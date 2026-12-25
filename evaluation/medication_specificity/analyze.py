"""Reproduce the medication-specific evidence analysis (Figure 3, MIMIC-III).

Load the trained factual model and shared sparse gate once. Evaluate the
test-set node interventions, select the representative case, and export
attention and statistics for plot.py. No training or gate updates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import config as project_config
import train_counterfactual as train_module
import model as model_module

DATASET = "mimic3"
SEED = 1203
MEDICATION_THRESHOLD = 0.35
TEST_BATCH_SIZE = 8
PERTURB_BATCH_SIZE = 32
TOP_K = 5
N_RANDOM = 20
PAIR_PER_ADMISSION = 1
BOOTSTRAP_REPLICATES = 2000

# Fixed representative case from the reported experiment. Revalidate the
# deterministic hash selection on the entire test cohort before exporting.
TARGET_HADM_ID = 186076
EXPECTED_PID = 6268
EXPECTED_TP_COUNT = 14
EXPECTED_VALID_NODES = 27

TEXT_NODE_NAMES = [
    "Background",
    "Chronic history",
    "Acute presentation",
    "Examination",
    "Pre-admission medication",
    "Safety information",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def stable_integer(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)

def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

def read_progress(path: Path):
    completed = {}
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] Ignore incomplete progress line {line_no}")
                continue
            completed[int(record["hadm_id"])] = record
    return completed

def iter_target_items(entry, hadm_id: int):
    """Normalize target containers for eligible and ineligible admissions."""
    targets_obj = entry.get("targets", {})
    if isinstance(targets_obj, dict):
        return list(targets_obj.items())
    if isinstance(targets_obj, list):
        if not targets_obj:
            return []
        # Defensive compatibility with a serialized list of target records.
        return [(item["target_med_id"], item) for item in targets_obj]
    raise TypeError(
        f"Unsupported targets container for hadm_id={hadm_id}: "
        f"{type(targets_obj).__name__}"
    )

def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

def append_jsonl(path: Path, value) -> None:
    with path.open("a+", encoding="utf-8") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(f.tell() - 1)
            if f.read(1) != "\n":
                f.write("\n")
        f.seek(0, os.SEEK_END)
        f.write(json.dumps(json_safe(value), ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

def write_csv(path: Path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def med_name(ds, med_id: int) -> str:
    name = ds.med_id_to_name.get(int(med_id))
    dbid = ds.med_id_to_drugbank.get(int(med_id), "DrugBank-ID-NA")
    if name:
        return f"{name} ({dbid})"
    return f"Medication {med_id} ({dbid})"

def build_node_labels(raw_batch, batch, sample_index: int, node_count: int):
    """Map decoder-memory positions to source-preserving evidence-unit labels.

    Token order follows src/model.py:
      six text views, padded diagnosis codes, padded procedure codes.
    The procedure offset must use the batch-padded diagnosis length, not the
    unpadded count of this particular admission.
    """
    labels = {i: TEXT_NODE_NAMES[i] for i in range(6)}

    d_codes = raw_batch["d_codes"][sample_index]
    d_descs = raw_batch["d_descs"][sample_index]
    p_codes = raw_batch["p_codes"][sample_index]
    p_descs = raw_batch["p_descs"][sample_index]

    d_padded = int(batch["d_embed"].shape[1])
    d_start = 6
    p_start = 6 + d_padded

    for j, code in enumerate(d_codes):
        desc = d_descs[j] if j < len(d_descs) else ""
        text = f"Dx {code}"
        if desc:
            text += f": {desc}"
        labels[d_start + j] = text

    for j, code in enumerate(p_codes):
        desc = p_descs[j] if j < len(p_descs) else ""
        text = f"Px {code}"
        if desc:
            text += f": {desc}"
        labels[p_start + j] = text

    # Keep explicit labels for any unexpected valid positions rather than
    # silently assigning them to the wrong evidence type.
    for idx in range(node_count):
        labels.setdefault(idx, f"Evidence node {idx}")
    return labels

def topk_nodes(attention: np.ndarray, valid_nodes: np.ndarray, k: int):
    """Stable top-k selection; ties are resolved by original node index."""
    if k <= 0:
        return np.asarray([], dtype=np.int64)
    values = attention[valid_nodes]
    order = np.lexsort((valid_nodes, -values))
    return valid_nodes[order[:k]].astype(np.int64)

def get_tp_medications(y_row, probability_row, threshold):
    y = np.asarray(y_row) >= 0.5
    predicted = np.asarray(probability_row) >= threshold
    return np.flatnonzero(y & predicted).astype(np.int64)

@torch.inference_mode()
def shared_forward_with_attention(factual, gate, model_module, batch):
    """Return sparse logits, mean-head Cross-Attention, reference and gates."""
    ref = model_module.forward_reference(factual, batch)

    gate_output = gate(
        [ref["z"].detach(), ref["full_layer1"].detach()],
        ref["mask"],
        training=False,
        hard_forward=False,
    )
    gates = gate_output[0][:, 0]  # [B, 2, N, N], one shared graph/admission

    h = ref["z"]
    for layer_index, block in enumerate(factual.set_encoder):
        h = model_module.block_with_edges(
            block, h, ref["mask"], gates[:, layer_index]
        )

    # return_aux=True exposes [B,H,M,N] attention weights.
    with model_module.math_sdpa_for_gate():
        logits_with_aux, decoder_aux = factual.decoder(
            factual.med_prototypes,
            h,
            return_aux=True,
            view_mask=ref["mask"],
        )
        # Use the same no-aux decoder path for baseline logits and all masked
        # predictions, avoiding a backend mismatch in logit-difference scores.
        logits = factual.decoder(
            factual.med_prototypes,
            h,
            return_aux=False,
            view_mask=ref["mask"],
        )

    attention = decoder_aux["token_attn"].mean(dim=1)  # [B,M,N]
    max_backend_difference = float(
        (logits_with_aux - logits).abs().max().detach().cpu().item()
    )

    return {
        "ref": ref,
        "gates": gates,
        "logits": logits,
        "attention": attention,
        "max_backend_difference": max_backend_difference,
    }

@torch.inference_mode()
def run_masked_batch(
    factual,
    model_module,
    z_batch,
    original_mask_batch,
    original_gates_batch,
    keep_batch,
    target_med_ids,
):
    """Run a batch of evidence-node deletion interventions.

    The already learned shared graph is held fixed. Removing node j also removes
    every incident directed edge (i,j) and (j,i) in both Set Transformer layers.
    The Gate is never rerun after the intervention.
    """
    masked_nodes = original_mask_batch & keep_batch

    edge_keep = (
        keep_batch[:, None, :, None]
        & keep_batch[:, None, None, :]
    )
    masked_gates = original_gates_batch * edge_keep.to(
        dtype=original_gates_batch.dtype
    )

    h = z_batch
    for layer_index, block in enumerate(factual.set_encoder):
        h = model_module.block_with_edges(
            block,
            h,
            masked_nodes,
            masked_gates[:, layer_index],
        )

    with model_module.math_sdpa_for_gate():
        # Match the no-aux decoder path used for the unmasked baseline logits.
        # Attention weights are extracted only in the separate baseline pass.
        logits = factual.decoder(
            factual.med_prototypes,
            h,
            return_aux=False,
            view_mask=masked_nodes,
        )

    row = torch.arange(logits.shape[0], device=logits.device)
    return logits[row, target_med_ids]


def make_intervention_tasks(
    hadm_id,
    pid,
    tp_ids,
    valid_nodes,
    attention_matrix,
    baseline_logits,
    ds,
):
    """One deterministic co-prescribed TP pair per admission, two targets."""
    if len(tp_ids) < 2 or len(valid_nodes) < 2:
        return [], None

    pair_rng = np.random.default_rng(stable_integer(f"pair:{SEED}:{hadm_id}"))
    pair = np.sort(
        pair_rng.choice(np.asarray(tp_ids, dtype=np.int64), size=2, replace=False)
    )

    k = min(TOP_K, len(valid_nodes) - 1)
    if k < 1:
        return [], None

    target_info = {}
    tasks = []

    for target_med, other_med in ((int(pair[0]), int(pair[1])),
                                  (int(pair[1]), int(pair[0]))):
        own_top = topk_nodes(
            attention_matrix[target_med], valid_nodes, k
        )
        other_top = topk_nodes(
            attention_matrix[other_med], valid_nodes, k
        )

        own_set = set(map(int, own_top))
        other_set = set(map(int, other_top))
        overlap = len(own_set & other_set)

        target_record = {
            "target_med_id": target_med,
            "target_medication": med_name(ds, target_med),
            "other_med_id": other_med,
            "other_medication": med_name(ds, other_med),
            "baseline_logit": float(baseline_logits[target_med]),
            "baseline_probability": float(1.0 / (1.0 + np.exp(-np.clip(
                baseline_logits[target_med], -60, 60
            )))),
            "k": int(k),
            "own_topk_nodes": own_top.tolist(),
            "other_topk_nodes": other_top.tolist(),
            "topk_overlap_count": int(overlap),
            "topk_jaccard": float(overlap / max(1, len(own_set | other_set))),
            "delta_own_topk": None,
            "delta_other_topk": None,
            "random_deltas": [],
        }
        target_info[target_med] = target_record

        tasks.append({
            "target_med_id": target_med,
            "condition": "own",
            "random_rep": -1,
            "removed_nodes": own_top.tolist(),
        })
        tasks.append({
            "target_med_id": target_med,
            "condition": "other",
            "random_rep": -1,
            "removed_nodes": other_top.tolist(),
        })

        random_rng = np.random.default_rng(
            stable_integer(f"random:{SEED}:{hadm_id}:{target_med}")
        )
        for rep in range(N_RANDOM):
            random_nodes = random_rng.choice(
                valid_nodes, size=k, replace=False
            ).astype(np.int64)
            tasks.append({
                "target_med_id": target_med,
                "condition": "random",
                "random_rep": int(rep),
                "removed_nodes": random_nodes.tolist(),
            })

    admission_meta = {
        "hadm_id": int(hadm_id),
        "pid": int(pid),
        "paired_medication_ids": pair.tolist(),
        "num_tp_medications": int(len(tp_ids)),
        "num_valid_evidence_nodes": int(len(valid_nodes)),
        "k": int(k),
        "targets": target_info,
    }
    return tasks, admission_meta

def cluster_bootstrap(values_by_admission, rng, n_boot=BOOTSTRAP_REPLICATES):
    """Bootstrap admission-level means; admissions are the independent units."""
    ids = sorted(values_by_admission)
    values = np.asarray([values_by_admission[i] for i in ids], dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan"), 0

    point = float(values.mean())
    if len(values) == 1:
        return point, point, point, 1

    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot = values[indices].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return point, float(low), float(high), int(len(values))

def flatten_interventions(admissions):
    target_rows = []
    random_rows = []
    for admission in admissions:
        for _, target in iter_target_items(admission, int(admission["hadm_id"])):
            own = target.get("delta_own_topk")
            other = target.get("delta_other_topk")
            random_values = target.get("random_deltas", [])
            if own is None or other is None or not random_values:
                continue
            random_mean = float(np.mean(random_values))
            random_sd = float(np.std(random_values, ddof=1)) if len(random_values) > 1 else 0.0
            row = {
                "hadm_id": int(admission["hadm_id"]),
                "pid": int(admission["pid"]),
                "target_med_id": int(target["target_med_id"]),
                "target_medication": target["target_medication"],
                "other_med_id": int(target["other_med_id"]),
                "other_medication": target["other_medication"],
                "baseline_logit": float(target["baseline_logit"]),
                "baseline_probability": float(target["baseline_probability"]),
                "k": int(target["k"]),
                "delta_own_topk": float(own),
                "delta_other_topk": float(other),
                "delta_random_mean": random_mean,
                "delta_random_sd": random_sd,
                "topk_overlap_count": int(target["topk_overlap_count"]),
                "topk_jaccard": float(target["topk_jaccard"]),
                "random_repeats": len(random_values),
            }
            target_rows.append(row)
            for rep, value in enumerate(random_values):
                random_rows.append({
                    "hadm_id": int(admission["hadm_id"]),
                    "target_med_id": int(target["target_med_id"]),
                    "random_rep": int(rep),
                    "delta_logit": float(value),
                })
    return target_rows, random_rows

def summarize_interventions(target_rows, output_dir):
    rng = np.random.default_rng(SEED + 77)
    conditions = [
        ("Own Top-K", "delta_own_topk"),
        ("Other-drug Top-K", "delta_other_topk"),
        ("Random-K", "delta_random_mean"),
    ]

    # First aggregate the two targets within each admission. This prevents
    # admissions with more targets from receiving greater statistical weight.
    admission_values = {}
    for label, column in conditions:
        grouped = defaultdict(list)
        for row in target_rows:
            grouped[int(row["hadm_id"])].append(float(row[column]))
        admission_values[label] = {
            hadm: float(np.mean(values)) for hadm, values in grouped.items()
        }

    summary_rows = []
    for label, _ in conditions:
        mean, low, high, n_adm = cluster_bootstrap(
            admission_values[label], rng
        )
        n_targets = len(target_rows)
        summary_rows.append({
            "condition": label,
            "mean_logit_drop": mean,
            "ci95_low": low,
            "ci95_high": high,
            "n_admissions": n_adm,
            "n_target_medications": n_targets,
        })

    # Paired admission-level contrasts.
    contrasts = [
        ("Own - Other", "Own Top-K", "Other-drug Top-K"),
        ("Own - Random", "Own Top-K", "Random-K"),
        ("Other - Random", "Other-drug Top-K", "Random-K"),
    ]
    contrast_rows = []
    for label, left, right in contrasts:
        common = sorted(set(admission_values[left]) & set(admission_values[right]))
        differences = {
            hadm: admission_values[left][hadm] - admission_values[right][hadm]
            for hadm in common
        }
        mean, low, high, n_adm = cluster_bootstrap(differences, rng)
        contrast_rows.append({
            "contrast": label,
            "mean_paired_difference": mean,
            "ci95_low": low,
            "ci95_high": high,
            "n_admissions": n_adm,
        })

    write_csv(output_dir / "intervention_summary.csv", summary_rows)
    write_csv(output_dir / "paired_contrasts.csv", contrast_rows)
    return summary_rows, contrast_rows


def run_interventions(ds, factual, gate, test_loader, device, cfg,
                      checkpoint, loaded_record, output_dir):
    """Evaluate both targets per admission and resume completed admissions."""
    progress_jsonl = output_dir / "intervention_progress.jsonl"
    run_metadata = output_dir / "run_metadata.json"
    metadata = {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "factual_checkpoint": str(cfg.factual_checkpoint),
        "factual_checkpoint_sha256": sha256_file(Path(cfg.factual_checkpoint)),
        "seed": SEED,
        "experiment": cfg.experiment,
        "checkpoint_epoch": int(loaded_record.get("epoch", -1)),
        "medication_threshold": MEDICATION_THRESHOLD,
        "top_k": TOP_K,
        "random_repeats": N_RANDOM,
        "test_batch_size": TEST_BATCH_SIZE,
        "perturb_batch_size": PERTURB_BATCH_SIZE,
        "pair_per_admission": PAIR_PER_ADMISSION,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "intervention": (
            "Delete target-specific or paired-medication Top-K evidence nodes, "
            "or matched random-K nodes, together with all incident directed "
            "edges in both Set Transformer layers. Keep the learned shared "
            "graph and Gate fixed; do not rerun Gate after masking."
        ),
        "output_directory": str(output_dir),
        "dataset": DATASET,
    }

    if progress_jsonl.exists() and not run_metadata.exists():
        raise RuntimeError(
            f"Found {progress_jsonl} but no matching {run_metadata}. "
            "The progress file cannot be safely associated with this checkpoint. "
            "Do not mix it with a new run; inspect or move the unverified progress "
            "file before restarting."
        )

    if run_metadata.exists():
        old_metadata = json.loads(run_metadata.read_text(encoding="utf-8"))
        for key in (
            "checkpoint_sha256",
            "factual_checkpoint_sha256",
            "seed",
            "medication_threshold",
            "top_k",
            "random_repeats",
            "pair_per_admission",
            "test_batch_size",
            "perturb_batch_size",
            "dataset",
        ):
            if old_metadata.get(key) != metadata.get(key):
                raise RuntimeError(
                    f"Existing progress belongs to a different experiment ({key}). "
                    f"Refusing to mix results in {output_dir}."
                )
    else:
        write_json(run_metadata, metadata)

    # Resume only from complete admission records. A truncated or incomplete
    # record is recomputed and replaced by a later JSONL record for that HADM.
    completed_raw = read_progress(progress_jsonl)
    completed = {}
    invalid_progress = []
    for hadm_id, entry in completed_raw.items():
        try:
            target_items = iter_target_items(entry, int(hadm_id))
            if target_items:
                is_complete = (
                    len(target_items) == 2
                    and all(
                        info.get("delta_own_topk") is not None
                        and info.get("delta_other_topk") is not None
                        and len(info.get("random_deltas", [])) == N_RANDOM
                        for _, info in target_items
                    )
                )
            else:
                # Empty target lists are valid only for admissions that do not
                # satisfy the eligibility rule.
                is_complete = (
                    int(entry.get("num_tp_medications", 0)) < 2
                    or int(entry.get("num_valid_evidence_nodes", 0)) < 2
                )
            if is_complete:
                completed[int(hadm_id)] = entry
            else:
                invalid_progress.append(int(hadm_id))
        except Exception:
            invalid_progress.append(int(hadm_id))

    if invalid_progress:
        print(
            f"[RESUME] ignoring {len(invalid_progress)} incomplete/corrupt "
            "admission records; they will be recomputed"
        )
    print(
        f"[RESUME] complete admissions={len(completed)} / "
        f"{len(test_loader.dataset)}"
    )

    progress = tqdm(
        test_loader,
        desc="Node interventions",
        unit="batch",
    )

    eligible_now = 0
    perturbations_now = 0
    backend_difference_max = 0.0

    seen_hadm_ids = set()
    for raw_batch in progress:
        batch = train_module._move(raw_batch, device)
        batch_hadm_ids = [
            int(batch["hadm_id"][i].item())
            for i in range(len(raw_batch["hadm_id"]))
        ]

        seen_hadm_ids.update(batch_hadm_ids)

        # Avoid another model forward for a batch whose admissions are already
        # complete in the resumable progress file.
        if all(hadm_id in completed for hadm_id in batch_hadm_ids):
            progress.set_postfix(
                completed=len(completed),
                eligible=eligible_now,
                new_perturbations=perturbations_now,
            )
            continue

        with torch.inference_mode():
            output = shared_forward_with_attention(
                factual, gate, model_module, batch
            )

        ref = output["ref"]
        gates = output["gates"]
        logits = output["logits"]
        probabilities = logits.sigmoid()
        attention = output["attention"]
        backend_difference_max = max(
            backend_difference_max, output["max_backend_difference"]
        )

        y_np = batch["y"].detach().cpu().numpy()
        prob_np = probabilities.detach().cpu().numpy()
        mask_np = ref["mask"].detach().cpu().numpy()
        attention_cpu = attention.detach().cpu()
        logits_np = logits.detach().cpu().numpy()

        tasks = []
        admission_entries = {}

        for i in range(len(raw_batch["hadm_id"])):
            hadm_id = int(batch["hadm_id"][i].item())
            pid = int(batch["pid"][i].item())

            if hadm_id in completed:
                continue

            valid_nodes = np.flatnonzero(mask_np[i]).astype(np.int64)
            tp_ids = get_tp_medications(
                y_np[i], prob_np[i], MEDICATION_THRESHOLD
            )

            if len(tp_ids) < 2 or len(valid_nodes) < 2:
                admission_entries[hadm_id] = {
                    "hadm_id": hadm_id,
                    "pid": pid,
                    "num_tp_medications": int(len(tp_ids)),
                    "num_valid_evidence_nodes": int(len(valid_nodes)),
                    "paired_medication_ids": [],
                    "targets": [],
                }
                continue

            eligible_now += 1
            attention_np = attention_cpu[i].numpy().astype(np.float64)
            tasks_i, entry = make_intervention_tasks(
                hadm_id=hadm_id,
                pid=pid,
                tp_ids=tp_ids,
                valid_nodes=valid_nodes,
                attention_matrix=attention_np,
                baseline_logits=logits_np[i],
                ds=ds,
            )
            if entry is None or len(tasks_i) != 2 * (2 + N_RANDOM):
                raise RuntimeError(
                    f"Unexpected intervention task count for hadm_id={hadm_id}: "
                    f"{len(tasks_i)}"
                )

            admission_entries[hadm_id] = entry
            for task in tasks_i:
                task["batch_index"] = i
                task["hadm_id"] = hadm_id
                tasks.append(task)

        # Execute masked forwards in bounded chunks to control GPU memory.
        task_results = defaultdict(lambda: defaultdict(list))
        for start_idx in range(0, len(tasks), PERTURB_BATCH_SIZE):
            chunk = tasks[start_idx:start_idx + PERTURB_BATCH_SIZE]
            z_rows = []
            mask_rows = []
            gate_rows = []
            keep_rows = []
            target_ids = []

            for task in chunk:
                bi = int(task["batch_index"])
                remove = set(map(int, task["removed_nodes"]))
                keep = torch.ones_like(ref["mask"][bi], dtype=torch.bool)
                if remove:
                    remove_idx = torch.as_tensor(
                        sorted(remove), dtype=torch.long, device=device
                    )
                    keep[remove_idx] = False

                z_rows.append(ref["z"][bi])
                mask_rows.append(ref["mask"][bi])
                gate_rows.append(gates[bi])
                keep_rows.append(keep)
                target_ids.append(int(task["target_med_id"]))

            target_logits = run_masked_batch(
                factual,
                model_module,
                torch.stack(z_rows, dim=0),
                torch.stack(mask_rows, dim=0),
                torch.stack(gate_rows, dim=0),
                torch.stack(keep_rows, dim=0),
                torch.as_tensor(target_ids, dtype=torch.long, device=device),
            )
            target_logits_np = target_logits.detach().cpu().numpy()

            for task, perturbed_logit in zip(chunk, target_logits_np):
                bi = int(task["batch_index"])
                hadm_id = int(task["hadm_id"])
                target_med = int(task["target_med_id"])
                base_logit = float(logits_np[bi, target_med])
                delta = base_logit - float(perturbed_logit)

                if task["condition"] == "own":
                    task_results[hadm_id][target_med].append(("own", delta))
                elif task["condition"] == "other":
                    task_results[hadm_id][target_med].append(("other", delta))
                else:
                    task_results[hadm_id][target_med].append(
                        ("random", delta, int(task["random_rep"]))
                    )

        # Persist every newly completed admission immediately for restart safety.
        for hadm_id, entry in admission_entries.items():
            target_output = []
            for target_med, target_info in iter_target_items(entry, hadm_id):
                values = task_results[hadm_id][int(target_med)]
                for kind, value, *extra in values:
                    if kind == "own":
                        target_info["delta_own_topk"] = float(value)
                    elif kind == "other":
                        target_info["delta_other_topk"] = float(value)

                random_pairs = [
                    (int(extra[0]), float(value))
                    for kind, value, *extra in values
                    if kind == "random"
                ]
                target_info["random_deltas"] = [
                    value for _, value in sorted(
                        random_pairs, key=lambda item: item[0]
                    )
                ]

                if (
                    target_info["delta_own_topk"] is None
                    or target_info["delta_other_topk"] is None
                    or len(target_info["random_deltas"]) != N_RANDOM
                ):
                    raise RuntimeError(
                        f"Incomplete interventions for hadm_id={hadm_id}, "
                        f"target_med={target_med}: "
                        f"own={target_info['delta_own_topk']} "
                        f"other={target_info['delta_other_topk']} "
                        f"random={len(target_info['random_deltas'])}/{N_RANDOM}"
                    )
                target_output.append(target_info)

            entry["targets"] = target_output
            append_jsonl(progress_jsonl, entry)
            completed[hadm_id] = entry
            perturbations_now += len(target_output) * (2 + N_RANDOM)

        progress.set_postfix(
            completed=len(completed),
            eligible=eligible_now,
            new_perturbations=perturbations_now,
        )

    # Use the latest record for each HADM. This avoids double-counting if an
    # incomplete record from an interrupted earlier attempt was superseded.
    admissions = [completed[k] for k in sorted(completed)]
    if set(completed) != seen_hadm_ids:
        raise RuntimeError("Progress admission IDs do not match the current test split.")
    if len(admissions) != len(test_loader.dataset):
        raise RuntimeError(
            f"Progress contains {len(admissions)} unique admissions, "
            f"but test split contains {len(test_loader.dataset)}."
        )

    target_rows, random_rows = flatten_interventions(admissions)
    eligible_admissions = sum(
        len(iter_target_items(entry, int(entry["hadm_id"]))) > 0
        for entry in admissions
    )

    # Hard validation before writing the final statistical summaries.
    if len(admissions) != 2223:
        raise RuntimeError(f"Expected 2,223 test admissions; got {len(admissions)}.")
    if eligible_admissions != 2217:
        raise RuntimeError(
            f"Expected 2,217 eligible admissions; got {eligible_admissions}."
        )
    if len(target_rows) != 4434:
        raise RuntimeError(
            f"Expected 4,434 target-medication rows; got {len(target_rows)}."
        )
    if len(random_rows) != 88680:
        raise RuntimeError(
            f"Expected 88,680 random interventions; got {len(random_rows)}."
        )

    per_admission = defaultdict(list)
    for row in target_rows:
        per_admission[int(row["hadm_id"])].append(row)
        if int(row["random_repeats"]) != N_RANDOM:
            raise RuntimeError(
                f"Expected {N_RANDOM} random repeats for HADM {row['hadm_id']}."
            )
        if float(row["baseline_probability"]) < MEDICATION_THRESHOLD:
            raise RuntimeError(
                f"Target medication is below the TP threshold in HADM {row['hadm_id']}."
            )
        numeric_values = [
            row["baseline_probability"],
            row["delta_own_topk"],
            row["delta_other_topk"],
            row["delta_random_mean"],
        ]
        if not np.isfinite(np.asarray(numeric_values, dtype=np.float64)).all():
            raise RuntimeError(
                f"Non-finite intervention values in HADM {row['hadm_id']}."
            )

    if len(per_admission) != 2217 or any(len(v) != 2 for v in per_admission.values()):
        raise RuntimeError(
            "Each of the 2,217 eligible admissions must have exactly two target rows."
        )

    # Verify that each within-admission pair is reciprocal and has the same
    # Top-5 overlap count in both target directions.
    for hadm_id, group in per_admission.items():
        target_ids = {int(row["target_med_id"]) for row in group}
        other_ids = {int(row["other_med_id"]) for row in group}
        overlap_values = {int(row["topk_overlap_count"]) for row in group}
        if target_ids != other_ids:
            raise RuntimeError(
                f"Non-reciprocal medication pair in HADM {hadm_id}."
            )
        if len(overlap_values) != 1:
            raise RuntimeError(
                f"Inconsistent Top-K overlap count in HADM {hadm_id}."
            )

    k_counts = defaultdict(int)
    for row in target_rows:
        k_counts[int(row["k"])] += 1
    if dict(sorted(k_counts.items())) != {4: 2, 5: 4432}:
        raise RuntimeError(
            f"Unexpected Top-K distribution: {dict(sorted(k_counts.items()))}; "
            "expected 2 rows with K=4 and 4,432 rows with K=5."
        )

    # Save the inputs required by plot.py.
    write_csv(output_dir / "interventions.csv", target_rows)
    write_csv(output_dir / "random_replicates.csv", random_rows)
    summarize_interventions(target_rows, output_dir)

    final_summary = {
        **metadata,
        "num_test_admissions_processed": len(admissions),
        "num_admissions_with_at_least_two_tp_medications": eligible_admissions,
        "num_target_medication_observations": len(target_rows),
        "num_random_interventions": len(random_rows),
        "k_distribution_target_rows": dict(sorted(k_counts.items())),
        "eligible_admission_unit": "hospital admission (HADM_ID)",
        "summary_unit": (
            "For each admission, average its two target-medication values; "
            "then compute the mean and admission-cluster bootstrap CI."
        ),
        "bootstrap_seed": SEED + 77,
        "max_baseline_backend_logit_difference": (
            backend_difference_max if backend_difference_max > 0 else None
        ),
        "interpretation": (
            "Positive delta_logit means removing the selected evidence nodes "
            "decreased the target medication's logit."
        ),
    }
    write_json(output_dir / "run_summary.json", final_summary)

    validation_lines = [
        "NODE INTERVENTION VALIDATION",
        f"seed={SEED}",
        f"experiment={cfg.experiment}",
        f"checkpoint_epoch={loaded_record.get('epoch')}",
        f"checkpoint={checkpoint}",
        f"checkpoint_sha256={metadata['checkpoint_sha256']}",
        f"test_admissions={len(admissions)}",
        f"eligible_admissions={eligible_admissions}",
        f"target_medication_rows={len(target_rows)}",
        f"random_interventions={len(random_rows)}",
        f"top_k_distribution={dict(sorted(k_counts.items()))}",
        f"bootstrap_replicates={BOOTSTRAP_REPLICATES}",
        f"progress_jsonl={progress_jsonl}",
        f"output_directory={output_dir}",
        "status=PASS",
    ]
    (output_dir / "intervention_validation.txt").write_text(
        "\n".join(validation_lines) + "\n",
        encoding="utf-8",
    )

    print("\n[NODE INTERVENTION STATISTICS COMPLETE]")
    print(f"Processed test admissions: {len(admissions)}")
    print(f"Eligible admissions: {eligible_admissions}")
    print(f"Target-medication observations: {len(target_rows)}")
    print(f"Random perturbations: {len(random_rows)}")
    print(f"K distribution: {dict(sorted(k_counts.items()))}")
    print(f"Output directory: {output_dir}")
    for name in (
        "intervention_progress.jsonl",
        "run_metadata.json",
        "interventions.csv",
        "random_replicates.csv",
        "intervention_summary.csv",
        "paired_contrasts.csv",
        "run_summary.json",
        "intervention_validation.txt",
    ):
        print(output_dir / name)
    return admissions


def to_int_list(values):
    if torch.is_tensor(values):
        return [int(x) for x in values.detach().cpu().reshape(-1).tolist()]
    return [int(x) for x in values]


def extract_attention(ds, factual, gate, test_loader, device, cfg,
                      checkpoint, loaded_record, output_dir, admissions):
    """Select the same case using the full cohort; export all 14 TP queries."""
    candidates = [
        int(row["hadm_id"]) for row in admissions
        if int(row["num_tp_medications"]) == EXPECTED_TP_COUNT
    ]
    if not candidates:
        raise ValueError("No test admission has exactly 14 TP medications.")
    selected_hadm = min(candidates, key=lambda hadm: stable_integer(f"{SEED}:{hadm}"))
    if selected_hadm != TARGET_HADM_ID:
        raise ValueError(
            f"Deterministic case selection changed: {selected_hadm}, expected {TARGET_HADM_ID}."
        )
    attention_csv = output_dir / "attention.csv"
    selected_json = output_dir / "attention_case.json"
    extraction_meta = output_dir / "attention_metadata.json"

    found = False
    for batch_index, raw_batch in enumerate(test_loader):
        hadm_ids = to_int_list(raw_batch["hadm_id"])
        if selected_hadm not in hadm_ids:
            continue

        sample_index = hadm_ids.index(selected_hadm)
        batch = train_module._move(raw_batch, device)

        with torch.inference_mode():
            output = shared_forward_with_attention(
                factual, gate, model_module, batch
            )

        logits = output["logits"][sample_index]
        probabilities = logits.sigmoid().detach().cpu().numpy()
        labels = batch["y"][sample_index].detach().cpu().numpy()
        tp_ids = get_tp_medications(
            labels, probabilities, MEDICATION_THRESHOLD
        )

        pid = int(batch["pid"][sample_index].item())
        valid_mask = output["ref"]["mask"][sample_index]
        valid_nodes = np.flatnonzero(
            valid_mask.detach().cpu().numpy()
        ).astype(np.int64)

        if pid != EXPECTED_PID:
            raise ValueError(
                f"Admission {selected_hadm} patient ID changed: {pid}."
            )
        if len(tp_ids) != EXPECTED_TP_COUNT:
            raise ValueError(
                f"Admission {selected_hadm} has {len(tp_ids)} TP medications "
                f"at threshold 0.35, expected exactly {EXPECTED_TP_COUNT}."
            )
        if len(valid_nodes) != EXPECTED_VALID_NODES:
            raise ValueError(
                f"Admission {selected_hadm} has {len(valid_nodes)} valid evidence "
                f"nodes, expected {EXPECTED_VALID_NODES}."
            )

        # Include ALL 14 true-positive medications; do not subsample.
        selected_med_ids = sorted(int(x) for x in tp_ids.tolist())
        attention = (
            output["attention"][sample_index]
            .detach().cpu().numpy().astype(np.float64)
        )
        node_labels = build_node_labels(
            raw_batch,
            batch,
            sample_index,
            int(valid_mask.shape[0]),
        )

        rows = []
        medications = []
        attention_sums = {}
        topk_counts = {}

        for med_id in selected_med_ids:
            weights = attention[med_id, valid_nodes].copy()
            if not np.isfinite(weights).all() or (weights < -1e-8).any():
                raise ValueError(
                    f"Invalid attention weights for medication {med_id}."
                )
            total = float(weights.sum())
            if total <= 0:
                raise ValueError(
                    f"Zero attention mass for medication {med_id}."
                )
            weights /= total

            full_weights = np.zeros(attention.shape[-1], dtype=np.float64)
            full_weights[valid_nodes] = weights
            top_nodes = set(
                int(x) for x in topk_nodes(
                    full_weights, valid_nodes, TOP_K
                )
            )
            medication_name = med_name(ds, med_id)
            probability = float(probabilities[med_id])

            medications.append({
                "med_id": med_id,
                "name": medication_name,
                "probability": probability,
            })
            attention_sums[str(med_id)] = float(weights.sum())
            topk_counts[str(med_id)] = len(top_nodes)

            for node_index, weight in zip(valid_nodes.tolist(), weights.tolist()):
                rows.append({
                    "hadm_id": selected_hadm,
                    "pid": pid,
                    "node_index": int(node_index),
                    "evidence_unit": node_labels[int(node_index)],
                    "med_id": med_id,
                    "medication": medication_name,
                    "mean_head_attention": float(weight),
                    "is_topk_for_medication": int(int(node_index) in top_nodes),
                })

        if len(rows) != EXPECTED_TP_COUNT * EXPECTED_VALID_NODES:
            raise ValueError(
                f"Expected {EXPECTED_TP_COUNT * EXPECTED_VALID_NODES} attention rows, "
                f"found {len(rows)}."
            )

        write_csv(attention_csv, rows)
        selected_case = {
            "hadm_id": selected_hadm,
            "pid": pid,
            "selection_score": stable_integer(
                f"{SEED}:{TARGET_HADM_ID}"
            ),
            "criterion": (
                "Exactly 14 TP medications; selected by minimum stable SHA256 "
                "rank among all exact-14 test admissions. All 14 TP medications "
                "are included; no attention-based selection."
            ),
            "seed": SEED,
            "threshold": MEDICATION_THRESHOLD,
            "checkpoint_epoch": int(loaded_record.get("epoch", -1)),
            "medications": medications,
            "valid_node_indices": valid_nodes.tolist(),
            "valid_node_labels": [
                node_labels[int(i)] for i in valid_nodes
            ],
        }
        write_json(selected_json, selected_case)

        metadata = {
            "hadm_id": selected_hadm,
            "pid": pid,
            "seed": SEED,
            "checkpoint_sha256": sha256_file(checkpoint),
            "factual_checkpoint_sha256": sha256_file(
                Path(cfg.factual_checkpoint)
            ),
            "checkpoint_epoch": int(loaded_record.get("epoch", -1)),
            "number_of_exact_14_tp_admissions": (
                len(candidates)
            ),
            "case_selection_source": (
                "complete_test_cohort"
            ),
            "all_tp_medications_included": True,
            "number_of_medications": len(selected_med_ids),
            "number_of_valid_evidence_nodes": len(valid_nodes),
            "number_of_attention_rows": len(rows),
            "attention_sums": attention_sums,
            "top5_counts": topk_counts,
            "max_aux_vs_no_aux_logit_difference": output[
                "max_backend_difference"
            ],
            "batch_index_in_test_loader": batch_index,
            "sample_index_in_batch": sample_index,
        }
        write_json(extraction_meta, metadata)

        print(
            f"[ATTENTION EXTRACTION PASS] hadm_id={TARGET_HADM_ID} pid={pid} "
            f"TP medications={len(selected_med_ids)} valid_nodes={len(valid_nodes)} "
            f"rows={len(rows)}"
        )
        print(f"[CSV] {attention_csv}")
        print(f"[JSON] {selected_json}")
        print(f"[META] {extraction_meta}")
        print("[ATTENTION SUMS]", attention_sums)
        print("[TOP5 COUNTS]", topk_counts)
        found = True
        break

    if not found:
        raise RuntimeError(
            f"Admission {selected_hadm} was not found in the MIMIC-III test loader."
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=project_config.dataset_root(DATASET))
    parser.add_argument("--factual-checkpoint", type=Path,
                        default=project_config.factual_output(DATASET, SEED) / "best_stage1.pt")
    parser.add_argument("--sparse-checkpoint", type=Path,
                        default=project_config.counterfactual_output(DATASET, SEED) / "best_sparse.pt")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / DATASET / "medication_specificity")
    parser.add_argument("--device", type=int, default=project_config.DEVICE,
                        help="Visible CUDA device index; CPU is used if CUDA is unavailable.")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(SEED)
    output_dir = args.output_dir.expanduser().resolve()
    checkpoint = args.sparse_checkpoint.expanduser().resolve()
    factual_checkpoint = args.factual_checkpoint.expanduser().resolve()
    for path in (checkpoint, factual_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    record = train_module._torchload(checkpoint, device="cpu")
    if not {"config", "gate"} <= record.keys():
        raise ValueError("Sparse checkpoint must contain config and gate.")
    stored = record["config"]
    if int(stored.get("seed", -1)) != SEED:
        raise ValueError(f"Expected seed {SEED}.")
    if stored.get("experiment") != "B":
        raise ValueError("Expected the final experiment-B checkpoint.")
    if stored.get("dataset", DATASET) != DATASET:
        raise ValueError("Expected a MIMIC-III checkpoint.")
    if abs(float(stored.get("medication_threshold", -1)) - MEDICATION_THRESHOLD) > 1e-9:
        raise ValueError(f"Expected threshold {MEDICATION_THRESHOLD}.")

    cfg = train_module.Config()
    for key, value in stored.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    # Allow checkpoints and data to be relocated from the training machine.
    cfg.dataset = DATASET
    cfg.root = str(args.data_root.expanduser().resolve())
    cfg.factual_checkpoint = str(factual_checkpoint)
    cfg.out_dir = str(checkpoint.parent)
    cfg.device = args.device
    cfg.batch_size = TEST_BATCH_SIZE
    cfg.num_workers = 0
    device = torch.device(f"cuda:{cfg.device}" if torch.cuda.is_available() else "cpu")

    ds, prototypes, loaders = train_module._load_data(cfg)
    if len(loaders["test"].dataset) != 2223 or ds.num_med != 151:
        raise ValueError("The dataset does not match the reported MIMIC-III experiment.")
    factual = train_module._load_factual(ds, prototypes, cfg, device)
    gate, loaded_record = train_module.load_gate(cfg, factual, device, checkpoint)
    for model in (factual, gate):
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DEVICE] {device}")
    print(f"[CHECKPOINT] {checkpoint}")
    print(f"[OUTPUT] {output_dir}")
    print(f"[DATA] visits={len(ds)} patients={ds.num_patients} medications={ds.num_med}")
    test_loader = loaders["test"]
    admissions = run_interventions(
        ds, factual, gate, test_loader, device, cfg, checkpoint, loaded_record, output_dir
    )
    extract_attention(
        ds, factual, gate, test_loader, device, cfg, checkpoint, loaded_record, output_dir,
        admissions
    )
    print("[COMPLETE] Figure 3 data are ready for plot.py.")


if __name__ == "__main__":
    main()
