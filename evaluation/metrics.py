#!/usr/bin/env python3
"""Reproduce Table 1 of CF-EviMed from the selected model checkpoints.

From the project root:
    python evaluation/metrics.py
    python evaluation/metrics.py --dataset mimic3 --device 0
    python evaluation/metrics.py --dataset mimic4 --model sparse
    python evaluation/metrics.py --dataset mimic3 --no-med0-checkpoint PATH

Uses only the saved test_patient_indices, the original aligned inputs and
DrugBank DDI adjacency. No training, checkpoint selection, threshold tuning,
or previously exported predictions. The checkpoints must be trusted files.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 1203
THRESHOLD = 0.35
DATASETS = {"mimic3": ("MIMIC-III", 151), "mimic4": ("MIMIC-IV", 148)}
METRICS = ("Jaccard", "PRAUC", "F1", "DDI")


def average_precision(y, scores):
    """Non-interpolated AP with tied scores grouped; undefined without positives."""
    y = np.asarray(y, dtype=bool).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(y.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ranked)), len(ranked) - 1]
    tp = np.cumsum(y[order], dtype=np.float64)[ends]
    return float(np.sum((tp / (ends + 1)) * (np.diff(np.r_[0.0, tp]) / n_pos)))


def validate_ddi(matrix, num_med):
    matrix = np.asarray(matrix)
    if matrix.shape != (num_med, num_med):
        raise ValueError(f"DDI matrix shape {matrix.shape} does not match {num_med} medications.")
    if not np.isfinite(matrix).all() or not np.isin(matrix, (0, 1)).all():
        raise ValueError("DDI adjacency must be finite and binary.")
    if not np.array_equal(matrix, matrix.T) or np.any(np.diag(matrix) != 0):
        raise ValueError("DDI adjacency must be symmetric with a zero diagonal.")
    return matrix


def pair_weighted_ddi(pred, ddi):
    """Total adverse unordered predicted pairs / total unordered predicted pairs."""
    total = interacting = 0
    for row in pred:
        ids = np.flatnonzero(row)
        n = len(ids)
        total += n * (n - 1) // 2
        interacting += int(np.triu(ddi[np.ix_(ids, ids)], k=1).sum())
    return interacting / total if total else 0.0


def compute_metrics(y, prob, pid, ddi):
    """The same patient-macro JA/F1/AP and global-pair DDI as the original scripts."""
    labels = np.asarray(y)
    prob = np.asarray(prob)
    pid = np.asarray(pid)
    if labels.ndim != 2 or labels.shape != prob.shape or not len(labels):
        raise ValueError("Expected nonempty, matching [visits, medications] labels/probabilities.")
    if pid.shape != (len(labels),):
        raise ValueError("Patient IDs must align one-to-one with visits.")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be binary.")
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Expected finite sigmoid probabilities in [0, 1].")
    ddi = validate_ddi(ddi, labels.shape[1])
    labels = labels.astype(bool)
    # Preserve the checkpoint inference dtype for thresholding, as in the
    # training evaluators. This also ensures all threshold-based metrics use
    # exactly the same medication decisions. AP uses continuous float64 scores.
    pred = prob >= THRESHOLD
    tp = (pred & labels).sum(axis=1).astype(np.float64)
    fp = (pred & ~labels).sum(axis=1).astype(np.float64)
    fn = (~pred & labels).sum(axis=1).astype(np.float64)
    union = tp + fp + fn
    denom_f1 = 2 * tp + fp + fn
    ja = np.divide(tp, union, out=np.ones_like(tp), where=union != 0)
    f1 = np.divide(2 * tp, denom_f1, out=np.zeros_like(tp), where=denom_f1 != 0)
    # Average visits within a patient, then average patients equally.
    _, inv = np.unique(pid, return_inverse=True)
    counts = np.bincount(inv)
    patient_ja = np.bincount(inv, weights=ja) / counts
    patient_f1 = np.bincount(inv, weights=f1) / counts
    # AP is calculated using continuous scores, not thresholded predictions.
    aps = []
    for i in range(len(counts)):
        rows = inv == i
        ap = average_precision(labels[rows], prob[rows])
        if ap is not None:
            aps.append(ap)
    return {
        "Jaccard": float(patient_ja.mean()),
        "PRAUC": float(np.mean(aps)) if aps else None,
        "F1": float(patient_f1.mean()),
        "DDI": float(pair_weighted_ddi(pred, ddi)),
    }


def check_factual_checkpoint(ck, dataset, ds, no_med0=False):
    name, num_med = DATASETS[dataset]
    if ds.num_med != num_med or int(ck.get("num_med", -1)) != num_med:
        raise ValueError(f"{name}: expected {num_med} medications in data and checkpoint.")
    if ck.get("dataset") and str(ck["dataset"]).upper() != name:
        raise ValueError("Factual checkpoint dataset mismatch.")
    if not math.isclose(float(ck.get("threshold", -1)), THRESHOLD, abs_tol=1e-9, rel_tol=0):
        raise ValueError("Factual checkpoint threshold is not 0.35.")
    if int(ck["config"].get("seed", SEED)) != SEED:
        raise ValueError("Expected the paper's seed 1203 checkpoint.")
    saved = ck.get("med_id_to_drugbank")
    if saved is not None and {int(k): str(v) for k, v in saved.items()} != ds.med_id_to_drugbank:
        raise ValueError("Factual checkpoint medication order mismatch.")
    if "role_dims" in ck and ck["role_dims"] != ds.role_dims:
        raise ValueError("Factual checkpoint evidence embedding dimension mismatch.")
    if not no_med0 and ck.get("view_order") is not None:
        if tuple(ck["view_order"]) != ("bg", "chronic", "acute", "exam", "med0", "safety", "d", "p"):
            raise ValueError("Factual checkpoint evidence order mismatch.")
    has_med0 = any(k.startswith("proj_med0.") for k in ck["model"])
    if has_med0 == no_med0:
        raise ValueError("Checkpoint architecture mismatch: Med0 projector presence is incorrect.")


def load_ddi(root, ds, load_pickle, torch):
    """Check DDI vocabulary against the exact index order used by preprocessing."""
    folder = root / "processed"
    mapping = json.loads((folder / "med_idx2db.json").read_text(encoding="utf-8"))
    ordered = {int(k): str(v) for k, v in mapping.items()}
    if ordered != ds.med_id_to_drugbank:
        raise ValueError("DDI medication index order does not match the aligned dataset.")
    obj = load_pickle(str(folder / "ddi_A_final.pkl"))
    if isinstance(obj, Mapping):
        for key in ("ddi_A", "ddi_adj", "ddi_matrix", "matrix", "adjacency", "adverse"):
            if key in obj:
                obj = obj[key]
                break
        else:
            raise ValueError("No recognized adjacency field in ddi_A_final.pkl.")
    if torch.is_tensor(obj):
        obj = obj.detach().cpu().numpy()
    return validate_ddi(obj, ds.num_med)


def make_no_med0(model_class, ds, proto, ck, torch, device):
    """Exact token/projector removal used by the original Med0 ablation."""
    class NoMed0(model_class):
        def __init__(self, **kw):
            super().__init__(**kw)
            del self.proj_med0

        def encode_evidence(self, batch, evidence_keep_mask=None):
            roles = ("bg", "chronic", "acute", "exam", "safety")
            text_mask, d_mask, p_mask = self.effective_masks(batch)
            text_mask = text_mask[:, [0, 1, 2, 3, 5]]
            text = torch.stack([getattr(self, "proj_" + r)(self.drop(batch[r + "_embed"]))
                                for r in roles], dim=1)
            d = self.proj_d(self.drop(batch["d_embed"]))
            p = self.proj_p(self.drop(batch["p_embed"]))
            mask = torch.cat((text_mask, d_mask, p_mask), dim=1)
            # The original ablation removes Med0 rather than zeroing its embedding.
            if evidence_keep_mask is not None:
                if evidence_keep_mask.shape != mask.shape:
                    raise ValueError("Invalid no-Med0 evidence mask.")
                mask = mask & evidence_keep_mask.to(device=mask.device, dtype=torch.bool)
            tokens = self.token_ln(torch.cat((text, d, p), dim=1))
            tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
            for block in self.set_encoder:
                tokens = block(tokens, mask)
            return tokens, mask, {}

    c = ck["config"]
    model = NoMed0(
        **{r + "_dim": getattr(ds, r + "_dim")
           for r in ("bg", "chronic", "acute", "exam", "med0", "safety", "d", "p")},
        num_med=ds.num_med, med_prototypes=torch.as_tensor(proto),
        view_dim=int(c.get("view_dim", 512)), dropout=float(c.get("dropout", 0.2)),
        nhead=int(c.get("nhead", 4)), set_layers=int(c.get("set_layers", 2)),
        freeze_med_proto=True, use_view_mask=True,
    )
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval()


def infer_factual(model, loader, device, torch, core):
    """The original Stage-1 forward path (return_aux=False)."""
    model.eval()
    rows = []
    with torch.no_grad():
        for raw in loader:
            batch = core._move(raw, device)
            rows.append(tuple(t.detach().cpu().numpy() for t in (
                batch["y"], model(batch).sigmoid(), batch["pid"], batch["hadm_id"])))
    return concatenate(rows)


def infer_sparse(model, gate, loader, device, torch, core):
    """The original Stage-2 deterministic hard shared-graph forward path."""
    model.eval()
    gate.eval()
    rows = []
    with torch.no_grad():
        for raw in loader:
            batch = core._move(raw, device)
            ref = core.forward_reference(model, batch)
            masks, _ = core.shared_mask(model, gate, ref, training=False)
            logits, _ = core.shared_forward(model, ref, masks)
            rows.append(tuple(t.detach().cpu().numpy() for t in (
                batch["y"], logits.sigmoid(), batch["pid"], batch["hadm_id"])))
    return concatenate(rows)


def concatenate(rows):
    if not rows:
        raise ValueError("Empty test set.")
    return tuple(np.concatenate(parts, axis=0) for parts in zip(*rows))


def evaluate_dataset(dataset, args, torch, core, config):
    name, count = DATASETS[dataset]
    data_root = Path(args.root or config.dataset_root(dataset)).expanduser().resolve()
    factual_path = Path(args.factual_checkpoint or
                        config.factual_output(dataset, SEED) / "best_stage1.pt").expanduser().resolve()
    sparse_path = Path(args.sparse_checkpoint or
                       config.counterfactual_output(dataset, SEED) / "best_sparse.pt").expanduser().resolve()
    wants_sparse = args.model in ("both", "sparse")
    wants_factual = args.model in ("both", "factual")
    if args.device >= 0 and torch.cuda.is_available():
        if args.device >= torch.cuda.device_count():
            raise ValueError(f"Visible CUDA device {args.device} not available.")
        device = torch.device(f"cuda:{args.device}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    core._seed_everything(SEED)

    cfg = core.Config()
    if wants_sparse:
        ck_sparse = core._torchload(sparse_path)
        saved = ck_sparse["config"]
        cfg = core.Config(**{k: v for k, v in saved.items()
                             if k in core.Config.__dataclass_fields__})
        if cfg.experiment != "B" or cfg.seed != SEED:
            raise ValueError("Expected final experiment B, seed 1203.")
        if not math.isclose(cfg.medication_threshold, THRESHOLD, abs_tol=1e-9, rel_tol=0):
            raise ValueError("Sparse checkpoint medication threshold mismatch.")
        recorded_dataset = saved.get("dataset") or Path(saved.get("root", "")).name
        if recorded_dataset in DATASETS and recorded_dataset != dataset:
            raise ValueError("Sparse checkpoint belongs to a different dataset.")
    # Relocate paths to the public repository. Model/Gate settings remain as saved.
    cfg.dataset = dataset
    cfg.root = str(data_root)
    cfg.factual_checkpoint = str(factual_path)
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.device = args.device
    ds, proto, loaders = core._load_data(cfg)
    if ds.num_med != count:
        raise ValueError(f"{name}: expected {count} medications, found {ds.num_med}.")
    ddi = load_ddi(data_root, ds, core.load_pickle, torch)
    test = loaders["test"]
    # Verify the exact admissions selected by the saved patient split.
    expected = [(int(ds.samples[i].pid), int(ds.samples[i].hadm_id))
                for i in test.dataset.indices]
    if len(set(expected)) != len(expected):
        raise ValueError("Duplicate patient/admission IDs in the test set.")
    ck_fact = core._torchload(factual_path)
    check_factual_checkpoint(ck_fact, dataset, ds)
    model = core._load_factual(ds, proto, cfg, device)
    result = []

    def report(label, outputs, ck, path):
        y, prob, pid, hadm = outputs
        if list(zip(pid.tolist(), hadm.tolist())) != expected:
            raise ValueError("Test predictions do not match the saved test admission order.")
        values = compute_metrics(y, prob, pid, ddi)
        line = {"Dataset": name, "Model": label, **values}
        print(f"[{name} {label}] checkpoint={path} epoch={ck.get('epoch', '?')} "
              f"patients={len(np.unique(pid))} visits={len(pid)}", flush=True)
        print("  " + "  ".join(f"{key}={val:.6f}" if val is not None else f"{key}=NA"
                                for key, val in values.items()), flush=True)
        result.append(line)

    if wants_factual:
        report("CF-EviMed-Factual", infer_factual(model, test, device, torch, core),
               ck_fact, factual_path)
    if wants_sparse:
        # The original loader checks both the method ID and the exact SHA256 of
        # the factual anchor used to train this Gate. Never silently choose another anchor.
        gate, record = core.load_gate(cfg, model, device, sparse_path)
        report("CF-EviMed-Sparse", infer_sparse(model, gate, test, device, torch, core),
               record, sparse_path)
    if args.no_med0_checkpoint:
        path = Path(args.no_med0_checkpoint).expanduser().resolve()
        ck = core._torchload(path)
        check_factual_checkpoint(ck, dataset, ds, no_med0=True)
        ablation = make_no_med0(core.Stage1MedicationPredictor, ds, proto, ck, torch, device)
        report("CF-EviMed-Factual (w/o Med0)",
               infer_factual(ablation, test, device, torch, core), ck, path)
    return result


def selftest():
    # Two visits for patient 0, one for patient 1. This distinguishes visit
    # macro from patient macro; DDI uses pairs globally, not either mean.
    y = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]])
    prob = np.array([[.9, .7, .1], [.8, .6, .5], [.1, .2, .9]])
    pid = np.array([0, 0, 1])
    ddi = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    got = compute_metrics(y, prob, pid, ddi)
    expected = {
        "Jaccard": (.5 * (.5 + 2 / 3) + 1) / 2,
        "F1": (.5 * (2 / 3 + .8) + 1) / 2,
        # Patient 0's negative .7 precedes its third positive .6.
        "PRAUC": ((1 + 1 + 3 / 4) / 3 + 1) / 2,
        "DDI": 2 / 4,
    }
    for k in METRICS:
        if not np.isclose(got[k], expected[k], atol=1e-12, rtol=0):
            raise AssertionError(f"{k}: {got[k]} != {expected[k]}")
    assert average_precision([1, 0], [.5, .5]) == .5
    assert average_precision([0, 0], [.5, .5]) is None
    assert pair_weighted_ddi(np.array([[True, False, False]]), ddi) == 0
    assert compute_metrics([[1, 0, 0]], [[.35, 0, 0]], [1], ddi)["F1"] == 1
    assert compute_metrics([[1, 0, 0]], np.array([[.35, 0, 0]], dtype=np.float32),
                           [1], ddi)["F1"] == 1
    print("[METRICS SELFTEST PASS] " + json.dumps(got), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", "--dataset", nargs="+", choices=tuple(DATASETS),
                        default=list(DATASETS))
    parser.add_argument("--model", choices=("both", "factual", "sparse"), default="both")
    parser.add_argument("--device", type=int, default=0, help="Visible CUDA index; -1 forces CPU.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--root", help="Override data directory (single dataset only).")
    parser.add_argument("--factual-checkpoint", help="Override best_stage1.pt (single dataset only).")
    parser.add_argument("--sparse-checkpoint", help="Override best_sparse.pt (single dataset only).")
    parser.add_argument("--no-med0-checkpoint", help="Optional separately trained no-Med0 checkpoint.")
    parser.add_argument("--output", default=str(ROOT / "outputs" / "table1_metrics.csv"),
                        help="Aggregate CSV, no patient-level records are written.")
    parser.add_argument("--selftest", action="store_true", help="Test metric definitions without checkpoints.")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if (len(args.datasets) != 1 and any((args.root, args.factual_checkpoint,
                                        args.sparse_checkpoint, args.no_med0_checkpoint))):
        parser.error("Choose a single --dataset when overriding data/checkpoint paths.")
    if args.batch_size <= 0 or args.num_workers < 0 or args.device < -1:
        parser.error("Invalid device, batch size or worker count.")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("Dataset names must not be repeated.")

    # Lazy imports permit the numerical selftest with only NumPy installed.
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    import config
    import train_counterfactual as core

    rows = []
    for dataset in args.datasets:
        rows.extend(evaluate_dataset(dataset, args, torch, core, config))
    out = Path(args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("Dataset", "Model", *METRICS))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[TABLE 1] {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
