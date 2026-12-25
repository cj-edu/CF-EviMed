# -*- coding: utf-8 -*-
"""Attention-only analyses for the final MCEG shared sparse evidence graph.

This script is an add-on to the final MCEG implementation. It does not modify
train_counterfactual.py, model.py, or dataset.py, and it performs no training.

Experiment A - edge overlap
    Compare the MCEG native hard-Gate mask with factual Attention-top-k under
    exactly the same per-admission, per-layer edge budgets. Report overlap
    fraction (intersection / MCEG edges), Jaccard, precision, and recall for
    each layer and for the two layers combined.

Experiment B - layer-wise budget sensitivity
    Keep each admission's TOTAL number of selected edges equal to the MCEG
    reference total, redistribute that total over the two Set layers using
    nine predefined ratios, and select the top attention edges within each
    layer. No Gate or predictor is retrained.

All edge budgets count valid directed off-diagonal edges. Self-loops are
preserved by the mask implementation but excluded from budget and overlap
statistics, matching the original comparison script.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import config as project_config
import train_counterfactual as core


DEFAULT_LAYER_RATIOS = (
    "1:1,1:1.5,1:2,1:2.5,1:3,1.5:1,2:1,2.5:1,3:1"
)


@dataclass
class AttentionAnalysisConfig:
    dataset: str = "mimic3"
    root: str = ""
    factual_checkpoint: str = ""
    reference_checkpoint: str = ""
    out_dir: str = ""
    seed: int = 1203
    device: int = 0
    batch_size: int = 64
    num_workers: int = 0
    gate_rank: int = 32
    gate_bias: float = 2.5
    hard_concrete_temperature: float = 0.33
    medication_threshold: float = 0.35
    layer_ratios: str = DEFAULT_LAYER_RATIOS
    splits: str = "val,test"


def _build_core_cfg(cfg: AttentionAnalysisConfig):
    c = core.Config()
    c.dataset = cfg.dataset
    c.root = cfg.root
    c.factual_checkpoint = cfg.factual_checkpoint
    c.out_dir = cfg.out_dir
    c.experiment = "B"
    c.seed = cfg.seed
    c.device = cfg.device
    c.batch_size = cfg.batch_size
    c.num_workers = cfg.num_workers
    c.gate_rank = cfg.gate_rank
    c.gate_bias = cfg.gate_bias
    c.hard_concrete_temperature = cfg.hard_concrete_temperature
    c.medication_threshold = cfg.medication_threshold
    return c


def _parse_layer_ratios(value: str):
    ratios = []
    seen = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid layer ratio {item!r}; expected L1:L2")
        r1, r2 = map(float, parts)
        if not (math.isfinite(r1) and math.isfinite(r2) and r1 > 0 and r2 > 0):
            raise ValueError(f"Layer ratio values must be finite and positive: {item!r}")
        label = f"{r1:g}:{r2:g}"
        if label in seen:
            raise ValueError(f"Duplicate layer ratio: {label}")
        seen.add(label)
        ratios.append((label, r1, r2))
    if not ratios:
        raise ValueError("At least one layer ratio is required")
    return ratios


def _method_key(ratio_label: str):
    left, right = ratio_label.split(":")
    left = left.replace(".", "p")
    right = right.replace(".", "p")
    return f"Attention_ratio_{left}_to_{right}"


def _budget_from_reference(reference_masks: torch.Tensor, valid: torch.Tensor):
    """Exact valid directed off-diagonal edge counts [B,2] from MCEG masks."""
    if reference_masks.ndim != 4 or reference_masks.shape[1] != 2:
        raise ValueError(f"Expected reference masks [B,2,N,N], got {tuple(reference_masks.shape)}")
    if valid.shape != (reference_masks.shape[0], reference_masks.shape[2], reference_masks.shape[3]):
        raise ValueError("Reference mask and valid-edge tensor shapes do not match")
    return ((reference_masks.detach() > 0.5) & valid[:, None]).sum(dim=(-1, -2)).long()


def _topk_masks(scores: torch.Tensor, valid: torch.Tensor, budgets: torch.Tensor):
    """Create [B,2,N,N] masks with exactly K valid directed edges per layer."""
    if scores.ndim != 4 or scores.shape[1] != 2:
        raise ValueError(f"scores must be [B,2,N,N], got {tuple(scores.shape)}")
    b, layers, n, n2 = scores.shape
    if n != n2 or tuple(valid.shape) != (b, n, n) or tuple(budgets.shape) != (b, layers):
        raise ValueError("Incompatible score/valid/budget shapes")
    masks = torch.zeros_like(scores, dtype=torch.float32)
    eye = torch.eye(n, device=scores.device, dtype=torch.bool)
    masks[:, :, eye] = 1.0
    for bi in range(b):
        candidates = valid[bi].nonzero(as_tuple=False)
        n_candidates = int(candidates.shape[0])
        for li in range(layers):
            k = int(budgets[bi, li].item())
            if k < 0 or k > n_candidates:
                raise ValueError(
                    f"Invalid edge budget {k} for {n_candidates} candidates "
                    f"(batch={bi}, layer={li})"
                )
            if k == 0:
                continue
            values = scores[bi, li][valid[bi]]
            if not torch.isfinite(values).all():
                raise ValueError(f"Non-finite attention scores at batch={bi}, layer={li}")
            selected = torch.topk(values, k=k, largest=True, sorted=False).indices
            chosen = candidates[selected]
            masks[bi, li, chosen[:, 0], chosen[:, 1]] = 1.0
    return masks


def _redistribute_total_budget(
    total_budgets: torch.Tensor,
    valid: torch.Tensor,
    ratio: tuple[float, float],
):
    """Split each admission's fixed total budget according to L1:L2.

    Uses nearest-integer rounding for the requested L1 allocation, then clamps
    to the feasible interval so neither layer exceeds its candidate-edge
    capacity. The L1+L2 total is preserved exactly for every admission.
    """
    if total_budgets.ndim != 1 or valid.ndim != 3:
        raise ValueError("Expected total_budgets [B] and valid [B,N,N]")
    if total_budgets.shape[0] != valid.shape[0]:
        raise ValueError("Batch size mismatch in budget redistribution")
    r1, r2 = map(float, ratio)
    if not (math.isfinite(r1) and math.isfinite(r2) and r1 > 0 and r2 > 0):
        raise ValueError(f"Invalid ratio: {ratio}")

    candidate_counts = valid.sum(dim=(-1, -2)).long()
    result = torch.zeros((valid.shape[0], 2), dtype=torch.long, device=valid.device)
    for bi in range(valid.shape[0]):
        total = int(total_budgets[bi].item())
        # The same valid off-diagonal candidate set is used by both Set layers.
        cap1 = int(candidate_counts[bi].item())
        cap2 = cap1
        if total < 0 or total > cap1 + cap2:
            raise ValueError(
                f"Total budget {total} exceeds two-layer capacity {cap1 + cap2} "
                f"for batch item {bi}"
            )
        desired_l1 = int(math.floor(total * r1 / (r1 + r2) + 0.5))
        min_l1 = max(0, total - cap2)
        max_l1 = min(cap1, total)
        k1 = min(max(desired_l1, min_l1), max_l1)
        k2 = total - k1
        result[bi, 0] = k1
        result[bi, 1] = k2

    if not torch.equal(result.sum(dim=1), total_budgets.long()):
        raise AssertionError("Layer redistribution changed the per-admission total budget")
    if (result[:, 0] > candidate_counts).any() or (result[:, 1] > candidate_counts).any():
        raise AssertionError("Layer redistribution exceeded candidate-edge capacity")
    return result


def _factual_attention_scores(factual, ref):
    """Mean factual attention weights across heads for both Set layers.

    This preserves the attention extraction protocol from the previous
    comparison script: layer 1 uses the evidence-unit embeddings; layer 2 uses
    the full first-layer representations.
    """
    mask = ref["mask"]
    safe_mask = mask.clone()
    empty = ~safe_mask.any(dim=1)
    if empty.any():
        safe_mask[empty, 0] = True
    scores = []
    for li, block in enumerate(factual.set_encoder):
        x = ref["z"] if li == 0 else ref["full_layer1"]
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        _, weights = block.attn(
            x, x, x,
            key_padding_mask=~safe_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        if weights.ndim == 4:  # [B,H,N,N]
            weights = weights.mean(dim=1)
        elif weights.ndim != 3:
            raise RuntimeError(f"Unexpected MHA weight shape: {tuple(weights.shape)}")
        scores.append(weights)
    result = torch.stack(scores, dim=1)
    if result.shape[1] != 2:
        raise RuntimeError(f"Expected two Set layers, got attention shape {tuple(result.shape)}")
    return result


def _safe_ratio(numerator: int, denominator: int):
    return float(numerator / denominator) if denominator > 0 else None


def _edge_overlap_rows(mceg_masks, attention_masks, valid, pids, hadm_ids, split, seed):
    """Per-admission/per-layer overlap rows; self-loops are excluded."""
    mceg = (mceg_masks > 0.5) & valid[:, None]
    attn = (attention_masks > 0.5) & valid[:, None]
    rows = []
    batch_size = int(valid.shape[0])
    for bi in range(batch_size):
        per_layer = []
        for li in range(2):
            m = mceg[bi, li]
            a = attn[bi, li]
            intersection = int((m & a).sum().item())
            m_count = int(m.sum().item())
            a_count = int(a.sum().item())
            union = int((m | a).sum().item())
            per_layer.append((intersection, m_count, a_count, union))
            rows.append({
                "split": split,
                "seed": int(seed),
                "pid": int(pids[bi]),
                "hadm_id": int(hadm_ids[bi]),
                "layer": f"L{li + 1}",
                "mceg_edges": m_count,
                "attention_edges": a_count,
                "intersection": intersection,
                "union": union,
                "overlap_fraction": _safe_ratio(intersection, m_count),
                "jaccard": float(intersection / union) if union else 1.0,
                "precision": _safe_ratio(intersection, a_count),
                "recall": _safe_ratio(intersection, m_count),
            })

        intersection = sum(x[0] for x in per_layer)
        m_count = sum(x[1] for x in per_layer)
        a_count = sum(x[2] for x in per_layer)
        union = sum(x[3] for x in per_layer)
        rows.append({
            "split": split,
            "seed": int(seed),
            "pid": int(pids[bi]),
            "hadm_id": int(hadm_ids[bi]),
            "layer": "All",
            "mceg_edges": m_count,
            "attention_edges": a_count,
            "intersection": intersection,
            "union": union,
            "overlap_fraction": _safe_ratio(intersection, m_count),
            "jaccard": float(intersection / union) if union else 1.0,
            "precision": _safe_ratio(intersection, a_count),
            "recall": _safe_ratio(intersection, m_count),
        })
    return rows


def _summarize_overlap(rows):
    summary = {}
    for layer in ("L1", "L2", "All"):
        subset = [row for row in rows if row["layer"] == layer]
        item = {"n_admissions": len(subset)}
        for field in ("overlap_fraction", "jaccard", "precision", "recall"):
            values = np.asarray(
                [row[field] for row in subset if row[field] is not None], dtype=np.float64
            )
            item[field] = {
                "mean": float(values.mean()) if values.size else None,
                "std": float(values.std(ddof=1)) if values.size > 1 else (0.0 if values.size else None),
                "median": float(np.median(values)) if values.size else None,
                "q25": float(np.quantile(values, 0.25)) if values.size else None,
                "q75": float(np.quantile(values, 0.75)) if values.size else None,
            }
        total_intersection = sum(row["intersection"] for row in subset)
        total_union = sum(row["union"] for row in subset)
        total_mceg = sum(row["mceg_edges"] for row in subset)
        total_attention = sum(row["attention_edges"] for row in subset)
        item["pooled_jaccard"] = float(total_intersection / total_union) if total_union else 1.0
        item["pooled_overlap_fraction"] = _safe_ratio(total_intersection, total_mceg)
        item["pooled_precision"] = _safe_ratio(total_intersection, total_attention)
        item["pooled_recall"] = _safe_ratio(total_intersection, total_mceg)
        summary[layer] = item
    return summary


def _mean_average_precision(y: np.ndarray, p: np.ndarray):
    """Micro and macro average precision (AP), without sklearn dependency."""
    def ap_1d(yy, pp):
        yy = np.asarray(yy, dtype=np.uint8).reshape(-1)
        pp = np.asarray(pp, dtype=np.float64).reshape(-1)
        if int(yy.sum()) == 0:
            return None
        order = np.argsort(-pp, kind="mergesort")
        sorted_y = yy[order]
        precision = np.cumsum(sorted_y, dtype=np.float64) / np.arange(1, len(sorted_y) + 1)
        return float(precision[sorted_y == 1].mean())

    micro = ap_1d(y.reshape(-1), p.reshape(-1))
    per_drug = [ap_1d(y[:, m], p[:, m]) for m in range(y.shape[1])]
    valid = [value for value in per_drug if value is not None]
    return micro, (float(np.mean(valid)) if valid else None), int(len(valid))


def _metrics(y, probabilities, factual_prob, pids, keep_by_layer, threshold):
    yb = y > 0.5
    pred = probabilities >= threshold
    fact_pred = factual_prob >= threshold
    fact_correct = fact_pred == yb
    cf_correct = pred == yb

    base = core._patient_metrics(y.astype(np.float32), probabilities, pids, threshold)
    tp = yb & fact_pred
    tn = ~yb & ~fact_pred
    fp = ~yb & fact_pred
    fn = yb & ~fact_pred
    tp_to_fn = tp & ~pred
    tn_to_fp = tn & pred
    fp_to_tn = fp & ~pred
    fn_to_tp = fn & pred
    tp_n, tn_n, fp_n, fn_n = map(int, (tp.sum(), tn.sum(), fp.sum(), fn.sum()))

    tp_micro = int((yb & pred).sum())
    fp_micro = int((~yb & pred).sum())
    fn_micro = int((yb & ~pred).sum())
    precision = tp_micro / max(1, tp_micro + fp_micro)
    recall = tp_micro / max(1, tp_micro + fn_micro)
    micro_f1 = 2 * precision * recall / max(1e-12, precision + recall)
    micro_ap, macro_ap, n_drugs_with_positive = _mean_average_precision(yb, probabilities)

    visit_inter = (yb & pred).sum(axis=1)
    visit_union = (yb | pred).sum(axis=1)
    visit_ja = np.divide(
        visit_inter, visit_union,
        out=np.ones_like(visit_union, dtype=np.float64), where=visit_union != 0,
    )
    keep_by_layer = np.asarray(keep_by_layer, dtype=np.float64)
    result = dict(base)
    result.update({
        "visit_ja": float(visit_ja.mean()),
        "micro_precision": float(precision),
        "micro_recall": float(recall),
        "micro_f1": float(micro_f1),
        "micro_auprc": micro_ap,
        "macro_drug_auprc": macro_ap,
        "drugs_with_positive_labels": n_drugs_with_positive,
        "mean_keep_rate": float(keep_by_layer.mean()),
        "mean_keep_by_layer": keep_by_layer.mean(axis=0).astype(float).tolist(),
        "correct_retention": float((fact_correct & cf_correct).sum() / max(1, int(fact_correct.sum()))),
        "correct_to_wrong_rate": float((tp_to_fn.sum() + tn_to_fp.sum()) / max(1, int(fact_correct.sum()))),
        "wrong_to_correct_rate": float((fp_to_tn.sum() + fn_to_tp.sum()) / max(1, int((~fact_correct).sum()))),
        "TP_to_FN_rate": float(tp_to_fn.sum() / max(1, tp_n)),
        "TN_to_FP_rate": float(tn_to_fp.sum() / max(1, tn_n)),
        "FP_to_TN_rate": float(fp_to_tn.sum() / max(1, fp_n)),
        "FN_to_TP_rate": float(fn_to_tp.sum() / max(1, fn_n)),
        "TP_retention": float((tp & pred).sum() / max(1, tp_n)),
        "TN_retention": float((tn & ~pred).sum() / max(1, tn_n)),
        "FP_correction": float(fp_to_tn.sum() / max(1, fp_n)),
        "FN_correction": float(fn_to_tp.sum() / max(1, fn_n)),
        "fact_TP": tp_n,
        "fact_TN": tn_n,
        "fact_FP": fp_n,
        "fact_FN": fn_n,
        "n_visits": int(len(y)),
        "n_medication_pairs": int(y.size),
    })
    return result


def _csv_write(path: Path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_split(factual, reference_gate, loader, core_cfg, device, ratios, split, out_dir, seed):
    factual.eval()
    reference_gate.eval()

    ratio_methods = [(_method_key(label), label, (r1, r2)) for label, r1, r2 in ratios]
    method_names = ["MCEG", "Attention_MCEG_budget"] + [item[0] for item in ratio_methods]
    probability_chunks = {name: [] for name in method_names}
    keep_chunks = {name: [] for name in method_names}
    selected_edge_totals = {name: np.zeros(2, dtype=np.int64) for name in method_names}
    reference_edge_totals = np.zeros(2, dtype=np.int64)
    candidate_edge_totals = np.zeros(2, dtype=np.int64)

    all_y, all_fact, all_pid, all_hadm = [], [], [], []
    overlap_rows = []
    budget_rows = []

    with torch.no_grad():
        for batch_index, raw in enumerate(loader, 1):
            batch = core._move(raw, device)
            ref = core.forward_reference(factual, batch)
            valid = core.valid_edges(ref["mask"])
            reference_masks, _, _ = core.shared_mask(
                factual, reference_gate, ref, training=False, return_logits=True
            )
            reference_budgets = _budget_from_reference(reference_masks, valid)
            total_budgets = reference_budgets.sum(dim=1)
            attention_scores = _factual_attention_scores(factual, ref)
            attention_native_masks = _topk_masks(attention_scores, valid, reference_budgets)

            # Experiment A: compare edge identities under identical per-layer budgets.
            pids_batch = batch["pid"].detach().cpu().numpy().astype(np.int64)
            hadm_batch = batch["hadm_id"].detach().cpu().numpy().astype(np.int64)
            overlap_rows.extend(_edge_overlap_rows(
                reference_masks, attention_native_masks, valid,
                pids_batch, hadm_batch, split, seed,
            ))

            # Record the learned MCEG layer allocation itself as the reference
            # distribution for comparison with the nine imposed Attention ratios.
            for bi in range(len(pids_batch)):
                k1 = int(reference_budgets[bi, 0].item())
                k2 = int(reference_budgets[bi, 1].item())
                budget_rows.append({
                    "split": split,
                    "seed": int(seed),
                    "pid": int(pids_batch[bi]),
                    "hadm_id": int(hadm_batch[bi]),
                    "allocation": "MCEG-native",
                    "target_ratio_l1_l2": "learned",
                    "total_edges": int(total_budgets[bi].item()),
                    "layer1_edges": k1,
                    "layer2_edges": k2,
                    "actual_ratio_l1_l2": (float(k1 / k2) if k2 else None),
                    "candidate_edges_per_layer": int(valid[bi].sum().item()),
                })

            # MCEG-native and Attention-top-k with MCEG-native layer budgets.
            masks_by_method = {
                "MCEG": reference_masks,
                "Attention_MCEG_budget": attention_native_masks,
            }

            # Experiment B: preserve each admission's total budget and redistribute it.
            candidate_counts = valid.sum(dim=(-1, -2)).long()
            for method_key, ratio_label, ratio_pair in ratio_methods:
                redistributed = _redistribute_total_budget(total_budgets, valid, ratio_pair)
                if not torch.equal(redistributed.sum(dim=1), total_budgets):
                    raise AssertionError(f"Total edge budget changed for ratio {ratio_label}")
                ratio_masks = _topk_masks(attention_scores, valid, redistributed)
                selected_ratio = ((ratio_masks > 0.5) & valid[:, None]).sum(dim=(-1, -2)).long()
                if not torch.equal(selected_ratio, redistributed):
                    raise AssertionError(f"Per-layer budget mismatch for ratio {ratio_label}")
                if not torch.equal(selected_ratio.sum(dim=1), total_budgets):
                    raise AssertionError(f"Per-admission total budget mismatch for ratio {ratio_label}")
                masks_by_method[method_key] = ratio_masks

                for bi in range(len(pids_batch)):
                    k1 = int(redistributed[bi, 0].item())
                    k2 = int(redistributed[bi, 1].item())
                    budget_rows.append({
                        "split": split,
                        "seed": int(seed),
                        "pid": int(pids_batch[bi]),
                        "hadm_id": int(hadm_batch[bi]),
                        "allocation": ratio_label,
                        "target_ratio_l1_l2": ratio_label,
                        "total_edges": int(total_budgets[bi].item()),
                        "layer1_edges": k1,
                        "layer2_edges": k2,
                        "actual_ratio_l1_l2": (float(k1 / k2) if k2 else None),
                        "candidate_edges_per_layer": int(candidate_counts[bi].item()),
                    })

            # Save shared labels/reference probabilities once; all methods use the same batch.
            all_y.append(batch["y"].detach().cpu().numpy().astype(np.float32))
            all_fact.append(ref["prob"].detach().cpu().numpy().astype(np.float64))
            all_pid.append(pids_batch)
            all_hadm.append(hadm_batch)

            reference_edge_totals += reference_budgets.detach().cpu().numpy().sum(axis=0)
            candidate_sum = int(candidate_counts.sum().item())
            candidate_edge_totals += np.asarray([candidate_sum, candidate_sum], dtype=np.int64)

            for method_name, masks in masks_by_method.items():
                selected = ((masks > 0.5) & valid[:, None]).sum(dim=(-1, -2)).long()
                keep = selected.float() / candidate_counts.clamp_min(1)[:, None].float()
                if method_name in ("MCEG", "Attention_MCEG_budget"):
                    if not torch.equal(selected, reference_budgets):
                        raise AssertionError(f"Reference layer-budget mismatch for {method_name}")
                else:
                    if not torch.equal(selected.sum(dim=1), total_budgets):
                        raise AssertionError(f"Total-budget mismatch for {method_name}")

                logits, _ = core.shared_forward(
                    factual, ref, masks, checkpoint_blocks=False
                )
                probability_chunks[method_name].append(logits.sigmoid().detach().cpu().numpy())
                keep_chunks[method_name].append(keep.detach().cpu().numpy())
                selected_edge_totals[method_name] += selected.detach().cpu().numpy().sum(axis=0)

            if batch_index % 25 == 0 or batch_index == len(loader):
                print(
                    f"[ATTENTION ANALYSIS] split={split} batch={batch_index}/{len(loader)} "
                    f"visits={sum(len(x) for x in all_pid)}",
                    flush=True,
                )

    y = np.concatenate(all_y, axis=0)
    factual_prob = np.concatenate(all_fact, axis=0)
    pids = np.concatenate(all_pid, axis=0)
    hadm_ids = np.concatenate(all_hadm, axis=0)
    results = {}
    for method_name in method_names:
        probabilities = np.concatenate(probability_chunks[method_name], axis=0).astype(np.float64)
        keep_by_layer = np.concatenate(keep_chunks[method_name], axis=0)
        metrics = _metrics(
            y, probabilities, factual_prob, pids, keep_by_layer,
            core_cfg.medication_threshold,
        )
        selected_total = selected_edge_totals[method_name]
        metrics.update({
            "method": method_name,
            "split": split,
            "seed": int(seed),
            "selected_edges_total_by_layer": selected_total.astype(int).tolist(),
            "reference_edges_total_by_layer": reference_edge_totals.astype(int).tolist(),
            "candidate_edges_total_by_layer": candidate_edge_totals.astype(int).tolist(),
            "total_edge_budget_match_exact": bool(int(selected_total.sum()) == int(reference_edge_totals.sum())),
            "layer_budget_match_exact": bool(np.array_equal(selected_total, reference_edge_totals)),
            "total_keep_rate": float(selected_total.sum() / max(1, candidate_edge_totals.sum())),
            "mean_edges_per_admission": float(selected_total.sum() / max(1, len(y))),
            "pooled_keep_by_layer": (
                selected_total / np.maximum(candidate_edge_totals, 1)
            ).astype(float).tolist(),
        })
        if method_name == "MCEG":
            metrics["allocation"] = "MCEG-native"
        elif method_name == "Attention_MCEG_budget":
            metrics["allocation"] = "MCEG-native-budget"
        else:
            metrics["allocation"] = method_name.replace("Attention_ratio_", "")

        pred_path = out_dir / f"{split}_{method_name.lower()}_predictions.npz"
        np.savez_compressed(
            pred_path,
            y=y.astype(np.uint8),
            prob=probabilities,
            factual_prob=factual_prob,
            pid=pids,
            hadm_id=hadm_ids,
            threshold=np.asarray(core_cfg.medication_threshold, dtype=np.float32),
        )
        metrics["prediction_file"] = pred_path.name
        results[method_name] = metrics

    # The per-admission MCEG-native allocation and all nine redistributed
    # allocations have already been recorded in budget_rows.
    overlap_summary = _summarize_overlap(overlap_rows)
    return {
        "results": results,
        "overlap_rows": overlap_rows,
        "overlap_summary": overlap_summary,
        "budget_rows": budget_rows,
        "n_visits": int(len(y)),
    }


def _write_metric_csv(path: Path, split_results):
    rows = []
    for split, payload in split_results.items():
        for method, values in payload["results"].items():
            row = {"split": split, "method": method, "seed": values.get("seed")}
            for key, value in values.items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    row[key] = value
            row["mean_keep_l1"] = values["mean_keep_by_layer"][0]
            row["mean_keep_l2"] = values["mean_keep_by_layer"][1]
            row["pooled_keep_l1"] = values["pooled_keep_by_layer"][0]
            row["pooled_keep_l2"] = values["pooled_keep_by_layer"][1]
            rows.append(row)
    _csv_write(path, rows)


def _write_overlap_outputs(out_dir: Path, split_results):
    all_rows = []
    summary_rows = []
    for split, payload in split_results.items():
        all_rows.extend(payload["overlap_rows"])
        for layer, metrics in payload["overlap_summary"].items():
            row = {"split": split, "layer": layer, "n_admissions": metrics["n_admissions"]}
            for field in ("overlap_fraction", "jaccard", "precision", "recall"):
                for stat, value in metrics[field].items():
                    row[f"{field}_{stat}"] = value
            for field in ("pooled_jaccard", "pooled_overlap_fraction", "pooled_precision", "pooled_recall"):
                row[field] = metrics[field]
            summary_rows.append(row)
    _csv_write(out_dir / "edge_overlap_per_admission.csv", all_rows)
    _csv_write(out_dir / "edge_overlap_summary.csv", summary_rows)


def _write_budget_outputs(out_dir: Path, split_results):
    rows = []
    summary_rows = []
    for split, payload in split_results.items():
        rows.extend(payload["budget_rows"])
        for method, metrics in payload["results"].items():
            if method == "MCEG":
                allocation = "MCEG-native"
            elif method == "Attention_MCEG_budget":
                allocation = "Attention-MCEG-native-budget"
            else:
                allocation = method.replace("Attention_ratio_", "")
            summary_rows.append({
                "split": split,
                "allocation": allocation,
                "n_visits": metrics["n_visits"],
                "mean_edges_per_admission": metrics["mean_edges_per_admission"],
                "total_keep_rate": metrics["total_keep_rate"],
                "pooled_keep_l1": metrics["pooled_keep_by_layer"][0],
                "pooled_keep_l2": metrics["pooled_keep_by_layer"][1],
                "mean_keep_l1": metrics["mean_keep_by_layer"][0],
                "mean_keep_l2": metrics["mean_keep_by_layer"][1],
                "total_edge_budget_match_exact": metrics["total_edge_budget_match_exact"],
                "layer_budget_match_exact": metrics["layer_budget_match_exact"],
            })
    _csv_write(out_dir / "layer_budget_per_admission.csv", rows)
    _csv_write(out_dir / "layer_budget_summary.csv", summary_rows)


def evaluate_attention_experiments(cfg: AttentionAnalysisConfig):
    ratios = _parse_layer_ratios(cfg.layer_ratios)
    requested_splits = [item.strip() for item in cfg.splits.split(",") if item.strip()]
    invalid_splits = sorted(set(requested_splits) - {"train", "val", "test"})
    if invalid_splits or not requested_splits:
        raise ValueError(f"Invalid --splits value: {cfg.splits!r}")

    core_cfg = _build_core_cfg(cfg)
    core._seed_everything(cfg.seed)
    device = torch.device(f"cuda:{cfg.device}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[MCEG ATTENTION ANALYSIS CONFIG]", json.dumps({
        "seed": cfg.seed,
        "device": str(device),
        "factual_checkpoint": str(Path(cfg.factual_checkpoint).resolve()),
        "reference_checkpoint": str(Path(cfg.reference_checkpoint).resolve()),
        "out_dir": str(out_dir.resolve()),
        "splits": requested_splits,
        "layer_ratios": [label for label, _, _ in ratios],
        "ratio_definition": "number of retained valid directed off-diagonal edges, L1:L2",
        "budget_protocol": "per-admission total edge count fixed to the MCEG native mask; only L1/L2 allocation changes",
        "attention_protocol": "mean factual attention weight across heads; per-admission, per-layer top-k",
    }, ensure_ascii=False, indent=2), flush=True)

    # Fail fast on path mistakes before loading the full selected dataset.
    root_path = Path(cfg.root)
    factual_path = Path(cfg.factual_checkpoint)
    ref_path = Path(cfg.reference_checkpoint)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root_path}")
    if not factual_path.is_file():
        raise FileNotFoundError(f"Factual checkpoint not found: {factual_path}")
    if not ref_path.is_file():
        raise FileNotFoundError(f"Sparse reference checkpoint not found: {ref_path}")

    ds, proto, loaders = core._load_data(core_cfg)
    factual = core._load_factual(ds, proto, core_cfg, device)
    ref_raw = core._torchload(ref_path, device="cpu")
    ref_arch = ref_raw.get("config", {})
    for field, current in (
        ("gate_rank", core_cfg.gate_rank),
        ("gate_bias", core_cfg.gate_bias),
        ("hard_concrete_temperature", core_cfg.hard_concrete_temperature),
    ):
        if field in ref_arch and float(ref_arch[field]) != float(current):
            raise ValueError(
                f"Reference Gate architecture mismatch for {field}: "
                f"current={current}, checkpoint={ref_arch[field]}"
            )
    if ref_raw.get("factual_sha256") and ref_raw["factual_sha256"] != core.sha256(cfg.factual_checkpoint):
        raise ValueError("Reference Gate checkpoint was trained against a different factual checkpoint")
    reference_gate, reference_ck = core.load_gate(core_cfg, factual, device, ref_path)
    reference_gate.eval()

    split_results = {}
    for split in requested_splits:
        if split not in loaders:
            raise KeyError(f"Requested split {split!r} not found in data loaders")
        print(
            f"[MCEG ATTENTION ANALYSIS START] split={split} "
            f"reference_epoch={reference_ck.get('epoch', 'unknown')}",
            flush=True,
        )
        payload = _evaluate_split(
            factual, reference_gate, loaders[split], core_cfg, device,
            ratios, split, out_dir, cfg.seed,
        )
        split_results[split] = payload
        for method, metrics in payload["results"].items():
            print(
                f"[ATTENTION RESULT] split={split} method={method} "
                f"JA={metrics.get('patient_ja', float('nan')):.6f} "
                f"F1={metrics['micro_f1']:.6f} PRAUC={metrics['micro_auprc']:.6f} "
                f"CorrectRet={metrics['correct_retention']:.6f} "
                f"FPCorr={metrics['FP_correction']:.6f} "
                f"Keep={metrics['total_keep_rate']:.6f} "
                f"L1={metrics['pooled_keep_by_layer'][0]:.6f} "
                f"L2={metrics['pooled_keep_by_layer'][1]:.6f} "
                f"total_budget_exact={int(metrics['total_edge_budget_match_exact'])}",
                flush=True,
            )
        for layer, summary in payload["overlap_summary"].items():
            print(
                f"[EDGE OVERLAP] split={split} layer={layer} "
                f"overlap_fraction={summary['overlap_fraction']['mean']:.6f} "
                f"Jaccard={summary['jaccard']['mean']:.6f} "
                f"pooled_Jaccard={summary['pooled_jaccard']:.6f} "
                f"n={summary['n_admissions']}",
                flush=True,
            )

    metadata = {
        "script": "attention_analysis.py",
        "seed": int(cfg.seed),
        "factual_checkpoint": str(Path(cfg.factual_checkpoint).resolve()),
        "reference_checkpoint": str(ref_path.resolve()),
        "reference_epoch": int(reference_ck["epoch"]) if "epoch" in reference_ck else None,
        "reference_gate_sha256": core.sha256(cfg.reference_checkpoint),
        "factual_sha256": core.sha256(cfg.factual_checkpoint),
        "threshold": float(cfg.medication_threshold),
        "splits": requested_splits,
        "layer_ratios": [label for label, _, _ in ratios],
        "experiment_a": "MCEG native mask vs Attention-top-k under exact per-admission/per-layer budgets",
        "experiment_b": "Attention-top-k under nine L1:L2 allocations; per-admission total edge budget fixed to MCEG native total",
        "edge_definition": "valid directed off-diagonal edges; self-loops excluded from budget and overlap",
        "attention_definition": "mean factual multi-head attention weights, top-k independently within each admission and Set layer",
        "training_performed": False,
    }
    output = {
        "metadata": metadata,
        "splits": {
            split: {
                "n_visits": payload["n_visits"],
                "results": payload["results"],
                "edge_overlap_summary": payload["overlap_summary"],
            }
            for split, payload in split_results.items()
        },
    }
    with (out_dir / "attention_analysis_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, allow_nan=False)

    _write_metric_csv(out_dir / "attention_analysis_metrics.csv", split_results)
    _write_overlap_outputs(out_dir, split_results)
    _write_budget_outputs(out_dir, split_results)
    print("[MCEG ATTENTION ANALYSIS COMPLETE]", flush=True)
    for name in (
        "attention_analysis_metrics.json",
        "attention_analysis_metrics.csv",
        "edge_overlap_per_admission.csv",
        "edge_overlap_summary.csv",
        "layer_budget_per_admission.csv",
        "layer_budget_summary.csv",
    ):
        print(f"[OUTPUT] {out_dir / name}", flush=True)
    return output


def selftest():
    torch.manual_seed(1203)
    bsz, n = 4, 6
    valid = torch.ones((bsz, n, n), dtype=torch.bool)
    eye = torch.eye(n, dtype=torch.bool).unsqueeze(0)
    valid &= ~eye
    # Add one padded node for the final batch item.
    valid[3, 5, :] = False
    valid[3, :, 5] = False
    scores = torch.randn(bsz, 2, n, n)
    candidate_counts = valid.sum(dim=(-1, -2))
    budgets = torch.stack((candidate_counts // 3, candidate_counts // 4), dim=1)
    masks_a = _topk_masks(scores, valid, budgets)
    masks_b = _topk_masks(scores + torch.randn_like(scores) * 0.1, valid, budgets)
    selected_a = ((masks_a > 0.5) & valid[:, None]).sum(dim=(-1, -2))
    selected_b = ((masks_b > 0.5) & valid[:, None]).sum(dim=(-1, -2))
    assert torch.equal(selected_a, budgets)
    assert torch.equal(selected_b, budgets)

    total = budgets.sum(dim=1)
    ratios = _parse_layer_ratios(DEFAULT_LAYER_RATIOS)
    for label, r1, r2 in ratios:
        redistributed = _redistribute_total_budget(total, valid, (r1, r2))
        assert torch.equal(redistributed.sum(dim=1), total), label
        assert (redistributed <= candidate_counts[:, None]).all(), label
        ratio_masks = _topk_masks(scores, valid, redistributed)
        selected = ((ratio_masks > 0.5) & valid[:, None]).sum(dim=(-1, -2))
        assert torch.equal(selected, redistributed), label

    overlap_rows = _edge_overlap_rows(
        masks_a, masks_b, valid,
        np.arange(bsz, dtype=np.int64),
        np.arange(100, 100 + bsz, dtype=np.int64),
        "synthetic", 1203,
    )
    overlap_summary = _summarize_overlap(overlap_rows)
    assert len(overlap_rows) == bsz * 3
    assert set(overlap_summary) == {"L1", "L2", "All"}
    for row in overlap_rows:
        assert row["intersection"] <= row["mceg_edges"]
        assert row["intersection"] <= row["attention_edges"]
        assert row["union"] >= row["intersection"]
    print("[MCEG ATTENTION ANALYSIS SELFTEST PASS]", {
        "exact_per_layer_topk_budget": True,
        "nine_layer_allocations": len(ratios),
        "per_admission_total_budget_preserved": True,
        "candidate_capacity_respected": True,
        "edge_overlap_statistics": True,
        "self_loops_excluded_from_budget": True,
    }, flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="MCEG Attention edge-overlap and layer-wise budget sensitivity experiments"
    )
    parser.add_argument("--mode", choices=("selftest", "evaluate"), default="evaluate")
    defaults = AttentionAnalysisConfig()
    for name, default in asdict(defaults).items():
        parser.add_argument("--" + name, type=type(default), default=default)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = AttentionAnalysisConfig(**{
        field: getattr(args, field) for field in asdict(AttentionAnalysisConfig())
    })
    if cfg.dataset not in project_config.DATASETS:
        raise ValueError("--dataset must be mimic3 or mimic4")
    cfg.root = str(Path(cfg.root or project_config.dataset_root(cfg.dataset)).expanduser().resolve())
    cfg.factual_checkpoint = str(Path(cfg.factual_checkpoint or
        project_config.factual_output(cfg.dataset, cfg.seed) / "best_stage1.pt").expanduser().resolve())
    cfg.reference_checkpoint = str(Path(cfg.reference_checkpoint or
        project_config.counterfactual_output(cfg.dataset, cfg.seed) / "best_sparse.pt").expanduser().resolve())
    cfg.out_dir = str(Path(cfg.out_dir or (PROJECT_ROOT / "outputs" / cfg.dataset /
        f"attention_analysis_s{cfg.seed}")).expanduser().resolve())
    if args.mode == "selftest":
        selftest()
    else:
        evaluate_attention_experiments(cfg)


if __name__ == "__main__":
    main()
