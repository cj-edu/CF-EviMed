# -*- coding: utf-8 -*-
"""Budget-matched BCE+L0, Random, and Attention controls for final MCEG.

This script is an add-on to the final three-file MCEG implementation. It does
not modify train_counterfactual.py, model.py, or dataset.py.

Methods:
  1) BCE+L0: train the same frozen-predictor/shared-directed-Gate pipeline with
     class-balanced BCEWithLogits + lambda_sparse * ExpectedL0.
  2) Random: uniformly sample exactly the same number of directed off-diagonal
     edges as the final MCEG best_sparse mask, separately for every admission
     and every Set layer.
  3) Attention: retain the top attention-weight edges (mean over heads) under
     the same per-admission/per-layer edge budgets.

For a fair structural comparison, BCE+L0's learned Gate scores are also
converted to per-admission/per-layer top-k masks using the MCEG reference
budgets at validation/test time. The BCE+L0 training objective itself remains
BCE + ExpectedL0; the top-k operation is only the budget-matched evaluation
protocol. The reference MCEG model is evaluated with its native hard Gate.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import config as project_config
import train_counterfactual as core

METHOD_ID = "MCEG_BASELINE_CLASS_BALANCED_BCE_EXPECTED_L0_BUDGET_MATCHED_V1"


@dataclass
class BaselineConfig:
    dataset: str = "mimic3"
    root: str = ""
    factual_checkpoint: str = ""
    reference_checkpoint: str = ""
    out_dir: str = ""
    seed: int = 1203
    device: int = 0
    batch_size: int = 64
    num_workers: int = 0
    epochs: int = 200
    gate_rank: int = 32
    gate_bias: float = 2.5
    hard_concrete_temperature: float = 0.33
    gate_lr: float = 5e-5
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    lambda_sparse: float = 0.5
    checkpoint_blocks: bool = True
    medication_threshold: float = 0.35
    random_repeats: int = 10
    log_every: int = 25


def _build_core_cfg(cfg: BaselineConfig):
    c = core.Config()
    c.dataset = cfg.dataset
    c.root = cfg.root
    c.factual_checkpoint = cfg.factual_checkpoint
    c.out_dir = cfg.out_dir
    c.experiment = "B"  # reference checkpoint is the final B model
    c.seed = cfg.seed
    c.device = cfg.device
    c.batch_size = cfg.batch_size
    c.num_workers = cfg.num_workers
    c.epochs = cfg.epochs
    c.gate_rank = cfg.gate_rank
    c.gate_bias = cfg.gate_bias
    c.hard_concrete_temperature = cfg.hard_concrete_temperature
    c.gate_lr = cfg.gate_lr
    c.weight_decay = cfg.weight_decay
    c.grad_clip = cfg.grad_clip
    c.checkpoint_blocks = cfg.checkpoint_blocks
    c.medication_threshold = cfg.medication_threshold
    return c


def _seed_everything(seed: int):
    core._seed_everything(seed)


def _class_balanced_bce(logits: torch.Tensor, targets: torch.Tensor):
    """Equal-weight positive and negative label means over the whole minibatch."""
    targets = targets.float()
    elementwise = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    positive = targets > 0.5
    negative = ~positive
    terms = []
    if positive.any():
        terms.append(elementwise.masked_select(positive).mean())
    if negative.any():
        terms.append(elementwise.masked_select(negative).mean())
    if not terms:
        return logits.sum() * 0.0
    return torch.stack(terms).mean()


def _valid_counts(valid: torch.Tensor):
    return valid.sum(dim=(-1, -2)).clamp_min(1)


def _budget_from_reference(reference_masks: torch.Tensor, valid: torch.Tensor):
    """Return exact off-diagonal edge counts [B,2] from reference masks."""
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
        e = int(candidates.shape[0])
        for li in range(layers):
            k = int(budgets[bi, li].item())
            if k < 0 or k > e:
                raise ValueError(f"Invalid edge budget {k} for {e} candidates")
            if k:
                values = scores[bi, li][valid[bi]]
                selected = torch.topk(values, k=k, largest=True, sorted=False).indices
                chosen = candidates[selected]
                masks[bi, li, chosen[:, 0], chosen[:, 1]] = 1.0
    return masks


def _random_masks(valid: torch.Tensor, budgets: torch.Tensor, generator: torch.Generator):
    """Uniform random directed edges, exactly matching each visit/layer budget."""
    b, n, _ = valid.shape
    masks = torch.zeros((b, 2, n, n), device=valid.device, dtype=torch.float32)
    eye = torch.eye(n, device=valid.device, dtype=torch.bool)
    masks[:, :, eye] = 1.0
    for bi in range(b):
        candidates = valid[bi].nonzero(as_tuple=False).detach().cpu()
        e = int(candidates.shape[0])
        for li in range(2):
            k = int(budgets[bi, li].item())
            if k < 0 or k > e:
                raise ValueError(f"Invalid random edge budget {k} for {e} candidates")
            if k:
                order = torch.randperm(e, generator=generator)[:k]
                chosen = candidates[order].to(valid.device)
                masks[bi, li, chosen[:, 0], chosen[:, 1]] = 1.0
    return masks


def _factual_attention_scores(factual, ref):
    """Mean factual attention weights across heads for both Set layers."""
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
    return torch.stack(scores, dim=1)


def _mean_average_precision(y: np.ndarray, p: np.ndarray):
    """Micro and macro average precision (PR-AUC/AP), without sklearn dependency."""
    def ap_1d(yy, pp):
        yy = np.asarray(yy, dtype=np.uint8).reshape(-1)
        pp = np.asarray(pp, dtype=np.float64).reshape(-1)
        positives = int(yy.sum())
        if positives == 0:
            return None
        order = np.argsort(-pp, kind="mergesort")
        sorted_y = yy[order]
        precision = np.cumsum(sorted_y, dtype=np.float64) / np.arange(1, len(sorted_y) + 1)
        return float(precision[sorted_y == 1].mean())

    micro = ap_1d(y.reshape(-1), p.reshape(-1))
    per_drug = [ap_1d(y[:, m], p[:, m]) for m in range(y.shape[1])]
    valid = [v for v in per_drug if v is not None]
    return micro, (float(np.mean(valid)) if valid else None), int(len(valid))


def _metrics(y, probabilities, factual_prob, pids, hadm_ids, keep_by_layer,
             threshold, native_keep_rate=None):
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
    tp_to_tp = tp & pred
    tn_to_tn = tn & ~pred
    tp_n, tn_n, fp_n, fn_n = map(int, (tp.sum(), tn.sum(), fp.sum(), fn.sum()))
    c2w = int(tp_to_fn.sum() + tn_to_fp.sum())
    w2c = int(fp_to_tn.sum() + fn_to_tp.sum())
    fact_correct_n = int(fact_correct.sum())
    fact_wrong_n = int((~fact_correct).sum())

    tp_micro = int((yb & pred).sum())
    fp_micro = int((~yb & pred).sum())
    fn_micro = int((yb & ~pred).sum())
    precision = tp_micro / max(1, tp_micro + fp_micro)
    recall = tp_micro / max(1, tp_micro + fn_micro)
    micro_f1 = 2 * precision * recall / max(1e-12, precision + recall)
    micro_ap, macro_ap, n_drugs_with_positive = _mean_average_precision(yb, probabilities)

    visit_inter = (yb & pred).sum(axis=1)
    visit_union = (yb | pred).sum(axis=1)
    visit_ja = np.divide(visit_inter, visit_union,
                         out=np.ones_like(visit_union, dtype=np.float64), where=visit_union != 0)

    result = dict(base)
    result.update({
        "micro_precision": float(precision),
        "micro_recall": float(recall),
        "micro_f1": float(micro_f1),
        "micro_auprc": micro_ap,
        "macro_drug_auprc": macro_ap,
        "drugs_with_positive_labels": n_drugs_with_positive,
        "mean_visit_jaccard": float(visit_ja.mean()),
        "mean_keep_rate": float(np.mean(keep_by_layer.mean(axis=1))),
        "mean_keep_by_layer": np.mean(keep_by_layer, axis=0).astype(float).tolist(),
        "mean_reference_edges_per_visit_by_layer": None,
        "native_gate_keep_rate": native_keep_rate,
        "fact_correct_pairs": fact_correct_n,
        "fact_wrong_pairs": fact_wrong_n,
        "correct_retention": float((fact_correct & cf_correct).sum() / max(1, fact_correct_n)),
        "correct_to_wrong_count": c2w,
        "correct_to_wrong_rate": float(c2w / max(1, fact_correct_n)),
        "wrong_to_correct_count": w2c,
        "wrong_to_correct_rate": float(w2c / max(1, fact_wrong_n)),
        "TP_to_FN_count": int(tp_to_fn.sum()),
        "TP_to_FN_rate": float(tp_to_fn.sum() / max(1, tp_n)),
        "TN_to_FP_count": int(tn_to_fp.sum()),
        "TN_to_FP_rate": float(tn_to_fp.sum() / max(1, tn_n)),
        "FP_to_TN_count": int(fp_to_tn.sum()),
        "FP_to_TN_rate": float(fp_to_tn.sum() / max(1, fp_n)),
        "FN_to_TP_count": int(fn_to_tp.sum()),
        "FN_to_TP_rate": float(fn_to_tp.sum() / max(1, fn_n)),
        "fact_TP": tp_n,
        "fact_TN": tn_n,
        "fact_FP": fp_n,
        "fact_FN": fn_n,
        "TP_retention": float(tp_to_tp.sum() / max(1, tp_n)),
        "TN_retention": float(tn_to_tn.sum() / max(1, tn_n)),
        "FP_correction": float(fp_to_tn.sum() / max(1, fp_n)),
        "FN_correction": float(fn_to_tp.sum() / max(1, fn_n)),
        "n_visits": int(len(y)),
        "n_medication_pairs": int(y.size),
    })
    return result


def _evaluate_selector(factual, reference_gate, loader, core_cfg, device, *,
                       selector: str, selector_gate=None, random_seed=None,
                       split_name="val", prediction_path=None):
    """Evaluate one selector under exact per-admission/per-layer reference budgets."""
    factual.eval()
    reference_gate.eval()
    if selector_gate is not None:
        selector_gate.eval()
    generator = torch.Generator(device="cpu")
    if random_seed is not None:
        generator.manual_seed(int(random_seed))
    all_y, all_prob, all_fact, all_pid, all_hadm = [], [], [], [], []
    keep_rows = []
    native_keep_sum = native_keep_n = 0.0
    correct_cos_sum = correct_cos_n = 0.0
    correct_drift_sum = 0.0
    total_ref_edges = np.zeros(2, dtype=np.int64)
    total_selected_edges = np.zeros(2, dtype=np.int64)
    total_candidate_edges = np.zeros(2, dtype=np.int64)

    with torch.no_grad():
        for raw in loader:
            batch = core._move(raw, device)
            ref = core.forward_reference(factual, batch)
            valid = core.valid_edges(ref["mask"])
            ref_masks, _, _ = core.shared_mask(
                factual, reference_gate, ref, training=False, return_logits=True
            )
            budgets = _budget_from_reference(ref_masks, valid)
            reference_counts = budgets.detach().cpu().numpy()
            total_ref_edges += reference_counts.sum(axis=0)
            total_candidate_edges += valid.sum(dim=(-1, -2)).detach().cpu().numpy().sum() * np.ones(2, dtype=np.int64)

            native_keep = None
            if selector == "mceg_reference":
                masks = ref_masks
            elif selector == "bce_l0_budget_matched":
                if selector_gate is None:
                    raise ValueError("BCE+L0 selector requires selector_gate")
                native_masks, _, edge_logits = core.shared_mask(
                    factual, selector_gate, ref, training=False, return_logits=True
                )
                native_keep = core._keep_rate(native_masks, valid)[0]
                masks = _topk_masks(edge_logits, valid, budgets)
            elif selector == "attention_topk":
                attention = _factual_attention_scores(factual, ref)
                masks = _topk_masks(attention, valid, budgets)
            elif selector == "random_topk":
                masks = _random_masks(valid, budgets, generator)
            else:
                raise ValueError(f"Unknown selector: {selector}")

            selected_counts = ((masks > 0.5) & valid[:, None]).sum(dim=(-1, -2))
            if not torch.equal(selected_counts.long(), budgets.long()):
                raise AssertionError(
                    f"Budget mismatch for {selector}: selected={selected_counts.tolist()} "
                    f"target={budgets.tolist()}"
                )
            total_selected_edges += selected_counts.detach().cpu().numpy().sum(axis=0)
            keep_by_layer = selected_counts.float() / valid.sum(dim=(-1, -2)).clamp_min(1)[:, None].float()
            keep_rows.extend(keep_by_layer.detach().cpu().numpy().tolist())
            if native_keep is not None:
                native_keep_sum += float(native_keep.sum().item())
                native_keep_n += int(native_keep.numel())

            logits, context = core.shared_forward(
                factual, ref, masks, checkpoint_blocks=False
            )
            prob = logits.sigmoid()
            fact_prob = ref["prob"]
            fact_correct = (fact_prob >= core_cfg.medication_threshold) == (batch["y"] > 0.5)
            cos = F.cosine_similarity(context, ref["context"], dim=-1, eps=1e-8)
            correct_cos_sum += float((cos * fact_correct).sum().item())
            correct_cos_n += int(fact_correct.sum().item())
            correct_drift_sum += float(((prob - fact_prob).abs() * fact_correct).sum().item())

            all_y.append(batch["y"].detach().cpu().numpy())
            all_prob.append(prob.detach().cpu().numpy())
            all_fact.append(fact_prob.detach().cpu().numpy())
            all_pid.append(batch["pid"].detach().cpu().numpy())
            all_hadm.append(batch["hadm_id"].detach().cpu().numpy())

    y = np.concatenate(all_y).astype(np.float32)
    probabilities = np.concatenate(all_prob).astype(np.float64)
    factual_prob = np.concatenate(all_fact).astype(np.float64)
    pids = np.concatenate(all_pid).astype(np.int64)
    hadm = np.concatenate(all_hadm).astype(np.int64)
    keep_array = np.asarray(keep_rows, dtype=np.float64)
    native_keep_rate = (native_keep_sum / max(1.0, native_keep_n)) if native_keep_n else None
    result = _metrics(y, probabilities, factual_prob, pids, hadm, keep_array,
                      core_cfg.medication_threshold, native_keep_rate=native_keep_rate)
    result["mean_correct_embedding_cosine"] = correct_cos_sum / max(1, correct_cos_n)
    result["mean_correct_probability_drift"] = correct_drift_sum / max(1, correct_cos_n)
    result["budget_match_exact"] = bool(np.array_equal(total_ref_edges, total_selected_edges))
    result["mean_reference_edges_per_visit_by_layer"] = (
        total_ref_edges / max(1, len(y))
    ).astype(float).tolist()
    result["reference_edges_total_by_layer"] = total_ref_edges.astype(int).tolist()
    result["selected_edges_total_by_layer"] = total_selected_edges.astype(int).tolist()
    result["candidate_edges_total_by_layer"] = total_candidate_edges.astype(int).tolist()
    result["budget_keep_by_layer_from_counts"] = (
        total_selected_edges / np.maximum(total_candidate_edges, 1)
    ).astype(float).tolist()
    result["selector"] = selector
    result["split"] = split_name
    if prediction_path is not None:
        np.savez_compressed(
            prediction_path, y=y.astype(np.uint8), prob=probabilities,
            factual_prob=factual_prob, pid=pids, hadm_id=hadm,
            threshold=core_cfg.medication_threshold,
        )
    return result


def _aggregate_random(rows):
    fields = [
        "patient_ja", "visit_ja", "visit_f1", "micro_precision", "micro_recall",
        "micro_f1", "micro_auprc", "macro_drug_auprc", "mean_keep_rate",
        "correct_retention", "correct_to_wrong_rate", "wrong_to_correct_rate",
        "TP_to_FN_rate", "TN_to_FP_rate", "FP_to_TN_rate", "FN_to_TP_rate",
        "TP_retention", "TN_retention", "FP_correction", "FN_correction",
    ]
    summary = {}
    for field in fields:
        values = [float(row[field]) for row in rows if row.get(field) is not None]
        summary[field] = dict(
            mean=float(np.mean(values)) if values else None,
            std=float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None),
            n=len(values),
        )
    return summary


def _save_comparison_csv(path, results):
    fields = [
        "split", "method", "replicate", "patient_ja", "visit_ja", "visit_f1",
        "micro_precision", "micro_recall", "micro_f1", "micro_auprc",
        "macro_drug_auprc", "mean_keep_rate", "keep_l1", "keep_l2",
        "correct_retention", "correct_to_wrong_rate", "wrong_to_correct_rate",
        "TP_to_FN_rate", "TN_to_FP_rate", "FP_to_TN_rate", "FN_to_TP_rate",
        "TP_retention", "TN_retention", "FP_correction", "FN_correction",
        "mean_correct_embedding_cosine", "mean_correct_probability_drift",
        "native_gate_keep_rate", "budget_match_exact",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for split, methods in results.items():
            for method, value in methods.items():
                if method == "random_repeats":
                    for idx, row in enumerate(value, 1):
                        row_out = dict(row)
                        row_out.update({
                            "split": split,
                            "method": "Random",
                            "replicate": idx,
                            "keep_l1": row["mean_keep_by_layer"][0],
                            "keep_l2": row["mean_keep_by_layer"][1],
                        })
                        writer.writerow(row_out)
                elif method == "random_summary":
                    # The replicate-level CSV is the primary random record;
                    # mean/std aggregates are retained in comparison_metrics.json.
                    continue
                else:
                    row_out = dict(value)
                    row_out.update({
                        "split": split,
                        "method": method,
                        "keep_l1": value["mean_keep_by_layer"][0],
                        "keep_l2": value["mean_keep_by_layer"][1],
                    })
                    writer.writerow(row_out)


def evaluate_controls(cfg: BaselineConfig, *, bce_checkpoint: str | None = None):
    core_cfg = _build_core_cfg(cfg)
    _seed_everything(cfg.seed)
    device = torch.device(f"cuda:{cfg.device}" if torch.cuda.is_available() else "cpu")
    ds, proto, loaders = core._load_data(core_cfg)
    factual = core._load_factual(ds, proto, core_cfg, device)

    ref_path = Path(cfg.reference_checkpoint)
    if not ref_path.is_file():
        raise FileNotFoundError(f"Final MCEG best_sparse checkpoint not found: {ref_path}")
    ref_raw = core._torchload(ref_path, device="cpu")
    ref_arch = ref_raw.get("config", {})
    for field, current in (
        ("gate_rank", core_cfg.gate_rank),
        ("gate_bias", core_cfg.gate_bias),
        ("hard_concrete_temperature", core_cfg.hard_concrete_temperature),
    ):
        if field in ref_arch and float(ref_arch[field]) != float(current):
            raise ValueError(
                f"Baseline Gate architecture must match final MCEG checkpoint: "
                f"{field}={current}, reference={ref_arch[field]}"
            )
    reference_gate, reference_ck = core.load_gate(core_cfg, factual, device, ref_path)

    bce_path = Path(bce_checkpoint or (Path(cfg.out_dir) / "best_val_ja.pt"))
    if not bce_path.is_file():
        raise FileNotFoundError(f"BCE+L0 checkpoint not found: {bce_path}")
    bce_ck = core._torchload(bce_path, device="cpu")
    if bce_ck.get("method") != METHOD_ID:
        raise ValueError(f"Unexpected BCE+L0 checkpoint method: {bce_ck.get('method')}")
    if bce_ck.get("factual_sha256") != core.sha256(cfg.factual_checkpoint):
        raise ValueError("BCE+L0 checkpoint factual Stage-1 SHA256 mismatch")
    if bce_ck.get("reference_sha256") != core.sha256(cfg.reference_checkpoint):
        raise ValueError("BCE+L0 checkpoint reference Gate SHA256 mismatch")
    bce_arch = bce_ck.get("core_config", {})
    for field, current in (
        ("gate_rank", core_cfg.gate_rank),
        ("gate_bias", core_cfg.gate_bias),
        ("hard_concrete_temperature", core_cfg.hard_concrete_temperature),
    ):
        if field in bce_arch and float(bce_arch[field]) != float(current):
            raise ValueError(f"BCE+L0 Gate architecture mismatch for {field}")
    bce_gate = core.make_gate(factual, core_cfg, device)
    bce_gate.load_state_dict(bce_ck["gate"], strict=True)
    bce_gate.eval()

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    comparison = {
        "metadata": {
            "method": METHOD_ID,
            "reference_checkpoint": str(ref_path.resolve()),
            "reference_epoch": int(reference_ck["epoch"]),
            "bce_checkpoint": str(bce_path.resolve()),
            "bce_epoch": int(bce_ck["epoch"]),
            "random_repeats": int(cfg.random_repeats),
            "budget_protocol": "exact per-admission, per-layer directed off-diagonal edge count from final MCEG best_sparse",
            "attention_protocol": "mean factual attention weight across heads; global top-k within each admission and Set layer",
            "random_protocol": "uniform random sampling without replacement within each admission and Set layer",
            "bce_objective": "class-balanced BCEWithLogits + lambda_sparse * ExpectedL0",
            "lambda_sparse": float(cfg.lambda_sparse),
            "threshold": float(cfg.medication_threshold),
        },
        "splits": {},
    }
    csv_results = {}
    for split in ("val", "test"):
        loader = loaders[split]
        print(f"[MCEG CONTROL EVAL] split={split} reference={ref_path} bce={bce_path}", flush=True)
        split_results = {}
        mceg = _evaluate_selector(
            factual, reference_gate, loader, core_cfg, device,
            selector="mceg_reference", split_name=split,
            prediction_path=out / f"{split}_mceg_reference_pred.npz",
        )
        bce = _evaluate_selector(
            factual, reference_gate, loader, core_cfg, device,
            selector="bce_l0_budget_matched", selector_gate=bce_gate,
            split_name=split,
            prediction_path=out / f"{split}_bce_l0_budget_matched_pred.npz",
        )
        attention = _evaluate_selector(
            factual, reference_gate, loader, core_cfg, device,
            selector="attention_topk", split_name=split,
            prediction_path=out / f"{split}_attention_topk_pred.npz",
        )
        split_results["MCEG"] = mceg
        split_results["BCE+L0 (budget-matched)"] = bce
        split_results["Attention"] = attention
        random_rows = []
        for rep in range(cfg.random_repeats):
            rep_seed = cfg.seed + 1009 * (rep + 1) + (0 if split == "val" else 500000)
            row = _evaluate_selector(
                factual, reference_gate, loader, core_cfg, device,
                selector="random_topk", random_seed=rep_seed, split_name=split,
                prediction_path=out / f"{split}_random_rep{rep+1:02d}_pred.npz",
            )
            row["random_seed"] = int(rep_seed)
            random_rows.append(row)
            print(f"[MCEG RANDOM] split={split} rep={rep+1}/{cfg.random_repeats} "
                  f"JA={row['patient_ja']:.6f} F1={row['micro_f1']:.6f} "
                  f"keep={row['mean_keep_rate']:.6f} budget_exact={int(row['budget_match_exact'])}",
                  flush=True)
        split_results["random_repeats"] = random_rows
        split_results["random_summary"] = _aggregate_random(random_rows)
        comparison["splits"][split] = split_results
        csv_results[split] = split_results
        for name in ("MCEG", "BCE+L0 (budget-matched)", "Attention"):
            row = split_results[name]
            print(f"[MCEG CONTROL RESULT] split={split} method={name} "
                  f"JA={row['patient_ja']:.6f} PRAUC={row['micro_auprc']:.6f} "
                  f"F1={row['micro_f1']:.6f} keep={row['mean_keep_rate']:.6f} "
                  f"TP2FN={row['TP_to_FN_rate']:.5f} TN2FP={row['TN_to_FP_rate']:.5f} "
                  f"FP2TN={row['FP_to_TN_rate']:.5f} FN2TP={row['FN_to_TP_rate']:.5f} "
                  f"budget_exact={int(row['budget_match_exact'])}", flush=True)
        random_summary = split_results["random_summary"]
        print(f"[MCEG RANDOM SUMMARY] split={split} "
              f"JA={random_summary['patient_ja']['mean']:.6f}±{random_summary['patient_ja']['std']:.6f} "
              f"PRAUC={random_summary['micro_auprc']['mean']:.6f}±{random_summary['micro_auprc']['std']:.6f} "
              f"F1={random_summary['micro_f1']['mean']:.6f}±{random_summary['micro_f1']['std']:.6f}",
              flush=True)

    core._write_json(out / "comparison_metrics.json", comparison)
    _save_comparison_csv(out / "comparison_metrics.csv", csv_results)
    print(f"[MCEG CONTROL COMPLETE] json={out / 'comparison_metrics.json'} "
          f"csv={out / 'comparison_metrics.csv'}", flush=True)
    return comparison


def _save_bce_checkpoint(out, name, epoch, cfg, core_cfg, gate, optimizer, val):
    ck = {
        "method": METHOD_ID,
        "epoch": int(epoch),
        "config": asdict(cfg),
        "core_config": {
            "gate_rank": int(core_cfg.gate_rank),
            "gate_bias": float(core_cfg.gate_bias),
            "hard_concrete_temperature": float(core_cfg.hard_concrete_temperature),
            "batch_size": int(core_cfg.batch_size),
            "gate_lr": float(core_cfg.gate_lr),
            "weight_decay": float(core_cfg.weight_decay),
        },
        "factual_sha256": core.sha256(cfg.factual_checkpoint),
        "reference_sha256": core.sha256(cfg.reference_checkpoint),
        "gate": gate.state_dict(),
        "optimizer": optimizer.state_dict(),
        "val": val,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
        "rng_python": random.getstate(),
    }
    core._atomic_checkpoint(out / name, ck)


def _train_bce_epoch(factual, reference_gate, gate, optimizer, loader,
                     core_cfg, cfg, device, epoch):
    factual.eval()
    reference_gate.eval()
    gate.train()
    sums = {"loss": 0.0, "bce": 0.0, "l0": 0.0, "native_keep": 0.0}
    visits = steps = 0
    for bi, raw in enumerate(loader, 1):
        batch = core._move(raw, device)
        with torch.no_grad():
            ref = core.forward_reference(factual, batch)
        masks, expected_l0 = core.shared_mask(
            factual, gate, ref, training=True, return_logits=False
        )
        logits, _ = core.shared_forward(
            factual, ref, masks, checkpoint_blocks=cfg.checkpoint_blocks
        )
        bce = _class_balanced_bce(logits, batch["y"])
        l0 = expected_l0.mean()
        loss = bce + cfg.lambda_sparse * l0
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            gate.parameters(), cfg.grad_clip, error_if_nonfinite=True
        )
        optimizer.step()
        valid = core.valid_edges(ref["mask"])
        native_keep, _ = core._keep_rate(masks, valid)
        b = int(batch["y"].shape[0])
        sums["loss"] += float(loss.detach()) * b
        sums["bce"] += float(bce.detach()) * b
        sums["l0"] += float(l0.detach()) * b
        sums["native_keep"] += float(native_keep.mean().detach()) * b
        visits += b
        steps += 1
        if bi % cfg.log_every == 0 or bi == len(loader):
            print(f"[BCE+L0 TRAIN] epoch={epoch}/{cfg.epochs} batch={bi}/{len(loader)} "
                  f"loss={float(loss.detach()):.6f} bce={float(bce.detach()):.6f} "
                  f"L0={float(l0.detach()):.6f} weighted_L0={cfg.lambda_sparse*float(l0.detach()):.6f} "
                  f"native_keep={float(native_keep.mean()):.5f} grad_preclip={float(grad_norm):.5f}",
                  flush=True)
    return {k: v / max(1, visits) for k, v in sums.items()} | {"visits": visits, "steps": steps}


def train_bce(cfg: BaselineConfig, *, restart=False, resume=False):
    if restart and resume:
        raise ValueError("--restart_train and --resume_train cannot be used together")
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.random_repeats < 1:
        raise ValueError("epochs, batch_size, and random_repeats must be positive")
    if cfg.lambda_sparse < 0 or cfg.gate_lr <= 0 or cfg.weight_decay < 0 or cfg.grad_clip <= 0:
        raise ValueError("Invalid BCE+L0 optimizer/loss configuration")

    core_cfg = _build_core_cfg(cfg)
    _seed_everything(cfg.seed)
    device = torch.device(f"cuda:{cfg.device}" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out_dir)
    if out.exists() and not (restart or resume):
        raise FileExistsError(f"{out} already exists; use --resume_train or --restart_train")

    ds, proto, loaders = core._load_data(core_cfg)
    factual = core._load_factual(ds, proto, core_cfg, device)
    ref_path = Path(cfg.reference_checkpoint)
    if not ref_path.is_file():
        raise FileNotFoundError(f"Final MCEG best_sparse checkpoint not found: {ref_path}")
    reference_gate, reference_ck = core.load_gate(core_cfg, factual, device, ref_path)

    if resume:
        ck = core._torchload(out / "last.pt", device="cpu")
        if ck.get("method") != METHOD_ID:
            raise ValueError("Cannot resume: baseline method ID mismatch")
        if ck.get("factual_sha256") != core.sha256(cfg.factual_checkpoint):
            raise ValueError("Cannot resume: factual checkpoint changed")
        if ck.get("reference_sha256") != core.sha256(cfg.reference_checkpoint):
            raise ValueError("Cannot resume: reference best_sparse checkpoint changed")
        old_cfg = ck.get("config", {})
        for key, value in asdict(cfg).items():
            if key not in ("epochs", "device", "num_workers", "out_dir") and old_cfg.get(key) != value:
                raise ValueError(f"Cannot resume: config mismatch for {key}: {old_cfg.get(key)} != {value}")
        gate = core.make_gate(factual, core_cfg, device)
        gate.load_state_dict(ck["gate"], strict=True)
        optimizer = core._optimizer(gate, core_cfg)
        optimizer.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng_torch"].cpu())
        core._restore_cuda_rng_states(ck.get("rng_cuda"))
        np.random.set_state(ck["rng_numpy"])
        random.setstate(ck["rng_python"])
        start_epoch = int(ck["epoch"]) + 1
        history_path = out / "history.jsonl"
        history = [json.loads(x) for x in history_path.read_text().splitlines() if x.strip()]
        if not history or int(history[-1]["epoch"]) != start_epoch - 1:
            raise ValueError("BCE+L0 history/last checkpoint mismatch")
        best_val_ja = max(float(x["val"]["patient_ja"]) for x in history)
        best_epoch = max(history, key=lambda x: float(x["val"]["patient_ja"]))["epoch"]
    else:
        if restart:
            core._archive_run(out, core_cfg)
        out.mkdir(parents=True, exist_ok=False)
        # Match the final MCEG Gate initialization seed; loading the reference
        # Gate above constructs a temporary module and consumes RNG otherwise.
        _seed_everything(cfg.seed)
        gate = core.make_gate(factual, core_cfg, device)
        optimizer = core._optimizer(gate, core_cfg)
        start_epoch = 1
        best_val_ja = -float("inf")
        best_epoch = -1
        history = []
        core._write_json(out / "config.json", {
            "method": METHOD_ID,
            "baseline_config": asdict(cfg),
            "core_config": {
                "gate_rank": core_cfg.gate_rank,
                "gate_bias": core_cfg.gate_bias,
                "hard_concrete_temperature": core_cfg.hard_concrete_temperature,
            },
            "factual_sha256": core.sha256(cfg.factual_checkpoint),
            "reference_sha256": core.sha256(cfg.reference_checkpoint),
            "reference_epoch": int(reference_ck["epoch"]),
            "objective": "class_balanced_BCEWithLogits + lambda_sparse * ExpectedL0",
        })
        (out / "history.jsonl").write_text("", encoding="utf-8")

    print("[MCEG BCE+L0 PLAN]", json.dumps({
        "seed": cfg.seed, "epochs": cfg.epochs, "batch_size": cfg.batch_size,
        "gate_rank": core_cfg.gate_rank, "gate_bias": core_cfg.gate_bias,
        "hard_concrete_temperature": core_cfg.hard_concrete_temperature,
        "gate_lr": cfg.gate_lr, "weight_decay": cfg.weight_decay,
        "lambda_sparse": cfg.lambda_sparse, "objective": "class_balanced_BCE + lambda_sparse*ExpectedL0",
        "frozen_factual": True, "same_shared_directed_gate": True,
        "budget_matching": "per-admission, per-layer top-k at validation/test using reference best_sparse",
        "reference_checkpoint": str(ref_path), "reference_epoch": int(reference_ck["epoch"]),
        "output": str(out), "start_epoch": start_epoch,
    }, sort_keys=True), flush=True)

    for epoch in range(start_epoch, cfg.epochs + 1):
        train_stats = _train_bce_epoch(
            factual, reference_gate, gate, optimizer, loaders["train"],
            core_cfg, cfg, device, epoch,
        )
        val = _evaluate_selector(
            factual, reference_gate, loaders["val"], core_cfg, device,
            selector="bce_l0_budget_matched", selector_gate=gate,
            split_name="val",
        )
        row = {"epoch": epoch, "train": train_stats, "val": val}
        history.append(row)
        with (out / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

        _save_bce_checkpoint(out, "last.pt", epoch, cfg, core_cfg, gate, optimizer, val)
        if float(val["patient_ja"]) > best_val_ja + 1e-9:
            best_val_ja = float(val["patient_ja"])
            best_epoch = epoch
            _save_bce_checkpoint(out, "best_val_ja.pt", epoch, cfg, core_cfg, gate, optimizer, val)

        print(f"[BCE+L0 EPOCH] {epoch}/{cfg.epochs} "
              f"train_bce={train_stats['bce']:.6f} train_L0={train_stats['l0']:.6f} "
              f"native_keep={train_stats['native_keep']:.5f} "
              f"val_JA={val['patient_ja']:.6f} val_PRAUC={val['micro_auprc']:.6f} "
              f"val_F1={val['micro_f1']:.6f} matched_keep={val['mean_keep_rate']:.6f} "
              f"TP2FN={val['TP_to_FN_rate']:.5f} TN2FP={val['TN_to_FP_rate']:.5f} "
              f"FP2TN={val['FP_to_TN_rate']:.5f} FN2TP={val['FN_to_TP_rate']:.5f} "
              f"best_val_JA={best_val_ja:.6f}@{best_epoch}", flush=True)

    summary = {
        "best_epoch": int(best_epoch),
        "best_val_patient_ja": float(best_val_ja),
        "best_checkpoint": str((out / "best_val_ja.pt").resolve()),
        "selection_rule": "highest validation patient-macro Jaccard under exact per-visit/per-layer MCEG edge budgets",
    }
    core._write_json(out / "selection_summary.json", summary)
    print("[MCEG BCE+L0 TRAIN COMPLETE]", json.dumps(summary), flush=True)
    return summary


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


def selftest():
    torch.manual_seed(7)
    logits = torch.tensor([[0.2, -0.4, 1.1, -1.2]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    bce = _class_balanced_bce(logits, target)
    assert torch.isfinite(bce)
    bce.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)
    valid = core.valid_edges(mask)
    scores = torch.randn(2, 2, 5, 5)
    budgets = torch.tensor([[3, 5], [1, 2]])
    topk = _topk_masks(scores, valid, budgets)
    selected = ((topk > 0.5) & valid[:, None]).sum(dim=(-1, -2))
    assert torch.equal(selected, budgets)
    random_masks = _random_masks(valid, budgets, torch.Generator(device="cpu").manual_seed(13))
    selected_random = ((random_masks > 0.5) & valid[:, None]).sum(dim=(-1, -2))
    assert torch.equal(selected_random, budgets)
    eye = torch.eye(5, dtype=torch.bool)
    assert torch.all(topk[:, :, eye] == 1) and torch.all(random_masks[:, :, eye] == 1)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(8, 2, dropout=0.0, batch_first=True)

    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.set_encoder = nn.ModuleList([Block(), Block()])

    dummy = Dummy().eval()
    z = torch.randn(2, 5, 8)
    first = torch.randn(2, 5, 8)
    ref = {"mask": mask, "z": z, "full_layer1": first}
    attn = _factual_attention_scores(dummy, ref)
    assert attn.shape == (2, 2, 5, 5) and torch.isfinite(attn).all()
    attn_masks = _topk_masks(attn, valid, budgets)
    assert torch.equal(((attn_masks > .5) & valid[:, None]).sum(dim=(-1, -2)), budgets)

    # Small end-to-end integration with the actual final Stage-1 predictor and
    # shared directed Gate. This exercises all four selectors and one BCE+L0
    # optimizer step without loading MIMIC files.
    bsz, d_model, n_med = 3, 8, 5
    proto = torch.randn(n_med, 6)
    factual = core.Stage1MedicationPredictor(
        bg_dim=4, chronic_dim=4, acute_dim=4, exam_dim=4,
        med0_dim=4, safety_dim=4, d_dim=4, p_dim=4,
        num_med=n_med, med_prototypes=proto,
        view_dim=d_model, dropout=0.0, nhead=2, set_layers=2,
        use_view_mask=True, freeze_med_proto=True,
    ).eval()
    for parameter in factual.parameters():
        parameter.requires_grad_(False)
    fake_batch = {
        name + "_embed": torch.randn(bsz, 4)
        for name in ("bg", "chronic", "acute", "exam", "med0", "safety")
    }
    fake_batch.update({
        "d_embed": torch.randn(bsz, 2, 4),
        "d_mask": torch.tensor([[1, 1], [1, 0], [1, 1]], dtype=torch.bool),
        "p_embed": torch.randn(bsz, 1, 4),
        "p_mask": torch.tensor([[1], [1], [0]], dtype=torch.bool),
        "view_mask": torch.ones(bsz, 8, dtype=torch.bool),
        "y": torch.tensor([[1, 0, 1, 0, 0], [0, 1, 0, 0, 1], [1, 0, 0, 1, 0]], dtype=torch.float32),
        "pid": torch.tensor([101, 102, 103]),
        "hadm_id": torch.tensor([1001, 1002, 1003]),
    })
    core_cfg = core.Config()
    core_cfg.device = 0
    core_cfg.checkpoint_blocks = False
    gate_ref = core.SharedEvidenceEdgeGate(
        d_model=d_model, rank=4, n_layers=2, init_bias=0.0, temp=0.33
    ).eval()
    with torch.no_grad():
        gate_ref.bias.fill_(-0.1)
        ref = core.forward_reference(factual, fake_batch)
        ref_masks, _, _ = core.shared_mask(factual, gate_ref, ref, training=False, return_logits=True)
        valid_fake = core.valid_edges(ref["mask"])
        budget_fake = _budget_from_reference(ref_masks, valid_fake)
        scores_fake = torch.randn(bsz, 2, ref["z"].shape[1], ref["z"].shape[1])
        bce_topk = _topk_masks(scores_fake, valid_fake, budget_fake)
        rand_fake = _random_masks(valid_fake, budget_fake, torch.Generator(device="cpu").manual_seed(91))
        attn_fake = _factual_attention_scores(factual, ref)
        attn_topk = _topk_masks(attn_fake, valid_fake, budget_fake)
    for selector_mask in (ref_masks, bce_topk, rand_fake, attn_topk):
        selected_fake = ((selector_mask > .5) & valid_fake[:, None]).sum(dim=(-1, -2))
        assert torch.equal(selected_fake, budget_fake)
    # One differentiable BCE+L0 step through the final frozen predictor/Gate.
    gate_train = core.SharedEvidenceEdgeGate(
        d_model=d_model, rank=4, n_layers=2, init_bias=0.0, temp=0.33
    )
    opt = torch.optim.AdamW(gate_train.parameters(), lr=1e-4)
    train_stats = _train_bce_epoch(
        factual, gate_ref, gate_train, opt, [fake_batch], core_cfg,
        BaselineConfig(batch_size=bsz, epochs=1, gate_rank=4, gate_bias=0.0,
                       hard_concrete_temperature=0.33, gate_lr=1e-4,
                       checkpoint_blocks=False, log_every=100),
        torch.device("cpu"), 1,
    )
    assert math.isfinite(train_stats["loss"]) and train_stats["steps"] == 1
    eval_stats = _evaluate_selector(
        factual, gate_ref, [fake_batch], core_cfg, torch.device("cpu"),
        selector="bce_l0_budget_matched", selector_gate=gate_train,
        split_name="synthetic",
    )
    assert eval_stats["budget_match_exact"] is True
    print("[MCEG BASELINE SELFTEST PASS]", {
        "balanced_bce_gradients": True,
        "topk_exact_budget": True,
        "random_exact_budget": True,
        "attention_mean_heads": True,
        "self_loops_preserved": True,
        "final_model_integration": True,
        "bce_l0_optimizer_step": True,
        "budget_matched_evaluation": True,
    }, flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MCEG BCE+L0 / Random / Attention matched-budget controls")
    parser.add_argument("--mode", choices=("selftest", "train-bce", "evaluate-controls"), default="selftest")
    parser.add_argument("--restart_train", action="store_true")
    parser.add_argument("--resume_train", action="store_true")
    parser.add_argument("--bce_checkpoint", type=str, default=None)
    defaults = BaselineConfig()
    for name, default in asdict(defaults).items():
        if isinstance(default, bool):
            parser.add_argument("--" + name, type=_parse_bool, default=None)
        else:
            parser.add_argument("--" + name, type=type(default), default=None)
    args = parser.parse_args(argv)
    cfg = BaselineConfig()
    for name in asdict(cfg):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    if cfg.dataset not in project_config.DATASETS:
        parser.error("--dataset must be mimic3 or mimic4")
    cfg.root = str(Path(cfg.root or project_config.dataset_root(cfg.dataset)).expanduser().resolve())
    cfg.factual_checkpoint = str(Path(cfg.factual_checkpoint or
        project_config.factual_output(cfg.dataset, cfg.seed) / "best_stage1.pt").expanduser().resolve())
    cfg.reference_checkpoint = str(Path(cfg.reference_checkpoint or
        project_config.counterfactual_output(cfg.dataset, cfg.seed) / "best_sparse.pt").expanduser().resolve())
    cfg.out_dir = str(Path(cfg.out_dir or (PROJECT_ROOT / "outputs" / cfg.dataset /
        f"selector_comparison_s{cfg.seed}")).expanduser().resolve())
    if args.restart_train and args.resume_train:
        parser.error("--restart_train and --resume_train cannot be used together")
    if cfg.random_repeats < 1:
        parser.error("--random_repeats must be >= 1")
    return args, cfg


def main(argv=None):
    args, cfg = parse_args(argv)
    if args.mode == "selftest":
        selftest()
    elif args.mode == "train-bce":
        train_bce(cfg, restart=args.restart_train, resume=args.resume_train)
    else:
        evaluate_controls(cfg, bce_checkpoint=args.bce_checkpoint)


if __name__ == "__main__":
    main()
