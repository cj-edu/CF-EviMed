# -*- coding: utf-8 -*-
"""Unified CF-EviMed factual full-graph trainer for MIMIC-III and MIMIC-IV.

Select the dataset with --dataset. This is Stage 1 only: it trains
Stage1MedicationPredictor on the complete valid evidence graph. No Gate,
edge pruning, counterfactual loss, or Expected-L0 regularizer is used.
The checkpoint format remains compatible with the CF-EviMed Stage-2 loader.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

from dataset import (
    EvidenceDataset,
    collate_evidence_graph,
    load_drugbank_prototypes,
    load_pickle,
)
from model import Stage1MedicationPredictor
import config

THRESHOLD = 0.35
if abs(float(config.THRESHOLD) - THRESHOLD) > 1e-12:
    raise ValueError("config.THRESHOLD is fixed at 0.35 and must not be changed")
VIEW_ORDER = ("bg", "chronic", "acute", "exam", "med0", "safety", "d", "p")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=("show_config", "train", "evaluate", "check_data", "selftest"),
        default="show_config",
    )
    p.add_argument("--dataset", choices=config.DATASETS, default=config.DATASET)
    p.add_argument("--root", default=None, help="Dataset directory containing processed/ and cache/")
    p.add_argument("--device", type=int, default=config.DEVICE, help="Visible CUDA index")
    p.add_argument("--checkpoint", default="", help="Optional checkpoint for --mode evaluate; defaults to selected output directory")
    p.add_argument("--overwrite", action="store_true", help="Archive the selected dataset's existing output directory before training")
    return p.parse_args()


def apply_config(args) -> None:
    dataset = args.dataset
    args.dataset_name = "MIMIC-III" if dataset == "mimic3" else "MIMIC-IV"
    args.root = str(Path(args.root or config.dataset_root(dataset)).expanduser().resolve())
    args.seed = int(config.SEED)
    args.epochs = int(config.EPOCHS)
    args.patience = int(config.PATIENCE)
    args.batch_size = int(config.BATCH_SIZE)
    args.num_workers = int(config.NUM_WORKERS)
    args.pin_memory = bool(config.PIN_MEMORY)

    args.view_dim = int(config.VIEW_DIM)
    args.set_layers = int(config.SET_LAYERS)
    args.nhead = int(config.NHEAD)
    args.dropout = float(config.DROPOUT)
    args.freeze_med_proto = bool(config.FREEZE_MED_PROTO)

    args.alignment_lr = float(config.ALIGNMENT_LR)
    args.task_lr = float(config.TASK_LR)
    args.weight_decay = float(config.WEIGHT_DECAY)
    args.grad_clip = float(config.GRAD_CLIP)
    args.threshold = float(config.THRESHOLD)
    args.log_every = int(config.LOG_EVERY)

    args.out_dir = config.factual_output(dataset, args.seed)


def resolve_paths(args) -> Dict[str, Path]:
    return config.data_paths(args.root)


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def write_json(path: Path, payload: Any) -> None:
    def safe(x):
        if isinstance(x, dict):
            return {str(k): safe(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [safe(v) for v in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating, float)):
            v = float(x)
            return v if math.isfinite(v) else None
        if isinstance(x, (np.ndarray,)):
            return safe(x.tolist())
        if isinstance(x, Path):
            return str(x)
        return x
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def patient_macro(values: np.ndarray, pid: np.ndarray) -> Tuple[float, Dict[int, float]]:
    """Average visit-level values within each patient, then macro-average patients."""
    unique, inverse = np.unique(pid.astype(np.int64), return_inverse=True)
    sums = np.bincount(inverse, weights=values.astype(np.float64))
    counts = np.bincount(inverse)
    means = sums / np.maximum(counts, 1)
    return float(means.mean()), {int(p): float(v) for p, v in zip(unique, means)}


def average_precision_binary(y_true: np.ndarray, score: np.ndarray) -> float | None:
    """Non-interpolated average precision for one patient's flattened visit-drug pairs."""
    y = np.asarray(y_true, dtype=np.bool_).reshape(-1)
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    positives = int(y.sum())
    if positives == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    sorted_scores = s[order]
    sorted_y = y[order].astype(np.float64)
    # Group tied scores at one threshold, matching non-interpolated AP rather
    # than imposing an arbitrary within-tie ordering.
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(sorted_scores) - 1]
    true_positive_at_threshold = np.cumsum(sorted_y)[group_ends]
    predicted_at_threshold = group_ends.astype(np.float64) + 1.0
    precision = true_positive_at_threshold / predicted_at_threshold
    newly_recalled = np.diff(np.r_[0.0, true_positive_at_threshold]) / positives
    return float(np.sum(precision * newly_recalled))


def compute_patient_metrics(y: np.ndarray, prob: np.ndarray, pid: np.ndarray, threshold: float) -> Dict[str, Any]:
    """Patient-macro metrics; Patient-JA follows the current CF-EviMed definition exactly."""
    yb = np.asarray(y) > 0.5
    pred = np.asarray(prob) >= float(threshold)
    if yb.shape != pred.shape or yb.ndim != 2 or len(pid) != yb.shape[0]:
        raise ValueError("Metric input shape mismatch")

    tp = np.logical_and(yb, pred).sum(axis=1).astype(np.float64)
    fp = np.logical_and(~yb, pred).sum(axis=1).astype(np.float64)
    fn = np.logical_and(yb, ~pred).sum(axis=1).astype(np.float64)
    intersection = tp
    union = tp + fp + fn
    visit_ja = np.divide(intersection, union, out=np.ones_like(union), where=union != 0)
    visit_f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) != 0)
    visit_precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) != 0)
    visit_recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
    patient_ja, ja_by_patient = patient_macro(visit_ja, pid)
    patient_f1, f1_by_patient = patient_macro(visit_f1, pid)
    patient_precision, precision_by_patient = patient_macro(visit_precision, pid)
    patient_recall, recall_by_patient = patient_macro(visit_recall, pid)

    # Patient-PRAUC: flatten all visit-medication pairs belonging to one patient,
    # compute AP within that patient, then macro-average patients.
    ap_by_patient: Dict[int, float] = {}
    unique_pids = np.unique(pid.astype(np.int64))
    for patient in unique_pids:
        rows = np.flatnonzero(pid == patient)
        ap = average_precision_binary(yb[rows], prob[rows])
        if ap is not None:
            ap_by_patient[int(patient)] = ap
    patient_prauc = float(np.mean(list(ap_by_patient.values()))) if ap_by_patient else None

    # Patient-balanced BCE and prediction counts (mean visits within patient first).
    eps = 1e-7
    clipped = np.clip(prob.astype(np.float64), eps, 1.0 - eps)
    bce_visit = -(yb * np.log(clipped) + (~yb) * np.log(1.0 - clipped)).mean(axis=1)
    patient_bce, bce_by_patient = patient_macro(bce_visit, pid)
    pred_count_visit = pred.sum(axis=1).astype(np.float64)
    true_count_visit = yb.sum(axis=1).astype(np.float64)
    patient_pred_count, pred_count_by_patient = patient_macro(pred_count_visit, pid)
    patient_true_count, true_count_by_patient = patient_macro(true_count_visit, pid)

    return {
        "threshold": float(threshold),
        "num_patients": int(len(unique_pids)),
        "num_visits": int(len(pid)),
        "patient_ja": patient_ja,
        "patient_f1": patient_f1,
        "patient_precision": patient_precision,
        "patient_recall": patient_recall,
        "patient_prauc": patient_prauc,
        "patient_prauc_defined_patients": int(len(ap_by_patient)),
        "patient_bce": patient_bce,
        "patient_mean_predicted_medications": patient_pred_count,
        "patient_mean_true_medications": patient_true_count,
        "per_patient": {
            str(p): {
                "patient_ja": ja_by_patient[p],
                "patient_f1": f1_by_patient[p],
                "patient_precision": precision_by_patient[p],
                "patient_recall": recall_by_patient[p],
                "patient_prauc": ap_by_patient.get(p),
                "patient_bce": bce_by_patient[p],
                "mean_predicted_medications_per_visit": pred_count_by_patient[p],
                "mean_true_medications_per_visit": true_count_by_patient[p],
            }
            for p in ja_by_patient
        },
    }


def build_loaders(args, paths: Dict[str, Path]):
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"[{args.dataset_name} INPUT MISSING] {name}: {path}")

    ds = EvidenceDataset(
        str(paths["jsonl"]), str(paths["cache"]),
        require_view_mask=True, strict_cache=True,
    )
    prototypes, prototype_stats = load_drugbank_prototypes(
        str(paths["prototype"]), ds.med_id_to_drugbank, l2_normalize=True,
    )
    if prototypes.ndim != 2 or prototypes.shape[0] != ds.num_med:
        raise ValueError(f"DrugBank prototype shape {prototypes.shape} does not match num_med={ds.num_med}")

    split = load_pickle(str(paths["split"]))
    if not isinstance(split, dict):
        raise ValueError("split_patient.pkl must contain a dictionary")
    split_keys = ("train_patient_indices", "val_patient_indices", "test_patient_indices")
    missing = [key for key in split_keys if key not in split]
    if missing:
        raise ValueError(f"{args.dataset_name} patient split is missing keys: {missing}")
    patient_sets = {key: set(int(v) for v in split[key]) for key in split_keys}
    if any(not s for s in patient_sets.values()):
        raise ValueError(f"An empty patient split was found: { {k: len(v) for k, v in patient_sets.items()} }")
    if (patient_sets[split_keys[0]] & patient_sets[split_keys[1]] or
        patient_sets[split_keys[0]] & patient_sets[split_keys[2]] or
        patient_sets[split_keys[1]] & patient_sets[split_keys[2]]):
        raise ValueError("Patient overlap detected across train/validation/test")

    dataset_patients = {int(sample.pid) for sample in ds.samples}
    split_patients = set.union(*patient_sets.values())
    if dataset_patients != split_patients:
        missing_from_split = sorted(dataset_patients - split_patients)[:10]
        absent_from_data = sorted(split_patients - dataset_patients)[:10]
        raise ValueError(
            "Patient IDs in aligned JSONL and split_patient.pkl do not match; "
            f"not_in_split={missing_from_split}, not_in_dataset={absent_from_data}"
        )

    indices = {
        tag: [i for i, sample in enumerate(ds.samples) if int(sample.pid) in patient_sets[key]]
        for tag, key in zip(("train", "val", "test"), split_keys)
    }
    if any(not idx for idx in indices.values()):
        raise ValueError(f"A split has no visits after patient filtering: { {k: len(v) for k, v in indices.items()} }")

    kwargs = dict(
        batch_size=int(args.batch_size), num_workers=int(args.num_workers),
        collate_fn=collate_evidence_graph,
        pin_memory=bool(args.pin_memory and torch.cuda.is_available()),
        persistent_workers=bool(args.num_workers > 0),
    )
    loaders = {
        "train": DataLoader(Subset(ds, indices["train"]), shuffle=True, **kwargs),
        "val": DataLoader(Subset(ds, indices["val"]), shuffle=False, **kwargs),
        "test": DataLoader(Subset(ds, indices["test"]), shuffle=False, **kwargs),
    }
    split_stats = {
        tag: {
            "visits": int(len(indices[tag])),
            "patients": int(len(patient_sets[key])),
        }
        for tag, key in zip(("train", "val", "test"), split_keys)
    }
    data_stats = {
        "visits": int(len(ds)),
        "patients": int(ds.num_patients),
        "num_medications": int(ds.num_med),
        "role_dims": dict(ds.role_dims),
        "view_available_counts": dict(ds.view_available_counts),
        "med0_unknown_text_correction_count": int(ds.med0_unknown_text_correction_count),
        "view_mask_legacy_fallback_count": int(ds.view_mask_legacy_fallback_count),
        "split": split_stats,
        "med_id_to_drugbank": {str(k): v for k, v in ds.med_id_to_drugbank.items()},
        "med_id_to_name": {str(k): v for k, v in ds.med_id_to_name.items()},
    }
    return ds, prototypes, prototype_stats, loaders, data_stats


def make_model(ds, prototypes: np.ndarray, args, device: torch.device):
    model = Stage1MedicationPredictor(
        bg_dim=ds.bg_dim, chronic_dim=ds.chronic_dim,
        acute_dim=ds.acute_dim, exam_dim=ds.exam_dim,
        med0_dim=ds.med0_dim, safety_dim=ds.safety_dim,
        d_dim=ds.d_dim, p_dim=ds.p_dim,
        num_med=ds.num_med,
        med_prototypes=torch.as_tensor(prototypes, dtype=torch.float32, device=device),
        view_dim=int(args.view_dim), dropout=float(args.dropout),
        nhead=int(args.nhead), set_layers=int(args.set_layers),
        freeze_med_proto=bool(args.freeze_med_proto), use_view_mask=True,
    )
    return model.to(device)


@torch.no_grad()
def predict(model, loader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys, probs, pids, hadm_ids = [], [], [], []
    for raw in loader:
        batch = to_device(raw, device)
        logits = model(batch)
        ys.append(batch["y"].detach().cpu().numpy().astype(np.float32))
        probs.append(torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32))
        pids.append(batch["pid"].detach().cpu().numpy().astype(np.int64))
        hadm_ids.append(batch["hadm_id"].detach().cpu().numpy().astype(np.int64))
    if not ys:
        raise RuntimeError("Evaluation loader produced no batches")
    return np.concatenate(ys), np.concatenate(probs), np.concatenate(pids), np.concatenate(hadm_ids)


def save_split_outputs(out: Path, split: str, ds, y, prob, pid, hadm, threshold: float):
    metrics = compute_patient_metrics(y, prob, pid, threshold)
    med_ids = np.arange(ds.num_med, dtype=np.int64)
    med_db = np.asarray([ds.med_id_to_drugbank[i] for i in range(ds.num_med)], dtype=str)
    np.savez_compressed(
        out / f"predictions_{split}.npz",
        y=y.astype(np.float32), probability=prob.astype(np.float32),
        patient_index=pid.astype(np.int64), hadm_id=hadm.astype(np.int64),
        med_id=med_ids, drugbank_id=med_db,
        threshold=np.float32(threshold),
    )

    patient_rows = []
    for patient, values in metrics["per_patient"].items():
        patient_rows.append({"patient_index": int(patient), **values})
    with (out / f"per_patient_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(patient_rows[0].keys()))
        writer.writeheader()
        writer.writerows(patient_rows)

    # Remove the nested per-patient payload from the compact split-level JSON.
    compact = {k: v for k, v in metrics.items() if k != "per_patient"}
    return compact


def train_one_epoch(model, loader, optimizer, device, grad_clip: float):
    model.train()
    total_loss = 0.0
    total_visits = 0
    for step, raw in enumerate(loader, start=1):
        batch = to_device(raw, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)  # complete factual graph: no evidence_keep_mask
        loss = F.binary_cross_entropy_with_logits(logits, batch["y"].float())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite factual BCE at training step {step}")
        loss.backward()
        clip_grad_norm_(model.parameters(), float(grad_clip), error_if_nonfinite=True)
        optimizer.step()
        bsz = int(batch["y"].shape[0])
        total_loss += float(loss.detach()) * bsz
        total_visits += bsz
    if total_visits == 0:
        raise RuntimeError("Training loader produced no visits")
    return total_loss / total_visits


def archive_existing_output(out: Path):
    if not out.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = out.with_name(out.name + f"__backup_{stamp}")
    suffix = 1
    while backup.exists():
        backup = out.with_name(out.name + f"__backup_{stamp}_{suffix}")
        suffix += 1
    out.rename(backup)
    return backup


def run_train(args):
    if abs(float(args.threshold) - THRESHOLD) > 1e-12:
        raise ValueError("CF-EviMed factual benchmark uses the fixed medication threshold 0.35")
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("epochs, patience and batch_size must be positive; num_workers nonnegative")
    if args.view_dim < 1 or args.set_layers != 2 or args.nhead < 1 or args.view_dim % args.nhead:
        raise ValueError("The factual CF-EviMed baseline requires view_dim divisible by nhead and exactly 2 Set layers")
    if not (0 <= args.dropout < 1) or args.alignment_lr <= 0 or args.task_lr <= 0:
        raise ValueError("Invalid dropout or learning rate")
    if args.weight_decay < 0 or args.grad_clip <= 0:
        raise ValueError("weight_decay must be nonnegative and grad_clip positive")

    seed_everything(args.seed)
    if torch.cuda.is_available():
        if args.device >= torch.cuda.device_count():
            raise ValueError(f"Visible CUDA device {args.device} unavailable; visible_count={torch.cuda.device_count()}")
        device = torch.device(f"cuda:{args.device}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    paths = resolve_paths(args)
    ds, prototypes, prototype_stats, loaders, data_stats = build_loaders(args, paths)

    out = Path(args.out_dir).expanduser().resolve()
    project_root = Path(config.PROJECT_DIR).resolve()
    if project_root not in out.parents and out != project_root:
        raise ValueError(
            f"Training output must stay under the current project directory {project_root}; got {out}"
        )
    if out.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory already exists: {out}; change SEED in config.py or pass --overwrite")
        backup = archive_existing_output(out)
        print(f"[OUTPUT ARCHIVED] {backup}", flush=True)
    out.mkdir(parents=True, exist_ok=False)

    model = make_model(ds, prototypes, args, device)
    projection_params = [p for name, p in model.named_parameters() if p.requires_grad and name.startswith("proj_")]
    task_params = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("proj_")]
    if not projection_params or not task_params:
        raise RuntimeError("Expected nonempty projection and task parameter groups")
    optimizer = AdamW(
        [
            {"params": projection_params, "lr": float(args.alignment_lr), "weight_decay": float(args.weight_decay)},
            {"params": task_params, "lr": float(args.task_lr), "weight_decay": float(args.weight_decay)},
        ]
    )

    config_payload = {
        "dataset": args.dataset_name,
        "task": "factual full-graph medication recommendation",
        "threshold": THRESHOLD,
        "objective": "BCEWithLogits(full_evidence_graph, prescription_labels)",
        "counterfactual_loss": False,
        "gate": False,
        "edge_pruning": False,
        "expected_l0": False,
        "args": {
            **{k: v for k, v in vars(args).items() if k not in ("paths_config", "dataset_name")},
            "out_dir": str(args.out_dir),
        },
        "paths": {k: str(v) for k, v in paths.items()},
        "prototype_stats": prototype_stats,
        "data_stats": data_stats,
    }
    write_json(out / "stage1_config.json", config_payload)
    history_path = out / "stage1_history.jsonl"
    best_path = out / "best_stage1.pt"
    best_ja = -float("inf")
    best_epoch = -1
    bad_epochs = 0

    print(f"[{args.dataset.upper()} FACTUAL INIT]", json.dumps({
        "device": str(device), "seed": args.seed,
        "visits": data_stats["visits"], "patients": data_stats["patients"],
        "num_med": data_stats["num_medications"],
        "embedding_dims": data_stats["role_dims"],
        "split": data_stats["split"],
        "prototype": prototype_stats,
        "threshold": THRESHOLD,
        "architecture": {"view_dim": args.view_dim, "set_layers": args.set_layers,
                          "nhead": args.nhead, "dropout": args.dropout},
    }, ensure_ascii=False), flush=True)

    with history_path.open("w", encoding="utf-8") as history:
        for epoch in range(1, int(args.epochs) + 1):
            train_loss = train_one_epoch(model, loaders["train"], optimizer, device, args.grad_clip)
            val_y, val_prob, val_pid, _ = predict(model, loaders["val"], device)
            val_metrics = compute_patient_metrics(val_y, val_prob, val_pid, THRESHOLD)
            val_ja = float(val_metrics["patient_ja"])
            row = {
                "epoch": epoch,
                "train_bce": train_loss,
                "val": {k: v for k, v in val_metrics.items() if k != "per_patient"},
            }
            history.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            history.flush()

            print(
                f"[{args.dataset.upper()} FACTUAL EPOCH {epoch:03d}] train_BCE={train_loss:.6f} "
                f"val_patient_JA_035={val_ja:.6f} "
                f"val_patient_F1={val_metrics['patient_f1']:.6f} "
                f"val_patient_PRAUC={val_metrics['patient_prauc'] if val_metrics['patient_prauc'] is not None else 'NA'}",
                flush=True,
            )

            if val_ja > best_ja + 1e-8:
                best_ja = val_ja
                best_epoch = epoch
                bad_epochs = 0
                checkpoint = {
                    "model": model.state_dict(),
                    "epoch": int(epoch),
                    "threshold": THRESHOLD,
                    "config": {
                        **{
                            k: v for k, v in vars(args).items()
                            if k not in ("paths_config", "dataset_name")
                        },
                        "out_dir": str(args.out_dir),
                        "view_dim": int(args.view_dim),
                        "dropout": float(args.dropout),
                        "nhead": int(args.nhead),
                        "set_layers": int(args.set_layers),
                    },
                    "dataset": args.dataset_name,
                    "label_space": "DrugBank ID",
                    "role_dims": dict(ds.role_dims),
                    "num_med": int(ds.num_med),
                    "view_order": VIEW_ORDER,
                    "med_id_to_drugbank": dict(ds.med_id_to_drugbank),
                    "med_id_to_name": dict(ds.med_id_to_name),
                    "prototype_stats": prototype_stats,
                    "data_stats": data_stats,
                    "val": {k: v for k, v in val_metrics.items() if k != "per_patient"},
                }
                tmp = best_path.with_suffix(".pt.partial")
                torch.save(checkpoint, tmp)
                os.replace(tmp, best_path)
                print(f"[{args.dataset.upper()} FACTUAL BEST] epoch={best_epoch} val_patient_JA_035={best_ja:.6f}", flush=True)
            else:
                bad_epochs += 1
                if bad_epochs >= int(args.patience):
                    print(f"[{args.dataset.upper()} FACTUAL EARLY STOP] best_epoch={best_epoch} best_val_patient_JA={best_ja:.6f}", flush=True)
                    break

    # Reload the selected checkpoint before any final split reporting.
    try:
        best = torch.load(best_path, map_location=device, weights_only=False)
    except TypeError:
        best = torch.load(best_path, map_location=device)
    model.load_state_dict(best["model"], strict=True)
    model.eval()

    final_metrics = {"best_epoch": int(best_epoch), "selection": "maximum validation Patient-JA at fixed threshold 0.35",
                     "threshold": THRESHOLD, "splits": {}}
    for split in ("train", "val", "test"):
        y, prob, pid, hadm = predict(model, loaders[split], device)
        metrics = save_split_outputs(out, split, ds, y, prob, pid, hadm, THRESHOLD)
        final_metrics["splits"][split] = metrics
        print(
            f"[{args.dataset.upper()} FACTUAL FINAL {split.upper()}] patients={metrics['num_patients']} visits={metrics['num_visits']} "
            f"Patient-JA={metrics['patient_ja']:.6f} Patient-F1={metrics['patient_f1']:.6f} "
            f"Patient-PRAUC={metrics['patient_prauc'] if metrics['patient_prauc'] is not None else 'NA'}",
            flush=True,
        )
    write_json(out / "factual_metrics.json", final_metrics)
    print(f"[{args.dataset.upper()} FACTUAL COMPLETE] checkpoint={best_path} output={out}", flush=True)



def run_show_config(args):
    paths = resolve_paths(args)
    print(f"[FACTUAL CONFIG] dataset={args.dataset_name}", flush=True)
    print(json.dumps({
        "dataset": args.dataset_name,
        "data_root": args.root,
        "input_paths": {k: str(v) for k, v in paths.items()},
        "output_dir": str(args.out_dir),
        "checkpoint": str(Path(args.out_dir) / "best_stage1.pt"),
        "seed": args.seed,
        "device": args.device,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "threshold": THRESHOLD,
        "architecture": {
            "view_dim": args.view_dim,
            "set_layers": args.set_layers,
            "nhead": args.nhead,
            "dropout": args.dropout,
            "freeze_med_proto": args.freeze_med_proto,
        },
        "optimizer": {
            "alignment_lr": args.alignment_lr,
            "task_lr": args.task_lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
        },
    }, ensure_ascii=False, indent=2), flush=True)


def run_check_data(args):
    paths = resolve_paths(args)
    ds, prototypes, prototype_stats, loaders, data_stats = build_loaders(args, paths)
    print(f"[{args.dataset.upper()} FACTUAL DATA CHECK PASS]", json.dumps({
        "paths": {k: str(v) for k, v in paths.items()},
        "data": data_stats,
        "prototype_stats": prototype_stats,
        "prototype_shape": list(prototypes.shape),
        "loader_visits": {k: len(v.dataset) for k, v in loaders.items()},
    }, ensure_ascii=False, indent=2), flush=True)


def run_evaluate(args):
    checkpoint_path = Path(args.checkpoint).expanduser() if args.checkpoint else Path(args.out_dir) / "best_stage1.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Factual checkpoint not found: {checkpoint_path}")
    seed_everything(args.seed)
    if torch.cuda.is_available():
        if args.device >= torch.cuda.device_count():
            raise ValueError(f"Visible CUDA device {args.device} unavailable")
        device = torch.device(f"cuda:{args.device}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    paths = resolve_paths(args)
    ds, prototypes, prototype_stats, loaders, data_stats = build_loaders(args, paths)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    if abs(float(checkpoint.get("threshold", -1)) - THRESHOLD) > 1e-9:
        raise ValueError("Checkpoint threshold does not match fixed 0.35")
    checkpoint_dataset = checkpoint.get("dataset")
    if checkpoint_dataset and str(checkpoint_dataset).upper() != args.dataset_name:
        raise ValueError(
            f"Checkpoint dataset mismatch: checkpoint={checkpoint_dataset}, selected={args.dataset_name}. "
            "Select the correct --dataset or provide the matching checkpoint."
        )
    if int(checkpoint.get("num_med", -1)) != int(ds.num_med):
        raise ValueError(
            f"Checkpoint medication vocabulary size {checkpoint.get('num_med')} "
            f"does not match selected dataset size {ds.num_med}"
        )
    stored = checkpoint.get("config", {})
    for key in ("view_dim", "dropout", "nhead", "set_layers"):
        if key in stored:
            setattr(args, key, stored[key])
    model = make_model(ds, prototypes, args, device)
    model.load_state_dict(checkpoint["model"], strict=True)
    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    final = {
        "dataset": args.dataset_name,
        "checkpoint": str(checkpoint_path),
        "threshold": THRESHOLD,
        "splits": {},
    }
    for split in ("val", "test"):
        y, prob, pid, hadm = predict(model, loaders[split], device)
        final["splits"][split] = save_split_outputs(out, split, ds, y, prob, pid, hadm, THRESHOLD)
    write_json(out / "factual_eval_metrics.json", final)
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)


def run_selftest():
    seed_everything(17)
    torch.set_num_threads(1)
    model = Stage1MedicationPredictor(
        bg_dim=8, chronic_dim=8, acute_dim=8, exam_dim=8,
        med0_dim=8, safety_dim=8, d_dim=8, p_dim=8,
        num_med=4, med_prototypes=torch.randn(4, 12),
        view_dim=16, dropout=0.0, nhead=4, set_layers=2,
        freeze_med_proto=True, use_view_mask=True,
    )
    batch = {f"{v}_embed": torch.randn(3, 8) for v in ("bg", "chronic", "acute", "exam", "med0", "safety")}
    batch.update(
        d_embed=torch.randn(3, 2, 8), p_embed=torch.randn(3, 1, 8),
        d_mask=torch.tensor([[1, 1], [1, 0], [1, 1]], dtype=torch.bool),
        p_mask=torch.ones(3, 1, dtype=torch.bool),
        view_mask=torch.ones(3, 8, dtype=torch.bool),
        y=torch.randint(0, 2, (3, 4)).float(),
    )
    model.train()
    logits = model(batch)
    loss = F.binary_cross_entropy_with_logits(logits, batch["y"])
    loss.backward()
    assert logits.shape == (3, 4)
    assert model.decoder.out[0].weight.grad is not None
    model.eval()
    with torch.no_grad():
        probs = model(batch).sigmoid().numpy()
    metrics = compute_patient_metrics(batch["y"].numpy(), probs, np.asarray([1, 1, 2]), THRESHOLD)
    assert "patient_ja" in metrics and "patient_prauc" in metrics
    assert metrics["num_patients"] == 2
    print("[FACTUAL SELFTEST PASS] Stage1 full-graph forward/backward, fixed threshold, patient-macro metrics", flush=True)


def main():
    args = parse_args()
    apply_config(args)
    if args.mode == "selftest":
        run_selftest()
    elif args.mode == "show_config":
        run_show_config(args)
    elif args.mode == "check_data":
        run_check_data(args)
    elif args.mode == "train":
        run_train(args)
    else:
        run_evaluate(args)


if __name__ == "__main__":
    main()
