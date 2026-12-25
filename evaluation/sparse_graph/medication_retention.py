#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Patient-level medication-wise analysis for CF-EviMed shared evidence graphs.

Research questions / figure panels
----------------------------------
(a) Correct retention for ALL medications: tests broad applicability of the
    shared evidence graph across the medication vocabulary.
(b1) Medication-wise TP retention: how often factual true-positive predictions
     remain positive after graph sparsification.
(b2) Medication-wise FP correction: how often factual false-positive
     predictions are corrected to negative after graph sparsification.
(c) Training medication frequency versus TP retention: tests whether the
    shared graph disproportionately benefits frequent medications.

Statistical unit
----------------
For each seed, medication and patient, first calculate the relevant rate over
that patient's test admissions. Then macro-average the patient-level rates
for that medication. The paper uses seed 1203. For optional legacy multi-seed analyses, calculate
mean and sample SD across seed-specific medication-level estimates.

No model training or GPU is used. The script validates each NPZ against the
aligned JSONL and patient split before calculating any metric.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEEDS_DEFAULT = [1203]
PREDICTION_NAME = "test_best_sparse_pred.npz"
GROUPS = ("Low", "Medium", "High")


def load_pickle(path: Path) -> Any:
    try:
        import dill  # type: ignore
        with path.open("rb") as f:
            try:
                return dill.load(f)
            except Exception:
                f.seek(0)
                return pickle.load(f)
    except ImportError:
        with path.open("rb") as f:
            return pickle.load(f)


def resolve_input_paths(args):
    root = args.data_root.expanduser().resolve()
    if args.jsonl:
        jsonl = args.jsonl.expanduser().resolve()
    else:
        candidates = [
            root / "processed" / "visits.jsonl",
            root / "task_data_drug" / "visit_samples_flame_temporal_aligned.jsonl",
            root / "task_data_drug_mimic4" / "visit_samples_mimic4_flame_temporal_aligned.jsonl",
            root / "task_data_drug" / "visit_samples_mimic4_flame_temporal_aligned.jsonl",
        ]
        jsonl = next((p for p in candidates if p.is_file()), candidates[0])

    if args.split:
        split = args.split.expanduser().resolve()
    else:
        candidates = [
            jsonl.parent / "split_patient.pkl",
            root / "processed" / "split_patient.pkl",
            root / "task_data_drug" / "split_patient.pkl",
            root / "task_data_drug_mimic4" / "split_patient.pkl",
        ]
        split = next((p for p in candidates if p.is_file()), candidates[0])

    if not jsonl.is_file():
        raise FileNotFoundError(f"Aligned JSONL not found: {jsonl}; pass --jsonl explicitly")
    if not split.is_file():
        raise FileNotFoundError(f"Patient split not found: {split}; pass --split explicitly")
    return jsonl, split


def build_prediction_paths(args):
    paths = {}
    for seed in args.seeds:
        if seed == 1203:
            base = args.seed1203_dir.expanduser().resolve()
        else:
            if args.new_seed_root is None:
                raise ValueError("--new-seed-root is required for legacy seeds other than 1203.")
            base = args.new_seed_root.expanduser().resolve() / f"seed_{seed}" / "mceg"
        paths[seed] = base / PREDICTION_NAME
    missing = [p for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing prediction NPZ file(s); no analysis was started:\n  "
            + "\n  ".join(str(p) for p in missing)
        )
    return paths


def load_prediction(path: Path):
    with np.load(path, allow_pickle=False) as z:
        required = {"y", "prob", "fact_prob", "pid", "hadm_id", "threshold"}
        missing = required.difference(z.files)
        if missing:
            raise KeyError(f"{path}: missing NPZ keys {sorted(missing)}")
        d = {k: z[k] for k in required}
    d["path"] = str(path)
    d["y"] = np.asarray(d["y"])
    d["prob"] = np.asarray(d["prob"], dtype=np.float64)
    d["fact_prob"] = np.asarray(d["fact_prob"], dtype=np.float64)
    d["pid"] = np.asarray(d["pid"], dtype=np.int64).reshape(-1)
    d["hadm_id"] = np.asarray(d["hadm_id"], dtype=np.int64).reshape(-1)
    d["threshold"] = float(np.asarray(d["threshold"]).reshape(-1)[0])

    if d["y"].ndim != 2:
        raise ValueError(f"{path}: y must be a 2D [visits, medications] matrix")
    if d["prob"].shape != d["y"].shape or d["fact_prob"].shape != d["y"].shape:
        raise ValueError(
            f"{path}: probability shapes must equal y; y={d['y'].shape}, "
            f"prob={d['prob'].shape}, fact_prob={d['fact_prob'].shape}"
        )
    if len(d["pid"]) != d["y"].shape[0] or len(d["hadm_id"]) != d["y"].shape[0]:
        raise ValueError(f"{path}: pid/hadm_id length does not match visits")
    if len(set(zip(d["pid"].tolist(), d["hadm_id"].tolist()))) != len(d["pid"]):
        raise ValueError(f"{path}: duplicate (pid, hadm_id) pairs in prediction file")
    for key in ("prob", "fact_prob"):
        if not np.isfinite(d[key]).all():
            raise ValueError(f"{path}: {key} contains NaN/Inf")
        if np.any(d[key] < 0) or np.any(d[key] > 1):
            raise ValueError(f"{path}: {key} values must be in [0, 1]")
    if not np.isin(d["y"], [0, 1]).all():
        raise ValueError(f"{path}: y must contain binary 0/1 labels")
    return d


def read_split_ids(split_path: Path):
    split = load_pickle(split_path)
    required = ("train_patient_indices", "val_patient_indices", "test_patient_indices")
    missing = [k for k in required if k not in split]
    if missing:
        raise KeyError(f"{split_path}: missing split keys {missing}")
    train_ids, val_ids, test_ids = [set(int(x) for x in split[k]) for k in required]
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("Patient-level train/validation/test splits overlap")
    return train_ids, val_ids, test_ids


def scan_jsonl_and_reconstruct_test(jsonl_path: Path, split_path: Path):
    """Reconstruct test labels/order and count training visit/patient frequency."""
    train_ids, val_ids, test_ids = read_split_ids(split_path)
    med_to_db: dict[int, str] = {}
    db_to_med: dict[str, int] = {}
    med_to_name: dict[int, str] = {}
    train_visit_freq: dict[int, int] = {}
    train_patient_sets: dict[int, set[int]] = {}
    all_patients: set[int] = set()
    seen_visits: set[tuple[int, int]] = set()
    test_records = []
    train_visits = val_visits = total_visits = 0

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            task_meta = row.get("task_meta") or {}
            current = row.get("current") or {}
            if "patient_index" not in task_meta or "hadm_id" not in row:
                raise KeyError(f"{jsonl_path}:{line_no}: expected task_meta.patient_index and hadm_id")
            pid, hadm = int(task_meta["patient_index"]), int(row["hadm_id"])
            visit_key = (pid, hadm)
            if visit_key in seen_visits:
                raise ValueError(f"Duplicate (patient_index, hadm_id) at line {line_no}: {visit_key}")
            seen_visits.add(visit_key)
            all_patients.add(pid)
            total_visits += 1

            raw_mids = [int(x) for x in (current.get("med_ids") or [])]
            dbids = [str(x).strip() for x in (current.get("med_codes") or [])]
            names = [str(x).strip() for x in (current.get("med_names") or [])]
            if not (len(raw_mids) == len(dbids) == len(names)):
                raise ValueError(f"{jsonl_path}:{line_no}: med_ids/med_codes/med_names lengths differ")
            if len(set(raw_mids)) != len(raw_mids):
                unique = {}
                for mid, dbid, name in zip(raw_mids, dbids, names):
                    unique.setdefault(mid, (dbid, name))
                mids = list(dict.fromkeys(raw_mids))
                dbids = [unique[m][0] for m in mids]
                names = [unique[m][1] for m in mids]
            else:
                mids = raw_mids

            for mid, dbid, name in zip(mids, dbids, names):
                if mid < 0 or not dbid:
                    raise ValueError(f"Invalid med_id/DrugBank ID at {jsonl_path}:{line_no}")
                if mid in med_to_db and med_to_db[mid] != dbid:
                    raise ValueError(f"med_id={mid} maps to conflicting DrugBank IDs")
                if dbid in db_to_med and db_to_med[dbid] != mid:
                    raise ValueError(f"DrugBank ID {dbid} maps to multiple med_ids")
                med_to_db[mid] = dbid
                db_to_med[dbid] = mid
                if name and mid not in med_to_name:
                    med_to_name[mid] = name

            mids_unique = sorted(set(mids))
            if pid in train_ids:
                train_visits += 1
                for mid in mids_unique:
                    train_visit_freq[mid] = train_visit_freq.get(mid, 0) + 1
                    train_patient_sets.setdefault(mid, set()).add(pid)
            elif pid in val_ids:
                val_visits += 1
            elif pid in test_ids:
                test_records.append((pid, hadm, mids_unique))
            else:
                raise ValueError(f"Patient index {pid} is absent from train/val/test split")

    if all_patients != (train_ids | val_ids | test_ids):
        missing = sorted((train_ids | val_ids | test_ids) - all_patients)[:20]
        extra = sorted(all_patients - (train_ids | val_ids | test_ids))[:20]
        raise ValueError(f"Split coverage mismatch: missing={missing}; unassigned={extra}")

    med_ids = sorted(med_to_db)
    if not med_ids or med_ids != list(range(max(med_ids) + 1)):
        raise ValueError("Medication IDs are not contiguous from 0; cannot safely align NPZ columns")
    n_med = len(med_ids)
    expected_y = np.zeros((len(test_records), n_med), dtype=np.uint8)
    expected_pid = np.empty(len(test_records), dtype=np.int64)
    expected_hadm = np.empty(len(test_records), dtype=np.int64)
    for i, (pid, hadm, mids) in enumerate(test_records):
        expected_pid[i], expected_hadm[i] = pid, hadm
        for mid in mids:
            if mid >= n_med:
                raise ValueError(f"Test label med_id={mid} exceeds vocabulary size {n_med}")
            expected_y[i, mid] = 1

    medication_meta = []
    for mid in range(n_med):
        medication_meta.append({
            "med_id": mid,
            "drugbank_id": med_to_db[mid],
            "medication_name": med_to_name.get(mid, "") or med_to_db[mid],
            "train_visit_frequency": int(train_visit_freq.get(mid, 0)),
            "train_patient_frequency": int(len(train_patient_sets.get(mid, set()))),
            "train_visit_prevalence": float(train_visit_freq.get(mid, 0) / train_visits) if train_visits else 0.0,
        })

    return {
        "medication_meta": medication_meta,
        "expected_y": expected_y,
        "expected_pid": expected_pid,
        "expected_hadm": expected_hadm,
        "train_visits": train_visits,
        "val_visits": val_visits,
        "test_visits": len(test_records),
        "n_patients": len(all_patients),
        "n_medications": n_med,
        "n_train_patients": len(train_ids),
        "n_val_patients": len(val_ids),
        "n_test_patients": len(test_ids),
    }


def validate_prediction_against_jsonl(d, reconstructed, label):
    for key, expected_key in (("pid", "expected_pid"), ("hadm_id", "expected_hadm"), ("y", "expected_y")):
        expected, actual = reconstructed[expected_key], d[key]
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            mismatch = None
            if actual.shape == expected.shape:
                ix = np.argwhere(actual != expected)
                mismatch = ix[0].tolist() if len(ix) else None
            raise ValueError(f"{label}: {key} does not match JSONL test sequence; first mismatch={mismatch}")


def validate_same_seed_cohort(reference, candidate, label):
    for key in ("y", "pid", "hadm_id"):
        if not np.array_equal(reference[key], candidate[key]):
            raise ValueError(f"{label}: {key} differs across seeds")
    if not math.isclose(reference["threshold"], candidate["threshold"], abs_tol=1e-12):
        raise ValueError(f"{label}: threshold differs across seeds")
    if not np.allclose(reference["fact_prob"], candidate["fact_prob"], rtol=0, atol=1e-7):
        raise ValueError(f"{label}: factual probabilities differ across seeds")


def _patient_macro_rate(num_mask: np.ndarray, den_mask: np.ndarray, patient_indices):
    """Macro-average within-patient rates; return rate, patient support, pair support, SD."""
    patient_rates = []
    total_den_pairs = 0
    for ix in patient_indices:
        den = int(np.count_nonzero(den_mask[ix]))
        if den == 0:
            continue
        num = int(np.count_nonzero(num_mask[ix] & den_mask[ix]))
        patient_rates.append(num / den)
        total_den_pairs += den
    if not patient_rates:
        return float("nan"), 0, 0, float("nan"), 0
    arr = np.asarray(patient_rates, dtype=np.float64)
    return (
        float(arr.mean()),
        int(arr.size),
        int(total_den_pairs),
        float(arr.std(ddof=1)) if arr.size > 1 else float("nan"),
        int(arr.size),
    )


def medication_metrics_one_seed(y, sparse_prob, factual_prob, threshold, pid):
    """Calculate patient-macro medication metrics for one seed."""
    y = np.asarray(y, dtype=bool)
    sparse_pred = np.asarray(sparse_prob) >= threshold
    factual_pred = np.asarray(factual_prob) >= threshold
    patient_codes = np.asarray(pid, dtype=np.int64)
    unique_pid, inverse = np.unique(patient_codes, return_inverse=True)
    # Precompute visit indices once; avoid repeatedly scanning the full cohort
    # for every medication / metric / patient.
    patient_indices = [np.flatnonzero(inverse == i) for i in range(len(unique_pid))]
    n_med = y.shape[1]
    rows = []

    for m in range(n_med):
        ym = y[:, m]
        fp = factual_pred[:, m]
        sp = sparse_pred[:, m]
        factual_tp = ym & fp
        factual_tn = (~ym) & (~fp)
        factual_fp = (~ym) & fp
        factual_correct = factual_tp | factual_tn

        cr = _patient_macro_rate(sp == ym, factual_correct, patient_indices)
        tp = _patient_macro_rate(sp, factual_tp, patient_indices)
        tn = _patient_macro_rate(~sp, factual_tn, patient_indices)
        fpc = _patient_macro_rate(~sp, factual_fp, patient_indices)

        rows.append({
            "n_test_positive_pairs": int(ym.sum()),
            "n_test_negative_pairs": int((~ym).sum()),
            "fact_tp_pairs": int(factual_tp.sum()),
            "fact_tn_pairs": int(factual_tn.sum()),
            "fact_fp_pairs": int(factual_fp.sum()),
            "fact_correct_pairs": int(factual_correct.sum()),
            "correct_retention": cr[0],
            "correct_support_patients": cr[1],
            "correct_support_pairs": cr[2],
            "correct_patient_rate_sd": cr[3],
            "tp_retention": tp[0],
            "tp_support_patients": tp[1],
            "tp_support_pairs": tp[2],
            "tp_patient_rate_sd": tp[3],
            "tn_retention": tn[0],
            "tn_support_patients": tn[1],
            "tn_support_pairs": tn[2],
            "fp_correction": fpc[0],
            "fp_support_patients": fpc[1],
            "fp_support_pairs": fpc[2],
            "fp_patient_rate_sd": fpc[3],
        })
    return rows

def mean_sd(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), 0
    return float(arr.mean()), (float(arr.std(ddof=1)) if arr.size > 1 else float("nan")), int(arr.size)


def describe_distribution(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n_medications": 0, "mean": None, "median": None, "q1": None, "q3": None,
                "iqr": None, "p10": None, "minimum": None, "maximum": None}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"n_medications": int(x.size), "mean": float(x.mean()), "median": float(med),
            "q1": float(q1), "q3": float(q3), "iqr": float(q3-q1),
            "p10": float(np.percentile(x, 10)), "minimum": float(x.min()), "maximum": float(x.max())}


def assign_frequency_tertiles_tie_preserving(medication_meta):
    """Partition sorted unique frequencies into 3 near-equal groups without splitting ties."""
    freq_counts: dict[int, int] = {}
    for item in medication_meta:
        f = int(item["train_visit_frequency"])
        freq_counts[f] = freq_counts.get(f, 0) + 1
    unique_freq = sorted(freq_counts)
    k, n = len(unique_freq), len(medication_meta)
    if k == 0:
        return {}, {"method": "no frequencies", "cut1": None, "cut2": None}
    if k == 1:
        return ({item["med_id"]: "Low" for item in medication_meta},
                {"method": "only one unique frequency; all assigned Low", "cut1": None, "cut2": None})

    counts = [freq_counts[x] for x in unique_freq]
    best = None
    if k >= 3:
        for i in range(1, k - 1):
            for j in range(i + 1, k):
                sizes = [sum(counts[:i]), sum(counts[i:j]), sum(counts[j:])]
                score = sum((v - n / 3.0) ** 2 for v in sizes)
                candidate = (score, i, j, sizes)
                if best is None or candidate < best:
                    best = candidate
        _, i, j, sizes = best
        low_set, med_set, high_set = set(unique_freq[:i]), set(unique_freq[i:j]), set(unique_freq[j:])
        labels = {}
        for item in medication_meta:
            f = int(item["train_visit_frequency"])
            labels[item["med_id"]] = "Low" if f in low_set else ("Medium" if f in med_set else "High")
        info = {
            "method": "tie-preserving contiguous tertiles; cut points chosen to minimize group-size imbalance",
            "low_max_frequency": max(low_set), "medium_min_frequency": min(med_set),
            "medium_max_frequency": max(med_set), "high_min_frequency": min(high_set),
            "group_sizes": {"Low": sizes[0], "Medium": sizes[1], "High": sizes[2]},
        }
        return labels, info

    # With exactly two unique frequencies, do not invent a third group.
    low_freq = unique_freq[0]
    labels = {item["med_id"]: ("Low" if int(item["train_visit_frequency"]) == low_freq else "High")
              for item in medication_meta}
    return labels, {"method": "only two unique frequencies; Medium group omitted", "group_sizes": {
        "Low": sum(1 for v in labels.values() if v == "Low"),
        "Medium": 0, "High": sum(1 for v in labels.values() if v == "High")}}


def spearman_correlation(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = int(len(x))
    if n < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan"), float("nan"), n
    try:
        from scipy.stats import spearmanr
        result = spearmanr(x, y)
        return float(result.statistic), float(result.pvalue), n
    except Exception:
        # Fallback: calculate Spearman rho from average ranks; p-value is NA
        # without SciPy, but the effect-size estimate remains available.
        def average_ranks(values):
            order = np.argsort(values, kind="mergesort")
            ranks = np.empty(len(values), dtype=np.float64)
            sorted_values = values[order]
            i = 0
            while i < len(values):
                j = i + 1
                while j < len(values) and sorted_values[j] == sorted_values[i]:
                    j += 1
                ranks[order[i:j]] = 0.5 * (i + 1 + j)
                i = j
            return ranks
        rx, ry = average_ranks(x), average_ranks(y)
        rho = float(np.corrcoef(rx, ry)[0, 1])
        return rho, float("nan"), n


def kruskal_by_frequency_group(per_med_rows):
    """Exploratory medication-level comparison across frequency strata."""
    arrays = []
    used = {}
    for group in GROUPS:
        vals = [r["tp_retention_mean"] for r in per_med_rows
                if r["frequency_group"] == group and np.isfinite(r["tp_retention_mean"])]
        used[group] = len(vals)
        if vals:
            arrays.append(np.asarray(vals, dtype=float))
    if len(arrays) < 2:
        return {"statistic": None, "p_value": None, "group_n": used}
    pooled = np.concatenate(arrays)
    if np.unique(pooled).size < 2:
        return {"statistic": 0.0, "p_value": 1.0, "group_n": used,
                "note": "All medication-level TP-retention values are tied."}
    try:
        from scipy.stats import kruskal
        stat, pval = kruskal(*arrays)
        if not np.isfinite(stat) or not np.isfinite(pval):
            return {"statistic": None, "p_value": None, "group_n": used}
        return {"statistic": float(stat), "p_value": float(pval), "group_n": used}
    except Exception:
        return {"statistic": None, "p_value": None, "group_n": used}


def json_safe(value):
    """Recursively convert NumPy scalars and non-finite floats for strict JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return x if math.isfinite(x) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value

def write_csv(path: Path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _configure_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("matplotlib is required to generate the publication figures; install it in the active Python environment") from exc
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })
    return plt


PALETTE = {"blue": "#2878A5", "orange": "#D88927", "green": "#26966F",
           "grey": "#60666C", "light": "#D8DEE3", "dark": "#20252A"}
GROUP_COLORS = {"Low": PALETTE["blue"], "Medium": PALETTE["orange"], "High": PALETTE["green"]}
GROUP_MARKERS = {"Low": "o", "Medium": "s", "High": "^"}


def _format_p(p):
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def _clean_axis(ax, y_label=None, show_y=True):
    ax.set_ylim(0.0, 1.02)
    ax.set_yticks(np.linspace(0, 1, 5))
    ax.grid(axis="y", color="#D9DEE2", linewidth=0.55, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if y_label:
        ax.set_ylabel(y_label)
    if not show_y:
        ax.tick_params(labelleft=False)


def _ranked_values(rows, metric):
    valid = [r for r in rows if np.isfinite(r[metric])]
    valid.sort(key=lambda r: (r[metric], r["med_id"]))
    return valid


def _plot_ranked_medications(ax, rows, metric, sd_metric, support_key, color,
                             min_support_patients, panel_label, title, ylabel,
                             show_summary=None, show_support_note=False):
    valid = _ranked_values(rows, metric)
    n_total = len(rows)
    x = np.arange(1, len(valid) + 1)
    y = np.asarray([r[metric] for r in valid], dtype=float)
    sd = np.asarray([r[sd_metric] for r in valid], dtype=float)
    support = np.asarray([r[support_key] for r in valid], dtype=int)
    supported = support >= min_support_patients

    if len(valid):
        ax.fill_between([0.5, max(1.5, len(valid) + 0.5)],
                        np.percentile(y, 25), np.percentile(y, 75),
                        color=color, alpha=0.075, linewidth=0, zorder=0)
        finite_sd = np.isfinite(sd)
        if finite_sd.any():
            ax.errorbar(x[finite_sd], y[finite_sd], yerr=sd[finite_sd], fmt="none", ecolor="#858D93",
                        elinewidth=0.55, capsize=1.2, alpha=0.65, zorder=1)
        ax.scatter(x[supported], y[supported], s=17, marker="o", color=color,
                   edgecolors="white", linewidths=0.35, zorder=3)
        if (~supported).any():
            ax.scatter(x[~supported], y[~supported], s=20, marker="o",
                       facecolors="white", edgecolors=color, linewidths=0.9, zorder=4)
        ax.axhline(float(np.median(y)), color=PALETTE["dark"],
                   linestyle=(0, (3, 2)), linewidth=0.8, alpha=0.75, zorder=2)
    ax.set_xlim(0.5, max(1.5, len(valid) + 0.5))
    ax.set_xlabel("Medication rank (sorted by rate)")
    ax.set_title(f"{panel_label} {title} (n={len(valid)}/{n_total})",
                 loc="left", pad=4, fontweight="semibold")
    _clean_axis(ax, ylabel)
    if show_summary and len(valid):
        ax.text(0.015, 0.045, show_summary, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=6.7, linespacing=1.3,
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "white",
                      "edgecolor": "#C8CDD1", "linewidth": 0.5, "alpha": 0.96})
    if show_support_note:
        ax.text(0.99, 0.035, f"Open: <{min_support_patients} support patients",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2,
                color=PALETTE["grey"])
    return valid


def _plot_frequency_scatter(ax, med_rows, min_support_patients, corr_all,
                            corr_supported, compact=False):
    rho, pval, n_all = corr_all
    rho_s, pval_s, n_s = corr_supported
    for group in GROUPS:
        subset = [r for r in med_rows if r["frequency_group"] == group
                  and np.isfinite(r["tp_retention_mean"])]
        if not subset:
            continue
        x = np.log1p(np.asarray([r["train_visit_frequency"] for r in subset], dtype=float))
        y = np.asarray([r["tp_retention_mean"] for r in subset], dtype=float)
        ysd = np.asarray([r["tp_retention_sd"] for r in subset], dtype=float)
        support = np.asarray([r["tp_support_patients"] for r in subset], dtype=int)
        ok = support >= min_support_patients
        marker, color = GROUP_MARKERS[group], GROUP_COLORS[group]
        if ok.any():
            finite_sd = ok & np.isfinite(ysd)
            if finite_sd.any():
                ax.errorbar(x[finite_sd], y[finite_sd], yerr=ysd[finite_sd], fmt="none", ecolor=color,
                            elinewidth=0.55, capsize=1.2, alpha=0.55, zorder=1)
            ax.scatter(x[ok], y[ok], s=13 if compact else 25, marker=marker,
                       color=color, edgecolors="white", linewidths=0.25, alpha=0.82,
                       zorder=3)
        if (~ok).any():
            ax.scatter(x[~ok], y[~ok], s=16 if compact else 29, marker=marker,
                       facecolors="white", edgecolors=color, linewidths=0.8, zorder=4)

    annotation = (f"Spearman: ρ={rho:.2f}, p={_format_p(pval)}, n={n_all}\n"
                  f"Support ≥{min_support_patients}: ρ={rho_s:.2f}, p={_format_p(pval_s)}, n={n_s}")
    ax.text(0.035, 0.035, annotation, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=6.5 if compact else 7.2,
            linespacing=1.35,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white",
                  "edgecolor": "#C8CDD1", "linewidth": 0.5, "alpha": 0.96})
    ax.set_xlabel("log(1 + training admissions)")
    _clean_axis(ax, "TP retention")


def make_publication_figures(out_dir: Path, dataset: str, med_rows, distribution,
                             corr_all, corr_supported, group_stats, min_support_patients, n_seeds):
    plt = _configure_matplotlib()
    uncertainty_note = ("Single run (seed 1203); no across-seed SD."
                        if n_seeds == 1 else f"Error bars show SD across {n_seeds} seeds.")
    st = distribution["correct_retention"]
    note = (f"Mean {st['mean']:.3f}   Median {st['median']:.3f}\n"
            f"IQR {st['iqr']:.3f}   P10 {st['p10']:.3f}   Min {st['minimum']:.3f}") if st["n_medications"] else "No estimable medication"

    # Main composite: three conceptual graphs. The second graph is represented
    # by adjacent (b1)/(b2) facets for TP retention and FP correction.
    fig = plt.figure(figsize=(7.25, 5.55), constrained_layout=False)
    gs = fig.add_gridspec(2, 3, height_ratios=[0.86, 1.14],
                          left=0.09, right=0.985, bottom=0.205, top=0.91,
                          wspace=0.38, hspace=0.48)
    ax_a = fig.add_subplot(gs[0, :])
    ax_tp = fig.add_subplot(gs[1, 0])
    ax_fp = fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[1, 2])
    fig.suptitle(f"Medication-wise predictive retention ({dataset.upper()})",
                 fontsize=10.0, fontweight="semibold", y=0.975)

    _plot_ranked_medications(ax_a, med_rows, "correct_retention_mean", "correct_retention_sd",
                             "correct_support_patients", PALETTE["blue"], min_support_patients,
                             "(a)", "Correct retention (TP+TN) across all medications",
                             "Correct retention", note, show_support_note=False)
    ax_a.set_xlabel("Medication rank (all medications, sorted by correct retention)")
    # Inset preserves the full 0-1 axis while making the high-retention range legible.
    valid_a = _ranked_values(med_rows, "correct_retention_mean")
    if len(valid_a) >= 8:
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        y_a = np.asarray([r["correct_retention_mean"] for r in valid_a], dtype=float)
        y_min = max(0.0, min(0.95, float(np.nanmin(y_a)) - 0.015))
        axins = inset_axes(ax_a, width="24%", height="70%", loc="lower right", borderpad=0.8)
        xx = np.arange(1, len(valid_a) + 1)
        ss = np.asarray([r["correct_retention_sd"] for r in valid_a])
        axins.plot(xx, y_a, "o", markersize=1.8, color=PALETTE["blue"])
        finite_sd = np.isfinite(ss)
        if finite_sd.any():
            axins.errorbar(xx[finite_sd], y_a[finite_sd], yerr=ss[finite_sd], fmt="none",
                           ecolor="#9AA1A7", elinewidth=0.35, capsize=0)
        axins.set_ylim(y_min, 1.005)
        axins.set_xlim(0, len(valid_a) + 1)
        axins.set_title("Zoomed view", fontsize=5.8, pad=2)
        axins.set_xticks([])
        axins.tick_params(axis="y", labelsize=5.5, length=2)
        axins.grid(axis="y", color="#D9DEE2", linewidth=0.4)
        axins.spines["top"].set_visible(False); axins.spines["right"].set_visible(False)

    _plot_ranked_medications(ax_tp, med_rows, "tp_retention_mean", "tp_retention_sd",
                             "tp_support_patients", PALETTE["blue"], min_support_patients,
                             "(b1)", "TP retention", "TP retention")
    ax_tp.set_xlabel("Medication rank")
    _plot_ranked_medications(ax_fp, med_rows, "fp_correction_mean", "fp_correction_sd",
                             "fp_support_patients", PALETTE["orange"], min_support_patients,
                             "(b2)", "FP correction", "FP correction")
    ax_fp.set_xlabel("Medication rank")
    _plot_frequency_scatter(ax_c, med_rows, min_support_patients, corr_all,
                            corr_supported, compact=True)
    ax_c.set_title("(c) Frequency vs TP retention", loc="left", pad=4, fontweight="semibold")
    ax_c.set_xlabel("log(1 + train visits)")

    from matplotlib.lines import Line2D
    group_n = {r["frequency_group"]: r["n_tp_retention_estimable"] for r in group_stats}
    legend_handles = [
        Line2D([0], [0], marker=GROUP_MARKERS[g], linestyle="none",
               markerfacecolor=GROUP_COLORS[g], markeredgecolor="white",
               markersize=5, label=f"{g} frequency (n={group_n.get(g, 0)})")
        for g in GROUPS if group_n.get(g, 0) > 0
    ]
    if legend_handles:
        fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles),
                   bbox_to_anchor=(0.5, 0.105), frameon=False, fontsize=6.7,
                   handletextpad=0.35, columnspacing=1.2)
    fig.text(0.5, 0.045,
             f"Each point represents one medication. Rates are macro-averaged over patients; {uncertainty_note} Open symbols: support < {min_support_patients} patients.",
             ha="center", va="center", fontsize=6.2, color=PALETTE["grey"])
    combined_png = out_dir / f"Figure2_RQ2_patient_level_{dataset}.png"
    combined_pdf = out_dir / f"Figure2_RQ2_patient_level_{dataset}.pdf"
    combined_svg = out_dir / f"Figure2_RQ2_patient_level_{dataset}.svg"
    fig.savefig(combined_png, dpi=600, bbox_inches="tight")
    fig.savefig(combined_pdf, bbox_inches="tight")
    fig.savefig(combined_svg, bbox_inches="tight")
    plt.close(fig)

    # Standalone panel (a), with full-scale axis and a zoomed inset.
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    _plot_ranked_medications(ax, med_rows, "correct_retention_mean", "correct_retention_sd",
                             "correct_support_patients", PALETTE["blue"], min_support_patients,
                             "(a)", "Correct retention (TP+TN) across all medications",
                             "Correct retention", note, show_support_note=False)
    ax.set_xlabel("Medication rank (all medications, sorted by correct retention)")
    valid_a = _ranked_values(med_rows, "correct_retention_mean")
    if len(valid_a) >= 8:
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        y_a = np.asarray([r["correct_retention_mean"] for r in valid_a], dtype=float)
        y_min = max(0.0, min(0.95, float(np.nanmin(y_a)) - 0.015))
        axins = inset_axes(ax, width="22%", height="70%", loc="lower right", borderpad=0.8)
        xx = np.arange(1, len(valid_a) + 1)
        ss = np.asarray([r["correct_retention_sd"] for r in valid_a])
        axins.plot(xx, y_a, "o", markersize=2.0, color=PALETTE["blue"])
        finite_sd = np.isfinite(ss)
        if finite_sd.any():
            axins.errorbar(xx[finite_sd], y_a[finite_sd], yerr=ss[finite_sd], fmt="none",
                           ecolor="#9AA1A7", elinewidth=0.4, capsize=0)
        axins.set_ylim(y_min, 1.005); axins.set_xlim(0, len(valid_a)+1)
        axins.set_title("Zoomed view", fontsize=6.0, pad=2)
        axins.set_xticks([])
        axins.tick_params(axis="y", labelsize=6, length=2)
        axins.grid(axis="y", color="#D9DEE2", linewidth=0.4)
        axins.spines["top"].set_visible(False); axins.spines["right"].set_visible(False)
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.20, top=0.90)
    fig.text(0.5, 0.035,
             f"Each point represents one medication; {uncertainty_note} Open symbols: support < {min_support_patients} patients.",
             ha="center", va="center", fontsize=7.0, color=PALETTE["grey"])
    a_png = out_dir / f"Figure2a_correct_retention_{dataset}.png"
    a_pdf = out_dir / f"Figure2a_correct_retention_{dataset}.pdf"
    fig.savefig(a_png, dpi=600, bbox_inches="tight"); fig.savefig(a_pdf, bbox_inches="tight"); plt.close(fig)

    # Standalone panel (b): two medication-wise metrics, never pooled into one rate.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    _plot_ranked_medications(axes[0], med_rows, "tp_retention_mean", "tp_retention_sd",
                             "tp_support_patients", PALETTE["blue"], min_support_patients,
                             "(b1)", "TP retention", "TP retention")
    _plot_ranked_medications(axes[1], med_rows, "fp_correction_mean", "fp_correction_sd",
                             "fp_support_patients", PALETTE["orange"], min_support_patients,
                             "(b2)", "FP correction", "FP correction")
    for a in axes:
        a.set_xlabel("Medication rank (sorted by rate)")
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.19, top=0.90, wspace=0.28)
    fig.text(0.5, 0.035,
             f"Each point represents one medication; {uncertainty_note} Open symbols: support < {min_support_patients} patients.",
             ha="center", va="center", fontsize=7.0, color=PALETTE["grey"])
    b_png = out_dir / f"Figure2b_tp_retention_fp_correction_{dataset}.png"
    b_pdf = out_dir / f"Figure2b_tp_retention_fp_correction_{dataset}.pdf"
    fig.savefig(b_png, dpi=600, bbox_inches="tight"); fig.savefig(b_pdf, bbox_inches="tight"); plt.close(fig)

    # Standalone panel (c).
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    _plot_frequency_scatter(ax, med_rows, min_support_patients, corr_all,
                            corr_supported, compact=False)
    ax.set_title("(c) Training medication frequency versus TP retention",
                 loc="left", pad=5, fontweight="semibold")
    ax.set_xlabel("log(1 + training admissions containing medication)")
    from matplotlib.lines import Line2D
    group_n = {r["frequency_group"]: r["n_tp_retention_estimable"] for r in group_stats}
    legend_handles = [
        Line2D([0], [0], marker=GROUP_MARKERS[g], linestyle="none",
               markerfacecolor=GROUP_COLORS[g], markeredgecolor="white",
               markersize=6, label=f"{g} frequency (n={group_n.get(g, 0)})")
        for g in GROUPS if group_n.get(g, 0) > 0
    ]
    if legend_handles:
        fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles),
                   bbox_to_anchor=(0.5, 0.075), frameon=False, fontsize=7.2)
    fig.subplots_adjust(bottom=0.25, top=0.89)
    fig.text(0.5, 0.025,
             f"Open symbols indicate fewer than {min_support_patients} supporting patients; {uncertainty_note}",
             ha="center", va="center", fontsize=7.0, color=PALETTE["grey"])
    c_png = out_dir / f"Figure2c_frequency_vs_tp_retention_{dataset}.png"
    c_pdf = out_dir / f"Figure2c_frequency_vs_tp_retention_{dataset}.pdf"
    fig.savefig(c_png, dpi=600, bbox_inches="tight"); fig.savefig(c_pdf, bbox_inches="tight"); plt.close(fig)

    return [combined_png, combined_pdf, combined_svg, a_png, a_pdf, b_png, b_pdf, c_png, c_pdf]

def run(args):
    if len(set(args.seeds)) != len(args.seeds) or 1203 not in args.seeds:
        raise ValueError("Use unique seeds including 1203; the paper uses 1203 only.")
    if args.min_support_patients < 1:
        raise ValueError("--min-support-patients must be >= 1")

    jsonl_path, split_path = resolve_input_paths(args)
    prediction_paths = build_prediction_paths(args)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("========== RQ2 PATIENT-LEVEL MEDICATION ANALYSIS ==========")
    print(f"dataset={args.dataset}; seeds={args.seeds}; min_support_patients={args.min_support_patients}")
    print(f"jsonl={jsonl_path}\nsplit={split_path}\nout_dir={out_dir}")
    reconstructed = scan_jsonl_and_reconstruct_test(jsonl_path, split_path)
    expected_meds = args.expected_medications or {"mimic3": 151, "mimic4": 148}[args.dataset]
    if reconstructed["n_medications"] != expected_meds:
        raise ValueError(f"Expected {expected_meds} medications, found {reconstructed['n_medications']}; check vocabulary alignment")
    print("[DATA] "
          f"train_visits={reconstructed['train_visits']}; val_visits={reconstructed['val_visits']}; "
          f"test_visits={reconstructed['test_visits']}; test_patients={reconstructed['n_test_patients']}; "
          f"medications={reconstructed['n_medications']}")

    predictions = {}
    reference = None
    for seed in args.seeds:
        d = load_prediction(prediction_paths[seed])
        validate_prediction_against_jsonl(d, reconstructed, f"seed={seed}")
        if reference is None:
            reference = d
        else:
            validate_same_seed_cohort(reference, d, f"seed={seed}")
        predictions[seed] = d
        print(f"[VALIDATED] seed={seed}; shape={d['y'].shape}; threshold={d['threshold']:.4f}")

    medication_meta = reconstructed["medication_meta"]
    group_map, group_info = assign_frequency_tertiles_tie_preserving(medication_meta)
    for item in medication_meta:
        item["frequency_group"] = group_map[item["med_id"]]

    per_seed_rows = []
    for seed in args.seeds:
        d = predictions[seed]
        metrics = medication_metrics_one_seed(d["y"], d["prob"], d["fact_prob"], d["threshold"], d["pid"])
        for meta, metric in zip(medication_meta, metrics):
            per_seed_rows.append({"seed": seed, **meta, **metric})
        print(f"[METRICS] completed patient-macro metrics for seed={seed}")

    # Summarize each medication over the requested seeds (one by default).
    per_med_rows = []
    metric_names = ("correct_retention", "tp_retention", "tn_retention", "fp_correction")
    support_names = (
        "correct_support_patients", "correct_support_pairs", "tp_support_patients", "tp_support_pairs",
        "tn_support_patients", "tn_support_pairs", "fp_support_patients", "fp_support_pairs",
        "n_test_positive_pairs", "n_test_negative_pairs", "fact_tp_pairs", "fact_tn_pairs", "fact_fp_pairs",
    )
    for mid, meta in enumerate(medication_meta):
        rows = [r for r in per_seed_rows if r["med_id"] == mid]
        base = dict(meta)
        for key in support_names:
            vals = {int(r[key]) for r in rows}
            if len(vals) != 1:
                raise ValueError(f"med_id={mid}: {key} varies across seeds: {vals}")
            base[key] = vals.pop()
        for metric in metric_names:
            mu, sd, n = mean_sd([r[metric] for r in rows])
            base[f"{metric}_mean"] = mu
            base[f"{metric}_sd"] = sd
            base[f"{metric}_n_seeds"] = n
        for r in rows:
            for metric in metric_names:
                base[f"seed{r['seed']}_{metric}"] = r[metric]
        per_med_rows.append(base)

    distribution = {metric: describe_distribution([r[f"{metric}_mean"] for r in per_med_rows])
                    for metric in metric_names}

    # Frequency-group summaries are descriptive; all computable medication-level TP rates are retained.
    group_rows = []
    for group in GROUPS:
        members = [r for r in per_med_rows if r["frequency_group"] == group]
        eligible = [r for r in members if np.isfinite(r["tp_retention_mean"])]
        stats = describe_distribution([r["tp_retention_mean"] for r in eligible])
        frequencies = [r["train_visit_frequency"] for r in members]
        group_rows.append({
            "frequency_group": group,
            "n_medications": len(members),
            "n_tp_retention_estimable": len(eligible),
            "n_tp_support_below_display_threshold": sum(r["tp_support_patients"] < args.min_support_patients for r in eligible),
            "train_visit_frequency_min": min(frequencies) if frequencies else None,
            "train_visit_frequency_max": max(frequencies) if frequencies else None,
            "train_visit_frequency_median": float(np.median(frequencies)) if frequencies else None,
            "tp_retention_mean_across_medications": stats["mean"],
            "tp_retention_median_across_medications": stats["median"],
            "tp_retention_iqr_across_medications": stats["iqr"],
            "tp_retention_p10_across_medications": stats["p10"],
            "tp_retention_min_across_medications": stats["minimum"],
        })

    tp_eligible = [r for r in per_med_rows if np.isfinite(r["tp_retention_mean"])]
    rho_all = spearman_correlation([r["train_visit_frequency"] for r in tp_eligible],
                                   [r["tp_retention_mean"] for r in tp_eligible])
    tp_supported = [r for r in tp_eligible if r["tp_support_patients"] >= args.min_support_patients]
    rho_supported = spearman_correlation([r["train_visit_frequency"] for r in tp_supported],
                                         [r["tp_retention_mean"] for r in tp_supported])
    kw = kruskal_by_frequency_group(per_med_rows)

    # CSVs: per seed, medication-level summary, distribution and frequency groups.
    write_csv(out_dir / "medication_metrics_per_seed_patient_macro.csv", per_seed_rows)
    write_csv(out_dir / "medication_metrics_summary_patient_macro.csv", per_med_rows)
    write_csv(out_dir / "medication_retention_distribution_patient_macro.csv",
              [{"metric": k, **v} for k, v in distribution.items()])
    write_csv(out_dir / "medication_frequency_group_patient_macro.csv", group_rows)

    summary = {
        "dataset": args.dataset,
        "seeds": args.seeds,
        "threshold": reference["threshold"],
        "test_visits": reconstructed["test_visits"],
        "test_patients": reconstructed["n_test_patients"],
        "train_visits": reconstructed["train_visits"],
        "train_patients": reconstructed["n_train_patients"],
        "validation_visits": reconstructed["val_visits"],
        "medications": reconstructed["n_medications"],
        "statistical_unit": "For each seed and medication, calculate each metric within each test patient across that patient's admissions, then macro-average across patients with a non-zero denominator; summarize medication-level estimates across the requested seeds using mean and sample SD (SD undefined for one seed).",
        "definitions": {
            "correct_retention": "Within each patient: factual-correct predictions retained as correct / factual-correct predictions; then macro-average across patients with >=1 factual-correct pair.",
            "tp_retention": "Within each patient: factual TP predictions remaining positive / factual TP predictions; then macro-average across patients with >=1 factual TP pair.",
            "fp_correction": "Within each patient: factual FP predictions changed to negative / factual FP predictions; then macro-average across patients with >=1 factual FP pair.",
            "tn_retention": "Within each patient: factual TN predictions remaining negative / factual TN predictions; then macro-average across patients with >=1 factual TN pair.",
            "training_frequency_x_axis": "Number of training admissions containing the medication; plotted as log(1 + count). Distinct training-patient count is also saved as a supplementary column.",
            "seed_aggregation": "For each medication, mean and sample SD across the requested seed-specific patient-macro estimates; SD is undefined for a single seed.",
            "support": "Support is reported both as number of patients with a non-zero denominator and number of admission-medication pairs in those patients. No medication is set to zero when its metric is not estimable.",
            "low_support_visualization": f"Medication points with fewer than {args.min_support_patients} supporting patients are hollow; they remain in descriptive statistics and the all-medication Spearman analysis.",
        },
        "frequency_grouping": group_info,
        "minimum_support_patients_for_filled_marker": args.min_support_patients,
        "distribution_across_medication_level_means": distribution,
        "frequency_groups": group_rows,
        "spearman_train_visit_frequency_vs_tp_retention_all_estimable": {
            "rho": rho_all[0] if np.isfinite(rho_all[0]) else None,
            "p_value": rho_all[1] if np.isfinite(rho_all[1]) else None,
            "n_medications": rho_all[2],
        },
        "spearman_train_visit_frequency_vs_tp_retention_support_filtered_sensitivity": {
            "minimum_support_patients": args.min_support_patients,
            "rho": rho_supported[0] if np.isfinite(rho_supported[0]) else None,
            "p_value": rho_supported[1] if np.isfinite(rho_supported[1]) else None,
            "n_medications": rho_supported[2],
        },
        "kruskal_wallis_frequency_group_tp_retention_exploratory": kw,
        "input_files": {
            "jsonl": str(jsonl_path), "split": str(split_path),
            "predictions": {str(k): str(v) for k, v in prediction_paths.items()},
        },
    }
    (out_dir / "medication_retention_summary_patient_macro.json").write_text(
        json.dumps(json_safe(summary), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    figures = make_publication_figures(out_dir, args.dataset, per_med_rows, distribution,
                                       rho_all, rho_supported, group_rows, args.min_support_patients, len(args.seeds))

    print("\n========== PATIENT-MACRO MEDICATION SUMMARY ==========")
    for metric, stats in distribution.items():
        print(f"{metric:20s} n={stats['n_medications']:3d} mean={stats['mean']} median={stats['median']} IQR={stats['iqr']} P10={stats['p10']} min={stats['minimum']}")
    print(f"[SPEARMAN all] rho={rho_all[0]} p={rho_all[1]} n={rho_all[2]}")
    print(f"[SPEARMAN support>={args.min_support_patients}] rho={rho_supported[0]} p={rho_supported[1]} n={rho_supported[2]}")
    print("\n[OUTPUT FILES]")
    for name in [
        "medication_metrics_per_seed_patient_macro.csv",
        "medication_metrics_summary_patient_macro.csv",
        "medication_retention_distribution_patient_macro.csv",
        "medication_frequency_group_patient_macro.csv",
        "medication_retention_summary_patient_macro.json",
    ]:
        print(out_dir / name)
    for path in figures:
        print(path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("mimic3", "mimic4"), required=True)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--jsonl", type=Path, default=None)
    p.add_argument("--split", type=Path, default=None)
    p.add_argument("--new-seed-root", type=Path, default=None)
    p.add_argument("--seed1203-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    p.add_argument("--expected-medications", type=int, default=None)
    p.add_argument("--min-support-patients", type=int, default=10,
                   help="Support threshold for hollow versus filled markers only; does not exclude medications.")
    # Backward-compatible aliases for the previous launcher. Their new meaning
    # is explicitly patient-support based, not admission-pair based.
    p.add_argument("--min-fact-tp-support", dest="min_support_patients", type=int,
                   help=argparse.SUPPRESS)
    p.add_argument("--min-fact-fp-support", dest="min_support_patients", type=int,
                   help=argparse.SUPPRESS)
    args = p.parse_args()
    args.data_root = args.data_root or PROJECT_ROOT / "data" / args.dataset
    args.seed1203_dir = args.seed1203_dir or PROJECT_ROOT / "outputs" / args.dataset / "counterfactual_s1203"
    args.out_dir = args.out_dir or PROJECT_ROOT / "outputs" / args.dataset / "medication_retention"
    return args


def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
