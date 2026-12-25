#!/usr/bin/env python3
"""Recompute patient-macro metrics for one selector-comparison run.

This script summarizes a single selector-comparison run (seed 1203).
It evaluates Attention-top-k and BCE+L0 once, and averages the metrics from
N independent Random-top-k prediction files within this run. It does NOT
aggregate across seeds.

Expected files in --seed-dir:
  test_attention_topk_pred.npz
  test_bce_l0_budget_matched_pred.npz
  test_random_rep01_pred.npz ... test_random_repNN_pred.npz

Required NPZ fields:
  y, prob, factual_prob (or fact_prob), pid, hadm_id, threshold
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ATT_FILE = "test_attention_topk_pred.npz"
BCE_FILE = "test_bce_l0_budget_matched_pred.npz"
RANDOM_PATTERN = "test_random_rep{rep:02d}_pred.npz"


def _first_existing_key(npz, candidates, path, logical_name):
    for key in candidates:
        if key in npz.files:
            return key
    raise KeyError(
        f"{path}: missing {logical_name}; expected one of {list(candidates)}, "
        f"available keys={list(npz.files)}"
    )


def load_npz(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as z:
        factual_key = _first_existing_key(
            z, ("factual_prob", "fact_prob"), path, "factual probabilities"
        )
        required = ("y", "prob", "pid", "hadm_id", "threshold")
        missing = [k for k in required if k not in z.files]
        if missing:
            raise KeyError(f"{path}: missing NPZ keys {missing}")
        d = {k: z[k] for k in required}
        d["factual_prob"] = z[factual_key]

    d["path"] = str(path.resolve())
    d["y"] = np.asarray(d["y"])
    d["prob"] = np.asarray(d["prob"], dtype=np.float64)
    d["factual_prob"] = np.asarray(d["factual_prob"], dtype=np.float64)
    d["pid"] = np.asarray(d["pid"])
    d["hadm_id"] = np.asarray(d["hadm_id"])
    d["threshold"] = float(np.asarray(d["threshold"]).reshape(-1)[0])

    if d["y"].ndim != 2:
        raise ValueError(f"{path}: y must be a 2D [visits, medications] array")
    if d["prob"].shape != d["y"].shape:
        raise ValueError(f"{path}: prob shape {d['prob'].shape} != y shape {d['y'].shape}")
    if d["factual_prob"].shape != d["y"].shape:
        raise ValueError(
            f"{path}: factual_prob shape {d['factual_prob'].shape} != y shape {d['y'].shape}"
        )
    n_visits = d["y"].shape[0]
    if d["pid"].shape != (n_visits,) or d["hadm_id"].shape != (n_visits,):
        raise ValueError(f"{path}: pid/hadm_id must each have shape ({n_visits},)")
    if not np.isfinite(d["prob"]).all() or not np.isfinite(d["factual_prob"]).all():
        raise ValueError(f"{path}: probability arrays contain NaN or Inf")
    if not (0.0 <= d["threshold"] <= 1.0):
        raise ValueError(f"{path}: invalid threshold {d['threshold']}")
    return d


def check_same(ref, d, label):
    for key in ("y", "pid", "hadm_id"):
        if not np.array_equal(ref[key], d[key]):
            raise ValueError(
                f"{label}: {key} differs from reference; test split/order mismatch"
            )
    if not np.isclose(ref["threshold"], d["threshold"], atol=1e-12, rtol=0):
        raise ValueError(f"{label}: threshold differs from reference")
    if not np.allclose(ref["factual_prob"], d["factual_prob"], atol=1e-7, rtol=0):
        raise ValueError(f"{label}: factual probabilities differ from reference")


def patient_macro_mean(per_visit_values, pid):
    per_patient = []
    for patient in np.unique(pid):
        per_patient.append(float(np.mean(per_visit_values[pid == patient])))
    return float(np.mean(per_patient))


def safe_rate(numerator, denominator):
    """Return a transition rate; NaN means the factual stratum is empty."""
    denominator = int(np.asarray(denominator).sum())
    numerator = int(np.asarray(numerator).sum())
    return float(numerator / denominator) if denominator > 0 else float("nan")


def compute_transition_metrics(d, selected_probabilities=None):
    """Measure changes relative to the factual full-graph decisions.

    Each transition uses its own factual-stratum denominator:
      TP->FN / factual TP; TN->FP / factual TN;
      FP->TN / factual FP; FN->TP / factual FN.
    Correct retention is the fraction of all factual-correct pairs (TP+TN)
    that remain correct after selection. FP correction is FP->TN / factual FP.
    """
    y = np.asarray(d["y"]) > 0.5
    factual_pred = np.asarray(d["factual_prob"], dtype=np.float64) >= d["threshold"]
    selected_prob = (
        d["prob"] if selected_probabilities is None
        else np.asarray(selected_probabilities, dtype=np.float64)
    )
    if selected_prob.shape != y.shape:
        raise ValueError(
            f"selected probability shape {selected_prob.shape} does not match labels {y.shape}"
        )
    selected_pred = selected_prob >= d["threshold"]

    factual_tp = y & factual_pred
    factual_tn = (~y) & (~factual_pred)
    factual_fp = (~y) & factual_pred
    factual_fn = y & (~factual_pred)

    tp_to_fn = factual_tp & (~selected_pred)
    tn_to_fp = factual_tn & selected_pred
    fp_to_tn = factual_fp & (~selected_pred)
    fn_to_tp = factual_fn & selected_pred
    factual_correct = factual_tp | factual_tn
    retained_correct = (factual_tp & selected_pred) | (factual_tn & (~selected_pred))
    factual_wrong = factual_fp | factual_fn
    corrected_wrong = fp_to_tn | fn_to_tp

    return {
        "tp_to_fn_rate": safe_rate(tp_to_fn, factual_tp),
        "tn_to_fp_rate": safe_rate(tn_to_fp, factual_tn),
        "fp_correction": safe_rate(fp_to_tn, factual_fp),
        "fn_to_tp_rate": safe_rate(fn_to_tp, factual_fn),
        "correct_retention": safe_rate(retained_correct, factual_correct),
        "wrong_to_correct_rate": safe_rate(corrected_wrong, factual_wrong),
        "factual_tp_count": int(factual_tp.sum()),
        "factual_tn_count": int(factual_tn.sum()),
        "factual_fp_count": int(factual_fp.sum()),
        "factual_fn_count": int(factual_fn.sum()),
        "fp_corrected_count": int(fp_to_tn.sum()),
        "fn_corrected_count": int(fn_to_tp.sum()),
    }


def compute_metrics(d, probabilities=None):
    y = np.asarray(d["y"]) > 0.5
    p = d["prob"] if probabilities is None else np.asarray(probabilities, dtype=np.float64)
    if p.shape != y.shape:
        raise ValueError(f"probability shape {p.shape} does not match labels {y.shape}")

    pred = p >= d["threshold"]
    tp = np.logical_and(y, pred).sum(axis=1).astype(np.float64)
    fp = np.logical_and(~y, pred).sum(axis=1).astype(np.float64)
    fn = np.logical_and(y, ~pred).sum(axis=1).astype(np.float64)

    union = np.logical_or(y, pred).sum(axis=1).astype(np.float64)
    visit_jaccard = np.divide(
        tp, union, out=np.ones_like(tp), where=union != 0
    )
    visit_f1 = np.divide(
        2.0 * tp,
        2.0 * tp + fp + fn,
        out=np.zeros_like(tp),
        where=(2.0 * tp + fp + fn) != 0,
    )

    patient_ap = []
    patients_without_positive = 0
    for patient in np.unique(d["pid"]):
        mask = d["pid"] == patient
        y_patient = y[mask].reshape(-1).astype(np.uint8)
        p_patient = p[mask].reshape(-1)
        if y_patient.sum() == 0:
            patients_without_positive += 1
            continue
        patient_ap.append(float(average_precision_score(y_patient, p_patient)))

    return {
        "jaccard": patient_macro_mean(visit_jaccard, d["pid"]),
        "f1": patient_macro_mean(visit_f1, d["pid"]),
        "prauc": float(np.mean(patient_ap)) if patient_ap else float("nan"),
        "visit_f1": float(np.mean(visit_f1)),
        "micro_auprc": float(
            average_precision_score(y.reshape(-1).astype(np.uint8), p.reshape(-1))
        ),
        "avg_predicted_drugs_per_visit": float(np.mean(pred.sum(axis=1))),
        **compute_transition_metrics(d, p),
        "patients_excluded_no_positive": int(patients_without_positive),
        "visits": int(y.shape[0]),
        "patients": int(len(np.unique(d["pid"]))),
        "medications": int(y.shape[1]),
        "threshold": float(d["threshold"]),
    }


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Recompute selector-comparison patient-macro metrics for one run (default seed 1203)."
    )
    parser.add_argument("--dataset", choices=("mimic3", "mimic4"), default="mimic3")
    parser.add_argument(
        "--seed-dir", type=Path, default=None,
        help="Directory containing the single-run comparison prediction NPZ files."
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--random-repeats", type=int, default=10,
        help="Number of Random-top-k replicate files to average (default: 10)."
    )
    parser.add_argument(
        "--seed", type=int, default=1203,
        help="Run identifier for the output metadata only (default: 1203)."
    )
    args = parser.parse_args()

    if args.random_repeats < 1:
        parser.error("--random-repeats must be >= 1")

    seed_dir = (args.seed_dir or (PROJECT_ROOT / "outputs" / args.dataset /
                                f"selector_comparison_s{args.seed}")).expanduser().resolve()
    out_dir = (args.out_dir or (PROJECT_ROOT / "outputs" / args.dataset /
                               f"selector_metrics_s{args.seed}")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "Attention-top-k": seed_dir / ATT_FILE,
        "BCE+L0 (budget matched)": seed_dir / BCE_FILE,
        "Random-top-k": [
            seed_dir / RANDOM_PATTERN.format(rep=i)
            for i in range(1, args.random_repeats + 1)
        ],
    }

    missing = [p for method, value in paths.items()
               for p in (value if isinstance(value, list) else [value])
               if not p.is_file()]
    if missing:
        print("[ERROR] Missing prediction files; no metrics were calculated:")
        for path in missing:
            print(f"  {path}")
        raise SystemExit(2)

    print(f"[INPUT] single run={args.seed}; directory={seed_dir}")
    loaded = {}
    ref = None

    for method in ("Attention-top-k", "BCE+L0 (budget matched)"):
        d = load_npz(paths[method])
        if ref is None:
            ref = d
        else:
            check_same(ref, d, method)
        loaded[method] = d

    random_data = []
    for rep, path in enumerate(paths["Random-top-k"], start=1):
        d = load_npz(path)
        if ref is None:
            ref = d
        else:
            check_same(ref, d, f"Random-top-k replicate {rep}")
        random_data.append(d)

    # Factual reference is stored with the comparison predictions and is
    # evaluated once, using exactly the same test labels and threshold.
    factual_metrics = compute_metrics(ref, probabilities=ref["factual_prob"])

    result_rows = [{"method": "Factual full graph", **factual_metrics}]
    replicate_rows = []
    method_results = {"Factual full graph": factual_metrics}

    for method in ("Attention-top-k", "BCE+L0 (budget matched)"):
        m = compute_metrics(loaded[method])
        method_results[method] = m
        result_rows.append({"method": method, **m, "prediction_file": loaded[method]["path"]})

    random_metrics = [compute_metrics(d) for d in random_data]
    metric_keys = (
        "jaccard", "f1", "prauc", "visit_f1", "micro_auprc",
        "avg_predicted_drugs_per_visit", "tp_to_fn_rate", "tn_to_fp_rate",
        "fp_correction", "fn_to_tp_rate", "correct_retention",
        "wrong_to_correct_rate",
    )
    random_mean = {
        key: float(np.mean([m[key] for m in random_metrics]))
        for key in metric_keys
    }
    random_sd = {
        key: float(np.std([m[key] for m in random_metrics], ddof=1))
        if len(random_metrics) > 1 else float("nan")
        for key in metric_keys
    }
    # Transition denominators are fixed because every replicate is checked
    # against the same labels and factual probabilities. Preserve these counts
    # alongside the arithmetic mean of replicate-level rates.
    transition_count_keys = (
        "factual_tp_count", "factual_tn_count", "factual_fp_count",
        "factual_fn_count",
    )
    random_result = {
        **random_mean,
        **{f"{key}_within_run_sd": value for key, value in random_sd.items()},
        **{key: random_metrics[0][key] for key in transition_count_keys},
        "fp_corrected_count_mean": float(np.mean([m["fp_corrected_count"] for m in random_metrics])),
        "fn_corrected_count_mean": float(np.mean([m["fn_corrected_count"] for m in random_metrics])),
        "random_repeats": len(random_metrics),
        "visits": factual_metrics["visits"],
        "patients": factual_metrics["patients"],
        "medications": factual_metrics["medications"],
        "threshold": factual_metrics["threshold"],
    }
    method_results["Random-top-k"] = random_result
    result_rows.append({"method": "Random-top-k", **random_result})

    for rep, (d, m) in enumerate(zip(random_data, random_metrics), start=1):
        replicate_rows.append({
            "run": args.seed,
            "replicate": rep,
            **m,
            "prediction_file": d["path"],
        })

    # Main CSV contains one point estimate per method; Random-top-k is the
    # arithmetic mean of its independent draws within this single run.
    write_csv(out_dir / "selector_patient_metrics_single_run.csv", result_rows)
    write_csv(out_dir / "selector_patient_metrics_random_replicates.csv", replicate_rows)

    latex_labels = {
        "Factual full graph": "Factual full graph",
        "Attention-top-k": r"Attention-top-$k$",
        "Random-top-k": r"Random-top-$k$",
        "BCE+L0 (budget matched)": "BCE+L0 (budget matched)",
    }
    latex_rows = []
    for method in (
        "Factual full graph", "Attention-top-k", "Random-top-k",
        "BCE+L0 (budget matched)",
    ):
        m = method_results[method]
        latex_rows.append(
            f"{latex_labels[method]} & {m['jaccard']:.4f} & "
            f"{m['f1']:.4f} & {m['prauc']:.4f} " + r"\\"
        )
    (out_dir / "selector_patient_metrics_latex_rows.tex").write_text(
        "\n".join(latex_rows) + "\n", encoding="utf-8"
    )

    transition_latex_order = (
        "Factual full graph", "Attention-top-k", "Random-top-k",
        "BCE+L0 (budget matched)",
    )
    transition_latex_labels = {
        "Factual full graph": "Factual full graph",
        "Attention-top-k": r"Attention-top-$k$",
        "Random-top-k": r"Random-top-$k$",
        "BCE+L0 (budget matched)": "BCE+L0 (budget matched)",
    }
    transition_latex_rows = []
    for method in transition_latex_order:
        m = method_results[method]
        transition_latex_rows.append(
            f"{transition_latex_labels[method]} & {m['correct_retention']:.4f} & "
            f"{m['fp_correction']:.4f} " + r"\\"
        )
    (out_dir / "selector_transition_latex_rows.tex").write_text(
        "\n".join(transition_latex_rows) + "\n", encoding="utf-8"
    )

    transition_summary_row = {
        "method": "Random-top-k",
        "random_repeats": len(random_metrics),
        "correct_retention_mean": random_result["correct_retention"],
        "correct_retention_within_run_sd": random_result["correct_retention_within_run_sd"],
        "fp_correction_mean": random_result["fp_correction"],
        "fp_correction_within_run_sd": random_result["fp_correction_within_run_sd"],
        "factual_fp_count": random_result["factual_fp_count"],
        "fp_corrected_count_mean": random_result["fp_corrected_count_mean"],
        "threshold": random_result["threshold"],
    }
    write_csv(out_dir / "selector_random_transition_summary.csv", [transition_summary_row])

    summary = {
        "run": args.seed,
        "aggregation": {
            "cross_run_aggregation": "none; exactly one run is evaluated",
            "random_top_k": f"arithmetic mean of {len(random_metrics)} independent within-run draws; transition rates are calculated per draw against the shared factual predictions, then averaged",
            "fp_correction": "among factual false positives, the proportion changed to negative by the selected graph; averaged over random draws for Random-top-k",
            "correct_retention": "among all factual-correct medication pairs (TP+TN), the proportion remaining correct after selection",
            "jaccard": "visit-level Jaccard averaged within each patient, then macro-averaged across patients",
            "f1": "visit-level F1 at the stored threshold averaged within each patient, then macro-averaged across patients",
            "prauc": "average precision over flattened admission-medication pairs per patient, then macro-averaged across patients with at least one positive label",
        },
        "test": {
            "visits": factual_metrics["visits"],
            "patients": factual_metrics["patients"],
            "medications": factual_metrics["medications"],
            "threshold": factual_metrics["threshold"],
            "patients_excluded_from_prauc_no_positive": factual_metrics["patients_excluded_no_positive"],
        },
        "methods": method_results,
        "inputs": {
            "attention": loaded["Attention-top-k"]["path"],
            "bce_l0": loaded["BCE+L0 (budget matched)"]["path"],
            "random": [d["path"] for d in random_data],
        },
    }
    (out_dir / "selector_patient_metrics_single_run.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )

    print("\n========== SINGLE-RUN PATIENT-MACRO RESULTS ==========")
    print(
        f"Test: visits={factual_metrics['visits']}, "
        f"patients={factual_metrics['patients']}, "
        f"medications={factual_metrics['medications']}, "
        f"threshold={factual_metrics['threshold']:.6f}"
    )
    for method in (
        "Factual full graph", "Attention-top-k", "Random-top-k",
        "BCE+L0 (budget matched)",
    ):
        m = method_results[method]
        print(
            f"{method}: JA={m['jaccard']:.6f}, "
            f"F1={m['f1']:.6f}, PRAUC={m['prauc']:.6f}, "
            f"CorrectRetention={m['correct_retention']:.6f}, "
            f"FPCorrection={m['fp_correction']:.6f}"
        )
    print(
        "\n[RANDOM TRANSITIONS] "
        f"Correct retention={random_result['correct_retention']:.6f} "
        f"(within-run SD={random_result['correct_retention_within_run_sd']:.6f}); "
        f"FP correction={random_result['fp_correction']:.6f} "
        f"(within-run SD={random_result['fp_correction_within_run_sd']:.6f})"
    )
    print(f"\n[SAVED] {out_dir}")


if __name__ == "__main__":
    main()
