#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Render publication-layout CF-EviMed Figure 3 (a/b/c), seed 1203.

Panel A: all 14 TP medications in representative visit 186076.
Panel B: selected-evidence overlap across all 2,217 eligible visits (K=5 for
         2,216 visits and K=4 for one visit).
Panel C: strict Top-5 perturbation distributions, excluding the one visit
         with only five valid evidence nodes (K=4 was used there).

This is plotting-only. It does not load a model or alter experiment results.
Panel A uses flat-color cells (no image interpolation or overlaid minor grid).
Redundant panel annotations (Visit ID and sample-size n) are omitted.
Run from the project root:
    python evaluation/medication_specificity/plot.py
"""

from __future__ import annotations

import json
import argparse
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MultipleLocator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULT_DIR = PROJECT_ROOT / "outputs" / "mimic3" / "medication_specificity"

SEED = 1203
EXPECTED_HADM_ID = 186076
EXPECTED_PID = 6268
EXPECTED_MEDICATIONS = 14
EXPECTED_VALID_NODES = 27
THRESHOLD = 0.35

# Sizes refer to the 17.8 cm final journal print width.
FIG_WIDTH_CM = 17.8
FIG_HEIGHT_CM = 10.7
FONT_SIZE = 8.5
DENSE_FONT_SIZE = 7.0
PANEL_SIZE = 10.0

# Muted blue / ochre / grey, coordinated with the Figure 2 palette.
# The heatmap uses the same blue family as Own and the highlighted bars.
COLOR_OWN = "#386F94"
COLOR_OTHER = "#C28B50"
COLOR_RANDOM = "#A6ADB4"
COLOR_BAR = COLOR_OWN
COLOR_BAR_OTHER = "#C5CBD1"
COLOR_TEXT = "#24272B"
COLOR_GRID = "#E5E7EB"
COLOR_SPINE = "#A0A5AB"

OUTPUT_STEM = "medication_specificity"


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.titleweight": "semibold",
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "axes.linewidth": 0.7,
        "axes.edgecolor": COLOR_SPINE,
        "axes.labelcolor": COLOR_TEXT,
        "xtick.color": COLOR_TEXT,
        "ytick.color": COLOR_TEXT,
        "text.color": COLOR_TEXT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "dejavusans",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def style_axis(ax, grid_axis):
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set_color(COLOR_SPINE)
        ax.spines[name].set_linewidth(0.7)
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE,
                   length=2.6, width=0.65, pad=3, colors=COLOR_TEXT)
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.grid(axis=grid_axis, color=COLOR_GRID, linewidth=0.6)


def require_columns(df, required, name):
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def load_inputs(result_dir):
    ATTENTION_FILE = result_dir / "attention.csv"
    SELECTED_CASE_FILE = result_dir / "attention_case.json"
    TARGET_RESULTS_FILE = result_dir / "interventions.csv"
    ORIGINAL_SUMMARY_FILE = result_dir / "intervention_summary.csv"
    ORIGINAL_CONTRASTS_FILE = result_dir / "paired_contrasts.csv"
    RUN_SUMMARY_FILE = result_dir / "run_summary.json"
    metadata_file = result_dir / "attention_metadata.json"

    paths = [
        ATTENTION_FILE, SELECTED_CASE_FILE, TARGET_RESULTS_FILE,
        ORIGINAL_SUMMARY_FILE, ORIGINAL_CONTRASTS_FILE, RUN_SUMMARY_FILE, metadata_file,
    ]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required Figure 3 input(s):\n" + "\n".join(missing)
        )

    attention = pd.read_csv(ATTENTION_FILE, encoding="utf-8-sig")
    targets = pd.read_csv(TARGET_RESULTS_FILE, encoding="utf-8-sig")
    summary = pd.read_csv(ORIGINAL_SUMMARY_FILE, encoding="utf-8-sig")
    contrasts = pd.read_csv(ORIGINAL_CONTRASTS_FILE, encoding="utf-8-sig")
    selected_case = json.loads(SELECTED_CASE_FILE.read_text(encoding="utf-8"))
    run_summary = json.loads(RUN_SUMMARY_FILE.read_text(encoding="utf-8"))
    attention_metadata = json.loads(metadata_file.read_text(encoding="utf-8"))

    for key in ("checkpoint_sha256", "factual_checkpoint_sha256", "seed", "checkpoint_epoch"):
        if attention_metadata.get(key) is None or attention_metadata[key] != run_summary.get(key):
            raise ValueError(f"Attention and intervention outputs come from different runs: {key}")
    require_columns(
        attention,
        {"hadm_id", "pid", "node_index", "evidence_unit", "med_id",
         "medication", "mean_head_attention", "is_topk_for_medication"},
        ATTENTION_FILE.name,
    )
    require_columns(
        targets,
        {"hadm_id", "pid", "target_med_id", "target_medication",
         "other_med_id", "other_medication", "baseline_probability", "k",
         "delta_own_topk", "delta_other_topk", "delta_random_mean",
         "topk_overlap_count", "random_repeats"},
        TARGET_RESULTS_FILE.name,
    )
    return attention, targets, summary, contrasts, selected_case, run_summary


def validate_attention(attention, selected_case):
    if int(selected_case.get("seed", -1)) != SEED:
        raise ValueError("Selected attention case is not seed 1203.")
    if int(selected_case.get("hadm_id", -1)) != EXPECTED_HADM_ID:
        raise ValueError("Unexpected attention admission ID.")
    if int(selected_case.get("pid", -1)) != EXPECTED_PID:
        raise ValueError("Unexpected patient ID for attention admission.")
    if abs(float(selected_case.get("threshold", -1)) - THRESHOLD) > 1e-9:
        raise ValueError("Attention case threshold does not match 0.35.")

    med_ids = sorted(attention["med_id"].astype(int).unique().tolist())
    case_med_ids = sorted(int(m["med_id"]) for m in selected_case["medications"])
    if len(med_ids) != EXPECTED_MEDICATIONS or med_ids != case_med_ids:
        raise ValueError(
            f"Panel A requires all 14 TP medications. CSV has {len(med_ids)} "
            f"and selected-case JSON has {len(case_med_ids)}."
        )

    if attention["hadm_id"].nunique() != 1 or int(attention["hadm_id"].iloc[0]) != EXPECTED_HADM_ID:
        raise ValueError("Attention CSV contains an unexpected admission.")
    if attention["pid"].nunique() != 1 or int(attention["pid"].iloc[0]) != EXPECTED_PID:
        raise ValueError("Attention CSV contains an unexpected patient.")
    if not np.isfinite(attention["mean_head_attention"].to_numpy(float)).all():
        raise ValueError("Non-finite attention weights.")
    if (attention["mean_head_attention"] < -1e-8).any():
        raise ValueError("Negative Cross-Attention weights detected.")

    node_counts = attention.groupby("med_id")["node_index"].nunique()
    if not (node_counts == EXPECTED_VALID_NODES).all():
        raise ValueError(
            f"Expected {EXPECTED_VALID_NODES} valid evidence nodes per medication: "
            f"{node_counts.to_dict()}"
        )
    sums = attention.groupby("med_id")["mean_head_attention"].sum()
    if not np.allclose(sums.to_numpy(), 1.0, atol=1e-5):
        raise ValueError(f"Attention mass is not normalized: {sums.to_dict()}")

    top_counts = attention.groupby("med_id")["is_topk_for_medication"].sum()
    if not (top_counts == 5).all():
        raise ValueError(f"Each medication must have exactly five Top-5 nodes: {top_counts.to_dict()}")

    labels_per_node = attention.groupby("node_index")["evidence_unit"].nunique()
    if not (labels_per_node == 1).all():
        raise ValueError("One evidence node maps to multiple labels.")

    return {
        "hadm_id": EXPECTED_HADM_ID,
        "pid": EXPECTED_PID,
        "medications": len(med_ids),
        "valid_nodes": int(node_counts.iloc[0]),
        "attention_sums": {str(k): float(v) for k, v in sums.items()},
    }


def validate_and_aggregate_targets(targets, summary, contrasts, run_summary):
    if int(run_summary.get("seed", -1)) != SEED:
        raise ValueError("Intervention summary is not seed 1203.")
    if run_summary.get("experiment") != "B":
        raise ValueError("Intervention summary is not final experiment B.")
    if abs(float(run_summary.get("medication_threshold", -1)) - THRESHOLD) > 1e-9:
        raise ValueError("Intervention threshold mismatch.")
    if int(run_summary.get("num_test_admissions_processed", -1)) != 2223:
        raise ValueError("Expected 2,223 processed test admissions.")
    if int(run_summary.get("num_admissions_with_at_least_two_tp_medications", -1)) != 2217:
        raise ValueError("Expected 2,217 eligible test admissions.")
    if int(run_summary.get("num_target_medication_observations", -1)) != 4434:
        raise ValueError("Expected 4,434 target-medication observations.")
    if int(run_summary.get("num_random_interventions", -1)) != 88680:
        raise ValueError("Expected 88,680 random interventions.")

    numeric = [
        "baseline_probability", "delta_own_topk",
        "delta_other_topk", "delta_random_mean",
    ]
    if not np.isfinite(targets[numeric].to_numpy(float)).all():
        raise ValueError("Non-finite target-level intervention values.")
    if (targets["baseline_probability"] < THRESHOLD).any():
        raise ValueError("A target medication does not satisfy the TP probability threshold.")
    if not (targets["random_repeats"].astype(int) == 20).all():
        raise ValueError("Each target must have exactly 20 random perturbations.")

    per_admission_count = targets.groupby("hadm_id").size()
    if not (per_admission_count == 2).all():
        raise ValueError("Each eligible admission must have two target-medication rows.")
    unique_targets = targets.groupby("hadm_id")["target_med_id"].nunique()
    if not (unique_targets == 2).all():
        raise ValueError("Target medications are not unique within admission.")

    for hadm_id, group in targets.groupby("hadm_id", sort=False):
        target_ids = set(group["target_med_id"].astype(int))
        other_ids = set(group["other_med_id"].astype(int))
        if target_ids != other_ids:
            raise ValueError(f"Non-reciprocal medication pair in admission {hadm_id}.")

    if not (targets.groupby("hadm_id")["topk_overlap_count"].nunique() == 1).all():
        raise ValueError("Two directions of a pair disagree on selected-evidence overlap count.")

    k_counts = targets["k"].astype(int).value_counts().sort_index().to_dict()
    if k_counts != {4: 2, 5: 4432}:
        raise ValueError(f"Unexpected K distribution: {k_counts}")

    # Panel B uses all eligible visits. For 2,216 visits K=5; for one visit
    # with only five valid evidence nodes, K=4 is used to leave one node
    # unmasked. The overlap is therefore the intersection of the two
    # medication-specific selected sets under that visit's matched K budget.
    if not (targets.groupby("hadm_id")["k"].nunique() == 1).all():
        raise ValueError("The two target rows in a visit must use the same K.")
    if (targets["topk_overlap_count"].astype(int) < 0).any():
        raise ValueError("Negative selected-evidence overlap count.")
    if (targets["topk_overlap_count"].astype(int) > targets["k"].astype(int)).any():
        raise ValueError("Selected-evidence overlap cannot exceed the visit-specific K.")

    admissions = (
        targets.groupby("hadm_id", sort=True)
        .agg(
            overlap=("topk_overlap_count", "first"),
            k=("k", "first"),
        )
        .reset_index()
    )
    admission_k_counts = (
        admissions["k"].astype(int).value_counts().sort_index().to_dict()
    )
    if len(admissions) != 2217 or admission_k_counts != {4: 1, 5: 2216}:
        raise ValueError(
            "Panel B/C must contain 2,217 visits: 2,216 with K=5 and one with K=4; "
            f"observed n={len(admissions)}, K distribution={admission_k_counts}."
        )
    selected_overlap = admissions["overlap"].astype(int)

    # Statistical unit for panel C: admission. Average its two target drugs.
    value_cols = ["delta_own_topk", "delta_other_topk", "delta_random_mean"]
    admission_means = targets.groupby("hadm_id", sort=True)[value_cols].mean()
    if len(admission_means) != 2217:
        raise ValueError("Panel C does not contain 2,217 admission-level observations.")

    summary_lookup = summary.set_index("condition")
    condition_cols = {
        "Own Top-K": "delta_own_topk",
        "Other-drug Top-K": "delta_other_topk",
        "Random-K": "delta_random_mean",
    }
    for condition, col in condition_cols.items():
        if condition not in summary_lookup.index:
            raise ValueError(f"Missing original summary row: {condition}")
        recomputed_mean = float(admission_means[col].mean())
        saved_mean = float(summary_lookup.loc[condition, "mean_logit_drop"])
        if abs(recomputed_mean - saved_mean) > 1e-8:
            raise ValueError(
                f"Admission-level mean mismatch for {condition}: "
                f"{recomputed_mean} vs {saved_mean}"
            )
        if int(summary_lookup.loc[condition, "n_admissions"]) != 2217:
            raise ValueError(f"Unexpected n_admissions in summary for {condition}.")
        if int(summary_lookup.loc[condition, "n_target_medications"]) != 4434:
            raise ValueError(f"Unexpected target count in summary for {condition}.")

    # Verify paired contrast point estimates against the admission-level data.
    contrast_map = {
        "Own - Other": ("delta_own_topk", "delta_other_topk"),
        "Own - Random": ("delta_own_topk", "delta_random_mean"),
        "Other - Random": ("delta_other_topk", "delta_random_mean"),
    }
    contrast_lookup = contrasts.set_index("contrast")
    for name, (left, right) in contrast_map.items():
        actual = float((admission_means[left] - admission_means[right]).mean())
        saved = float(contrast_lookup.loc[name, "mean_paired_difference"])
        if abs(actual - saved) > 1e-8:
            raise ValueError(f"Paired contrast mismatch for {name}: {actual} vs {saved}")

    return admission_means, selected_overlap, k_counts


def bootstrap_mean_ci(values, rng, n_boot=2000):
    """Percentile bootstrap CI over independent visit-level observations."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("Bootstrap requires a non-empty 1D visit-level array.")
    point = float(values.mean())
    if len(values) == 1:
        return point, point, point
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot_means = values[indices].mean(axis=1)
    low, high = np.quantile(boot_means, [0.025, 0.975])
    return point, float(low), float(high)


def build_top5_panel_c_statistics(targets):
    """Recompute Panel-C statistics using only strict Top-5 visits (K=5)."""
    top5_targets = targets.loc[targets["k"].astype(int) == 5].copy()
    visit_counts = top5_targets.groupby("hadm_id").size()
    if len(top5_targets) != 4432 or len(visit_counts) != 2216:
        raise ValueError(
            "Strict Top-5 Panel C requires 4,432 target rows across 2,216 visits; "
            f"got {len(top5_targets)} rows across {len(visit_counts)} visits."
        )
    if not (visit_counts == 2).all():
        raise ValueError("Each Top-5 visit must contribute exactly two target rows.")
    if not (top5_targets["k"].astype(int) == 5).all():
        raise ValueError("Panel C contains a non-Top-5 intervention.")

    value_cols = ["delta_own_topk", "delta_other_topk", "delta_random_mean"]
    admission_means = top5_targets.groupby("hadm_id", sort=True)[value_cols].mean()
    if len(admission_means) != 2216:
        raise ValueError("Panel C must contain 2,216 strict Top-5 visits.")

    conditions = [
        ("Own Top-K", "delta_own_topk"),
        ("Other-drug Top-K", "delta_other_topk"),
        ("Random-K", "delta_random_mean"),
    ]
    # Match the original intervention analysis: admission/visit is the
    # independent unit, 2,000 percentile-bootstrap replicates, fixed seed.
    rng = np.random.default_rng(SEED + 77)
    summary_rows = []
    for label, column in conditions:
        mean, low, high = bootstrap_mean_ci(
            admission_means[column].to_numpy(dtype=np.float64), rng
        )
        summary_rows.append({
            "condition": label,
            "mean_logit_drop": mean,
            "ci95_low": low,
            "ci95_high": high,
            "n_admissions": len(admission_means),
            "n_target_medications": len(top5_targets),
        })

    contrast_specs = [
        ("Own - Other", "delta_own_topk", "delta_other_topk"),
        ("Own - Random", "delta_own_topk", "delta_random_mean"),
        ("Other - Random", "delta_other_topk", "delta_random_mean"),
    ]
    contrast_rows = []
    for label, left, right in contrast_specs:
        differences = (admission_means[left] - admission_means[right]).to_numpy(
            dtype=np.float64
        )
        mean, low, high = bootstrap_mean_ci(differences, rng)
        contrast_rows.append({
            "contrast": label,
            "mean_paired_difference": mean,
            "ci95_low": low,
            "ci95_high": high,
            "n_admissions": len(admission_means),
        })

    return (
        top5_targets,
        admission_means,
        pd.DataFrame(summary_rows),
        pd.DataFrame(contrast_rows),
    )


def shorten_words(text, width):
    """Prefer complete words; hyphen-free ellipsis only when required."""
    text = " ".join(str(text).split())
    if len(text) <= width:
        return text
    shortened = textwrap.shorten(text, width=width, placeholder="…")
    # Avoid leaving only a generic first word when the next term is long.
    # The source label is also exported in full for audit.
    if shortened == "…" or len(shortened) < 0.70 * width:
        return text[:width-1].rstrip(" ,.;") + "…"
    return shortened


def short_evidence_label(raw):
    """Preserve source Dx/Px identifiers and avoid duplicated code labels."""
    raw = " ".join(str(raw).split())
    semantic_names = {
        "Background": "Background",
        "Chronic history": "Chronic history",
        "Acute presentation": "Acute presentation",
        "Examination": "Examination",
        "Pre-admission medication": "Prior medication",
        "Prior medication": "Prior medication",
        "Safety information": "Safety",
        "Safety": "Safety",
    }
    if raw in semantic_names:
        return semantic_names[raw]

    # Support original colon-separated labels and previously formatted
    # middle-dot labels. Do not infer missing medical descriptions.
    match = re.match(r"^(Dx|Px)\s+([^\s:·]+)\s*(?:[:·]\s*(.*))?$", raw)
    if not match:
        return shorten_words(raw, 31)
    kind, code, desc = match.groups()
    prefix = f"{kind} {code}"
    desc = (desc or "").strip()
    if not desc or desc.lower() == code.lower() or desc.lower() in {"unknown", "none", "nan"}:
        return prefix

    # The following substitutions are transparent abbreviations of the
    # provided source descriptions, not inferred diagnoses or procedures.
    replacements = {
        "Methicillin resistant pneumonia due to Staphylococcus aureus": "MRSA pneumonia",
        "Continuous invasive mechanical ventilation for less than 96 consecutive hours": "Mechanical ventilation (<96 h)",
        "Enteral infusion of concentrated nutritional substances": "Enteral nutrition",
        "Acute kidney failure, unspecified": "Acute kidney failure",
        "Congestive heart failure, unspecified": "Congestive heart failure",
        "Coronary atherosclerosis of unspecified type of vessel, native or graft": "Coronary atherosclerosis",
        "Personal history of venous thrombosis and embolism": "History of venous thrombosis",
        "Long-term (current) use of aspirin": "Long-term aspirin use",
    }
    desc = replacements.get(desc, desc)
    # Source-preserving abbreviations for recurrent long phrases.
    # Apply only when the phrase is actually present in the supplied label.
    phrase_abbr = [
        (r"Regional lymph node excision", "Regional LN excision"),
        (r"Old myocardial infarction", "Old MI"),
        (r"Other acute postoperative pain", "Acute postop. pain"),
        (r"Coronary atherosclerosis", "Coronary atheroscl."),
        (r"Retention of urine, unspecified", "Urinary retention"),
        (r"Parenteral infusion of concentrated nutritional substances", "Parenteral nutrition"),
        (r"Other iatrogenic hypotension", "Iatrogenic hypotens."),
        (r"Body Mass Index", "BMI"),
        (r"Malignant neoplasm", "Malignancy"),
        (r"Pain in joint, lower leg", "Lower-leg joint pain"),
    ]
    for pattern, replacement in phrase_abbr:
        desc = re.sub(pattern, replacement, desc, flags=re.IGNORECASE)
    return f"{prefix} · {shorten_words(desc, max(12, 32-len(prefix)-3))}"


def short_medication_label(name):
    # Canonical medication names, without the DrugBank suffix.
    name = str(name).split(" (DB")[0].strip()
    return shorten_words(name, 22)


def build_attention_matrix(attention):
    med_ids = sorted(attention["med_id"].astype(int).unique().tolist())
    med_name_map = (
        attention.drop_duplicates("med_id")
        .set_index("med_id")["medication"].to_dict()
    )
    pivot = attention.pivot(
        index="node_index", columns="med_id", values="mean_head_attention"
    ).reindex(columns=med_ids)
    if pivot.isna().any().any():
        raise ValueError("Missing node-medication attention values.")

    top_sets = {}
    for med_id in med_ids:
        rows = attention[
            (attention["med_id"].astype(int) == med_id)
            & (attention["is_topk_for_medication"].astype(int) == 1)
        ]
        top_sets[med_id] = set(rows["node_index"].astype(int).tolist())
    if any(len(s) != 5 for s in top_sets.values()):
        raise ValueError("Every medication must contribute exactly five Top-5 nodes.")

    union_nodes = set().union(*top_sets.values())
    all_nodes = set(pivot.index.astype(int).tolist())
    other_nodes = all_nodes - union_nodes

    ordered_nodes = sorted(
        union_nodes,
        key=lambda node: (-float(pivot.loc[node].max()), int(node)),
    )
    rows = [[float(pivot.loc[node, med]) for med in med_ids] for node in ordered_nodes]
    labels = []
    for node in ordered_nodes:
        raw = attention.loc[
            attention["node_index"].astype(int) == int(node), "evidence_unit"
        ].iloc[0]
        labels.append(short_evidence_label(raw))

    if other_nodes:
        other_mass = pivot.loc[sorted(other_nodes), med_ids].sum(axis=0)
        rows.append([float(other_mass[med]) for med in med_ids])
        labels.append(f"Other evidence ({len(other_nodes)} units)")

    matrix = np.asarray(rows, dtype=float)
    if not np.allclose(matrix.sum(axis=0), 1.0, atol=1e-5):
        raise ValueError("Top-5 union plus Other does not conserve attention mass.")

    medication_labels = [
        short_medication_label(med_name_map[mid]) for mid in med_ids
    ]
    return matrix, labels, medication_labels, med_ids, len(other_nodes)


def draw_panel_a(ax, colorbar_ax, fig, attention, selected_case):
    matrix, row_labels, med_labels, med_ids, n_other = build_attention_matrix(attention)
    # Sequential slate-blue palette: distinguish the attention-weight
    # range around 0.10, 0.20 and 0.30 without hiding near-zero weights.
    # All weights >= 0.40 share the darkest colour for visualization only.
    # A fixed numerical scale preserves the same colour across all cells.
    display_max = 0.40
    cmap = LinearSegmentedColormap.from_list(
        "cfevimed_attention_slate_blue",
        [
            (0.0000, "#FCFDFE"),    # 0.000
            (0.0625, "#F5F8FA"),    # 0.025
            (0.1250, "#E4EBF2"),    # 0.050
            (0.2500, "#CBD9E5"),    # 0.100
            (0.3750, "#A9C2D4"),    # 0.150
            (0.5000, "#6B95B4"),    # 0.200
            (0.7500, "#477599"),    # 0.300
            (1.0000, "#20496D"),    # 0.400 and above
        ],
        N=512,
    )
    norm = Normalize(vmin=0.0, vmax=display_max, clip=True)
    color_ticks = np.linspace(0.0, display_max, 5)
    color_ticklabels = ["0.0", "0.1", "0.2", "0.3", "≥0.4"]

    n_rows, n_cols = matrix.shape
    x_edges = np.arange(n_cols + 1, dtype=float) - 0.5
    y_edges = np.arange(n_rows + 1, dtype=float) - 0.5
    image = ax.pcolormesh(
        x_edges, y_edges, matrix, cmap=cmap,
        norm=norm, shading="flat",
        edgecolors="white", linewidth=0.36,
        # Keep every cell as a vector polygon in PDF/SVG.
        # PNG/TIFF remain high-resolution raster exports.
        antialiased=False, rasterized=False,
    )
    ax.set_xlim(-0.5, n_cols-0.5)
    ax.set_ylim(n_rows-0.5, -0.5)
    ax.set_xticks(np.arange(len(med_labels)), med_labels,
                  rotation=45, ha="right", va="top",
                  rotation_mode="anchor", fontsize=DENSE_FONT_SIZE)
    ax.set_yticks(np.arange(len(row_labels)), row_labels, fontsize=DENSE_FONT_SIZE)
    # Medication names identify columns; no redundant x-axis title.
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="both", which="major", length=2.0, width=0.6, pad=2.0)
    for spine in ax.spines.values():
        spine.set_color(COLOR_SPINE)
        spine.set_linewidth(0.7)

    # A compact horizontal scale above A removes the vertical colorbar
    # competing with panel B's axis text.
    cbar = fig.colorbar(image, cax=colorbar_ax, orientation="horizontal")
    cbar.set_ticks(color_ticks, labels=color_ticklabels)
    # Matplotlib may rasterize a dense colorbar independently of the
    # heatmap. Keep its rectangles vector-based as well.
    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
        cbar.solids.set_edgecolor("face")
    cbar.ax.tick_params(labelsize=DENSE_FONT_SIZE, length=2.0, width=0.6, pad=1.5)
    cbar.outline.set_linewidth(0.6)
    cbar.outline.set_edgecolor(COLOR_SPINE)


def draw_panel_b(ax, overlap_counts):
    """One selected TP-medication pair per eligible admission."""
    counts = (
        overlap_counts.value_counts().reindex(range(6), fill_value=0).sort_index()
    )
    n = int(counts.sum())
    if n != 2217:
        raise ValueError(f"Panel B requires 2,217 visits, received {n}.")
    percentages = counts.to_numpy(float) / n * 100.0
    x = np.arange(6)
    ax.bar(
        x, percentages, width=0.70,
        color=[COLOR_BAR] * 3 + [COLOR_BAR_OTHER] * 3,
        edgecolor="none", zorder=2,
    )
    ax.set_xticks(x)
    ax.set_xlabel("Shared evidence units", labelpad=4)
    ax.set_ylabel("Medication pairs (%)", labelpad=4)
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(0, max(35.0, float(percentages.max()) * 1.20))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    style_axis(ax, grid_axis="y")

    for xi, pct in zip(x, percentages):
        if pct > 0:
            ax.annotate(f"{pct:.1f}", (xi, pct), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=FONT_SIZE, color=COLOR_TEXT)

    return pd.DataFrame({
        "shared_selected_evidence_units": x,
        "visits": counts.to_numpy(int),
        "visits_percent": percentages,
        "denominator_visits": n,
    })

def draw_panel_c(ax, summary_top5, admission_means_top5):
    conditions = [
        ("Own", "Own Top-K", "delta_own_topk", COLOR_OWN),
        ("Other-drug", "Other-drug Top-K", "delta_other_topk", COLOR_OTHER),
        ("Random", "Random-K", "delta_random_mean", COLOR_RANDOM),
    ]
    positions = [2, 1, 0]
    values = [admission_means_top5[col].to_numpy(dtype=float)
              for _, _, col, _ in conditions]
    if any(len(v) != 2216 for v in values):
        raise ValueError("Panel C requires 2,216 strict Top-5 visit-level observations per condition.")

    violins = ax.violinplot(
        values, positions=positions, vert=False, widths=0.66,
        showmeans=False, showmedians=False, showextrema=False,
        points=180, bw_method=0.25,
    )
    for body, (_, _, _, color) in zip(violins["bodies"], conditions):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.24)
        body.set_linewidth(0.8)
        body.set_zorder(1)

    boxes = ax.boxplot(
        values, positions=positions, vert=False, widths=0.20,
        patch_artist=True, showfliers=False, manage_ticks=False,
        medianprops={"color": COLOR_TEXT, "linewidth": 0.95},
        whiskerprops={"color": "#59636A", "linewidth": 0.75},
        capprops={"color": "#59636A", "linewidth": 0.75},
        zorder=3,
    )
    for patch, (_, _, _, color) in zip(boxes["boxes"], conditions):
        patch.set_facecolor("white")
        patch.set_edgecolor(color)
        patch.set_linewidth(1.0)

    summary_lookup = summary_top5.set_index("condition")
    for y, (_, summary_label, _, color) in zip(positions, conditions):
        row = summary_lookup.loc[summary_label]
        mean, low, high = (float(row[col]) for col in
                           ("mean_logit_drop", "ci95_low", "ci95_high"))
        if not (low <= mean <= high):
            raise ValueError(f"Invalid Top-5 95% CI for {summary_label}.")
        marker_y = y + 0.32
        ax.errorbar(
            mean, marker_y, xerr=np.asarray([[mean-low], [high-mean]]),
            fmt="D", markersize=3.9, markerfacecolor="white",
            markeredgecolor=color, markeredgewidth=0.95,
            ecolor=color, elinewidth=1.0, capsize=2.4,
            capthick=0.8, zorder=5,
        )
        # A point-based offset stays constant at any logit-axis range.
        ax.annotate(f"{mean:.2f}", (high, marker_y), xytext=(5, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=FONT_SIZE, color=COLOR_TEXT, zorder=6)

    ax.axvline(0, color="#9CA3AA", linestyle=(0, (2, 2)), linewidth=0.8, zorder=0)
    ax.set_yticks(positions, [row[0] for row in conditions])
    ax.set_xlabel(r"Target logit decrease ($\Delta z$)", labelpad=4)
    ax.set_ylabel("")
    all_values = np.concatenate(values)
    left = min(-3.8, float(all_values.min()) - 0.4)
    right = max(18.0, float(all_values.max()) + 1.0)
    # Explicit endpoints show the negative (logit increase) side as well.
    left = 5 * np.floor(left/5)
    right = 5 * np.ceil(right/5)
    ax.set_xlim(left, right)
    ax.xaxis.set_major_locator(MultipleLocator(5 if right-left <= 30 else 10))
    ax.set_ylim(-0.52, 2.60)
    style_axis(ax, grid_axis="x")

def write_captions(summary_top5, contrasts_top5, selected_case, overlap_counts,
                   has_other, admission_k_counts, output_dir):
    sm = summary_top5.set_index("condition")
    ct = contrasts_top5.set_index("contrast")
    other_sentence = (
        "The remaining valid evidence units are aggregated into an “Other” row."
        if has_other else
        "All valid evidence units occur in the union of the medication-specific Top-5 sets."
    )
    other_sentence_zh = (
        "其余有效证据单元的注意力质量合并为“Other”。"
        if has_other else
        "所有有效证据单元均出现在各药物 Top-5 证据集合的并集中，因此无需额外的 Other 行。"
    )
    n_k5 = int(admission_k_counts.get(5, 0))
    n_k4 = int(admission_k_counts.get(4, 0))

    en = f"""Figure 3. Medication-specific evidence utilization over the shared sparse graph learned by CF-EviMed.

(a) Medication-conditioned cross-attention for all 14 true-positive medications in the representative test visit {int(selected_case['hadm_id'])}. The visit was selected from test visits with exactly 14 true-positive medications using a prespecified deterministic hash rule, without reference to attention values. Rows denote valid evidence units and columns denote medication queries. The displayed evidence rows are the union of the individual Top-5 sets across all 14 medications. {other_sentence} Attention weights are averaged over the decoder's four heads and normalized over valid evidence units for each medication. They represent medication-conditioned evidence retrieval weights, not signed feature contributions. For visualization, weights of 0.40 or greater share the darkest colour.

(b) Distribution of the overlap between the selected evidence sets of one within-visit pair of true-positive medications. One pair was selected deterministically per eligible test visit. All 2,217 eligible visits are included: K=5 for {n_k5:,} visits and K=4 for {n_k4:,} visit because only five valid evidence nodes were available and one node was retained unmasked. Bars show the percentage of selected medication pairs for each number of shared evidence units (0–5), equivalent to the percentage of eligible visits (one pair per visit). Bins with at most two shared units are highlighted in blue.

(c) Strict Top-5 perturbation analysis of target-medication logits. The panel includes the {n_k5:,} test visits with at least six valid evidence nodes; the one visit with only five valid nodes (for which K=4 was used to retain one unmasked node) is excluded. Both medications in the selected true-positive pair are evaluated as targets, yielding 4,432 target-medication observations. Own Top-5 deletes the target medication's five highest-attended evidence units; Other-drug Top-5 deletes the paired medication's five highest-attended evidence units; Random-5 deletes five randomly selected valid evidence units, repeated 20 times per target. The learned shared graph and model parameters are fixed during perturbation, and each removed node together with its incident directed edges is removed from both Set Transformer layers. The plotted Δz is the unmasked target logit minus the masked target logit; positive values indicate a decrease in the target logit after deletion. For each visit, the two target-medication results are averaged before plotting. Violin shapes show the visit-level density, boxes show the median and interquartile range, and diamonds with horizontal bars show the Top-5-only mean and 95% visit-level bootstrap confidence intervals. Raw observations are not overlaid.

The mean Δz values were {sm.loc['Own Top-K','mean_logit_drop']:.3f} (95% CI {sm.loc['Own Top-K','ci95_low']:.3f}–{sm.loc['Own Top-K','ci95_high']:.3f}) for Own Top-5, {sm.loc['Other-drug Top-K','mean_logit_drop']:.3f} (95% CI {sm.loc['Other-drug Top-K','ci95_low']:.3f}–{sm.loc['Other-drug Top-K','ci95_high']:.3f}) for Other-drug Top-5, and {sm.loc['Random-K','mean_logit_drop']:.3f} (95% CI {sm.loc['Random-K','ci95_low']:.3f}–{sm.loc['Random-K','ci95_high']:.3f}) for Random-5. Visit-level paired differences were Own minus Other-drug = {ct.loc['Own - Other','mean_paired_difference']:.3f} (95% CI {ct.loc['Own - Other','ci95_low']:.3f}–{ct.loc['Own - Other','ci95_high']:.3f}) and Own minus Random = {ct.loc['Own - Random','mean_paired_difference']:.3f} (95% CI {ct.loc['Own - Random','ci95_low']:.3f}–{ct.loc['Own - Random','ci95_high']:.3f}).
"""
    zh = f"""图3 共享住院级稀疏证据图上的药物特异性证据利用。

(a) 代表性测试 Visit {int(selected_case['hadm_id'])} 中全部 14 种 TP 药物的药物条件化 Cross-Attention。该 Visit 从 TP 药物数量恰好为 14 的测试集中，按照预先确定的哈希规则选出，病例选择不依赖注意力权重。行表示有效证据单元，列表示药物查询。展示的证据行为全部 14 种药物各自 Top-5 证据集合的并集。{other_sentence_zh} 注意力权重为 Decoder 四个 Attention Head 的平均值，并在每种药物的有效证据单元上归一化；该权重表示药物条件化的证据读取分布，而非带符号的特征贡献。为便于可视化，0.40 及以上的权重使用同一种最深颜色。

(b) 同一次住院中一对 TP 药物所选证据集合的重叠数量分布。每次符合条件的测试住院通过固定规则确定一对 TP 药物。共纳入全部 2,217 次符合条件的住院：其中 {n_k5:,} 次使用 K=5，另有 {n_k4:,} 次因仅有五个有效证据节点而使用 K=4，并保留一个节点不删除。柱形表示共享证据单元数量（0–5）对应的药物对比例（每次住院选取一对，因此等同于住院比例）；蓝色突出显示共享单元数不超过两个的情况。

(c) 严格 Top-5 证据删除实验的目标药物 Logit 变化分布。本图仅纳入具有至少六个有效证据节点的 {n_k5:,} 次测试住院；另有一例仅有五个有效证据节点、因而采用 K=4 并保留一个节点的住院不参与本图统计。每次纳入住院均将所选 TP 药物对中的两种药物分别作为目标药物，共得到 4,432 个目标药物观测。Own Top-5 删除目标药物自身注意力最高的五个证据单元；Other-drug Top-5 删除配对药物注意力最高的五个证据单元；Random-5 随机删除五个有效证据单元，每个目标药物重复 20 次。干预期间固定已学习的共享图和模型参数；删除节点时，同时移除两个 Set Transformer 层中与该节点关联的全部有向边。Δz 定义为未屏蔽 Logit 减去屏蔽后 Logit，正值表示删除证据后目标药物 Logit 下降。每次住院先对两个目标药物的结果取平均。小提琴表示住院级分布密度，箱线表示中位数及四分位距；菱形及水平误差线表示仅基于 Top-5 样本重新计算的均值及住院级 Bootstrap 95% 置信区间，不叠加原始散点。

Own Top-5、Other-drug Top-5 和 Random-5 的平均 Δz 分别为 {sm.loc['Own Top-K','mean_logit_drop']:.3f}（95% CI {sm.loc['Own Top-K','ci95_low']:.3f}–{sm.loc['Own Top-K','ci95_high']:.3f}）、{sm.loc['Other-drug Top-K','mean_logit_drop']:.3f}（95% CI {sm.loc['Other-drug Top-K','ci95_low']:.3f}–{sm.loc['Other-drug Top-K','ci95_high']:.3f}）和 {sm.loc['Random-K','mean_logit_drop']:.3f}（95% CI {sm.loc['Random-K','ci95_low']:.3f}–{sm.loc['Random-K','ci95_high']:.3f}）。住院级配对差异中，Own−Other-drug 为 {ct.loc['Own - Other','mean_paired_difference']:.3f}（95% CI {ct.loc['Own - Other','ci95_low']:.3f}–{ct.loc['Own - Other','ci95_high']:.3f}），Own−Random 为 {ct.loc['Own - Random','mean_paired_difference']:.3f}（95% CI {ct.loc['Own - Random','ci95_low']:.3f}–{ct.loc['Own - Random','ci95_high']:.3f}）。
"""
    (output_dir / "caption_en.txt").write_text(en, encoding="utf-8")
    (output_dir / "caption_zh.txt").write_text(zh, encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--output-dir", type=Path, help="Defaults to the figures directory within result-dir.")
    args = parser.parse_args()
    result_dir = args.result_dir.expanduser().resolve()
    output_dir = (args.output_dir or result_dir / "figures").expanduser().resolve()
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Result directory does not exist: {result_dir}")
    set_style()
    attention, targets, summary, contrasts, selected_case, run_summary = load_inputs(result_dir)

    attention_check = validate_attention(attention, selected_case)
    admission_means_all, overlap_counts, k_counts = validate_and_aggregate_targets(
        targets, summary, contrasts, run_summary
    )
    admission_k_counts = (
        targets.groupby("hadm_id")["k"].first().astype(int)
        .value_counts().sort_index().to_dict()
    )
    (
        targets_top5,
        admission_means_top5,
        summary_top5,
        contrasts_top5,
    ) = build_top5_panel_c_statistics(targets)

    matrix, row_labels, med_labels, med_ids, n_other = build_attention_matrix(attention)

    # Full-width, asymmetrical layout: A needs width for 14 medication
    # names and many evidence rows; B and C share a wide right column.
    fig = plt.figure(figsize=(FIG_WIDTH_CM / 2.54, FIG_HEIGHT_CM / 2.54))
    ax_a = fig.add_axes([0.255, 0.215, 0.274, 0.642])
    cb_a = fig.add_axes([0.2785, 0.916, 0.230, 0.018])
    ax_b = fig.add_axes([0.690, 0.585, 0.281, 0.300])
    ax_c = fig.add_axes([0.690, 0.105, 0.281, 0.305])

    panel_kwargs = dict(ha="left", va="top", fontsize=PANEL_SIZE,
                        fontweight="bold", color=COLOR_TEXT)
    title_kwargs = dict(ha="center", va="top", fontsize=FONT_SIZE,
                        fontweight="semibold", color=COLOR_TEXT)
    fig.text(0.025, 0.971, "(a)", **panel_kwargs)
    fig.text(0.3935, 0.971, "Mean attention weight", **title_kwargs)
    fig.text(0.595, 0.971, "(b)", **panel_kwargs)
    fig.text(0.8305, 0.971, "Evidence overlap", **title_kwargs)
    fig.text(0.595, 0.485, "(c)", **panel_kwargs)
    fig.text(0.8305, 0.485, "Top-5 perturbation", **title_kwargs)

    draw_panel_a(ax_a, cb_a, fig, attention, selected_case)
    overlap_export = draw_panel_b(ax_b, overlap_counts)
    draw_panel_c(ax_c, summary_top5, admission_means_top5)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Source labels are retained even when the compact plotting labels
    # are shortened. This leaves the full clinical identifier auditable.
    node_labels = attention[["node_index", "evidence_unit"]].drop_duplicates()
    node_labels = node_labels.assign(
        display_label=node_labels["evidence_unit"].map(short_evidence_label)
    )
    node_labels.to_csv(output_dir / "evidence_labels.csv",
                       index=False, encoding="utf-8-sig")
    med_labels_full = attention[["med_id", "medication"]].drop_duplicates()
    med_labels_full = med_labels_full.assign(
        display_label=med_labels_full["medication"].map(short_medication_label)
    )
    med_labels_full.to_csv(output_dir / "medication_labels.csv",
                           index=False, encoding="utf-8-sig")

    outputs = []
    for ext, kwargs in (
        ("png", {"dpi": 600}), ("pdf", {"dpi": 600}),
        ("svg", {"dpi": 600}), ("tiff", {"dpi": 600}),
    ):
        out = output_dir / f"{OUTPUT_STEM}.{ext}"
        # Preserve physical figure dimensions for journal insertion.
        fig.savefig(out, **kwargs)
        outputs.append(out)
    plt.close(fig)

    overlap_export.to_csv(
        output_dir / "overlap.csv",
        index=False, encoding="utf-8-sig",
    )
    write_captions(
        summary_top5, contrasts_top5, selected_case, overlap_counts, n_other > 0,
        admission_k_counts, output_dir,
    )
    summary_top5.to_csv(
        output_dir / "top5_summary.csv",
        index=False, encoding="utf-8-sig",
    )
    contrasts_top5.to_csv(
        output_dir / "top5_contrasts.csv",
        index=False, encoding="utf-8-sig",
    )

    # Detailed validation report for reproducibility.
    report = [
        "CF-EVIMED FIGURE 3 DATA VALIDATION",
        f"seed={SEED}",
        f"attention_case={attention_check}",
        f"top5_union_display_rows={len(row_labels) - int(n_other)}",
        f"other_evidence_nodes={n_other}",
        f"panel_B_selected_evidence_visits={len(overlap_counts)}",
        f"panel_B_K_distribution_by_visit={admission_k_counts}",
        f"panel_B_overlap_counts={overlap_export.set_index('shared_selected_evidence_units')['visits'].to_dict()}",
        f"panel_C_strict_top5_visits={len(admission_means_top5)}",
        f"panel_C_top5_target_medication_rows={len(targets_top5)}",
        f"panel_C_excluded_K4_visits={int(admission_k_counts.get(4, 0))}",
        f"all_target_rows_K_distribution={k_counts}",
        "panel_C_top5_visit_level_descriptives:",
        admission_means_top5.describe(percentiles=[0.25, 0.5, 0.75]).to_string(),
        "panel_C_top5_recomputed_means_and_bootstrap_CIs:",
        summary_top5.to_string(index=False),
        "panel_C_top5_recomputed_paired_contrasts:",
        contrasts_top5.to_string(index=False),
        "Original all-K intervention summary and contrasts were independently validated against all 2,217 visits before filtering.",
        "Panel B includes all 2,217 eligible visits: K=5 for 2,216 visits and K=4 for one visit.",
        "Panel C includes only K=5: 2,216 visits and 4,432 target-medication observations; the K=4 visit is excluded.",
        "Panel-C means, bootstrap CIs, and paired contrasts are recomputed on the strict Top-5 subset using visit-level bootstrap (2,000 replicates; seed=SEED+77).",
        "Panel C uses violin + box + mean/95% CI; raw jittered points are omitted.",
        "No retraining or model inference was performed by this plotting script.",
    ]
    (output_dir / "validation.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )

    print("[FIGURE 3 FINAL COMPLETE]")
    for path in outputs:
        print(path)
    print(output_dir / "caption_en.txt")
    print(output_dir / "caption_zh.txt")
    print(output_dir / "top5_summary.csv")
    print(output_dir / "top5_contrasts.csv")
    print(output_dir / "validation.txt")


if __name__ == "__main__":
    main()
