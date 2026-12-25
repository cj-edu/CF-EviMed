#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-layout Figure 2 (17.8 x 8.0 cm):
(a) overlap fraction between CF-EviMed and Attention-top-k under matched budgets
(b) Attention-top-k sensitivity to layer-wise edge allocation

Important:
- CF-EviMed's native layer direction is computed from mean_keep_l1 / mean_keep_l2
  in the test metrics, i.e. the mean per-admission layer retention.
- Do NOT use sum(layer1_edges) / sum(layer2_edges): pooled edge counts can
  reverse the direction when admission graph sizes differ.
- No numeric L1:L2 ratios or value annotations are printed on the figure.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator, FormatStrFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MIMIC3_DIR = str(PROJECT_ROOT / "outputs" / "mimic3" / "attention_analysis_s1203")
DEFAULT_MIMIC4_DIR = str(PROJECT_ROOT / "outputs" / "mimic4" / "attention_analysis_s1203")
DEFAULT_OUT_DIR = str(PROJECT_ROOT / "outputs" / "figures" / "attention_analysis")

# One consistent sans-serif type scale throughout the figure.
# These sizes are in points at the intended final journal width.
FIG_WIDTH_CM = 17.8
FIG_HEIGHT_CM = 8.0
FONT_SIZE = 8.5
PANEL_SIZE = 10.0
COLORS = {
    "MIMIC-III": "#2878A8",
    "MIMIC-IV": "#BF7938",
}
POINT_MARKERS = {"MIMIC-III": "o", "MIMIC-IV": "s"}
GRID = "#E5E7EB"
TEXT = "#24272B"
SPINE = "#A0A5AB"
REFERENCE = "#555B63"


def find_csv(directory: Path, stem: str) -> Path:
    exact = directory / f"{stem}.csv"
    if exact.is_file():
        return exact
    candidates = sorted(directory.glob(f"{stem}*.csv"))
    if not candidates:
        raise FileNotFoundError(f"Missing {stem}.csv in {directory}")
    candidates.sort(key=lambda p: (len(p.name), p.name))
    return candidates[0]


def load_dataset(directory: str, label: str) -> dict:
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{label} result directory not found: {root}")

    metrics_path = find_csv(root, "attention_analysis_metrics")
    overlap_path = find_csv(root, "edge_overlap_summary")

    metrics = pd.read_csv(metrics_path)
    overlap = pd.read_csv(overlap_path)

    required_metrics = {
        "split", "method", "patient_ja", "mean_keep_l1", "mean_keep_l2"
    }
    required_overlap = {
        "split", "layer", "overlap_fraction_mean",
        "overlap_fraction_q25", "overlap_fraction_q75"
    }
    missing_m = required_metrics - set(metrics.columns)
    missing_o = required_overlap - set(overlap.columns)
    if missing_m:
        raise ValueError(f"{label} metrics missing columns: {sorted(missing_m)}")
    if missing_o:
        raise ValueError(f"{label} overlap summary missing columns: {sorted(missing_o)}")

    return {
        "label": label,
        "root": root,
        "metrics": metrics,
        "overlap": overlap,
    }


def parse_ratio(method: str):
    match = re.fullmatch(r"Attention_ratio_(.+)_to_(.+)", str(method))
    if not match:
        return None

    def to_float(value):
        return float(value.replace("p", "."))

    l1 = to_float(match.group(1))
    l2 = to_float(match.group(2))
    ratio = l1 / l2
    return ratio, np.log2(ratio)


def get_results(data: dict) -> dict:
    metrics = data["metrics"]
    test = metrics[metrics["split"].astype(str).str.lower() == "test"].copy()

    def get_one(method):
        rows = test[test["method"] == method]
        if len(rows) != 1:
            raise ValueError(
                f"{data['label']}: expected one test row for {method}, got {len(rows)}"
            )
        return rows.iloc[0]

    # Historical experiment identifiers are not display labels.
    # Retain them to read the existing CSV files without modifications.
    mceg = get_one("MCEG")
    attention_native = get_one("Attention_MCEG_budget")

    # Critical correction: use the mean per-admission layer retention rates.
    # This preserves the observed direction of the native MCEG allocation.
    mean_l1 = float(mceg["mean_keep_l1"])
    mean_l2 = float(mceg["mean_keep_l2"])
    if mean_l1 <= 0 or mean_l2 <= 0:
        raise ValueError(f"{data['label']}: invalid mean_keep_l1/mean_keep_l2")
    native_ratio = mean_l1 / mean_l2
    native_x = float(np.log2(native_ratio))

    curve = []
    for _, row in test.iterrows():
        parsed = parse_ratio(row["method"])
        if parsed is None:
            continue
        ratio, x = parsed
        curve.append({
            "ratio": ratio,
            "x": float(x),
            "ja": float(row["patient_ja"]),
        })
    curve.sort(key=lambda item: item["x"])
    if len(curve) != 9:
        raise ValueError(
            f"{data['label']}: expected nine layer-allocation points, got {len(curve)}"
        )

    direction = (
        "Balanced" if np.isclose(mean_l1, mean_l2, rtol=1e-9, atol=1e-12)
        else "L1-dominant" if mean_l1 > mean_l2 else "L2-dominant"
    )
    return {
        "mceg_ja": float(mceg["patient_ja"]),
        "attention_native_ja": float(attention_native["patient_ja"]),
        "native_ratio": native_ratio,
        "native_x": native_x,
        "mean_keep_l1": mean_l1,
        "mean_keep_l2": mean_l2,
        "direction": direction,
        "curve": curve,
    }


def style_axis(ax, grid_axis):
    """Use a consistent type scale, thin axes and restrained grid lines."""
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set_color(SPINE)
        ax.spines[name].set_linewidth(0.7)
    ax.tick_params(
        axis="both", which="major", labelsize=FONT_SIZE,
        length=2.6, width=0.65, colors=TEXT, pad=3.0,
    )
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.65)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def plot_overlap(ax, datasets):
    """Show the actual mean and IQR endpoints without clipping the interval."""
    layer_order = ["L1", "L2", "All"]
    y_positions = [2, 1, 0]
    offsets = {"MIMIC-III": 0.14, "MIMIC-IV": -0.14}
    all_values = []

    for data in datasets:
        label = data["label"]
        test = data["overlap"][
            data["overlap"]["split"].astype(str).str.lower() == "test"
        ]
        color = COLORS[label]
        marker = POINT_MARKERS[label]
        for layer, y in zip(layer_order, y_positions):
            rows = test[test["layer"].astype(str) == layer]
            if len(rows) != 1:
                raise ValueError(
                    f"{label}: expected one test overlap row for {layer}"
                )
            row = rows.iloc[0]
            mean = float(row["overlap_fraction_mean"])
            q25 = float(row["overlap_fraction_q25"])
            q75 = float(row["overlap_fraction_q75"])
            if not np.all(np.isfinite([q25, mean, q75])):
                raise ValueError(f"{label}/{layer}: non-finite overlap value")
            if not (0 <= q25 <= q75 <= 1 and 0 <= mean <= 1):
                raise ValueError(f"{label}/{layer}: invalid overlap values")
            all_values.extend([q25, mean, q75])
            yy = y + offsets[label]

            # Draw the quartiles directly: the mean need not be inside the IQR.
            ax.hlines(yy, q25, q75, color=color, linewidth=1.15, zorder=3)
            ax.vlines(
                [q25, q75], yy - 0.045, yy + 0.045,
                color=color, linewidth=0.9, zorder=3,
            )
            ax.scatter(
                [mean], [yy], marker=marker, s=30,
                facecolor=color, edgecolor="white", linewidth=0.65, zorder=4,
            )

    ax.set_yticks(y_positions, ["Layer 1", "Layer 2", "Overall"])
    ax.set_ylim(-0.40, 2.40)
    # Retain the original informative range, expanding only when needed
    # so that no observed mean or interval is hidden.
    xmin = max(0.0, min(0.58, min(all_values) - 0.012))
    xmax = min(1.0, max(0.82, max(all_values) + 0.012))
    ax.set_xlim(xmin, xmax)
    ax.xaxis.set_major_locator(MultipleLocator(0.10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100*x:.0f}"))
    # Both panel groups receive aligned figure-level x-axis labels.
    ax.set_xlabel("")
    ax.set_ylabel("")
    style_axis(ax, grid_axis="x")


def sensitivity_limits(results):
    """Use one common, data-inclusive Jaccard scale for both datasets."""
    values = []
    for result in results:
        values.extend([result["mceg_ja"], result["attention_native_ja"]])
        values.extend(p["ja"] for p in result["curve"])
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite Jaccard value in sensitivity analysis")
    if not np.all((np.asarray(values) >= 0) & (np.asarray(values) <= 1)):
        raise ValueError("Jaccard values must lie in [0, 1]")
    lower = max(0.0, min(0.45, np.floor((min(values)-0.001)*100)/100))
    upper = min(1.0, max(0.48, np.ceil((max(values)+0.001)*100)/100))
    return lower, upper


def plot_sensitivity(ax, data, result, xlim, ylim, show_ylabel=False):
    label = data["label"]
    color = COLORS[label]
    marker = "o"
    curve = result["curve"]
    x = np.asarray([p["x"] for p in curve])
    y = np.asarray([p["ja"] for p in curve])

    # A neutral balance reference, behind all measurements.
    ax.axvline(0.0, color="#D1D5DB", linewidth=0.75, zorder=0)
    ax.axhline(
        result["mceg_ja"], color=color, linestyle=(0, (4, 2)),
        linewidth=1.1, alpha=0.9, zorder=2,
    )
    ax.axvline(
        result["native_x"], color=color, linestyle=(0, (1, 2)),
        linewidth=1.0, alpha=0.95, zorder=1,
    )
    ax.plot(
        x, y, color=color, linewidth=1.45,
        marker=marker, markersize=4.0,
        markerfacecolor="white", markeredgecolor=color,
        markeredgewidth=0.95, zorder=3,
    )
    # The diamond is the measured Attention-top-k result under the
    # CF-EviMed allocation, NOT the CF-EviMed reference Jaccard itself.
    ax.scatter(
        [result["native_x"]], [result["attention_native_ja"]],
        marker="D", s=32, color=color, edgecolor="white",
        linewidth=0.65, zorder=5,
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(
        [np.log2(1 / 3), 0.0, np.log2(3)],
        ["L2-heavy", "Balanced", "L1-heavy"],
    )
    # Four ticks for the current [0.45, 0.48] range; choose a wider
    # interval automatically if other valid CSVs have a larger span.
    span = ylim[1] - ylim[0]
    if span <= 0.05 + 1e-10:
        step = 0.01
    elif span <= 0.10:
        step = 0.02
    elif span <= 0.25:
        step = 0.05
    else:
        step = 0.10
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    if show_ylabel:
        ax.set_ylabel("Patient-level Jaccard", fontsize=FONT_SIZE, labelpad=6)
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.set_title(label, fontsize=FONT_SIZE, fontweight="semibold", pad=8)
    style_axis(ax, grid_axis="y")


def build_summary(datasets, results):
    rows = []
    for data, result in zip(datasets, results):
        label = data["label"]
        test_overlap = data["overlap"][
            data["overlap"]["split"].astype(str).str.lower() == "test"
        ]
        for _, row in test_overlap.iterrows():
            rows.append({
                "dataset": label,
                "panel": "a_edge_overlap",
                "layer": row["layer"],
                "overlap_fraction_mean": row["overlap_fraction_mean"],
                "overlap_fraction_q25": row["overlap_fraction_q25"],
                "overlap_fraction_q75": row["overlap_fraction_q75"],
            })
        for point in result["curve"]:
            rows.append({
                "dataset": label,
                "panel": "b_attention_layer_allocation",
                "allocation_position": point["x"],
                "patient_ja": point["ja"],
                "mceg_patient_ja": result["mceg_ja"],
                "mceg_native_allocation_position": result["native_x"],
                "attention_at_mceg_allocation_ja": result["attention_native_ja"],
                "native_layer_direction": result["direction"],
            })
    return pd.DataFrame(rows)


def create_figure(mimic3_dir, mimic4_dir, out_dir, dpi=600):
    datasets = [
        load_dataset(mimic3_dir, "MIMIC-III"),
        load_dataset(mimic4_dir, "MIMIC-IV"),
    ]
    results = [get_results(d) for d in datasets]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "mathtext.fontset": "dejavusans",
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })

    # Match the final two-column print width, and use explicit axis
    # positions for stable whitespace and baseline alignment.
    fig = plt.figure(figsize=(FIG_WIDTH_CM / 2.54, FIG_HEIGHT_CM / 2.54))
    bottom, top = 0.29, 0.82
    height = top - bottom
    ax_a = fig.add_axes([0.120, bottom, 0.220, height])
    ax_b1 = fig.add_axes([0.445, bottom, 0.228, height])
    ax_b2 = fig.add_axes([0.748, bottom, 0.216, height], sharey=ax_b1)

    plot_overlap(ax_a, datasets)
    ylim = sensitivity_limits(results)
    # Native layer allocation may lie beyond the nine-point sweep.
    # Expand both axes identically rather than dropping that reference.
    xs = [p["x"] for result in results for p in result["curve"]]
    xs.extend(result["native_x"] for result in results)
    pad = 0.26
    xlim = (
        min(np.log2(1/3), min(xs)) - pad,
        max(np.log2(3), max(xs)) + pad,
    )
    plot_sensitivity(ax_b1, datasets[0], results[0], xlim, ylim, show_ylabel=True)
    plot_sensitivity(ax_b2, datasets[1], results[1], xlim, ylim, show_ylabel=False)

    # Independent figure coordinates keep the panel labels outside the
    # plotting area and away from both dataset headings and tick labels.
    panel_kwargs = dict(
        ha="left", va="top", fontsize=PANEL_SIZE,
        fontweight="bold", color=TEXT,
    )
    # Use the same horizontal offset from the first axis of each panel.
    panel_x_offset = 0.059
    fig.text(ax_a.get_position().x0 - panel_x_offset, 0.944, "(a)", **panel_kwargs)
    fig.text(ax_b1.get_position().x0 - panel_x_offset, 0.944, "(b)", **panel_kwargs)

    # Separate legend groups for the two visual encodings. The legend
    # font is the same size as the axes, not a smaller footnote.
    dataset_handles = [
        Line2D([0], [0], color=COLORS[label], marker=POINT_MARKERS[label],
               markeredgecolor="white", markeredgewidth=0.6, linewidth=0,
               markersize=5.1, label=label)
        for label in ("MIMIC-III", "MIMIC-IV")
    ]
    method_handles = [
        Line2D([0], [0], color=REFERENCE, marker="o", linewidth=1.4,
               markersize=4, markerfacecolor="white",
               label="Attention-top-k"),
        Line2D([0], [0], color=REFERENCE, linestyle=(0, (4, 2)),
               linewidth=1.15, label="CF-EviMed"),
        Line2D([0], [0], color=REFERENCE, linestyle=(0, (1, 2)),
               marker="D", markerfacecolor=REFERENCE, markersize=4.2, linewidth=1.05,
               label="Learned allocation"),
    ]

    fig.legend(
        handles=dataset_handles, loc="lower center",
        bbox_to_anchor=(0.230, 0.035), ncol=2,
        frameon=False, fontsize=FONT_SIZE,
        handlelength=0.85, handletextpad=0.4, columnspacing=0.9,
        borderaxespad=0.0,
    )
    fig.legend(
        handles=method_handles, loc="lower center",
        bbox_to_anchor=(0.7045, 0.035), ncol=3,
        frameon=False, fontsize=FONT_SIZE,
        handlelength=1.55, handletextpad=0.45, columnspacing=1.05,
        borderaxespad=0.0,
    )
    fig.text(
        0.230, 0.176, "Edge overlap (%)",
        ha="center", va="center", fontsize=FONT_SIZE, color=TEXT,
    )
    fig.text(
        0.7045, 0.176, "Layer-wise edge allocation",
        ha="center", va="center", fontsize=FONT_SIZE, color=TEXT,
    )

    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    png = out / "Figure2_attention_structure_analysis.png"
    pdf = out / "Figure2_attention_structure_analysis.pdf"
    tif = out / "Figure2_attention_structure_analysis.tiff"

    # Preserve the declared 17.8 x 8.0 cm canvas for predictable journal sizing.
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf)
    fig.savefig(tif, dpi=dpi)
    plt.close(fig)

    summary_path = out / "Figure2_attention_structure_summary.csv"
    build_summary(datasets, results).to_csv(summary_path, index=False)

    caption = (
        "Figure 2. Structural analysis of CF-EviMed and Attention-top-k. "
        "(a) Admission-level overlap fraction between the edge sets selected "
        "by CF-EviMed and Attention-top-k under matched per-admission, per-layer "
        "budgets. Points indicate means and horizontal bars indicate the "
        "interquartile range. (b) Test patient-level Jaccard performance of "
        "Attention-top-k under nine layer-wise edge-budget allocations, while "
        "keeping the total retained edge budget fixed. The horizontal dashed "
        "line indicates CF-EviMed performance. The vertical dotted lines and diamonds "
        "indicate CF-EviMed's learned native layer allocations and the corresponding "
        "Attention-top-k performance. Native layer direction is determined "
        "from mean per-admission layer retention: MIMIC-III is L2-dominant, "
        "whereas MIMIC-IV is L1-dominant. All analyses use seed 1203."
    )
    (out / "Figure2_caption.txt").write_text(caption + "\n", encoding="utf-8")

    print("[FIGURE 2 REVISED]")
    print(f"[PNG] {png}")
    print(f"[PDF] {pdf}")
    print(f"[TIFF] {tif}")
    print(f"[SUMMARY] {summary_path}")
    for data, result in zip(datasets, results):
        print(
            f"[{data['label']}] mean_keep_l1={result['mean_keep_l1']:.6f}; "
            f"mean_keep_l2={result['mean_keep_l2']:.6f}; "
            f"native_direction={result['direction']}; "
            f"native_allocation_x={result['native_x']:.4f}; "
            f"CF-EviMed_JA={result['mceg_ja']:.6f}; "
            f"Attention_at_native_JA={result['attention_native_ja']:.6f}"
        )

    return png, pdf, tif, summary_path


def main():
    parser = argparse.ArgumentParser(
        description="Create publication-layout Figure 2 from existing attention-analysis CSVs (17.8 x 8.0 cm)."
    )
    parser.add_argument("--mimic3-dir", default=DEFAULT_MIMIC3_DIR)
    parser.add_argument("--mimic4-dir", default=DEFAULT_MIMIC4_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    create_figure(args.mimic3_dir, args.mimic4_dir, args.out_dir, args.dpi)


if __name__ == "__main__":
    main()
