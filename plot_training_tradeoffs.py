#!/usr/bin/env python3
"""Plot model-family test-accuracy tradeoffs for both CSDS 465 split protocols.

Input (generated previously by collect_results.py):
    PROJECT/results/comparisons/comparison_metrics.csv

Output (two separate 2-panel figures, PNG and PDF by default):
    PROJECT/results/comparisons/figures/original/
      original_accuracy_parameters_training_time.{png,pdf}
    PROJECT/results/comparisons/figures/pooled_70_15_15/
      pooled_70_15_15_accuracy_parameters_training_time.{png,pdf}

The colored lines connect *all* models within each family in ascending
PARAMETER COUNT, including on the training-time panel. Colored family lines
are NOT mathematically Pareto frontiers: a black dashed line can optionally highlight the
actual globally nondominated points (--show-frontier).

No PyTorch, GPU or SLURM is needed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd

PROTOCOLS = ("original", "pooled_70_15_15")
FAMILIES = ("CNN", "Pure ViT", "ConvViT")
COLORS = {"CNN": "#7B61A8", "Pure ViT": "#3E91FC", "ConvViT": "#4BC077"}
MARKERS = {"CNN": "o", "Pure ViT": "s", "ConvViT": "^"}
SHORT_LABELS = {
    "EEGNet": "EEGNet",
    "Mobile-EEGNet-v2": "Mobile-v2",
    "MobileNet-style CNN v1": "Mobile-v1",
    "LeNet-5": "LeNet-5",
    "Shallow ConvNet": "ShallowConvNet",
    "Deep ConvNet": "DeepConvNet",
    "1M-Conv": "1M-Conv",
    "ResNet-18": "ResNet-18",
}


def format_parameters(value, _pos=None):
    if value >= 1e7:
        return f"{value / 1e6:g}M"
    if value >= 1e6:
        return f"{value / 1e6:g}M"
    if value >= 1e3:
        return f"{value / 1e3:g}K"
    return f"{value:g}"


def model_shortname(row):
    family = row["family"]
    name = str(row.get("display_name", row.get("slug", "Model")))
    if family in ("Pure ViT", "ConvViT"):
        return name.replace("Pure ViT", "Pure").replace("ConvViT", "Conv")
    return name.replace("MobileNet-style CNN v1", "Mobile v1").replace("Mobile-EEGNet-v2", "Mobile v2")


def nondominated(frame, cost_column):
    """Pareto-efficient rows: maximize test accuracy and minimize positive cost."""
    subset = frame.dropna(subset=[cost_column, "accuracy"]).copy()
    subset = subset[(subset[cost_column] > 0) & np.isfinite(subset[cost_column])]
    subset = subset.sort_values([cost_column, "accuracy"], ascending=[True, False])
    keep = []
    best_accuracy = float("-inf")
    for i, row in subset.iterrows():
        if row["accuracy"] > best_accuracy + 1e-12:
            keep.append(i)
            best_accuracy = row["accuracy"]
    return subset.loc[keep].sort_values(cost_column)


def plot_protocol(all_metrics, protocol, root, formats, show_frontier=True, labels=False):
    frame = all_metrics.loc[all_metrics["protocol"] == protocol].copy()
    if frame.empty:
        print(f"WARNING: no rows for {protocol}")
        return

    for c in ("accuracy", "parameters", "total_training_wall_seconds", "epochs_trained"):
        frame[c] = pd.to_numeric(frame[c], errors="coerce") if c in frame else np.nan
    frame["training_hours"] = frame["total_training_wall_seconds"] / 3600.0

    for f in FAMILIES:
        n = int((frame["family"] == f).sum())
        if n != (8 if f == "CNN" else 4):
            print(f"NOTE: {protocol}: {f}: found {n} models (expected {8 if f == 'CNN' else 4}).")

    if "device" in frame:
        cpu_rows = frame[~frame["device"].fillna("").str.lower().str.contains("cuda")]
        if not cpu_rows.empty:
            print(f"WARNING: {protocol}: non-CUDA training timing recorded for: "
                  + ", ".join(cpu_rows["slug"].astype(str)))

    fig, axs = plt.subplots(1, 2, figsize=(16.0, 6.6), sharey=True)
    axes_spec = [
        (axs[0], "parameters", "Number of trainable parameters (log scale)"),
        (axs[1], "training_hours", "Total 500-epoch training wall-clock time (hours)"),
    ]

    for ax, cost, xlabel in axes_spec:
        # Filter absent/non-positive measurements, without inventing values.
        keep = np.isfinite(frame["accuracy"]) & np.isfinite(frame[cost]) & (frame[cost] > 0)
        if cost == "training_hours":
            incomplete = frame[keep & (frame["epochs_trained"] < 500)]
            if not incomplete.empty:
                print(f"WARNING: {protocol}: excluded from 500-epoch time panel (incomplete runs): "
                      + ", ".join(incomplete["slug"].astype(str)))
            keep = keep & (frame["epochs_trained"] >= 500)
        valid = frame.loc[keep].copy()

        for family in FAMILIES:
            group = valid.loc[valid["family"] == family].sort_values(cost)
            if group.empty:
                continue
            xx = group[cost].to_numpy(dtype=float)
            yy = group["accuracy"].to_numpy(dtype=float) * 100
            ax.plot(xx, yy, "-", color=COLORS[family], linewidth=1.65,
                    marker=MARKERS[family], markersize=6.2,
                    markeredgecolor="white", markeredgewidth=0.75,
                    alpha=0.98, zorder=3, label=family)
                    
            # Add labels to CNN models only (exclude Pure ViT and ConvViT)
            if family == "CNN":
                for i, (_, row) in enumerate(group.iterrows()):
                    model_name = str(row.get("display_name", row.get("slug", "")))
                    label = SHORT_LABELS.get(model_name, model_name)
            
                    # Alternate offsets to reduce label overlap
                    offsets = [(5, 6), (5, -10), (-35, 6), (-35, -10)]
                    xytext = offsets[i % len(offsets)]
            
                    ax.annotate(
                        label,
                        xy=(row[cost], row["accuracy"] * 100.0),
                        xytext=xytext,
                        textcoords="offset points",
                        fontsize=8,
                        color="black",
                        alpha=0.95
                    )
                
            if labels:
                for j, (_, row) in enumerate(group.iterrows()):
                    dy = (8 if j % 2 == 0 else -13)
                    ax.annotate(model_shortname(row),
                                (row[cost], row["accuracy"] * 100),
                                xytext=(4, dy), textcoords="offset points",
                                fontsize=7.0, color=COLORS[family], alpha=0.92,
                                bbox=dict(boxstyle="round,pad=.09", fc="white", ec="none", alpha=.55))

        if show_frontier and not valid.empty:
            frontier = nondominated(valid, cost)
            if not frontier.empty:
                ax.plot(frontier[cost], frontier["accuracy"] * 100,
                        color="#222222", linestyle="--", linewidth=1.4,
                        marker="D", markersize=5.3, markerfacecolor="white",
                        markeredgewidth=1.0, alpha=.78, zorder=4,
                        label="Global Pareto frontier")

        ax.axhline(25, color="#888888", linewidth=0.9,
                   linestyle=":", alpha=.68, label="Chance (25%)")
        ax.set(xlabel=xlabel)
        ax.grid(True, linestyle="--", alpha=.20)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{x:.0f}%"))
        if cost == "parameters":
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=8))
            ax.xaxis.set_major_formatter(FuncFormatter(format_parameters))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_title("Test accuracy vs. parameter count", pad=11, fontweight="bold")
        else:
            ax.set_title("Test accuracy vs. training wall-clock time", pad=11, fontweight="bold")

        if valid.empty:
            ax.text(.5, .5, "No valid measurements", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12)

    yv = frame["accuracy"].dropna().to_numpy(dtype=float) * 100
    if yv.size:
        lo = max(0, min(25, float(yv.min())) - 7)
        hi = min(100, max(25, float(yv.max())) + 9)
        if hi - lo < 20:
            hi = min(100, lo + 20)
        axs[0].set_ylim(lo, hi)
    axs[0].set_ylabel("Test accuracy (%)", fontweight="medium")

    legend = [Line2D([0], [0], color=COLORS[f], marker=MARKERS[f],
                     markersize=6, linewidth=2, label=f) for f in FAMILIES]
    if show_frontier:
        legend.append(Line2D([0], [0], color="#222", marker="D", markerfacecolor="white",
                             linestyle="--", linewidth=1.4, label="Global Pareto frontier"))
    # legend.append(Line2D([0], [0], color="#888", linestyle=":", label="Chance (25%)"))

    fig.legend(handles=legend, loc="upper center", ncol=len(legend),
               bbox_to_anchor=(0.5, .935), frameon=False, fontsize=9.8)
    title = ("Original T→E split" if protocol == "original" else "Pooled 70/15/15 split")
    fig.suptitle(f"{title}  |  Accuracy–efficiency tradeoffs by architecture family",
                 y=1.005, fontsize=15.5, fontweight="bold")
    fig.text(.5, -.006, "",
             # "Colored paths connect models in ascending parameter count; they are not necessarily Pareto frontiers. "
             # "Training times include validation/checkpoint overhead.",
             ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, .045, 1, .865), w_pad=2.4)

    out_dir = root / "results" / "comparisons" / "figures" / protocol
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{protocol}_accuracy_parameters_training_time"
    for fmt in formats:
        out_path = base.with_suffix(f".{fmt}")
        fig.savefig(out_path, bbox_inches="tight", dpi=200, facecolor="white")
        print(f"Saved {out_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Folder containing results/comparisons/comparison_metrics.csv")
    parser.add_argument("--formats", default="png,pdf", help="png,pdf,svg (comma-separated)")
    parser.add_argument("--show-frontier", action="store_true", help="Also draw the global nondominated Pareto frontier")
    parser.add_argument("--labels", action="store_true", help="Annotate individual model points")
    args = parser.parse_args()

    formats = [s.strip().lower() for s in args.formats.split(",") if s.strip()]
    if not formats or any(fmt not in {"png", "pdf", "svg"} for fmt in formats):
        parser.error("--formats must contain png, pdf and/or svg")
    project_dir = args.project_dir.resolve()
    file = project_dir / "results" / "comparisons" / "comparison_metrics.csv"
    if not file.exists():
        parser.error(f"Missing {file}. Run python collect_results.py first.")
    metrics = pd.read_csv(file)
    required = {"protocol", "family", "accuracy", "parameters", "total_training_wall_seconds"}
    missing = required - set(metrics.columns)
    if missing:
        parser.error("Required columns missing in comparison_metrics.csv: " + ", ".join(sorted(missing)))
    for protocol in PROTOCOLS:
        plot_protocol(metrics, protocol, project_dir, formats,
                      show_frontier=args.show_frontier, labels=args.labels)


if __name__ == "__main__":
    main()
