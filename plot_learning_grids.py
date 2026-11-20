#!/usr/bin/env python3
"""Regenerate only the four existing model learning-curve grid figures.

Reads results/comparisons/comparison_metrics.csv and comparison_histories.csv
(created by collect_results.py). Does not train models or modify source results.

Run from 465_project/:
    python plot_learning_grids.py

For a custom location:
    python plot_learning_grids.py --project-dir /path/to/465_project
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

PROTOCOLS = ("original", "pooled_70_15_15")
FAMILY_ORDER = {"CNN": 0, "Pure ViT": 1, "ConvViT": 2}
TRAIN = "#9E9E9E"
VAL = "#177AA0"


def set_style():
    # Reproduce the style used by plot_results.py.
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 190,
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.18,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def short_num(value):
    if pd.isna(value):
        return "?"
    value = float(value)
    if value >= 1e6:
        return f"{value / 1e6:.2f}M"
    if value >= 1e3:
        return f"{value / 1e3:.1f}K"
    return str(int(value))


def plot_learning_grid(metrics, histories, protocol, metric, output_dir, formats):
    # Same sorting as the latest learning-grid figures: CNN -> Pure ViT -> ConvViT,
    # and ascending parameter count within each family.
    table = metrics.loc[metrics["protocol"] == protocol].copy()
    table["family_order"] = table["family"].map(FAMILY_ORDER).fillna(99)
    table["parameters"] = pd.to_numeric(table["parameters"], errors="coerce")
    table = table.sort_values(
        ["family_order", "parameters", "slug"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    entries = []
    for _, row in table.iterrows():
        history = histories.loc[
            (histories["protocol"] == protocol) & (histories["slug"] == row["slug"])
        ].sort_values("epoch")
        if not history.empty:
            entries.append((row, history))

    if not entries:
        print(f"No learning histories for {protocol} / {metric}; skipping")
        return

    n_cols = 4
    n_rows = math.ceil(len(entries) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15.3, 3.2 * n_rows), squeeze=False)

    for ax, (row, history) in zip(axes.flat, entries):
        train_col = f"train_{metric}"
        val_col = f"val_{metric}"
        if not {"epoch", train_col, val_col}.issubset(history.columns):
            ax.text(0.5, 0.5, "Missing history columns", ha="center", va="center")
            ax.axis("off")
            continue

        epochs = pd.to_numeric(history["epoch"], errors="coerce")
        train_values = pd.to_numeric(history[train_col], errors="coerce")
        val_values = pd.to_numeric(history[val_col], errors="coerce")
        ax.plot(epochs, train_values, color=TRAIN, lw=1.05, label="Train")
        ax.plot(epochs, val_values, color=VAL, lw=1.20, label="Validation")
        if metric == "accuracy":
            ax.set_ylim(0, 1.03)
            ax.axhline(0.25, ls=":", color="#777777", lw=0.75)
        ax.set_title(f"{row['display_name']} · {short_num(row['parameters'])}", fontsize=9.3)
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())

    for ax in axes.flat[len(entries):]:
        ax.axis("off")

    legend = [
        Line2D([0], [0], color=TRAIN, lw=2, label="Train"),
        Line2D([0], [0], color=VAL, lw=2, label="Validation"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.985),
               ncol=2, frameon=False)
    fig.suptitle(
        f"{protocol.replace('_', ' ')} · {metric.capitalize()} learning curves\n"
        "CNN → Pure ViT → ConvViT (ascending size within each family)",
        y=1.03, fontsize=14, weight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))

    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / f"{protocol}_learning_{metric}_grid"
    for fmt in formats:
        fig.savefig(base.with_suffix(f".{fmt}"), dpi=190,
                    bbox_inches="tight", facecolor="white")
        print(f"Saved {base.with_suffix('.' + fmt)}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Root 465_project directory (default: script's directory)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Results comparison directory containing the two CSVs")
    parser.add_argument("--formats", default="png,pdf",
                        help="Comma-separated output formats (png,pdf,svg)")
    args = parser.parse_args()

    project = args.project_dir.expanduser().resolve()
    comparisons = (args.output_dir.expanduser().resolve() if args.output_dir
                   else project / "results" / "comparisons")
    formats = [s.strip().lower() for s in args.formats.split(",") if s.strip()]
    if not formats or any(fmt not in {"png", "pdf", "svg"} for fmt in formats):
        parser.error("--formats must be a comma-separated subset of png,pdf,svg")

    metrics_file = comparisons / "comparison_metrics.csv"
    histories_file = comparisons / "comparison_histories.csv"
    for path in (metrics_file, histories_file):
        if not path.is_file():
            parser.error(f"Required file not found: {path}. Run collect_results.py first.")

    metrics = pd.read_csv(metrics_file)
    histories = pd.read_csv(histories_file)
    set_style()
    for protocol in PROTOCOLS:
        output_dir = comparisons / "figures" / protocol
        for metric in ("loss", "accuracy"):
            plot_learning_grid(metrics, histories, protocol, metric, output_dir, formats)

    print("Done. Four learning-grid figures regenerated (each in the selected formats).")


if __name__ == "__main__":
    main()
