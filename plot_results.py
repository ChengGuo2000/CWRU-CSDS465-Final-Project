#!/usr/bin/env python3
"""Generate CPU-only comparison figures for completed CNN, Pure ViT, and ConvViT runs.

First run collect_results.py, then:
    python plot_results.py

Writes all figures under results/comparisons/figures/. Original T->E and
pooled 70/15/15 protocols are plotted separately, except the explicitly
labelled cross-protocol descriptive comparison.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # works on HPC login/CPU nodes without a graphical display
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from collect_results import PROTOCOLS, SUBJECTS, pareto_frame

PALETTE = {"CNN": "#1976A3", "Pure ViT": "#D17B19", "ConvViT": "#368967"}
MARKERS = {"CNN": "o", "Pure ViT": "s", "ConvViT": "^"}
TRAIN = "#9E9E9E"
VAL = "#177AA0"


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 190,
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.18,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def clean_text(s: str):
    return str(s).replace("_", " ")


def short_num(val):
    if pd.isna(val):
        return "?"
    num = float(val)
    if num >= 1e6:
        return f"{num / 1e6:.2f}M"
    if num >= 1e3:
        return f"{num / 1e3:.1f}K"
    return str(int(num))


def save(fig, base: Path, formats: list[str], dpi=190):
    base.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(base.with_suffix("." + fmt), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {base} ({', '.join(formats)})")


def sorted_protocol(metrics: pd.DataFrame, protocol: str):
    data = metrics.loc[metrics["protocol"] == protocol].copy()
    return data.sort_values(["parameters", "family", "slug"]).reset_index(drop=True)


def matching_history(histories: pd.DataFrame, protocol, slug):
    if histories.empty:
        return histories
    return histories.loc[(histories["protocol"] == protocol) & (histories["slug"] == slug)].sort_values("epoch")


def plot_learning_grid(metrics, histories, protocol, metric, out, formats):
    """Group CNN, Pure ViT, and ConvViT; sort by parameters within each group."""

    table = sorted_protocol(metrics, protocol)

    # Display CNN first, then Pure ViT, then ConvViT
    family_order = {
        "CNN": 0,
        "Pure ViT": 1,
        "ConvViT": 2
    }

    # Sort by model family, then ascending parameter count
    table["family_order"] = table["family"].map(family_order).fillna(99)

    table = table.sort_values(
        ["family_order", "parameters", "slug"],
        ascending=[True, True, True]
    ).reset_index(drop=True)
    entries = [(r, matching_history(histories, protocol, r["slug"])) for _, r in table.iterrows()]
    entries = [(r, h) for r, h in entries if not h.empty]
    if not entries:
        return
    n_cols = 4
    n_rows = math.ceil(len(entries) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15.3, 3.2 * n_rows), squeeze=False)
    for ax, (row, h) in zip(axes.flat, entries):
        train_col = f"train_{metric}"
        val_col = f"val_{metric}"
        if not {"epoch", train_col, val_col}.issubset(h.columns):
            ax.text(0.5, 0.5, "Missing history columns", ha="center", va="center")
            ax.axis("off")
            continue
        epochs = pd.to_numeric(h["epoch"], errors="coerce")
        tr = pd.to_numeric(h[train_col], errors="coerce")
        va = pd.to_numeric(h[val_col], errors="coerce")
        ax.plot(epochs, tr, color=TRAIN, lw=1.05, label="Train")
        ax.plot(epochs, va, color=VAL, lw=1.20, label="Validation")
        if metric == "accuracy":
            ax.set_ylim(0, 1.03)
            ax.axhline(0.25, ls=":", color="#777777", lw=0.75)
        ax.set_title(f"{row['display_name']} · {short_num(row['parameters'])}", fontsize=9.3)
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
    for ax in axes.flat[len(entries):]:
        ax.axis("off")
    legend = [Line2D([0], [0], color=TRAIN, lw=2, label="Train"),
              Line2D([0], [0], color=VAL, lw=2, label="Validation")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=2, frameon=False)
    fig.suptitle(
        f"{protocol.replace('_', ' ')} · {metric.capitalize()} learning curves\n"
        "CNN → Pure ViT → ConvViT (ascending size within each family)",
        y=1.03,
        fontsize=14,
        weight="bold"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save(fig, out / f"{protocol}_learning_{metric}_grid", formats)


def plot_learning_overlay(metrics, histories, protocol, metric, out, formats):
    """Validation curves from every model on the same axes with size-ordered legend."""
    table = sorted_protocol(metrics, protocol)
    fig, ax = plt.subplots(figsize=(12.8, 6.3))
    colors = plt.get_cmap("turbo")(np.linspace(0.05, 0.9, max(2, len(table))))
    available = 0
    for (i, (_, r)) in enumerate(table.iterrows()):
        h = matching_history(histories, protocol, r["slug"])
        if h.empty or f"val_{metric}" not in h: continue
        xs = pd.to_numeric(h["epoch"], errors="coerce")
        ys = pd.to_numeric(h[f"val_{metric}"], errors="coerce")
        ax.plot(xs, ys, lw=1.45, alpha=0.89, color=colors[i],
                label=f"{r['display_name']} · {short_num(r['parameters'])}")
        available += 1
    if available == 0:
        plt.close(fig)
        return
    if metric == "accuracy":
        ax.set_ylim(0, 1.025)
        ax.axhline(.25, color="gray", ls="--", lw=.9, alpha=.6)
    ax.set(xlabel="Epoch", ylabel=f"Validation {metric}",
           title=f"All models · validation {metric} · {protocol.replace('_', ' ')}")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, .5), frameon=False,
              fontsize=8, title="Ascending parameter count", title_fontsize=9)
    fig.tight_layout()
    save(fig, out / f"{protocol}_learning_{metric}_overlay", formats)


def plot_subject_heatmap(metrics, subjects, protocol, out, formats):
    table = sorted_protocol(metrics, protocol)
    if subjects.empty or table.empty: return
    part = subjects.loc[subjects["protocol"] == protocol].copy()
    if part.empty: return
    mat = []
    for _, r in table.iterrows():
        sp = part.loc[part["slug"] == r["slug"]]
        look = dict(zip(sp["subject"], pd.to_numeric(sp["accuracy"], errors="coerce")))
        mat.append([look.get(s, np.nan) for s in SUBJECTS])
    data = np.array(mat, dtype=float)
    masked = np.ma.masked_invalid(data)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#E6E6E6")
    fig, ax = plt.subplots(figsize=(11.6, max(5.5, len(table) * .47 + 1.2)))
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(9), SUBJECTS)
    ax.set_yticks(range(len(table)),
                  [f"{r['display_name']} ({short_num(r['parameters'])})" for _, r in table.iterrows()])
    for i in range(len(table)):
        for j in range(9):
            if np.isfinite(data[i, j]):
                ax.text(j, i, f"{data[i,j]*100:.0f}", ha="center", va="center",
                        color="white" if data[i,j] > .60 else "#23313D", fontsize=8)
    ax.grid(False)
    ax.set(xlabel="Subject", ylabel="Models sorted by parameter count",
           title=f"Per-subject test accuracy (%) · {protocol.replace('_', ' ')}")
    bar = fig.colorbar(im, ax=ax, shrink=.90, pad=.025)
    bar.set_label("Accuracy")
    fig.tight_layout()
    save(fig, out / f"{protocol}_subject_accuracy_heatmap", formats)


def plot_subject_profiles(metrics, subjects, protocol, out, formats, top_n=7):
    table = sorted_protocol(metrics, protocol)
    if subjects.empty or table.empty: return
    table = table.loc[table["accuracy"].notna()].sort_values("accuracy", ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(11.3, 5.3))
    found = 0
    for _, r in table.iterrows():
        sub = subjects.loc[(subjects["protocol"] == protocol) & (subjects["slug"] == r["slug"])]
        look = dict(zip(sub["subject"], pd.to_numeric(sub["accuracy"], errors="coerce")))
        vals = [look.get(s, np.nan) for s in SUBJECTS]
        if not np.any(np.isfinite(vals)):
            continue
        ax.plot(SUBJECTS, vals, "-o", lw=1.5, markersize=4.2,
                label=f"{r['display_name']} ({short_num(r['parameters'])})")
        found += 1
    if not found:
        plt.close(fig);return
    ax.axhline(0.25, linestyle="--", color="gray", alpha=.7, label="Chance (25%)")
    ax.set(xlabel="Subject", ylabel="Test accuracy", ylim=(0, 1.025),
           title=f"Across the nine subjects · top {found} models by overall test accuracy · {protocol.replace('_', ' ')}")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), fontsize=8.5, frameon=False)
    fig.tight_layout()
    save(fig, out / f"{protocol}_subject_accuracy_profiles", formats)


def plot_accuracy_by_size(metrics, protocol, out, formats):
    table = sorted_protocol(metrics, protocol)
    good = table.dropna(subset=["accuracy", "parameters"])
    if good.empty: return
    fig, ax = plt.subplots(figsize=(12, max(6, len(good)*.36 + 1.4)))
    ys = np.arange(len(good))
    colors = [PALETTE[r["family"]] for _, r in good.iterrows()]
    ax.barh(ys, good["accuracy"] * 100, color=colors, height=.69)
    ax.set_yticks(ys, [f"{r['display_name']} ({short_num(r['parameters'])})" for _, r in good.iterrows()])
    ax.invert_yaxis()
    ax.set(xlabel="Test accuracy (%)", xlim=(0, max(100, float(good["accuracy"].max()*105))),
           title=f"Model test accuracy · sorted by trainable parameter count · {protocol.replace('_', ' ')}")
    ax.axvline(25, color="#777", ls="--", lw=.9)
    for i, value in enumerate(good["accuracy"]):
        ax.text(float(value*100)+.6, i, f"{value*100:.1f}%", va="center", fontsize=8.5)
    ax.legend(handles=[Line2D([0], [0], lw=7, color=val, label=name) for name, val in PALETTE.items()],
              loc="lower right", frameon=False)
    fig.tight_layout()
    save(fig, out / f"{protocol}_accuracy_by_model_size", formats)


def plot_pareto(metrics, protocol, out, formats):
    part = sorted_protocol(metrics, protocol)
    if part.empty: return
    options = [
        ("parameters", "Trainable parameters", 1.0),
        ("macs_per_trial", "Estimated MACs per trial (millions)", 1e6),
        ("cpu_latency_ms_median", "CPU inference latency (ms, median)", 1.0),
        ("gpu_latency_ms_median", "GPU inference latency (ms, median)", 1.0),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(15.5, 11.0), squeeze=False)
    for ax, (metric, x_label, scale) in zip(axs.flat, options):
        if metric not in part:
            ax.text(.5,.5,"Metric unavailable",ha="center",va="center",transform=ax.transAxes)
            continue
        plotted = 0
        for family, group in part.groupby("family"):
            data = group.copy()
            xx = pd.to_numeric(data[metric], errors="coerce") / scale
            yy = pd.to_numeric(data["accuracy"], errors="coerce") * 100
            valid = np.isfinite(xx) & (xx > 0) & np.isfinite(yy)
            if valid.any():
                ax.scatter(xx[valid], yy[valid], s=62,
                           marker=MARKERS[family], color=PALETTE[family], alpha=.84,
                           label=family, edgecolors="white", linewidths=.5, zorder=3)
                plotted += int(valid.sum())
        if not plotted:
            ax.text(.5,.5,"No valid measurements", ha="center", va="center", transform=ax.transAxes)
            ax.set(title=x_label)
            continue
        frontier = pareto_frame(part, metric)
        if not frontier.empty:
            fx = pd.to_numeric(frontier[metric], errors="coerce") / scale
            fy = pd.to_numeric(frontier["accuracy"], errors="coerce") * 100
            ax.plot(fx, fy, "k--", lw=1.45, alpha=.75, zorder=2, label="Pareto frontier")
            for (_, row), x, y in zip(frontier.iterrows(), fx, fy):
                ax.annotate(row["display_name"], (x,y), xytext=(5,6), textcoords="offset points",
                            fontsize=7.5, color="#222222", alpha=.92)
        ax.axhline(25, ls=":", color="#888888", lw=.9)
        ax.set_xscale("log")
        ax.set(xlabel=x_label + " (log scale)", ylabel="Test accuracy (%)",
               ylim=(max(0, float(part["accuracy"].min()*100)-8), min(101, float(part["accuracy"].max()*100)+10)))
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle(f"Accuracy–efficiency Pareto frontiers · {protocol.replace('_', ' ')}",
                 fontsize=16, weight="bold", y=.995)
    fig.tight_layout(rect=(0, 0, 1, .97))
    save(fig, out / f"{protocol}_pareto_four_metrics", formats)


def plot_capacity_groups(metrics, protocol, out, formats):
    table = sorted_protocol(metrics, protocol)
    tiers = ["~10K", "~100K", "~1M", "~10M"]
    fig, axs = plt.subplots(2,2,figsize=(14.5,9.0))
    exists = False
    for ax,tier in zip(axs.flat, tiers):
        group = table.loc[table["size_tier"] == tier].sort_values("parameters")
        if group.empty:
            ax.text(.5,.5,"No models",ha="center",va="center",transform=ax.transAxes)
            ax.set_title(tier); continue
        exists = True
        labels = [r["display_name"] for _, r in group.iterrows()]
        xs = np.arange(len(group))
        bars = ax.bar(xs, group["accuracy"].astype(float)*100,
                      color=[PALETTE[r["family"]] for _,r in group.iterrows()], width=.65)
        ax.set_xticks(xs, [f"{s}\n{short_num(p)}" for s,p in zip(labels,group["parameters"])], rotation=20, ha="right", fontsize=8.5)
        ax.set(title=tier + " model capacity", ylabel="Accuracy (%)", ylim=(0,100))
        ax.axhline(25, ls=":", color="gray", lw=.8)
        for b,val in zip(bars,group["accuracy"]):
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.1, f"{float(val)*100:.1f}",ha="center",fontsize=8)
    if not exists:
        plt.close(fig);return
    fig.suptitle(f"CNN vs ViT vs ConvViT · size-matched tiers · {protocol.replace('_', ' ')}",fontsize=15,weight="bold")
    fig.tight_layout(rect=(0,0,1,.965))
    save(fig, out / f"{protocol}_size_tier_accuracy", formats)


def plot_cross_protocol(metrics, out, formats):
    left = metrics.loc[metrics["protocol"] == "original", ["slug", "display_name", "parameters", "accuracy"]].copy()
    right = metrics.loc[metrics["protocol"] == "pooled_70_15_15", ["slug", "accuracy"]].copy()
    if left.empty or right.empty: return
    joined = left.merge(right, on="slug", how="inner", suffixes=("_original", "_pooled"))
    joined = joined.sort_values("parameters")
    if joined.empty: return
    fig, ax = plt.subplots(figsize=(12.0, max(6, .43*len(joined)+1.5)))
    for i, r in enumerate(joined.itertuples(index=False)):
        x1 = float(r.accuracy_original)*100
        x2 = float(r.accuracy_pooled)*100
        ax.plot([x1,x2],[i,i],color="#C7C7C7",lw=1.3,zorder=1)
        ax.scatter(x1,i,color="#1976A3",s=42,zorder=2)
        ax.scatter(x2,i,color="#D17B19",s=42,zorder=2)
    ax.set_yticks(np.arange(len(joined)), [f"{r.display_name} ({short_num(r.parameters)})" for r in joined.itertuples(index=False)])
    ax.invert_yaxis()
    ax.set(xlabel="Test accuracy (%)", title="Descriptive comparison: original T→E vs pooled 70/15/15")
    ax.axvline(25, color="gray", ls=":", lw=.8)
    ax.legend(handles=[Line2D([0],[0],marker="o",linestyle="None",color="#1976A3",label="Original T→E"),
                       Line2D([0],[0],marker="o",linestyle="None",color="#D17B19",label="Pooled 70/15/15")],
              loc="lower right",frameon=False)
    fig.text(.5,-.005,"Different evaluation protocols and test sets; gaps are descriptive, not matched-test improvements.",
             ha="center",fontsize=9,color="#555555")
    fig.tight_layout()
    save(fig, out / "cross_protocol_accuracy_comparison", formats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory with comparison_metrics.csv created by collect_results.py")
    parser.add_argument("--formats", default="png,pdf", help="Comma-separated output types: png,pdf")
    args = parser.parse_args()
    project = args.project_dir.expanduser().resolve()
    directory = args.output_dir.expanduser().resolve() if args.output_dir else project / "results" / "comparisons"
    formats = [s.strip().lower() for s in args.formats.split(",") if s.strip()]
    if not formats or any(s not in ("png", "pdf", "svg") for s in formats):
        parser.error("--formats must be png,pdf,svg or a comma-separated subset")
    metric_path = directory / "comparison_metrics.csv"
    if not metric_path.is_file():
        raise SystemExit(f"Missing {metric_path}; run 'python collect_results.py' first")
    set_style()
    metrics = pd.read_csv(metric_path)
    histories_path = directory / "comparison_histories.csv"
    subjects_path = directory / "comparison_subjects.csv"
    histories = (pd.read_csv(histories_path) if histories_path.exists() and histories_path.stat().st_size else pd.DataFrame())
    subjects = (pd.read_csv(subjects_path) if subjects_path.exists() and subjects_path.stat().st_size else pd.DataFrame())
    figures = directory / "figures"
    for protocol in PROTOCOLS:
        if metrics.loc[metrics["protocol"] == protocol].empty:
            print(f"No results for {protocol}, skipping")
            continue
        output = figures / protocol
        for metric in ("loss", "accuracy"):
            plot_learning_grid(metrics, histories, protocol, metric, output, formats)
            plot_learning_overlay(metrics, histories, protocol, metric, output, formats)
        plot_subject_heatmap(metrics, subjects, protocol, output, formats)
        plot_subject_profiles(metrics, subjects, protocol, output, formats)
        plot_accuracy_by_size(metrics, protocol, output, formats)
        plot_pareto(metrics, protocol, output, formats)
        plot_capacity_groups(metrics, protocol, output, formats)
    plot_cross_protocol(metrics, figures, formats)
    print(f"All figures are in {figures}")


if __name__ == "__main__":
    main()
