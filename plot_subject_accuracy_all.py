#!/usr/bin/env python3
"""Plot all 16 CNN/Pure ViT/ConvViT subject-accuracy profiles for both splits.

Reads the consolidated tables created by collect_results.py:
    results/comparisons/comparison_metrics.csv
    results/comparisons/comparison_subjects.csv

Overwrites exactly the two existing profile figures (PNG and PDF):
    results/comparisons/figures/original/original_subject_accuracy_profiles.*
    results/comparisons/figures/pooled_70_15_15/
        pooled_70_15_15_subject_accuracy_profiles.*

No GPU, PyTorch, SLURM, checkpoint loading, or model training is required.

Usage, from the project root:
    python plot_subject_accuracy_all.py
    python plot_subject_accuracy_all.py --project-dir /home/cxg438/465_project
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

SUBJECTS = [f"A{i:02d}" for i in range(1, 10)]
PROTOCOLS = {
    "original": "Original T→E split",
    "pooled_70_15_15": "Pooled 70/15/15 split",
}
# Use fixed family order and consistent marker shapes across both figures.
FAMILIES = ("CNN", "Pure ViT", "ConvViT")
MARKERS = {"CNN": "o", "Pure ViT": "s", "ConvViT": "^"}
LINE_STYLES = {"CNN": "-", "Pure ViT": "--", "ConvViT": "-."}

# Exact model identifiers from collect_results.py. This also allows the script
# to detect stale/incomplete comparison tables rather than silently plotting 7.
EXPECTED_MODELS = {
    "CNN": (
        "eegnet", "mobile_eggnet_v2", "mobile_eegnet", "lenet5",
        "shallow_convnet", "deep_convnet", "1m_conv", "resnet18",
    ),
    "Pure ViT": ("purevit_10k", "purevit_100k", "purevit_1m", "purevit_10m"),
    "ConvViT": ("convvit_10k", "convvit_100k", "convvit_1m", "convvit_10m"),
}


def format_size(value: float) -> str:
    """Show a readable parameter count alongside each legend entry."""
    if not np.isfinite(value):
        return "?"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(int(value))


def normalize_subject(value) -> str:
    """Accept A01, 01, 1, or 1.0 as subject A01."""
    txt = str(value).strip().upper()
    if txt.startswith("A"):
        txt = txt[1:]
    try:
        number = int(float(txt))
        if 1 <= number <= 9:
            return f"A{number:02d}"
    except (TypeError, ValueError):
        pass
    return str(value).strip().upper()


def read_tables(comparison_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_path = comparison_dir / "comparison_metrics.csv"
    subject_path = comparison_dir / "comparison_subjects.csv"
    missing = [str(p) for p in (metric_path, subject_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing consolidated CSV files:\n  " + "\n  ".join(missing)
            + "\nRun 'python collect_results.py' from the project root first."
        )

    metrics = pd.read_csv(metric_path)
    subjects = pd.read_csv(subject_path)
    for name, table, needed in (
        ("comparison_metrics.csv", metrics, {"protocol", "family", "slug", "display_name", "parameters"}),
        ("comparison_subjects.csv", subjects, {"protocol", "slug", "subject", "accuracy"}),
    ):
        missing_cols = needed - set(table.columns)
        if missing_cols:
            raise ValueError(f"{name} is missing columns: {sorted(missing_cols)}")

    metrics["parameters"] = pd.to_numeric(metrics["parameters"], errors="coerce")
    subjects["accuracy"] = pd.to_numeric(subjects["accuracy"], errors="coerce")
    subjects["subject"] = subjects["subject"].map(normalize_subject)
    return metrics, subjects


def ordered_models(metrics: pd.DataFrame, subjects: pd.DataFrame, protocol: str) -> list[tuple[pd.Series, np.ndarray]]:
    """Select all 16 expected models, ordered by family then parameter count."""
    here = metrics.loc[metrics["protocol"] == protocol].copy()
    sub_here = subjects.loc[subjects["protocol"] == protocol].copy()

    expected = {slug for group in EXPECTED_MODELS.values() for slug in group}
    available = set(here["slug"].astype(str))
    missing_models = sorted(expected - available)
    if missing_models:
        raise ValueError(
            f"{protocol}: {len(missing_models)} of 16 models are missing from comparison_metrics.csv:\n"
            + "  " + ", ".join(missing_models)
            + "\nRe-run 'python collect_results.py' after verifying all model summaries."
        )

    result: list[tuple[pd.Series, np.ndarray]] = []
    for family in FAMILIES:
        slugs = EXPECTED_MODELS[family]
        family_rows = here.loc[here["slug"].isin(slugs)].sort_values(["parameters", "slug"])
        if len(family_rows) != len(slugs):
            raise ValueError(f"{protocol}/{family}: expected {len(slugs)} unique model summaries")
        for _, model in family_rows.iterrows():
            data = sub_here.loc[sub_here["slug"] == model["slug"], ["subject", "accuracy"]]
            if data["subject"].duplicated().any():
                raise ValueError(f"{protocol}/{model['slug']}: duplicate subject entries")
            values = data.set_index("subject")["accuracy"].reindex(SUBJECTS)
            if values.isna().any():
                absent = list(values.index[values.isna()])
                raise ValueError(
                    f"{protocol}/{model['slug']}: missing or invalid subject accuracies for {absent}. "
                    "Check the model's *_subject_results.csv and rerun collect_results.py."
                )
            arr = values.to_numpy(dtype=float)
            if np.any((arr < 0) | (arr > 1)):
                raise ValueError(f"{protocol}/{model['slug']}: accuracy must be a fraction in [0, 1]")
            result.append((model, arr))
    return result


def plot_protocol(metrics: pd.DataFrame, subjects: pd.DataFrame, protocol: str, comparison_dir: Path) -> None:
    models = ordered_models(metrics, subjects, protocol)
    out_dir = comparison_dir / "figures" / protocol
    out_dir.mkdir(parents=True, exist_ok=True)
    out_base = out_dir / f"{protocol}_subject_accuracy_profiles"

    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 14, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.alpha": 0.18, "savefig.dpi": 220,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    # Use distinct colors within each family and consistent colors across protocols.
    color_maps = {
        "CNN": plt.get_cmap("tab10"),
        "Pure ViT": plt.get_cmap("Blues"),
        "ConvViT": plt.get_cmap("Greens"),
    }
    family_index = {family: 0 for family in FAMILIES}
    count_per_family = {k: len(v) for k, v in EXPECTED_MODELS.items()}

    fig, ax = plt.subplots(figsize=(15.2, 7.2))
    positions = np.arange(len(SUBJECTS))
    for row, scores in models:
        family = str(row["family"])
        idx = family_index[family]
        family_index[family] += 1
        if family == "CNN":
            color = color_maps[family](idx % 10)
        else:
            color = color_maps[family](0.48 + (0.48 * idx / max(1, count_per_family[family] - 1)))
        label = f"{row['display_name']} ({format_size(row['parameters'])})"
        ax.plot(
            positions, scores, color=color, lw=1.6, alpha=0.88,
            marker=MARKERS[family], markersize=4.7,
            linestyle=LINE_STYLES[family], label=label,
        )

    ax.axhline(0.25, linestyle="--", color="#777777", alpha=0.7, lw=1.3, label="Chance (25%)")
    ax.set_xticks(positions, SUBJECTS)
    ax.set_ylim(0, 1.025)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.set_xlabel("Subject")
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"Across the nine subjects · all 16 models · {PROTOCOLS[protocol]}", pad=12)
    ax.grid(True, axis="both", color="#bfc7ce")
    ax.set_axisbelow(True)

    # Full legend on the right: 8 CNN, 4 Pure ViT, 4 ConvViT, then chance.
    ax.legend(
        loc="center left", bbox_to_anchor=(1.015, 0.5), frameon=False,
        title="Architecture (ascending size within family)", title_fontsize=10,
        fontsize=9.1, labelspacing=0.7, handlelength=2.5,
    )
    fig.tight_layout()
    for extension in ("png", "pdf"):
        dest = out_base.with_suffix("." + extension)
        fig.savefig(dest, dpi=220, bbox_inches="tight", facecolor="white")
        print(f"Saved {dest}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-dir", type=Path, default=Path(__file__).resolve().parent,
        help="Project root containing results/comparisons/ (default: script's folder)",
    )
    args = parser.parse_args()
    comparison_dir = args.project_dir.expanduser().resolve() / "results" / "comparisons"
    metrics, subjects = read_tables(comparison_dir)
    for protocol in PROTOCOLS:
        plot_protocol(metrics, subjects, protocol, comparison_dir)
    print("Done: both subject accuracy profile figures contain all 16 models.")


if __name__ == "__main__":
    main()
