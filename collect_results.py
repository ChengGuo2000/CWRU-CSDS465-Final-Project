#!/usr/bin/env python3
"""Collect completed CSDS-465 CNN and ViT experiments into comparison tables.

Only reads results already written by the existing training pipeline.
No CUDA, checkpoints, original EEG CSVs, or large files required.

Example:
    cd ~/465_project
    python collect_results.py
    python collect_results.py --project-dir /home/cxg438/465_project
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

CNN_NAMES = {
    "resnet18": "ResNet-18",
    "deep_convnet": "Deep ConvNet",
    "shallow_convnet": "Shallow ConvNet",
    "eegnet": "EEGNet",
    "lenet5": "LeNet-5",
    "mobile_eegnet": "MobileNet-style CNN v1",
    "mobile_eggnet_v2": "Mobile-EEGNet-v2",
    "1m_conv": "1M-Conv",
}
SIZES = ("10k", "100k", "1m", "10m")
VIT_FAMILIES = ("purevit", "convvit")
PROTOCOLS = ("original", "pooled_70_15_15")
SUBJECTS = [f"A{i:02d}" for i in range(1, 10)]

# Fixed order and explicit result paths prevent accidental ingestion of
# unrelated experiments, temporary results, or comparison-summary files.
def expected_runs(results_root: Path):
    for protocol in PROTOCOLS:
        for slug, display in CNN_NAMES.items():
            parent = (results_root / slug if protocol == "original"
                      else results_root / "pooled_70_15_15" / slug)
            yield dict(protocol=protocol, family="CNN", slug=slug,
                       display_name=display, directory=parent)
        for family in VIT_FAMILIES:
            for size in SIZES:
                slug = f"{family}_{size}"
                display = f"{'Pure ViT' if family == 'purevit' else 'ConvViT'} ({size.upper()})"
                parent = results_root / "vit_study" / protocol / slug
                yield dict(protocol=protocol,
                           family="Pure ViT" if family == "purevit" else "ConvViT",
                           slug=slug, display_name=display, directory=parent)


def read_metrics(directory: Path, slug: str):
    csv_file = directory / f"{slug}_summary.csv"
    json_file = directory / f"{slug}_summary.json"
    if csv_file.is_file():
        frame = pd.read_csv(csv_file)
        if frame.empty:
            raise ValueError(f"Empty summary: {csv_file}")
        return frame.iloc[0].to_dict(), csv_file
    if json_file.is_file():
        with json_file.open(encoding="utf-8") as f:
            return json.load(f), json_file
    return None, csv_file


def normalized_subject(value):
    text = str(value).strip().upper()
    if text.startswith("A"):
        tail = text[1:]
    else:
        tail = text
    try:
        val = int(float(tail))
        if 1 <= val <= 9:
            return f"A{val:02d}"
    except (TypeError, ValueError):
        pass
    return text


def classify_tier(n):
    try:
        n = float(n)
    except (ValueError, TypeError):
        return "unknown"
    if not np.isfinite(n) or n <= 0:
        return "unknown"
    targets = np.array([1e4, 1e5, 1e6, 1e7], dtype=float)
    return ["~10K", "~100K", "~1M", "~10M"][int(np.argmin(abs(np.log10(targets) - np.log10(n))))]


def metric_number(row, name):
    val = row.get(name, np.nan)
    try:
        value = float(val)
    except (ValueError, TypeError):
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def pareto_frame(table: pd.DataFrame, cost_column: str):
    """Return genuine nondominated points (minimize cost, maximize accuracy)."""
    if table.empty or cost_column not in table:
        return table.iloc[0:0].copy()
    candidates = table.copy()
    candidates["_cost"] = pd.to_numeric(candidates[cost_column], errors="coerce")
    candidates["_accuracy"] = pd.to_numeric(candidates["accuracy"], errors="coerce")
    candidates = candidates.loc[
        np.isfinite(candidates["_cost"]) & (candidates["_cost"] > 0)
        & np.isfinite(candidates["_accuracy"])
    ].sort_values(["_cost", "_accuracy"], ascending=[True, False])
    if candidates.empty:
        return candidates.drop(columns=["_cost", "_accuracy"])
    keep = []
    max_accuracy = -float("inf")
    for idx, r in candidates.iterrows():
        # Equal accuracy at higher cost is dominated; equal cost lower accuracy is dominated.
        if r["_accuracy"] > max_accuracy + 1e-12:
            keep.append(idx)
            max_accuracy = r["_accuracy"]
    return candidates.loc[keep].drop(columns=["_cost", "_accuracy"])


def format_float(value, digits=3, unit=""):
    if pd.isna(value):
        return "—"
    return f"{float(value):,.{digits}f}{unit}"


def pct(value):
    return "—" if pd.isna(value) else f"{float(value) * 100:.2f}%"


def fmt_int(value):
    return "—" if pd.isna(value) else f"{int(float(value)):,}"


def fmt_macs(value):
    return "—" if pd.isna(value) else f"{float(value) / 1e6:,.2f} M"


def markdown_table(frame: pd.DataFrame):
    if frame.empty:
        return "(no completed results found)"
    cols = [str(c) for c in frame.columns]
    rows = frame.fillna("—").astype(str).values.tolist()
    def safe(s):
        return str(s).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(safe, cols)) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    lines.extend("| " + " | ".join(map(safe, r)) + " |" for r in rows)
    return "\n".join(lines)


def formatted_summary(subset: pd.DataFrame):
    cols = [
        "Model", "Family", "Params", "Accuracy", "Macro-F1", "Kappa", "MACs/trial",
        "Weights (MiB)", "CPU (ms)", "GPU (ms)", "Train (h)", "Best/Total epoch",
        "Train/Val/Test", "Device",
    ]
    rows = []
    for _, r in subset.iterrows():
        best, epochs = r.get("best_checkpoint_epoch"), r.get("epochs_trained")
        epoch_txt = f"{fmt_int(best)}/{fmt_int(epochs)}"
        splits_txt = "/".join(fmt_int(r.get(k)) for k in ("train_trials", "val_trials", "test_trials"))
        wall = r.get("total_training_wall_seconds")
        rows.append([
            r["display_name"], r["family"], fmt_int(r.get("parameters")),
            pct(r.get("accuracy")), pct(r.get("macro_f1")), format_float(r.get("kappa"), 3),
            fmt_macs(r.get("macs_per_trial")), format_float(r.get("weight_size_mib"), 2),
            format_float(r.get("cpu_latency_ms_median"), 3),
            format_float(r.get("gpu_latency_ms_median"), 3),
            format_float(wall / 3600 if pd.notna(wall) else np.nan, 2),
            epoch_txt, splits_txt, str(r.get("device", "—")),
        ])
    return pd.DataFrame(rows, columns=cols)


def write_protocol_report(subset: pd.DataFrame, protocol: str, out: Path):
    if subset.empty:
        return
    formatted = formatted_summary(subset)
    header = ("Original T→E session evaluation" if protocol == "original"
              else "Pooled 70/15/15 evaluation")
    notes = [
        f"# {header}", "",
        f"Models with final summaries: **{len(subset)}** (expected 16).",
        "", "## Combined model, performance, and efficiency table", "",
        markdown_table(formatted), "",
        "**Ordering:** ascending number of trainable parameters. ",
        "**Accuracy / Macro-F1:** percentages. **Latency:** median inference time for batch size 1. ",
        "**Train (h):** measured total training wall-clock time.", "",
        "## Interpretation notes", "",
        "- Original and pooled protocols use different test sets; compare models within a protocol first.",
        "- GPU latency comparisons are meaningful only if the GPU hardware and timing conditions match.",
        "- Recorded MAC estimates can be partial (especially for Transformer attention operations); inspect the estimator field in the raw CSV.",
        "- CPU inference times may vary with cluster node type and contention.",
        "- The pooled CSVs may use trial-level rather than recording-run-grouped splitting if run IDs were unavailable.",
        "- All displayed test metrics are read from existing model summaries; this script does not recompute or retrain them.",
    ]
    content = "\n".join(notes) + "\n"
    (out / f"summary_{protocol}.md").write_text(content, encoding="utf-8")
    (out / f"summary_{protocol}.txt").write_text(
        f"{header}\n\n" + formatted.to_string(index=False) + "\n", encoding="utf-8")


def collect(project_dir: Path, output_dir: Path):
    results = project_dir / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    master, history_rows, subject_rows = [], [], []
    missing, notes = [], []
    for spec in expected_runs(results):
        slug, directory = spec["slug"], spec["directory"]
        try:
            record, source = read_metrics(directory, slug)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            notes.append(f"Invalid summary {directory}: {exc}")
            continue
        if record is None:
            missing.append(str(source.relative_to(project_dir)))
            continue
        # raw_split = str(record.get("split_mode", ""))
        # if raw_split:
            # is_pooled = "pooled" in raw_split.lower()
            # if (spec["protocol"] == "pooled_70_15_15") != is_pooled:
                # notes.append(f"Protocol mismatch for {source}: {raw_split}")
                # continue
        # Handle older training summaries with hardcoded split descriptions
        raw_split = str(record.get("split_mode", "")).strip()
        
        legacy_split = (
            "fixed CSV: train/val from T, test from E (as exported)"
        )
        
        expected_pooled = spec["protocol"] == "pooled_70_15_15"
        
        if expected_pooled and raw_split == legacy_split:
            # Older pooled CNN runs used the pooled CSVs but saved
            # the original split description incorrectly.
            notes.append(
                f"Legacy split metadata in {source}; "
                f"using pooled result directory as the protocol. "
                f"Verify train/val/test counts."
            )
        
        elif raw_split:
            is_pooled = "pooled" in raw_split.lower()
        
            if expected_pooled != is_pooled:
                notes.append(
                    f"Protocol mismatch for {source}: {raw_split}"
                )
                continue  
    
        row = {**record,
               "protocol": spec["protocol"],
               "family": spec["family"],
               "slug": slug,
               "display_name": spec["display_name"],
               "source_summary": str(source.relative_to(project_dir))}
        # Preserve the original description and provide the verified protocol
        row["split_mode_recorded"] = raw_split
        row["split_mode"] = spec["protocol"]
        row["parameters"] = metric_number(row, "parameters")
        row["size_tier"] = classify_tier(row["parameters"])
        requested = metric_number(row, "epochs_requested")
        trained = metric_number(row, "epochs_trained")
        row["complete_epochs"] = (bool(trained >= requested) if np.isfinite(requested) and np.isfinite(trained)
                                  else False)
        if not row["complete_epochs"]:
            notes.append(f"Incomplete epoch count: {slug}, {spec['protocol']} ({trained}/{requested})")
        master.append(row)

        history_path = directory / f"{slug}_training_history.csv"
        if history_path.is_file():
            try:
                hist = pd.read_csv(history_path)
                if not hist.empty and "epoch" in hist:
                    hist["protocol"] = spec["protocol"]
                    hist["family"] = spec["family"]
                    hist["slug"] = slug
                    hist["display_name"] = spec["display_name"]
                    hist["parameters"] = row["parameters"]
                    history_rows.append(hist)
            except Exception as exc:
                notes.append(f"Cannot read history {history_path}: {exc}")
        else:
            notes.append(f"Missing history: {history_path.relative_to(project_dir)}")

        subject_path = directory / f"{slug}_subject_results.csv"
        if subject_path.is_file():
            try:
                sub = pd.read_csv(subject_path)
                if not sub.empty and {"subject", "accuracy"} <= set(sub.columns):
                    sub["subject"] = sub["subject"].map(normalized_subject)
                    sub["protocol"] = spec["protocol"]
                    sub["family"] = spec["family"]
                    sub["slug"] = slug
                    sub["display_name"] = spec["display_name"]
                    sub["parameters"] = row["parameters"]
                    subject_rows.append(sub)
                else:
                    notes.append(f"Malformed subject results: {subject_path}")
            except Exception as exc:
                notes.append(f"Cannot read subject data {subject_path}: {exc}")
        else:
            notes.append(f"Missing subject results: {subject_path.relative_to(project_dir)}")

    if not master:
        raise FileNotFoundError(f"No model summary files found in {results}; check project path")
    metrics = pd.DataFrame(master).sort_values(["protocol", "parameters", "family", "slug"]).reset_index(drop=True)
    metrics.to_csv(output_dir / "comparison_metrics.csv", index=False)
    for protocol in PROTOCOLS:
        sub = metrics.loc[metrics["protocol"] == protocol].copy()
        if not sub.empty:
            sub.to_csv(output_dir / f"comparison_metrics_{protocol}.csv", index=False)
            write_protocol_report(sub, protocol, output_dir)
    histories = pd.concat(history_rows, ignore_index=True) if history_rows else pd.DataFrame()
    subjects = pd.concat(subject_rows, ignore_index=True) if subject_rows else pd.DataFrame()
    histories.to_csv(output_dir / "comparison_histories.csv", index=False)
    subjects.to_csv(output_dir / "comparison_subjects.csv", index=False)

    all_pareto = []
    cost_cols = ["parameters", "macs_per_trial", "cpu_latency_ms_median", "gpu_latency_ms_median", "weight_size_mib"]
    for protocol in PROTOCOLS:
        sub = metrics.loc[metrics["protocol"] == protocol]
        for cost in cost_cols:
            front = pareto_frame(sub, cost)
            for _, r in front.iterrows():
                all_pareto.append({"protocol": protocol, "cost_metric": cost,
                                   "slug": r["slug"], "display_name": r["display_name"],
                                   "family": r["family"], "parameters": r["parameters"],
                                   "accuracy": r["accuracy"], "cost_value": r[cost]})
    pareto = pd.DataFrame(all_pareto, columns=["protocol", "cost_metric", "slug", "display_name",
                                             "family", "parameters", "accuracy", "cost_value"])
    pareto.to_csv(output_dir / "pareto_frontiers.csv", index=False)

    if not subjects.empty:
        for protocol in PROTOCOLS:
            selected = subjects.loc[subjects["protocol"] == protocol]
            if selected.empty: continue
            matrix = selected.pivot_table(index=["slug", "display_name"], columns="subject", values="accuracy", aggfunc="first")
            matrix = matrix.reindex(columns=SUBJECTS)
            order = metrics.loc[metrics["protocol"] == protocol, ["slug", "parameters"]].set_index("slug")["parameters"]
            matrix = matrix.loc[sorted(matrix.index, key=lambda pair: order.get(pair[0], float("inf")))]
            matrix.to_csv(output_dir / f"subject_accuracy_matrix_{protocol}.csv")

    overview = ["# Completed EEG model experiments", "",
                "All data are read from the existing training summaries. No model is retrained.", "",
                "| Protocol | Found | Expected | Best accuracy | Best model |", "|---|---:|---:|---:|---|"]
    for protocol in PROTOCOLS:
        sub = metrics.loc[metrics["protocol"] == protocol]
        valid = sub.loc[pd.to_numeric(sub["accuracy"], errors="coerce").notna()]
        if not valid.empty:
            best = valid.loc[pd.to_numeric(valid["accuracy"], errors="coerce").idxmax()]
            overview.append(f"| {protocol} | {len(sub)} | 16 | {pct(best['accuracy'])} | {best['display_name']} |")
        else:
            overview.append(f"| {protocol} | {len(sub)} | 16 | — | — |")
    overview.extend(["", "## Data and measurement caveats", "",
                     "- Results from the original and pooled protocols are not directly interchangeable.",
                     "- Hardware differences across SLURM allocations can affect training/GPU/CPU latency.",
                     "- MAC estimates depend on the instrumentation used; Transformer attention may be omitted.",
                     "- Per-subject values are from the saved independent test predictions for each protocol.",
                     "- A model is on a Pareto frontier only if no other model has at least as high an accuracy at equal or lower cost (with one strict improvement).",
                     "", "## Warnings", ""])
    overview.extend(f"- {message}" for message in notes) if notes else overview.append("- None")
    (output_dir / "comparison_overview.md").write_text("\n".join(overview) + "\n", encoding="utf-8")
    manifest = {"project_dir": str(project_dir), "output_dir": str(output_dir),
                "models_found": len(metrics), "expected": 32,
                "by_protocol": {p: int((metrics["protocol"] == p).sum()) for p in PROTOCOLS},
                "missing_summary_paths": missing, "notes": notes}
    (output_dir / "collection_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Collected {len(metrics)}/32 experiment summaries into {output_dir}")
    for p in PROTOCOLS:
        print(f"  {p}: {int((metrics['protocol'] == p).sum())}/16")
    print(f"  Training histories: {len(history_rows)} | per-subject tables: {len(subject_rows)}")
    print("  See comparison_overview.md and summary_<protocol>.md")
    return metrics, histories, subjects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.project_dir.expanduser().resolve()
    out = args.output_dir.expanduser().resolve() if args.output_dir else root / "results" / "comparisons"
    collect(root, out)


if __name__ == "__main__":
    main()
