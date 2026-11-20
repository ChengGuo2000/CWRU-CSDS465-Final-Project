#!/usr/bin/env bash
# Submit 16 GPU-required jobs for the eight ViT architectures x two protocols.
# Run from within 465_project/: bash submit_vit_jobs.sh
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
mkdir -p outputs/vit_study/original outputs/vit_study/pooled_70_15_15
mkdir -p results/vit_study/original results/vit_study/pooled_70_15_15
for d in "$PROJECT_DIR" "$PROJECT_DIR/pooled_70_15_15"; do
    for filename in train.csv val.csv test.csv; do
        [[ -f "$d/$filename" ]] || { echo "Missing: $d/$filename" >&2; exit 1; }
    done
done
for protocol in original pooled; do
    for family in purevit convvit; do
        for size in 10k 100k 1m 10m; do
            echo "Submitting ${family}_${size}_${protocol}.slurm"
            sbatch "${family}_${size}_${protocol}.slurm"
        done
    done
done
