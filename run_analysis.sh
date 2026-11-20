#!/usr/bin/env bash
# Build CSV/Markdown/text summaries and PNG/PDF plots using CPU only.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
python collect_results.py --project-dir "$PROJECT_DIR"
python plot_results.py --project-dir "$PROJECT_DIR" --formats png,pdf
printf '\nAnalysis completed: %s\n' "$PROJECT_DIR/results/comparisons"
