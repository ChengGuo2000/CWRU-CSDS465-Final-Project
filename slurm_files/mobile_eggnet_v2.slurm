#!/usr/bin/env bash
#SBATCH --job-name=465_mobegg_v2
#SBATCH --account=csds465
#SBATCH --partition=markov_gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=outputs/mobile_eggnet_v2/%x-%j.out
#SBATCH --error=outputs/mobile_eggnet_v2/%x-%j.err
#SBATCH --signal=USR1@240

# Original cross-session CSVs: train/val are T; test is E.
# Before sbatch: mkdir -p outputs/mobile_eggnet_v2 results/mobile_eggnet_v2
# Always submit this from the root of 465_project/.
set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Run sbatch from 465_project/}"
cd "$PROJECT_DIR"
[[ -f "$PROJECT_DIR/setup_env.sh" ]] || { echo 'Missing setup_env.sh' >&2; exit 1; }
[[ -f "$PROJECT_DIR/train.csv" && -f "$PROJECT_DIR/val.csv" && -f "$PROJECT_DIR/test.csv" ]] || {
    echo 'Missing original CSVs at project root' >&2; exit 1;
}
source "$PROJECT_DIR/setup_env.sh"  # Only configures module/caches when sourced.
source "$VENV_DIR/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg

FRESH_ARGS=()
if [[ "${FRESH:-0}" == '1' ]]; then
    FRESH_ARGS+=(--fresh)
fi

srun python -u "$PROJECT_DIR/mobile_eggnet_v2.py" \
    --data-dir "$PROJECT_DIR" \
    --results-dir "$PROJECT_DIR/results/mobile_eggnet_v2" \
    --epochs 500 \
    --batch-size 32 \
    --num-workers 2 \
    --seed 42 \
    --save-every 10 \
    "${FRESH_ARGS[@]}"
