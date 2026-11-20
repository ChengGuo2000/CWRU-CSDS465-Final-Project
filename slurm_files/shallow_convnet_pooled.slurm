#!/usr/bin/env bash
#SBATCH --job-name=465_pool_shallow_convnet
#SBATCH --account=csds465
#SBATCH --partition=markov_gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=outputs/pooled/%x-%j.out
#SBATCH --error=outputs/pooled/%x-%j.err
#SBATCH --signal=USR1@240

# Submit from 465_project/ AFTER running prepare_pooled_splits.py.
# Logs, checkpoints, and results are entirely separate from original T->E jobs.
set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit with sbatch from 465_project/}"
cd "$PROJECT_DIR"
[[ -f "$PROJECT_DIR/setup_env.sh" ]] || { echo 'Missing setup_env.sh in project root' >&2; exit 1; }
[[ -f "$PROJECT_DIR/pooled_70_15_15/train.csv" ]] || { echo 'First generate pooled splits using prepare_pooled_splits.py' >&2; exit 1; }
source "$PROJECT_DIR/setup_env.sh"
source "$VENV_DIR/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg

FRESH_ARGS=()
if [[ "${FRESH:-0}" == '1' ]]; then
    FRESH_ARGS+=(--fresh)
fi

srun python -u "$PROJECT_DIR/shallow_convnet.py" \
    --data-dir "$PROJECT_DIR/pooled_70_15_15" \
    --results-dir "$PROJECT_DIR/results/pooled_70_15_15/shallow_convnet" \
    --epochs 500 \
    --batch-size 32 \
    --num-workers 2 \
    --seed 42 \
    --save-every 10 \
    "${FRESH_ARGS[@]}"
