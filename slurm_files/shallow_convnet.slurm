#!/usr/bin/env bash
#SBATCH --job-name=465_shallow_convnet
#SBATCH --account=csds465
#SBATCH --partition=markov_gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=outputs/%x-%j.out
#SBATCH --error=outputs/%x-%j.err
#SBATCH --signal=USR1@240

# Submit from 465_project/: sbatch shallow_convnet.slurm
# If 500 epochs exceed the partition time limit, resubmit the same job to resume.
set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}"
PROJECT_DIR="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/setup_env.sh"  # Module load and cache setup; never reinstalls.
source "$VENV_DIR/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg

FRESH_ARGS=()
if [[ "${FRESH:-0}" == "1" ]]; then
    FRESH_ARGS+=(--fresh)
fi

srun python -u "$PROJECT_DIR/shallow_convnet.py" \
    --data-dir "$PROJECT_DIR" \
    --results-dir "$PROJECT_DIR/results/shallow_convnet" \
    --epochs 500 \
    --batch-size 32 \
    --num-workers 2 \
    --seed 42 \
    --save-every 10 \
    "${FRESH_ARGS[@]}"
