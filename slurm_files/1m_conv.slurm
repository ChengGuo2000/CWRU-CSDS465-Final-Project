#!/usr/bin/env bash
#SBATCH --job-name=465_1mconv
#SBATCH --account=csds465
#SBATCH --partition=markov_gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=outputs/1m_conv/%x-%j.out
#SBATCH --error=outputs/1m_conv/%x-%j.err
#SBATCH --signal=USR1@240

# Original T->E split, existing train.csv/val.csv/test.csv in project root.
# Before submission: mkdir -p outputs/1m_conv results/1m_conv
# Submit from the root of 465_project: sbatch 1m_conv.slurm
set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the 465_project directory}"
cd "$PROJECT_DIR"
[[ -f "$PROJECT_DIR/setup_env.sh" && -f "$PROJECT_DIR/training_common.py" ]] || {
    echo 'Missing setup_env.sh or training_common.py in project root' >&2; exit 1;
}
[[ -f "$PROJECT_DIR/train.csv" && -f "$PROJECT_DIR/val.csv" && -f "$PROJECT_DIR/test.csv" ]] || {
    echo 'Missing original train.csv / val.csv / test.csv' >&2; exit 1;
}
source "$PROJECT_DIR/setup_env.sh"   # Sets module and course cache paths; no reinstall.
source "$VENV_DIR/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg

FRESH_ARGS=()
if [[ "${FRESH:-0}" == "1" ]]; then
    FRESH_ARGS+=(--fresh)
fi

srun python -u "$PROJECT_DIR/1m_conv.py" \
    --data-dir "$PROJECT_DIR" \
    --results-dir "$PROJECT_DIR/results/1m_conv" \
    --epochs 500 \
    --batch-size 32 \
    --num-workers 2 \
    --seed 42 \
    --save-every 10 \
    "${FRESH_ARGS[@]}"
