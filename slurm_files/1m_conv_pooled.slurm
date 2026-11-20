#!/usr/bin/env bash
#SBATCH --job-name=465_pool_1mconv
#SBATCH --account=csds465
#SBATCH --partition=markov_gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=outputs/pooled/1m_conv/%x-%j.out
#SBATCH --error=outputs/pooled/1m_conv/%x-%j.err
#SBATCH --signal=USR1@240

# Pooled 70/15/15 split, prepared by prepare_pooled_splits.py in project root.
# Before submission: mkdir -p outputs/pooled/1m_conv results/pooled_70_15_15/1m_conv
# Submit from the root of 465_project: sbatch 1m_conv_pooled.slurm
set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit from the 465_project directory}"
cd "$PROJECT_DIR"
[[ -f "$PROJECT_DIR/setup_env.sh" && -f "$PROJECT_DIR/training_common.py" ]] || {
    echo 'Missing setup_env.sh or training_common.py in project root' >&2; exit 1;
}
DATA_DIR="$PROJECT_DIR/pooled_70_15_15"
[[ -f "$DATA_DIR/train.csv" && -f "$DATA_DIR/val.csv" && -f "$DATA_DIR/test.csv" ]] || {
    echo 'Missing pooled train.csv / val.csv / test.csv; prepare pooled split first.' >&2; exit 1;
}
source "$PROJECT_DIR/setup_env.sh"
source "$VENV_DIR/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
# Prevent the pooled HPC job from falling back to CPU
export REQUIRE_CUDA=1

# Diagnose GPU allocation and CUDA availability before training
echo "===== GPU DIAGNOSTICS ====="
echo "SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

echo "===== GPU CHECK PASSED ====="

FRESH_ARGS=()
if [[ "${FRESH:-0}" == "1" ]]; then
    FRESH_ARGS+=(--fresh)
fi

srun python -u "$PROJECT_DIR/1m_conv.py" \
    --data-dir "$DATA_DIR" \
    --results-dir "$PROJECT_DIR/results/pooled_70_15_15/1m_conv" \
    --epochs 500 \
    --batch-size 32 \
    --num-workers 2 \
    --seed 42 \
    --save-every 10 \
    "${FRESH_ARGS[@]}"
