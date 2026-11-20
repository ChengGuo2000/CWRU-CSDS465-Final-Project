#!/usr/bin/env bash
#SBATCH --job-name=465_conv_100k_pool
#SBATCH --account=csds465
#SBATCH --partition=markov_gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=outputs/vit_study/pooled_70_15_15/%x-%j.out
#SBATCH --error=outputs/vit_study/pooled_70_15_15/%x-%j.err
#SBATCH --signal=USR1@240

# convvit 100k | pooled 70/15/15 | GPU strictly required.
# Submit from 465_project/; first mkdir -p outputs/vit_study/pooled_70_15_15
set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:?Submit sbatch from the 465_project/ directory}"
cd "$PROJECT_DIR"
[[ -f "$PROJECT_DIR/setup_env.sh" && -f "$PROJECT_DIR/training_common.py" && \
   -f "$PROJECT_DIR/vit_models.py" && -f "$PROJECT_DIR/vit_runner.py" ]] || {
    echo 'Missing setup_env.sh, training_common.py, vit_models.py, or vit_runner.py' >&2
    exit 1
}
DATA_DIR="$PROJECT_DIR/pooled_70_15_15"
for filename in train.csv val.csv test.csv; do
    [[ -f "$DATA_DIR/$filename" ]] || { echo "Missing $DATA_DIR/$filename" >&2; exit 1; }
done
source "$PROJECT_DIR/setup_env.sh"   # Module/cache setup only; no installs.
source "$VENV_DIR/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
export REQUIRE_CUDA=1

echo "SLURM job ${SLURM_JOB_ID:-unknown} on node $(hostname)"
echo "GPU allocation: ${SLURM_JOB_GPUS:-not-reported}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not-reported}"

FRESH_ARGS=()
if [[ "${FRESH:-0}" == '1' ]]; then
    FRESH_ARGS+=(--fresh)
fi

# GPU validation happens *inside* the Python srun task before CSV loading.
srun python -u "$PROJECT_DIR/vit_runner.py" \
    --family convvit \
    --size 100k \
    --data-dir "$DATA_DIR" \
    --results-dir "$PROJECT_DIR/results/vit_study/pooled_70_15_15/convvit_100k" \
    --epochs 500 \
    --batch-size 32 \
    --lr 0.0003 \
    --weight-decay 0.01 \
    --label-smoothing 0.05 \
    --num-workers 2 \
    --seed 42 \
    --save-every 10 \
    "${FRESH_ARGS[@]}"
