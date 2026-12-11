#!/bin/bash
#SBATCH --job-name=cpsam_at2at1
#SBATCH --output=retrain_at2at1_%j.out
#SBATCH --error=retrain_at2at1_%j.err
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:A5000:1
#SBATCH --qos=YOUR_QOS
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --requeue
# Finetune Cellpose-SAM on the hand-annotated AT2->AT1 set (tdTomato + DAPI, 16-bit).
# cpsam needs bfloat16 -> an Ampere-or-newer GPU (A5000 here; an A40 works too).
# Set --partition / --qos / --account above to your cluster's values.

set -o pipefail

# ---- Paths under scratch (nothing writes to the ~30GB home) ----
BASE="${BASE:-/path/to/scratch/workdir}"
PIPE="${PIPE:-$BASE/cellpose-segmentation-pipeline}"   # this repo; holds the .venv from `pip install -e .`
CPHOME="$BASE/.cphome"                       # fake HOME for the cellpose CLI (see below)

TRAIN_DIR="${TRAIN_DIR:-train}"
TEST_DIR="${TEST_DIR:-test}"
# Date-stamped so a re-run never overwrites an earlier checkpoint (2026-09-02 clobbered the
# 2026-08-25 weights). Point eval_at2at1.slurm at it with NEW_MODEL=train/models/<name>.
MODEL_NAME="${MODEL_NAME:-cpsam_at2at1_tdt_dapi_$(date +%Y%m%d)}"

echo "===== AT2->AT1 cpsam retrain ====="
echo "Job ${SLURM_JOB_ID:-NA}  Node ${SLURM_NODELIST:-NA}  Start $(date)"

cd "$SLURM_SUBMIT_DIR"
module load ml/pytorch/2.3.1-py3.11.7
source "${CP_VENV:-$PIPE/.venv}/bin/activate" || {
    echo "ERROR: could not activate ${CP_VENV:-$PIPE/.venv}"
    echo "       one-time: python -m venv .venv && source .venv/bin/activate && pip install -e ."
    echo "       or submit with CP_VENV=/path/to/venv"
    exit 1; }

export PYTHONNOUSERSITE=1                    # ignore ~/.local (conflicting numpy 2.x / old cellpose 4.0.8)
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# HOME on a shared cluster usually has a small quota; redirect all caches to scratch.
export XDG_CACHE_HOME="$BASE/.cache"
export MPLCONFIGDIR="$BASE/.cache/matplotlib"
export CELLPOSE_LOCAL_MODELS_PATH="${CELLPOSE_LOCAL_MODELS_PATH:-$BASE/.cellpose}"
mkdir -p "$MPLCONFIGDIR" "$CELLPOSE_LOCAL_MODELS_PATH" "$CPHOME"

echo "python: $(which python) ($(python --version 2>&1))"
python -c "import cellpose; print('cellpose', cellpose.version)"
nvidia-smi --query-gpu=name,memory.total --format=csv || echo "No GPU detected"

# Base cpsam weights (1.2 GB). Compute nodes have no outbound internet, so they must be
# staged on scratch beforehand -- fetch on the LOGIN node:
#   curl -L -o $CELLPOSE_LOCAL_MODELS_PATH/cpsam \
#        https://huggingface.co/mouseland/cellpose-sam/resolve/main/cpsam
if [ ! -f "$CELLPOSE_LOCAL_MODELS_PATH/cpsam" ]; then
    echo "ERROR: base cpsam weights not found at $CELLPOSE_LOCAL_MODELS_PATH/cpsam"
    echo "       compute nodes cannot download them - stage on the login node first."
    exit 1
fi
echo "cpsam weights: $(du -h $CELLPOSE_LOCAL_MODELS_PATH/cpsam | cut -f1)"

for d in "$TRAIN_DIR" "$TEST_DIR"; do
    [ -d "$d" ] || { echo "ERROR: missing $d"; exit 1; }
done
echo "train frames: $(ls $TRAIN_DIR/*.tif | wc -l)   test frames: $(ls $TEST_DIR/*.tif | wc -l)   model name: $MODEL_NAME"

# Split must be by WELL: sites from one well share cells/condition, so a well on both sides
# leaks into the held-out score (this happened with G04 before 2026-09-02).
wells () { ls "$1"/*.tif | sed -E 's#.*/([A-Z][0-9]+)_s[0-9]+\.tif#\1#' | sort -u; }
LEAK=$(comm -12 <(wells "$TRAIN_DIR") <(wells "$TEST_DIR"))
if [ -n "$LEAK" ]; then
    echo "ERROR: well(s) present in BOTH $TRAIN_DIR and $TEST_DIR: $(echo $LEAK)"
    echo "       move every frame of that well to one side before training."
    exit 1
fi
echo "train wells: $(wells "$TRAIN_DIR" | tr '\n' ' ')"
echo "test  wells: $(wells "$TEST_DIR" | tr '\n' ' ')"

# `python -m cellpose` calls io.logger_setup(), which writes Path.home()/.cellpose/run.log
# with no env override -- a full home kills the job at startup. The venv lives on scratch
# and does not resolve through HOME, so overriding it for this call only is safe.
HOME="$CPHOME" python -m cellpose \
    --train \
    --use_gpu \
    --dir              "$TRAIN_DIR" \
    --test_dir         "$TEST_DIR" \
    --pretrained_model cpsam \
    --mask_filter      _seg.npy \
    --learning_rate    0.00001 \
    --n_epochs         300 \
    --save_every       25 \
    --model_name_out   "$MODEL_NAME" \
    --verbose
EXIT_CODE=$?

echo "Completed $(date)  Exit $EXIT_CODE"
[ $EXIT_CODE -eq 0 ] && ls -lh "$TRAIN_DIR/models/" 2>/dev/null
exit $EXIT_CODE
