#!/bin/bash
#SBATCH --job-name=organoid_seg
#SBATCH --output=seg_%j.out
#SBATCH --error=seg_%j.err
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:A40:1
#SBATCH --qos=YOUR_QOS
#SBATCH --time=08:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --requeue
# NOTE: cpsam (Cellpose-SAM, 4.x) uses bfloat16, unsupported on Turing GPUs (GTX2080TI).
# Use an Ampere-or-newer GPU (A40 here, or an A5000). On a non-bf16 GPU,
# add `--no-bfloat16` to the run command below (fp32, slower).

set -o pipefail   # not -u: empty bash arrays (EXTRA) trip nounset on older bash

# ---- Parameters (override via env: e.g. INPUT=./data OUTPUT=./out sbatch run_segmentation.slurm) ----
INPUT="${INPUT:-./images/}"            # dir / glob / multi-frame stack to segment
OUTPUT="${OUTPUT:-./seg_results}"      # output directory
MODEL="${MODEL:-cpsam}"                # 'cpsam' baseline, or a fine-tuned weights path, e.g.
                                       #   ./models/my_finetuned_checkpoint
STACK="${STACK:---stack}"             # set STACK="" if inputs are individual image files
WELLMAP="${WELLMAP:-}"                 # optional: annotated_well_map.csv (adds well/condition cols)
DIAMETER="${DIAMETER:-}"               # RECOMMENDED: explicit px diameter to curb over-segmentation
SEGCHANNELS="${SEGCHANNELS:-}"         # channel index/indices to segment on for raw multi-channel
                                       #   stacks, e.g. "2" (DAPI) or "0,2". REQUIRED for >=4-channel
                                       #   raw stacks; verify the index from the TIFF ImageJ Labels.

echo "========================================"
echo "Organoid segmentation"
echo "Job ID: ${SLURM_JOB_ID:-NA}  Node: ${SLURM_NODELIST:-NA}  Start: $(date)"
echo "INPUT=$INPUT  OUTPUT=$OUTPUT  MODEL=$MODEL  SEGCHANNELS=${SEGCHANNELS:-<all>}"
echo "========================================"

# ---- Environment: cluster PyTorch module + the project venv with the pinned pipeline ----
cd "$SLURM_SUBMIT_DIR"            # ensure relative .venv / INPUT / OUTPUT paths resolve
module load ml/pytorch/2.3.1-py3.11.7
# one-time setup: python -m venv .venv && pip install -e .
source .venv/bin/activate || { echo "ERROR: could not activate .venv (run pip install -e . first)"; exit 1; }

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

echo "Python: $(which python) ($(python --version 2>&1))"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "No GPU detected"
echo ""

# ---- Sanity: confirm the env + model load and run BEFORE the long job ----
segment-organoids verify --model "$MODEL" || { echo "verify failed"; exit 1; }

# ---- Optional flags ----
EXTRA=()
[ -n "$WELLMAP" ]     && EXTRA+=(--well-map "$WELLMAP")
[ -n "$DIAMETER" ]    && EXTRA+=(--diameter "$DIAMETER")
[ -n "$SEGCHANNELS" ] && EXTRA+=(--segment-channels "$SEGCHANNELS")

# ---- Run (idempotent: --resume skips frames already completed, so a requeued job continues) ----
echo "Starting segmentation..."
segment-organoids run \
    "$INPUT" $STACK \
    -o "$OUTPUT" \
    --model "$MODEL" \
    --resume \
    "${EXTRA[@]}" \
    -v
EXIT_CODE=$?

echo ""
echo "Completed at: $(date)  Exit code: $EXIT_CODE"
if [ $EXIT_CODE -eq 0 ]; then
    wc -l "$OUTPUT/summary.csv" "$OUTPUT/cell_metrics.csv" 2>/dev/null || true
    echo "Manifest: $OUTPUT/run_manifest.json"
fi
exit $EXIT_CODE
