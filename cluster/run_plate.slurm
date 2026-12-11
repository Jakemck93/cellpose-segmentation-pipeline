#!/bin/bash
#SBATCH --job-name=at2at1_plate
#SBATCH --output=plate_%j.out
#SBATCH --error=plate_%j.err
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:A40:1
#SBATCH --qos=YOUR_QOS
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --account=YOUR_ACCOUNT
#
# =====================================================================================
#  Segment one plate: whole cells (tdTomato + DAPI) AND nuclei (DAPI only), in one job.
#
#  HOW TO USE
#    0. Once: set --partition / --qos / --account above to your cluster's values.
#    1. Edit the three lines in the "EDIT THESE" box below.
#    2. From the folder that contains this file, run:   sbatch run_plate.slurm
#    3. Watch it with:                                    squeue -u $USER
#    4. When it finishes, the results are in the two folders named in OUT_CELLS / OUT_NUCLEI.
#       Copy those two folders back to your computer (see the end of this file).
#
#  WHAT IT PRODUCES (inside each output folder)
#    masks/<well>_s<site>_instances.png   one image per field, every cell/nucleus painted with its ID
#    cell_metrics.csv                     one row per cell (or nucleus): area, shape, intensities
#    summary.csv                          one row per field: counts and QC
#    well_summary.csv                     one row per well
# =====================================================================================

# ---------------------------------- EDIT THESE ---------------------------------------
# Folder holding the raw microscope TIFFs (one file per channel per field).
RAW="/path/to/scratch/plates/PLATE_NAME/TimePoint_1"

# Where results go. Two folders are created: OUT_CELLS and OUT_NUCLEI (below).
OUT_BASE="/path/to/scratch/plates/PLATE_NAME/results/run1"

# Which antibody is on which filter FOR THIS PLATE. TRITC (tdTomato) and DAPI never change
# and are handled automatically. List only the variable filters, as FILTER=NAME, comma-separated.
FILTER_MARKERS="FITC=Ki67,Cy5=YAP,Cy7=phalloidin"
# -------------------------------------------------------------------------------------

OUT_CELLS="${OUT_BASE}"            # whole-cell results
OUT_NUCLEI="${OUT_BASE}_nuclei"    # nuclear results

# ---- Where the pipeline code lives on the cluster (does not change between plates) ----
PIPELINE="${PIPELINE:-/path/to/scratch/cellpose-segmentation-pipeline}"   # this repo, with its .venv
CELL_MODEL="$PIPELINE/models/cpsam_at2at1_tdt_dapi_20260902"               # the fine-tuned model
CELL_CONFIG="$PIPELINE/configs/at2_at1_multichannel.yaml"                   # whole-cell settings
NUC_CONFIG="$PIPELINE/configs/at2_at1_dapi_nuclei.yaml"                     # nuclear settings (base model)

# ---- Set up the software environment (do not edit) ----
cd "$PIPELINE"
module load ml/pytorch/2.3.1-py3.11.7
source "$PIPELINE/.venv/bin/activate"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8
export XDG_CACHE_HOME="$PIPELINE/.cache"
export MPLCONFIGDIR="$PIPELINE/.cache/matplotlib"
export CELLPOSE_LOCAL_MODELS_PATH="${CELLPOSE_LOCAL_MODELS_PATH:-$PIPELINE/.cellpose}"
mkdir -p "$MPLCONFIGDIR"

echo "==== Plate segmentation started $(date) on $(hostname) ===="
echo "raw images:   $RAW"
echo "cell results: $OUT_CELLS"
echo "nuclei:       $OUT_NUCLEI"
echo "filters:      $FILTER_MARKERS"
nvidia-smi --query-gpu=name --format=csv,noheader
echo

# ---- STEP 1: whole cells, segmented on tdTomato + DAPI with the fine-tuned model ----
echo "==== STEP 1 / 2: whole-cell segmentation (tdTomato + DAPI) ===="
python scripts/segment_raw_multichannel.py "$RAW" \
    --config "$CELL_CONFIG" \
    --model "$CELL_MODEL" \
    --markers tdTomato,DAPI \
    --filter-markers "$FILTER_MARKERS" \
    -o "$OUT_CELLS"
echo "step 1 finished $(date)"
echo

# ---- STEP 2: nuclei, segmented on DAPI alone with the base Cellpose-SAM model ----
echo "==== STEP 2 / 2: nuclear segmentation (DAPI only) ===="
python scripts/segment_raw_multichannel.py "$RAW" \
    --config "$NUC_CONFIG" \
    --model cpsam \
    --markers DAPI \
    --filter-markers "$FILTER_MARKERS" \
    -o "$OUT_NUCLEI"
echo "step 2 finished $(date)"
echo

echo "==== Done $(date) ===="
echo "Copy the results to your computer with (run this on your OWN computer, not the cluster):"
echo "  scp -r $USER@<cluster transfer node>:$OUT_CELLS $USER@<cluster transfer node>:$OUT_NUCLEI  <folder on your computer>"
