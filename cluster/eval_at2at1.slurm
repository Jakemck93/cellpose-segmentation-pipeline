#!/bin/bash
#SBATCH --job-name=at2at1_eval
#SBATCH --output=eval_at2at1_%j.out
#SBATCH --error=eval_at2at1_%j.err
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:A5000:1
#SBATCH --qos=YOUR_QOS
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --account=YOUR_ACCOUNT
# Score base cpsam vs the new finetune vs the older single-channel finetune on the held-out frames.
# Set --partition / --qos / --account above to your cluster's values.

set -o pipefail

BASE="${BASE:-/path/to/scratch/workdir}"
PIPE="${PIPE:-$BASE/cellpose-segmentation-pipeline}"
RETRAIN="${RETRAIN:-$BASE/at2at1_retrain}"       # holds train/ and test/ (image + _seg.npy pairs)
CPHOME="$BASE/.cphome"

TEST_DIR="$RETRAIN/test"
NEW_MODEL="${NEW_MODEL:-$RETRAIN/train/models/cpsam_at2at1_tdt_dapi}"   # override for date-stamped checkpoints
OLD_MODEL="$PIPE/models/cellpose_1772154373.374729"
OUT="${OUT:-$RETRAIN/eval}"

cd "$PIPE"     # organoid_pipeline lives here (pip install -e .)
module load ml/pytorch/2.3.1-py3.11.7
source "${CP_VENV:-$PIPE/.venv}/bin/activate" || { echo "ERROR: no venv at ${CP_VENV:-$PIPE/.venv}"; exit 1; }

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export XDG_CACHE_HOME="$BASE/.cache"
export MPLCONFIGDIR="$BASE/.cache/matplotlib"
export CELLPOSE_LOCAL_MODELS_PATH="${CELLPOSE_LOCAL_MODELS_PATH:-$BASE/.cellpose}"
mkdir -p "$MPLCONFIGDIR" "$CPHOME" "$OUT"

python -c "import cellpose, organoid_pipeline; print('cellpose', cellpose.version)"
nvidia-smi --query-gpu=name --format=csv,noheader || true
echo "test frames: $(ls $TEST_DIR/*.tif | wc -l)"

# --segment-channels 0,1 is REQUIRED: these are raw 2-channel stacks, and without it the
# segmenter falls back to legacy RGB-composite behavior instead of [tdTomato, DAPI].
# --filter-gt is REQUIRED for a fair score: the segmenter drops predictions within
# edge_margin px of the border and below min_area; GT must be filtered identically or
# every edge cell is charged as a miss (~5 recall points on this set).
# FRAMES: the checkpoint trained before 2026-09-02 saw well G04 (G04_s2 was in train), so
# score it on the 3 clean frames only. Leave FRAMES unset for models trained on the fixed split.
FRAMES="${FRAMES:-}"
EXTRA="${EXTRA:-}"          # e.g. EXTRA="--cellprob-threshold -1 --edge-margin 0"
run_eval () {   # $1 = label   $2 = model   $3.. = extra evaluate args (e.g. --config yaml)
    local label="$1" model="$2"; shift 2
    echo; echo "########## $label"
    [ "$model" != "cpsam" ] && [ ! -e "$model" ] && { echo "SKIP: missing $model"; return; }
    HOME="$CPHOME" python -m organoid_pipeline.evaluate "$TEST_DIR" \
        --model "$model" \
        --segment-channels 0,1 \
        --thresholds 0.5,0.75,0.9 \
        --filter-gt \
        ${FRAMES:+--frames "$FRAMES"} \
        $EXTRA "$@" \
        -o "$OUT/$label"
}

# Arms 1-3: segmenter defaults (diameter None, cellprob 0, flow 0.4, edge_margin 10).
run_eval base_cpsam    cpsam
run_eval new_finetune  "$NEW_MODEL"
run_eval old_aqp5_ft   "$OLD_MODEL"
# Arm 4: the PRODUCTION config (configs/at2_at1_multichannel.yaml: diameter 45, cellprob -1,
# flow 0.6) with the new checkpoint — this is what segment_raw_multichannel.py actually runs,
# and it had never been scored. --model overrides the yaml's model_type.
run_eval new_finetune_prodcfg "$NEW_MODEL" --config "$PIPE/configs/at2_at1_multichannel.yaml"

echo; echo "########## comparison"
HOME="$CPHOME" python - "$OUT" <<'PY'
import csv, sys, glob, os
from statistics import mean
rows=[]
for d in sorted(glob.glob(os.path.join(sys.argv[1],"*","per_frame_metrics.csv"))):
    arm=os.path.basename(os.path.dirname(d))
    r=list(csv.DictReader(open(d)))
    if not r: continue
    f=lambda k: mean(float(x[k]) for x in r)
    rows.append((arm, len(r), f("n_true"), f("n_pred"), f("count_error"),
                 f("recall@0.5"), f("precision@0.5"), f("f1@0.5"), f("ap@0.5"), f("ap@0.75")))
hdr=("arm","n","gt","pred","dCount","recall@.5","prec@.5","F1@.5","AP@.5","AP@.75")
print(f"{hdr[0]:16s} {hdr[1]:>3s} {hdr[2]:>7s} {hdr[3]:>7s} {hdr[4]:>7s} "
      f"{hdr[5]:>9s} {hdr[6]:>8s} {hdr[7]:>7s} {hdr[8]:>7s} {hdr[9]:>7s}")
for a in rows:
    print(f"{a[0]:16s} {a[1]:3d} {a[2]:7.1f} {a[3]:7.1f} {a[4]:+7.1f} "
          f"{a[5]:9.3f} {a[6]:8.3f} {a[7]:7.3f} {a[8]:7.3f} {a[9]:7.3f}")
print("\ndCount < 0 = under-detection (the missing-large-cells failure mode)")
PY
echo; echo "overlays: $OUT/<arm>/pred_masks/"
