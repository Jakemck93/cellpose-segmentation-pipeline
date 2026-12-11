# Running on a SLURM cluster

Four job scripts. Each has `YOUR_GPU_PARTITION`, `YOUR_QOS` and `YOUR_ACCOUNT` in its `#SBATCH`
header and `/path/to/...` placeholders for scratch paths: set them for your cluster before
submitting. The `module load ml/pytorch/...` line is the PyTorch module of the cluster these were
written on; use yours.

| script | what it does |
|---|---|
| `run_plate.slurm` | One plate, end to end: whole cells on raw 16-bit tdTomato + DAPI with the fine-tuned model, then nuclei on DAPI with base `cpsam`. Edit the three lines in its "EDIT THESE" box. |
| `retrain_at2at1.slurm` | Fine-tunes `cpsam` on a `train/` folder of `<frame>.tif` + `<frame>_seg.npy` pairs. Refuses to start if any well appears in both `train/` and `test/`. Checkpoints are date-stamped so a re-run never overwrites an earlier model. |
| `eval_at2at1.slurm` | Scores the base model, the new fine-tune and an older one on `test/`, each into its own folder, and prints a comparison table. |
| `run_segmentation.slurm` | The generic `segment-organoids run` on any image folder or TIFF stack, parameterized by environment variables (`INPUT`, `OUTPUT`, `MODEL`, ...). Resumes after preemption. |

## One-time setup

```bash
cd /path/to/this/repo
module load ml/pytorch/2.3.1-py3.11.7     # provides torch + CUDA; do not pip-install torch over it
python -m venv .venv && source .venv/bin/activate
pip install -e .
segment-organoids verify                  # versions, GPU, a tiny inference: expect "VERIFY OK"
```

Compute nodes often have no internet, so stage the base `cpsam` weights on a login node first
(the command is in `retrain_at2at1.slurm`).

## GPU

Cellpose-SAM uses bfloat16, which needs an Ampere-generation GPU or newer (A40, A5000, RTX 30xx and
up). On an older card (GTX 2080 Ti, V100) pass `--no-bfloat16` or set `use_bfloat16: false` in the
config: it runs in fp32, slower.

## Submit

```bash
# one plate, after editing RAW / OUT_BASE / FILTER_MARKERS in the script
sbatch cluster/run_plate.slurm

# fine-tune: submit from the folder that holds train/ and test/
cd /path/to/retrain_dir
MODEL_NAME=my_finetune sbatch /path/to/this/repo/cluster/retrain_at2at1.slurm

# score it: RETRAIN is that same folder
RETRAIN=/path/to/retrain_dir NEW_MODEL=/path/to/retrain_dir/train/models/my_finetune \
    sbatch /path/to/this/repo/cluster/eval_at2at1.slurm

# generic run: submit from the repo root, where .venv is
INPUT=./images OUTPUT=./results MODEL=cpsam sbatch cluster/run_segmentation.slurm
```

The outputs and every column are described in [`docs/OUTPUT_METRICS.md`](../docs/OUTPUT_METRICS.md).
