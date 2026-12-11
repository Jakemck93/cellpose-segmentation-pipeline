# Quickstart — organoid segmentation pipeline

A general-purpose Cellpose (4.x / Cellpose-SAM) segmentation tool for fluorescence
microscopy. Everything runs through **one command: `segment-organoids`**.

> This is the generic path: any folder of images or a TIFF stack. The plate workflow (raw
> multi-channel microscope exports → cells + nuclei → per-cell tables) is in the top-level
> `README.md`, and SLURM specifics are in **`cluster/README.md`**.

---

## 1. Install (once)

```bash
cd /path/to/this/repo              # the folder with pyproject.toml
python -m venv .venv && source .venv/bin/activate
pip install -e .                    # installs pinned deps + the CLI
# On an HPC cluster, load PyTorch from its module FIRST, e.g.: module load ml/pytorch/2.3.1-py3.11.7
```

This puts two commands on your PATH: `segment-organoids` and `organoid-metrics`.

## 2. Check it works

```bash
segment-organoids verify                       # cpsam baseline
segment-organoids verify --model ./path/to/custom_model
```

Prints package versions + GPU/bf16 availability, loads the model, runs a tiny inference.
If you don't see `VERIFY OK`, fix the environment before a real run.

## 3. Run

```bash
# RGB composite or single-channel grayscale (files or a folder):
segment-organoids run ./images/ -o results/ --diameter 60

# Multi-frame TIFF stack:
segment-organoids run stack.tif --stack -o results/ --diameter 60

# RAW multi-channel stack — pick the channel to segment on (e.g. DAPI):
segment-organoids run raw_stack.tif --stack -o results/ --diameter 60 --segment-channels 2

# Add condition labels from a well map, and make the run resumable:
segment-organoids run stack.tif --stack -o results/ \
    --well-map annotated_well_map.csv --resume
```

You no longer convert images to RGB — feed raw TIFFs at full bit depth (it's better; the old
8-bit conversion lost dynamic range). Cellpose-SAM is agnostic to *which wavelength* is in a
channel; you only tell it *which channel(s)* to use via `--segment-channels`.

## 4. The options you'll actually use

| Flag | What / when |
|------|-------------|
| `--diameter N` | **Set this.** Typical object diameter in px. Leaving it auto-estimated is the main cause of debris over-segmentation. |
| `--segment-channels "2"` / `"0,2"` | Which channel index/indices to segment on (raw multi-channel). **Required for ≥4-channel raw stacks.** Index = physical stored order — verify from the TIFF ImageJ `Labels` (`_w#`). |
| `--stack` | Treat a TIFF as a multi-frame stack (one result per frame). |
| `--model PATH` | Use a fine-tuned model instead of `cpsam`. |
| `--well-map FILE` | Annotate outputs with well/site/condition (joins on `_frameNNN`). |
| `--resume` | Skip frames already finished — safe restart after a crash/preemption. |
| `--cellprob-threshold` / `--flow-threshold` | Detection sensitivity / mask-quality. Raise both to cut over-segmentation. |
| `--min-area N` / `--min-area-frac F` | Drop objects smaller than N px (or a fraction of the image). |
| `--no-bfloat16` | Force fp32 — needed on GTX2080TI/V100 and some CPU/MPS setups. |
| `--overseg-threshold N` | Flag frames with >N objects as `suspect_overseg`. |
| `--config FILE` | Load all settings from YAML (CLI flags still override). Make one with `segment-organoids gen-config > pipeline.yaml`. |

Full list: `segment-organoids run --help`.

## 5. Outputs (in `-o` dir)

| File | Contents |
|------|----------|
| `summary.csv` | Per image: `status`, **`qc_status`**, `organoid_count`, `avg_size`, `coverage_percent` (+ well/condition if `--well-map`) |
| `cell_metrics.csv` | Per cell: area, perimeter, circularity, solidity, eccentricity, extent, axis lengths, centroid, bbox |
| `masks/` | `*_mask.png` (binary) + `*_instances.png` (each cell a unique id — for re-analysis) |
| `overlays/` | Colored masks over the segmented image |
| `run_manifest.json` | Provenance: code version, git commit, model + **SHA256**, params, package versions, seed, host |
| `resolved_config.yaml` | Exact config used (re-runnable) |
| `status/*.done` | Per-frame completion markers (used by `--resume`) |
| `processing.log` | JSONL event log |

**QC status** (in `summary.csv`): `ok` · `empty` (0 objects) · `suspect_overseg` (count above
`--overseg-threshold`) · `suspect_lowsignal` (near-blank image). Exclude non-`ok` frames before
downstream analysis.

## 6. The two decisions that matter

1. **Diameter** — eyeball the typical object size in a few images and pass `--diameter`. This
   is the biggest single lever on segmentation quality.
2. **Which channel to segment on** — for per-cell work, DAPI (nuclei) is usually the cleanest;
   for organoid extent, a cytoplasm/membrane marker. Confirm the channel index from the TIFF's
   ImageJ `Labels` for your acquisition.

## 7. Measuring accuracy (when you have ground-truth masks)

```bash
organoid-metrics --gt ./ground_truth/ --pred ./results/masks/ -o metrics.csv
```

Reports AP@IoU (0.5/0.75/0.9), F1, precision/recall, and count error — the objective way to
compare models (cpsam vs a fine-tune) and to tune `--diameter`/thresholds. Ground truth can be
Cellpose `*_seg.npy` files or label PNGs.

## 8. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `BFloat16 not implemented` / crash on load | `--no-bfloat16`, or use an A40/A5000 GPU (cpsam needs bf16) |
| Thousands of tiny "objects" (over-seg) | Set `--diameter`; raise `--cellprob-threshold`/`--flow-threshold`/`--min-area` |
| Many `empty` frames on a multi-channel stack | You forgot `--segment-channels`, or chose a near-blank channel |
| 4-channel stack: 4th channel ignored | Set `--segment-channels` (without it, a 4-channel frame is treated as RGBA and the 4th is dropped) |
| Job died partway | Re-submit with `--resume` (already on in `cluster/run_segmentation.slurm`) |
| Blank well/condition columns | Names need `_frameNNN` (use `--stack`) and must match the well map's `frame` column |
