# Cell segmentation for fluorescence microscopy plates, with a fine-tuned Cellpose-SAM model

A pipeline that takes a plate of raw 16-bit microscope images and returns, for every cell, an
outline, its shape measurements and its fluorescence in each channel. It was built to follow lung
epithelial cells as they differentiate from small round cells (AT2) into very large flat ones (AT1).
The flat cells are what general-purpose models get wrong, so the core of the project is a
Cellpose-SAM model fine-tuned on hand-corrected outlines, plus the evaluation code that shows it
works.

![Base Cellpose-SAM, the fine-tuned model and hand labels on two held-out fields](docs/images/base_vs_finetuned.png)

*Two fields the models never saw in training. A flat cell's signal is spread thin, so only the area
around its nucleus is bright. Base Cellpose-SAM outlines that bright centre; the fine-tuned model
follows the cell to its edge.*

## Results

Scored against hand-drawn outlines on 5 held-out frames (2,090 cells) from wells that contributed
nothing to training. A prediction counts as correct when it overlaps a hand label with IoU ≥ the
threshold; average precision is `TP / (TP + FP + FN)`.

| model | AP@0.5 | AP@0.75 | AP@0.9 | precision@0.5 | recall@0.5 |
|---|---|---|---|---|---|
| Base Cellpose-SAM (`cpsam`) | 0.32 | 0.07 | 0.00 | 0.47 | 0.45 |
| Earlier fine-tune | 0.69 | 0.54 | 0.08 | 0.86 | 0.76 |
| **Fine-tuned, this repo** | **0.78** | **0.66** | **0.35** | **0.93** | **0.84** |

![Average precision at three IoU thresholds for the three models](docs/images/ap_by_threshold.png)

The gap between the two fine-tunes is widest at the strict thresholds: both find most cells, but the
newer model's outlines sit on the true boundary far more often.

![Per-object matches, extra predictions and missed cells for the base and fine-tuned models](docs/images/error_map.png)

*The same scoring, drawn per object on a third held-out field.*

The numbers and all three figures come from
[`notebooks/model_comparison.ipynb`](notebooks/model_comparison.ipynb), which re-scores the saved
predictions with the repo's own metrics code.

**What still goes wrong.** Precision is higher than recall on every frame: what the model outlines
is usually right, and its errors are mostly cells it does not find. Lowering the detection threshold
recovered none of them, so the pipeline recovers missed cells another way (step 4 below). The test
set is five frames, which is small.

## How it works

```mermaid
flowchart LR
    A["Raw 16-bit TIFFs<br>one file per channel per field"] --> B["Channel lookup<br>from each file's filter metadata"]
    B --> C["Whole cells<br>fine-tuned Cellpose-SAM<br>on tdTomato + DAPI"]
    B --> D["Nuclei<br>base Cellpose-SAM<br>on DAPI"]
    C --> E["Per-cell shape and<br>background-corrected intensity"]
    C --> F["Join each nucleus to its cell<br>lineage call at the nucleus<br>grow bodies for missed cells"]
    D --> F
    E --> G["Tables per cell, nucleus,<br>field and well"]
    F --> G
```

1. **Read the plate.** The microscope writes one single-channel TIFF per wavelength per field. Which
   marker is in which file is read from the illumination filter in each file's metadata, not from
   the file order, which changes between acquisitions (`organoid_pipeline/channels.py`).
2. **Segment whole cells** on the raw 16-bit `[tdTomato, DAPI]` stack with the fine-tuned model, and
   drop objects that are too small, touch the border, or cover most of the frame
   (`organoid_pipeline/segmenter.py`).
3. **Measure every cell.** Shape from the mask (area, perimeter, circularity, solidity, eccentricity,
   axis lengths). Intensity from the raw 16-bit pixels of every channel, minus that image's
   background, with the fraction of saturated pixels recorded (`organoid_pipeline/cell_intensity.py`).
4. **Segment nuclei** with base Cellpose-SAM on DAPI alone, then match each nucleus to the cell mask
   under it. Lineage is called from tdTomato in a fixed-size patch at the nucleus, so the reading
   does not depend on how flat the cell is. A lineage-positive nucleus with no cell mask gets a body
   grown from it by watershed over the tdTomato signal (`scripts/join_nuclei_cells.py`).
5. **Write tables** per cell, per nucleus, per field and per well, plus label images and overlays.
   Every column is defined in [`docs/OUTPUT_METRICS.md`](docs/OUTPUT_METRICS.md).

## What made the difference

- **Raw 16-bit, two channels.** The first version converted images to 8-bit composites and segmented
  one channel. That conversion loses the faint signal that marks a flat cell's edge. The model now
  gets the raw `[tdTomato, DAPI]` values.
- **Train and test split by well.** Fields from one well share cells and conditions. An earlier
  checkpoint had one well on both sides of the split and scored better than it should have. The
  split was fixed, the model retrained, and the training job now refuses to start if a well appears
  on both sides (`cluster/retrain_at2at1.slurm`).
- **Symmetric scoring.** The pipeline deliberately drops cells that touch the frame border. Scoring
  those predictions against unfiltered labels charged every border cell as a miss, about 5 points of
  recall. The evaluation applies the same filters to the labels (`--filter-gt`).
- **Measured, not assumed, inference settings.** A hand-tuned set of Cellpose parameters was scored
  against the defaults on the test set and came out slightly worse (AP@0.5 0.774 against 0.784), so
  production runs use the defaults.
- **A size-independent intensity reading.** The median intensity over a whole mask is diluted in a
  large flat cell, so one threshold cannot classify cells of very different sizes. Reading every cell
  over the same small area at its nucleus removes that dependence.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # the build for your GPU; see pytorch.org
pip install -e ".[dev]"
segment-organoids verify               # versions, GPU, a tiny inference: expect "VERIFY OK"
```

The fine-tuned weights are not in the repo (see below), so `--model cpsam` in these examples uses the
base model, which Cellpose downloads on first use.

```bash
# a plate: one raw single-channel TIFF per wavelength per field
python scripts/segment_raw_multichannel.py <raw dir> --config configs/at2_at1_multichannel.yaml \
    --model cpsam --markers tdTomato,DAPI -o results/cells
python scripts/segment_raw_multichannel.py <raw dir> --config configs/at2_at1_dapi_nuclei.yaml \
    --markers DAPI -o results/nuclei
python scripts/join_nuclei_cells.py --cells results/cells --nuclei results/nuclei \
    --raw <raw dir> -o results/joined --overlays

# any folder of images or a TIFF stack
segment-organoids run ./images/ -o results/ --diameter 60

# score a model against hand labels (image.tif + image_seg.npy pairs)
python -m organoid_pipeline.evaluate <labeled dir> --model cpsam --segment-channels 0,1 \
    --filter-gt -o eval/base
```

A run can be interrupted and restarted with `--resume`: each finished field is recorded on its own,
written to a temporary file first so a kill mid-write never leaves a record the next run would
trust. More in [`docs/QUICKSTART.md`](docs/QUICKSTART.md).

### On a cluster

[`cluster/`](cluster/) has SLURM jobs for a full plate, for fine-tuning and for evaluation.

### On a Windows workstation, with a GUI

[`workstation/`](workstation/) is a second small package: an `at2at1` command that runs the three
steps above in one go, and a napari panel for people who do not use a terminal. It checks the input
folder before starting, shows progress and time left, resumes, and displays the finished plate as a
clickable well map. There is a step-by-step setup guide for the machine
([`WORKSTATION_SETUP.md`](workstation/WORKSTATION_SETUP.md)) and a user guide
([`GUI_GUIDE.md`](workstation/GUI_GUIDE.md)).

## Tests

```bash
pytest                                  # the pipeline: 84 tests
pip install -e "./workstation[test]"
cd workstation && pytest                # the command and GUI logic: 28 tests
```

They build small synthetic images and stand in for Cellpose, so they need no GPU, model or data and
finish in seconds. The one test of the Qt widget is skipped where napari is not installed.

## Layout

| path | what |
|---|---|
| `organoid_pipeline/` | The package: segmenter, channel lookup, per-cell intensity, metrics and evaluation, well summary, run manifest, the `segment-organoids` CLI |
| `scripts/` | Plate entry points: `segment_raw_multichannel.py`, `join_nuclei_cells.py`, and helpers for rendering masks and preparing frames for annotation |
| `configs/` | The whole-cell and nuclear settings used in production |
| `cluster/` | SLURM jobs: run a plate, fine-tune, evaluate |
| `workstation/` | The `at2at1` command, the napari GUI, their tests and guides |
| `notebooks/` | The model comparison, as an executed notebook and a paired `.py` |
| `models/CHECKPOINTS.md` | What each checkpoint is, with its SHA256 |
| `docs/` | Column definitions, quickstart, figures |
| `tests/` | Unit tests for the package and scripts |

## What is not in this repository

The images, the hand labels and the trained weights are unpublished lab data and are not included.
The figures above show crops of three held-out test fields. `models/CHECKPOINTS.md` records the
checkpoint's checksum and how it was trained and scored.

Built on [Cellpose](https://github.com/MouseLand/cellpose) (Cellpose-SAM) and
[napari](https://napari.org).
