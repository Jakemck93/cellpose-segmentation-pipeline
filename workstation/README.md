# workstation: AT2 → AT1 on a Windows GPU workstation

One command and a napari GUI for running AT2 → AT1 plates on a lab's GPU workstation. This folder is
its own Python package (`at2at1`) with its own install and tests, kept apart from the pipeline. It
adds no segmentation logic of its own: it runs this repo's `scripts/` with the production
configs in `configs/` and the model in `models/`, exactly as `cluster/run_plate.slurm` does on a
SLURM cluster.

Setting the workstation up from scratch: **[WORKSTATION_SETUP.md](WORKSTATION_SETUP.md)**.

## Commands

```
at2at1 run RAW_DIR OUT_DIR --filter-markers "FITC=Ki67,Cy5=YAP,Cy7=phalloidin" [--plate-map MAP.csv] [--gate N]
at2at1 join OUT_DIR --gate N     # redo only the nucleus join, e.g. after choosing the tdTomato gate (no GPU)
at2at1 check-model               # is models/cpsam_at2at1_tdt_dapi_20260902 intact (SHA256 in CHECKPOINTS.md)?
at2at1 validate [TEST_DIR]       # score the model on the 5 labeled validation images: PASS at AP@0.5 0.784 ± 0.02
at2at1 gui [OUT_DIR]             # napari with a Run tab and a Results tab (Windows: at2at1_gui.bat)
```

`run` writes three folders into `OUT_DIR`, then `run.json` with the settings, the model's checksum and
the software versions:

| folder | what | made by |
|---|---|---|
| `cells/` | whole cells: the fine-tuned model on raw 16-bit tdTomato + DAPI | `scripts/segment_raw_multichannel.py` with `configs/at2_at1_multichannel.yaml` |
| `nuclei/` | nuclei: base `cpsam` on raw 16-bit DAPI | the same script with `configs/at2_at1_dapi_nuclei.yaml` |
| `joined/` | each nucleus matched to its cell, tdTomato in a disc at the nucleus; with a gate, tdTomato+ calls and grown bodies (radius 150 px) for missed lineage cells | `scripts/join_nuclei_cells.py` |

The column definitions are in `../docs/OUTPUT_METRICS.md`. Re-running `run` resumes: each finished field is
recorded in `cells/sites/` and `nuclei/sites/` (the scripts' `--resume`).

## Install

On the Windows workstation: `install_windows.bat` in this folder (see WORKSTATION_SETUP.md). Anywhere
else, with PyTorch already installed:

```
pip install -e ..              # the segmentation pipeline (organoid_pipeline, Cellpose)
pip install -e .[gui,test]     # this folder
```

## Layout and tests

- `at2at1/cli.py`: the `at2at1` command. It finds the pipeline repo through the installed
  `organoid_pipeline` package.
- `at2at1/gui/`: the napari widget. `jobs.py` (command lines, input checks, progress parsing) and
  `results.py` (reading an output folder) need no Qt; `widget.py` is the Qt layer. The GUI runs the
  command as a child process, so GUI and command line give identical results, and Stop is a clean kill.
- `tests/`: `pytest` in this folder. They use a small synthetic plate and a fake Cellpose, so they need
  no GPU, model or data. The widget tests are skipped where napari isn't installed.
