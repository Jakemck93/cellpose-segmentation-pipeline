# Model weights: manifest

Weights are not in git (about 1.2 GB each) and are not distributed with this repository: they were
trained on unpublished images. This file records what each checkpoint is and its SHA256, so a copy
can be identified and verified (`at2at1 check-model` does the check).

## AT2 → AT1 whole-cell model (production)

| | |
|---|---|
| file | `models/cpsam_at2at1_tdt_dapi_20260902` |
| SHA256 | `776975a14caf275c8e2dda2d5ac4beb078cbc20fbc6578254f91094154f51d46` |
| size | 1,218,645,243 bytes |
| base | Cellpose-SAM (`cpsam`), fine-tuned for 300 epochs at learning rate 1e-5 (`cluster/retrain_at2at1.slurm`) |
| training set | 14 hand-corrected frames, 6,375 labeled cells |
| test set | 5 frames from 4 other wells, 2,090 labeled cells after the symmetric filter |
| input | 2-channel uint16 `[tdTomato, DAPI]`, `--segment-channels 0,1` |
| used by | `configs/at2_at1_multichannel.yaml`, `cluster/run_plate.slurm`, `at2at1 run` |

Held-out score on the 5 test frames, `--filter-gt`, segmenter defaults:
AP@0.5 0.784, recall 0.835, precision 0.93. The score was the same on the cluster GPU and on a
laptop, frame by frame (within one cell per frame).

Command:

```bash
python -m organoid_pipeline.evaluate validation/test \
    --model models/cpsam_at2at1_tdt_dapi_20260902 \
    --segment-channels 0,1 --thresholds 0.5,0.75,0.9 --filter-gt -o <out>
```

`notebooks/model_comparison.ipynb` re-scores the saved predictions and draws the comparison figures.

## Other checkpoints

| checkpoint | SHA256 (first 12) | notes |
|---|---|---|
| `cpsam_at2at1_tdt_dapi` (first version) | 3d2a05059e6f | Its training set included a frame from a test well, so its scores were inflated. Superseded by the model above, which was retrained on a split with no well on both sides. |
| `cellpose_1772154373.374729` | 0f18d5c27983 | An earlier fine-tune from this project, trained on images of a different marker. AP@0.5 0.69 on the same test set. |
| `cpsam` (Cellpose built-in) | – | Base model. AP@0.5 0.32 on the test set. Used as-is for nuclei (`configs/at2_at1_dapi_nuclei.yaml`); Cellpose downloads it on first use. |

## Backups

Cluster scratch space is purged on a schedule. Keep the production model in at least one other place
and check the SHA256 after every copy.
