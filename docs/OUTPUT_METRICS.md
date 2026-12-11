# Output files and what every column measures

All measurements are in **pixels** and **raw camera counts** unless stated. Nothing is
calibrated to microns inside the pipeline; the pixel size lives in the image metadata
(`spatial-calibration-x`; e.g. 0.6817 µm/px at 10x, so 1 px² = 0.465 µm²).
Coordinates are image coordinates: `x` is the column and `y` the row, counted from the
top-left corner, the same convention Fiji uses.

Cell IDs restart at 1 in every site. A cell is uniquely identified by **well + site + cell_id**.
The same ID is the integer painted into that cell's pixels in `masks/<well>_s<site>_instances.png`,
and the number printed on the overlays in `outlines_ids/`.

Each segmentation run also has a `sites/` folder with one record per finished field
(`<well>_s<site>.json`); `segment_raw_multichannel.py --resume` uses it to skip finished fields
after an interruption, and the CSVs are rebuilt from it.

---

## `cell_metrics.csv` — one row per segmented cell

Written by `scripts/segment_raw_multichannel.py`. Morphology comes from the mask; intensities
come from the raw 16-bit images, never from the model input.

### Identity

| column | meaning |
|---|---|
| `well`, `site` | Plate well (e.g. `C03`) and field of view within it (1–9). |
| `cell_id` | The cell's integer label in the mask image. |

### Morphology (from the mask, via scikit-image `regionprops`)

| column | meaning |
|---|---|
| `area` | Number of pixels inside the mask. Holes are not counted. |
| `perimeter` | Length of the mask boundary in pixels (scikit-image's 4-connected contour estimate). |
| `circularity` | `4π · area / perimeter²`. 1.0 is a perfect disc; lower is more irregular or elongated. Not clamped, so values slightly above 1 can appear on very small objects (a digitisation artefact, useful as a flag). |
| `centroid_x`, `centroid_y` | Centre of mass of the mask (mean column, mean row). |
| `bbox_width`, `bbox_height` | Width and height of the tightest axis-aligned rectangle around the mask. Depend on the cell's rotation in the image. |
| `aspect_ratio` | `max(bbox_width, bbox_height) / min(...)`. 1 = as wide as tall. |
| `solidity` | `area / area of the convex hull`. 1.0 = no concavities; a spiky or crescent cell scores lower. |
| `eccentricity` | Of the ellipse with the same second moments as the mask: 0 = circle, approaching 1 = a line. |
| `extent` | `area / (bbox_width · bbox_height)`: how much of its bounding box the cell fills. |
| `axis_major_length`, `axis_minor_length` | Long and short axis of that same fitted ellipse, in pixels. The closest thing to "length" and "width"; not a caliper measurement. |

There is no "diameter" column. Where notebooks quote a diameter it is the **equivalent
diameter** `2·sqrt(area/π)`, the diameter of a disc with the same area.

### Intensity, one block per marker (`<marker>_...`)

Marker names come from the raw file metadata (TRITC → `tdTomato`, DAPI → `DAPI`) and from the
`--filter-markers` mapping given at run time (e.g. `Cy5=Aqp5`, `FITC=Ager`). An unmapped filter
keeps its filter name (`Cy7_...`), so a channel is never silently given the wrong marker name.

Background for each image and channel is the median of every pixel that lies outside all
cell masks. "Corrected" means `max(raw − background, 0)` per pixel.

| column | meaning |
|---|---|
| `<m>_median` | Median of the corrected pixels inside the mask. Robust to a few saturated or bright pixels. **Diluted in large flat cells** (the same fluorophore over 10× the area reads ~10× dimmer per pixel), so a single threshold on this column cannot classify cells of very different sizes. |
| `<m>_median_raw` | The same median before background subtraction. |
| `<m>_mean` | Mean of the corrected pixels. |
| `<m>_p90` | 90th percentile of the corrected pixels: the cell's bright tail, e.g. perinuclear puncta. Less shape-dependent than the median but still not shape-free. |
| `<m>_integrated` | Sum of the corrected pixels over the mask: total fluorescence. Grows with area even for background noise, so it is biased *toward* large cells. |
| `<m>_frac_sat` | Fraction of the cell's pixels at the camera ceiling (65535). Above 0 means the value columns are clipped for that cell. |

**Which intensity to gate on.** None of these whole-mask statistics is independent of cell
shape. For lineage calls use the nucleus-anchored `tdTomato_disk` in the joined tables below.

---

## `cell_metrics_joined.csv` — one row per cell, plus its nuclei

Written by `scripts/join_nuclei_cells.py`. Every column of `cell_metrics.csv`, then the columns below. With `--grow-orphans`, grown cells are appended as extra rows with morphology measured from `masks_grown/` and empty intensity columns (they were not in the model run), so this table is the complete list of cell bodies, model and grown alike.

| column | meaning |
|---|---|
| `cell_source` | `model` (mask from the whole-cell model), `grown` (body grown from an orphan lineage nucleus, area real) or `grown_unbounded` (growth hit the radius cap, area not trustworthy). |
| `n_nuclei` | Nuclei (from the DAPI-only segmentation, ≥ 100 px) whose centre falls inside this cell's mask. 0 = no nucleus found; 2+ = binucleate cell or two cells the model merged. |
| `nucleus_ids` | Their IDs in the nuclear mask (`<nuclear run>/masks/`), pipe-separated. |
| `nucleus_area_sum` | Total area of those nuclei, px. |
| `tdTomato_disk_max`, `tdTomato_disk_mean` | The nucleus-anchored tdTomato reading (see `nuclei.csv`), max and mean over the cell's nuclei. Empty when `n_nuclei` = 0. |
| `tdT_gate` | The threshold used for the call (raw counts). |
| `tdT_pos` | **The lineage call for the cell:** true if any of its nuclei reads above `tdT_gate`. False when there is no nucleus — that is "no call possible", not "negative". |

---

## `nuclei.csv` — one row per nucleus

Written by `scripts/join_nuclei_cells.py`. The nucleus is the counting unit for lineage
questions because the DAPI model finds cells the whole-cell model misses.

| column | meaning |
|---|---|
| `well`, `site`, `nucleus_id` | Identity; `nucleus_id` is the label in the nuclear mask image. |
| `nucleus_area` | Pixels in the nuclear mask. Nuclei under 100 px were dropped as fragments. |
| `centroid_x`, `centroid_y` | Centre of the nucleus. |
| `cell_id` | The cell mask found at that centre pixel. **0 = no cell mask under this nucleus** (a cell the whole-cell model missed). |
| `cell_area` | Area of that cell, or 0. |
| `n_nuclei_in_cell` | How many nuclei share that cell. |
| `cell_source` | Only when the join was run with `--grow-orphans`: `model` = the cell mask came from the whole-cell model; `grown` = the nucleus had no mask and a body was grown from it over the tdTomato signal (watershed seeded at every orphan nucleus so bodies stop at the ridge between neighbours, bounded by background and existing masks, outline smoothed with an 8 px disc; only nuclei above the tdTomato gate are grown), growth stopped on its own so the area is real; `grown_unbounded` = the growth hit `--grow-radius` (150 px standard), the cell counts but its area is not trustworthy; `none` = no mask and growth was not run. Grown masks are written to `masks_grown/`. Grown outlines are slightly less regular than the model's (median circularity ≈0.52 vs 0.64 on comparable cells): use them for counts and area, and exclude `cell_source == grown` from shape comparisons. |
| `tdTomato_disk` | tdTomato read in a fixed patch at the nucleus: the raw image Gaussian-blurred (σ = 6 px, ≈ 12 px window), sampled at the centroid, minus the image background. Every nucleus is measured over the same number of pixels, so it does not depend on how flat the cell is. This is the value the lineage gate is applied to. |

---

## `summary.csv` — one row per site

| column | meaning |
|---|---|
| `status` | `success`, `failed`, or `missing_channels`. |
| `markers` | Channels the segmentation ran on (e.g. `tdTomato|DAPI`). |
| `n_cells` | Cells found (after the pipeline's size and border filters). |
| `coverage_percent` | Percent of the image covered by cell masks. |
| `avg_size` | Mean cell area, px. Skewed upward by flat cells; prefer medians from `cell_metrics.csv`. |
| `qc_status` | `ok`, `empty`, `suspect_overseg` (more than a configured count; with the fine-tuned model this just marks a dense field), or `suspect_lowsignal`. |

## `site_summary.csv` (joined run) — one row per site

`n_nuclei`, `n_cells`, `nuclei_without_cell` (missed cells), `cells_without_nucleus`
(nucleus out of the DAPI plane, or a false positive), `cells_with_2plus_nuclei`.

---

## `well_summary.csv` — one row per well

Written at the end of a run, or by `python -m organoid_pipeline.well_summary <run_dir>`.

| column | meaning |
|---|---|
| `n_sites`, `n_sites_failed` | Sites segmented / not. |
| `n_cells`, `cells_per_site` | Cell count and its per-site mean. |
| `coverage_percent_mean` | Mean site coverage. |
| `area_median` | Median cell area over all cells in the well (pooled, so weighted toward dense sites). |
| `<m>_median_of_medians` | Median over cells of `<m>_median`. |
| `<m>_integrated_mean` | Mean over cells of `<m>_integrated`. |
| `<m>_frac_sat_max` | Worst saturation fraction in the well. |
| `n_<m>_pos`, `frac_<m>_pos` | Only with `--gate <m>=threshold`: cells whose `<m>_median` exceeds the threshold. Whole-mask gates are shape-dependent (see above). |
| `frac_<b>_pos_among_<a>_pos` | With two gates: the conditional fraction, e.g. Aqp5⁺ among tdTomato⁺. |
| any plate-map columns | Joined from `--plate-map` on `well` (e.g. `condition`). |

---

## Reading the numbers

- **Site is the replicate unit.** Cells in one field are not independent. Per-well figures
  take one number per site (usually a median) and then summarise the nine sites.
- **Medians, not means, for area.** Areas run from ~200 px to ~50,000 px; a mean is set by the
  few largest cells.
- **Whole-mask medians pool every kind of object** the segmenter found — lineage cells,
  non-lineage cells, small DAPI-only objects. Differences between wells in such a median are
  usually differences in composition, not in the size of a given cell type.
- **Convert to microns last:** multiply areas by `(µm/px)²` and lengths by `µm/px`.
