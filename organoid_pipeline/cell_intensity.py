"""
Per-cell marker intensity on RAW 16-bit images, with background subtraction.

This replaces bulk, uncorrected, per-channel intensity means. For each segmented cell it
measures every marker on the raw 16-bit pixels (never the 8-bit segmentation input),
subtracts a per-image/per-channel background, and flags saturation — the prerequisites for
a valid AT2→AT1 conversion readout (Aqp5⁺ fraction among tdTomato⁺ cells).

Design notes:
- Background per channel = median of pixels OUTSIDE all cells (optionally restricted to the
  well interior). `corrected = max(raw - bg, 0)`.
- Vectorized via `regionprops_table` (one pass per channel) — no per-cell full-image scan.
- Measures on the RAW stack passed in; the caller must pass the uint16 data, not the model
  input.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from skimage.measure import regionprops_table


def background_per_channel(
    stack: np.ndarray,
    instances: np.ndarray,
    well_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Median background per channel from pixels outside all cells (optionally in-well)."""
    if stack.ndim == 2:
        stack = stack[:, :, None]
    bg_region = instances == 0
    if well_mask is not None:
        bg_region &= well_mask > 0
    bgs = np.zeros(stack.shape[2], dtype=np.float64)
    for c in range(stack.shape[2]):
        vals = stack[:, :, c][bg_region]
        bgs[c] = float(np.median(vals)) if vals.size else 0.0
    return bgs


def measure_cells(
    instances: np.ndarray,
    stack: np.ndarray,
    marker_names: Sequence[str],
    well_mask: Optional[np.ndarray] = None,
    saturation_level: Optional[float] = None,
) -> Tuple[List[Dict], np.ndarray]:
    """
    Per-cell, per-marker intensity on the raw stack (background-subtracted).

    Args:
        instances: (H, W) integer label image (0 = background).
        stack: (H, W, C) raw image; C must equal len(marker_names).
        marker_names: marker for each channel of ``stack``.
        well_mask: optional (H, W) well-interior mask for background estimation.
        saturation_level: raw value considered saturated (default = dtype max).

    Returns:
        (rows, backgrounds) — one dict per cell with, per channel: ``median`` (corrected),
        ``median_raw``, ``mean`` (corrected), ``p90`` (corrected 90th percentile),
        ``integrated`` (corrected sum), ``frac_sat``; and ``backgrounds`` the per-channel
        background used.

    Which statistic to gate on: the per-pixel ``median`` is diluted in large flat cells
    (the same fluorophore spread over 10x the area reads 10x dimmer per pixel), so a gate
    on it calls almost no flat cell positive; ``integrated`` has the opposite bias (summed
    background noise grows with area). ``p90`` — the bright tail of the cell's pixels,
    e.g. perinuclear tdTomato puncta in a spread AT1 cell — is far less shape-dependent
    and is the recommended basis for positive/negative calls on this assay.
    """
    from scipy import ndimage as ndi

    if stack.ndim == 2:
        stack = stack[:, :, None]
    if stack.shape[2] != len(marker_names):
        raise ValueError(f"stack has {stack.shape[2]} channels but {len(marker_names)} marker names")

    if saturation_level is None:
        saturation_level = (float(np.iinfo(stack.dtype).max)
                            if np.issubdtype(stack.dtype, np.integer) else float(stack.max()))

    bgs = background_per_channel(stack, instances, well_mask)

    if int(instances.max()) == 0:
        return [], bgs

    base = regionprops_table(instances, properties=["label", "area"])
    labels = base["label"]        # sorted ascending unique labels
    areas = base["area"]
    rows: List[Dict] = [{"cell_id": int(labels[i]), "area": int(areas[i])}
                        for i in range(len(labels))]

    for c, name in enumerate(marker_names):
        raw_c = stack[:, :, c].astype(np.float32)
        corr_c = np.clip(raw_c - bgs[c], 0, None)
        sat_c = (raw_c >= saturation_level).astype(np.float32)
        # regionprops has no median, so use scipy.ndimage over the label image (per cell).
        med_corr = np.atleast_1d(ndi.median(corr_c, labels=instances, index=labels))
        med_raw = np.atleast_1d(ndi.median(raw_c, labels=instances, index=labels))
        mean_corr = np.atleast_1d(ndi.mean(corr_c, labels=instances, index=labels))
        integ = np.atleast_1d(ndi.sum(corr_c, labels=instances, index=labels))
        sat_frac = np.atleast_1d(ndi.mean(sat_c, labels=instances, index=labels))
        p90 = _percentile_per_label(corr_c, instances, labels, 90.0)
        for i, row in enumerate(rows):
            row[f"{name}_median"] = round(float(med_corr[i]), 2)
            row[f"{name}_median_raw"] = round(float(med_raw[i]), 2)
            row[f"{name}_mean"] = round(float(mean_corr[i]), 2)
            row[f"{name}_p90"] = round(float(p90[i]), 2)
            row[f"{name}_integrated"] = round(float(integ[i]), 1)
            row[f"{name}_frac_sat"] = round(float(sat_frac[i]), 4)

    return rows, bgs


def _percentile_per_label(values: np.ndarray, labels: np.ndarray, index: np.ndarray, q: float) -> np.ndarray:
    """Per-object percentile in one pass: sort pixels by (label, value), then index into each run."""
    lab = labels.ravel()
    keep = lab > 0
    lab = lab[keep]
    val = values.ravel()[keep]
    order = np.lexsort((val, lab))
    lab, val = lab[order], val[order]
    starts = np.searchsorted(lab, index, side="left")
    ends = np.searchsorted(lab, index, side="right")
    n = ends - starts
    pos = starts + np.clip(np.round((n - 1) * q / 100.0).astype(np.int64), 0, np.maximum(n - 1, 0))
    out = val[np.minimum(pos, len(val) - 1)].astype(np.float64)
    out[n == 0] = 0.0
    return out


def log2_ratio(rows: List[Dict], numerator: str, denominator: str) -> None:
    """Add a continuous per-cell readout log2((num_median+1)/(den_median+1)) in place.

    For AT2→AT1: numerator=AT1 channel (e.g. 'Aqp5'/'Cy5'), denominator='tdTomato' (lineage).
    Robust, gate-free backup to any positive/negative classification.
    """
    for r in rows:
        num = r.get(f"{numerator}_median", 0.0)
        den = r.get(f"{denominator}_median", 0.0)
        r[f"log2_{numerator}_over_{denominator}"] = round(float(np.log2((num + 1) / (den + 1))), 4)
