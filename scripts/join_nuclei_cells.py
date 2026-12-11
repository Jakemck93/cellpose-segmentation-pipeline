#!/usr/bin/env python3
"""
Join a nuclear segmentation run to a whole-cell segmentation run, one row per nucleus.

Inputs are two run directories from segment_raw_multichannel.py over the same sites: a
whole-cell run (segmented on tdTomato+DAPI) and a nuclear run (base cpsam on DAPI only,
configs/at2_at1_dapi_nuclei.yaml). Both write masks/<well>_s<site>_instances.png on the same
pixel grid, so a nucleus is matched to its cell by looking up the cell label at the nucleus
centroid.

Why the nucleus is the unit: the nuclear model finds cells the whole-cell model misses (small,
clumped), and a fixed-size disc around the nucleus gives a tdTomato reading that does not
depend on how flat the cell is — every cell is measured over the same number of pixels, so
one threshold from a tdTomato-KO well applies to all sizes.

Per nucleus the table has: well, site, nucleus_id, nucleus_area, cell_id (0 = no cell mask
under the nucleus), cell_area, n_nuclei_in_cell, and tdTomato_disk (background-subtracted
mean tdTomato in a disc of DISC_RADIUS px around the nucleus centroid).

A second table, cell_metrics_joined.csv, is one row per CELL: every column of the cell run's
cell_metrics.csv (morphology + per-marker intensities) plus cell_source, n_nuclei, nucleus_ids,
nucleus_area_sum, tdTomato_disk_max / _mean over its nuclei, and (when --gate is given)
tdT_pos = any nucleus above the gate. Cells with no nucleus have n_nuclei = 0 and empty
nucleus columns. With --grow-orphans, grown cells are appended with morphology measured from
masks_grown/ (their intensity columns are empty — they were not in the model run's table).
Nuclei with no cell appear only in nuclei.csv.

Usage:
  python scripts/join_nuclei_cells.py --cells <cell run dir> --nuclei <nuclear run dir> \\
      --raw <TimePoint_1 dir> -o <out dir> [--wells C03,D03,E03,F03,G03] [--min-nucleus-area 100]

  # also write per-site overlays comparing the two lineage calls (gate values in raw counts):
  ... --gate 1259 --cell-gate 485 --overlays
  --grow-orphans: nuclei with no cell mask get a cell body grown from the nucleus over the
  tdTomato signal (watershed, stops at background / other cells / --grow-radius px), smoothed
  with a --grow-smooth px disc. By default only nuclei above --gate are grown (the bodies exist
  to measure lineage cells; --grow-all grows every orphan). Such rows
  carry cell_source=grown (growth stopped on its own: area is real) or grown_unbounded (growth
  hit --grow-radius: the cell is counted but its area is not trustworthy); masks with grown
  cells added are written to <out>/masks_grown/.
  Overlay legend: white = cell outline; cyan = grown cell body (bounded); orange = grown but hit
  the radius cap; green = nucleus called tdTomato+ by the nucleus-disc
  gate, dim grey = nucleus called negative; thin green/grey ring = the measurement disc;
  magenta tint = cell the OLD whole-mask median gate called positive (`--cell-gate`, needs the
  cell run's cell_metrics.csv).
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from organoid_pipeline import channels as ch
from organoid_pipeline.imagefiles import imread, imwrite

DISC_RADIUS = 6.0   # px sigma of the Gaussian used as the disc (~12 px window at 0.68 um/px)


def join_site(cell_mask: np.ndarray, nuc_mask: np.ndarray, tdt: np.ndarray, min_nucleus_area: int):
    """Return per-nucleus rows for one site. Pure function so it can be tested."""
    cell_mask = cell_mask.astype(np.int32)
    nuc_mask = nuc_mask.astype(np.int32)
    ids, areas = np.unique(nuc_mask[nuc_mask > 0], return_counts=True)
    keep = areas >= min_nucleus_area
    ids, areas = ids[keep], areas[keep]
    if len(ids) == 0:
        return []
    cents = np.array(ndi.center_of_mass(nuc_mask > 0, nuc_mask, ids)).round().astype(int)
    cy = np.clip(cents[:, 0], 0, cell_mask.shape[0] - 1)
    cx = np.clip(cents[:, 1], 0, cell_mask.shape[1] - 1)
    parent = cell_mask[cy, cx]
    cell_areas = np.bincount(cell_mask.ravel())
    per_cell = np.bincount(parent[parent > 0], minlength=cell_areas.size)

    # tdTomato in a fixed-size disc at the nucleus: Gaussian-smoothed, background = median outside cells
    tdt = tdt.astype(np.float32)
    bg = float(np.median(tdt[cell_mask == 0]))
    smooth = cv2.GaussianBlur(tdt, (0, 0), DISC_RADIUS)
    disc = smooth[cy, cx] - bg

    rows = []
    for k in range(len(ids)):
        c = int(parent[k])
        rows.append({
            "nucleus_id": int(ids[k]), "nucleus_area": int(areas[k]),
            "centroid_x": int(cx[k]), "centroid_y": int(cy[k]),
            "cell_id": c, "cell_area": int(cell_areas[c]) if c > 0 else 0,
            "n_nuclei_in_cell": int(per_cell[c]) if c > 0 else 0,
            "tdTomato_disk": round(float(disc[k]), 1),
        })
    return rows


def _smooth_region(region, nucleus, radius=4):
    """Morphological open + close with a disc, keep the piece that holds the nucleus, fill holes.
    Removes the pixel-level raggedness a watershed on a noisy image leaves behind.
    Works on the region's bounding box (plus a margin) rather than the whole frame."""
    from skimage.morphology import disk, binary_opening, binary_closing
    sl = ndi.find_objects(region.astype(np.int8))[0]
    if sl is None:
        return region | nucleus
    pad = radius + 2
    ys = slice(max(sl[0].start - pad, 0), min(sl[0].stop + pad, region.shape[0]))
    xs = slice(max(sl[1].start - pad, 0), min(sl[1].stop + pad, region.shape[1]))
    sub, nsub = region[ys, xs], nucleus[ys, xs]
    se = disk(radius)
    r = binary_closing(binary_opening(sub, se), se)
    r = ndi.binary_fill_holes(r)
    lab, n = ndi.label(r)
    if n > 1:
        ids = np.unique(lab[nsub & (lab > 0)])
        keep = ids[0] if len(ids) else np.argmax(np.bincount(lab.ravel())[1:]) + 1
        r = lab == keep
    out = np.zeros_like(region)
    out[ys, xs] = r
    return out | nucleus                     # never lose the nucleus itself


def grow_orphans(cell_mask, nuc_mask, tdt, rows, max_radius=45, k_mad=3.0, boundary_image=None,
                 only_nuclei=None, smooth_radius=8):
    """
    Give every nucleus that has no cell mask a cell body, grown outward from the nucleus over
    the tdTomato signal (CellProfiler's 'propagation' idea): a watershed on the smoothed
    tdTomato image seeded at the orphan nuclei, restricted to pixels that are (a) above
    background + k_mad * MAD in tdTomato, (b) not already inside any existing cell mask,
    (c) within max_radius px of the seed. Competing orphans split along the watershed ridge.
    Returns (new_cell_mask, grown_ids) where grown cells get ids above the existing maximum.
    """
    from skimage.segmentation import watershed
    # every orphan nucleus is a competing seed (so a growing body stops at the ridge between it and
    # its neighbours instead of swallowing them); only the wanted ones (only_nuclei) keep a body.
    orphan = [r for r in rows if r["cell_id"] == 0]
    wanted = {r["nucleus_id"] for r in orphan if only_nuclei is None or r["nucleus_id"] in only_nuclei}
    if not wanted:
        return cell_mask, {}
    tdt = tdt.astype(np.float32)
    bg_pix = tdt[cell_mask == 0]
    bg = float(np.median(bg_pix)); mad = float(np.median(np.abs(bg_pix - bg)) * 1.4826)
    if boundary_image is not None:
        # a cell-body / cortical stain (e.g. phalloidin): bright ridges ARE the cell edges, so flood
        # from the nuclei uphill-limited by the ridges (watershed on +image), everywhere unclaimed
        smooth = -cv2.GaussianBlur(boundary_image.astype(np.float32), (0, 0), 2)   # negated so '-smooth' below = +image
        foreground = cell_mask == 0
    else:
        smooth = cv2.GaussianBlur(tdt, (0, 0), 2)
        foreground = (smooth > bg + k_mad * mad) & (cell_mask == 0)
    markers = np.zeros_like(cell_mask)
    next_id = int(cell_mask.max()) + 1
    seed_of = {}
    for r in orphan:
        nid = r["nucleus_id"]
        markers[nuc_mask == nid] = next_id
        seed_of[next_id] = r
        next_id += 1
    # allowed region = foreground within max_radius of any orphan nucleus
    dist = ndi.distance_transform_edt(markers == 0)
    allowed = (foreground | (markers > 0)) & (dist <= max_radius)
    ws = watershed(-smooth, markers=markers, mask=allowed)
    new = cell_mask.copy()
    grown = {}                                   # gid -> True if growth stopped on its own (area is real)
    for gid in seed_of:
        if seed_of[gid]["nucleus_id"] not in wanted:
            continue                             # competitor only: its territory is discarded
        region = ws == gid
        nucleus = nuc_mask == seed_of[gid]["nucleus_id"]
        if region.sum() < 50:            # nothing grew beyond a few pixels: keep the nucleus itself as the body
            region = nucleus
        elif smooth_radius > 0:
            # smooth, but never beyond this seed's own watershed territory (no bridging into a neighbour)
            region = (_smooth_region(region, nucleus, smooth_radius) & (ws == gid)) | nucleus
        new[region & (cell_mask == 0)] = gid
        # bounded = the region never reached the radius cap; unbounded = it hit the cap, so the
        # area is set by the parameter, not by the cell (typically a faint flat cell with no visible edge)
        grown[gid] = bool(dist[region].max() < max_radius - 2)
    return new, grown


def draw_overlay(tdt, dapi, cell_mask, nuc_mask, rows, gate, old_pos_ids, out_path, grown_ids=()):
    """Raw tdTomato (red) + DAPI (blue), cell outlines, nuclei coloured by the disc call."""
    from skimage.segmentation import find_boundaries
    def nrm(a, p=99.5):
        lo, hi = np.percentile(a, [1, p]); return np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
    r = nrm(tdt); b = nrm(dapi)
    rgb = np.stack([r, 0.25 * r, b], -1)
    if old_pos_ids:
        tint = np.isin(cell_mask, list(old_pos_ids))
        rgb[tint] = 0.65 * rgb[tint] + 0.35 * np.array([1.0, 0.2, 1.0])       # magenta: old whole-mask call
    rgb[find_boundaries(cell_mask, mode="inner")] = (1, 1, 1)
    if grown_ids:
        bounded = [g for g, ok in grown_ids.items() if ok]; unbounded = [g for g, ok in grown_ids.items() if not ok]
        if bounded:
            rgb[find_boundaries(np.where(np.isin(cell_mask, bounded), cell_mask, 0), mode="inner")] = (0.2, 0.9, 1.0)   # cyan: grown, real area
        if unbounded:
            rgb[find_boundaries(np.where(np.isin(cell_mask, unbounded), cell_mask, 0), mode="inner")] = (1.0, 0.6, 0.1) # orange: hit the cap, area unknown
    img = (rgb * 255).astype(np.uint8)
    pos_ids = {r_["nucleus_id"] for r_ in rows if gate is not None and r_["tdTomato_disk"] > gate}
    nb = find_boundaries(nuc_mask, mode="inner")
    nid = nuc_mask[nb]
    col = np.where(np.isin(nid, list(pos_ids))[:, None], np.array([[0, 255, 0]]), np.array([[150, 150, 150]])).astype(np.uint8)
    img[nb] = col
    for r_ in rows:
        c = (0, 255, 0) if r_["nucleus_id"] in pos_ids else (150, 150, 150)
        cv2.circle(img, (r_["centroid_x"], r_["centroid_y"]), int(2 * DISC_RADIUS), c, 1)
    imwrite(out_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True, help="whole-cell run dir (has masks/*_instances.png)")
    ap.add_argument("--nuclei", required=True, help="nuclear run dir (has masks/*_instances.png)")
    ap.add_argument("--raw", required=True, help="raw TimePoint dir (for the tdTomato channel)")
    ap.add_argument("-o", "--output", required=True, help="output dir for nuclei.csv + site_summary.csv")
    ap.add_argument("--wells", default=None, help="comma-separated wells to include (default: all)")
    ap.add_argument("--min-nucleus-area", type=int, default=100, help="drop DAPI fragments below this (px)")
    ap.add_argument("--overlays", action="store_true", help="write <out>/overlays/<well>_s<site>_nuclei.png per site")
    ap.add_argument("--grow-orphans", action="store_true", dest="grow",
                    help="give nuclei with no cell mask a cell body grown over the tdTomato signal (marked cell_source=grown)")
    ap.add_argument("--grow-radius", type=int, default=45, help="max growth radius in px from the nucleus (default 45)")
    ap.add_argument("--grow-all", action="store_true",
                    help="grow bodies for every orphan nucleus; default grows only nuclei above --gate (lineage cells)")
    ap.add_argument("--grow-smooth", type=int, default=8, help="disc radius (px) for smoothing grown outlines; 0 = off")
    ap.add_argument("--grow-channel", default="tdTomato",
                    help="channel to grow over: 'tdTomato' (flood over signal above background) or a boundary/cell-body "
                         "stain by its raw channel name, e.g. 'Cy7' for phalloidin (flood from nuclei, stopped by bright ridges)")
    ap.add_argument("--gate", type=float, default=None, help="tdTomato_disk threshold for colouring nuclei in overlays")
    ap.add_argument("--cell-gate", type=float, default=None, dest="cell_gate",
                    help="old whole-mask gate on tdTomato_median (from the cell run's cell_metrics.csv) to tint for comparison")
    args = ap.parse_args(argv)

    cells_dir = Path(args.cells) / "masks"
    nuc_dir = Path(args.nuclei) / "masks"
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    groups = ch.group_sites(Path(args.raw))
    wells = set(w.strip().upper() for w in args.wells.split(",")) if args.wells else None

    old_calls = {}
    if args.cell_gate is not None:
        cm = Path(args.cells) / "cell_metrics.csv"
        if cm.exists():
            with open(cm, newline="") as f:
                for r in csv.DictReader(f):
                    if float(r.get("tdTomato_median", 0) or 0) > args.cell_gate:
                        old_calls.setdefault((r["well"], int(r["site"])), set()).add(int(r["cell_id"]))
    if args.overlays:
        (out / "overlays").mkdir(exist_ok=True)

    all_rows, site_rows = [], []
    grown_masks, grown_flags, grown_rows_all = {}, {}, []
    todo = [(k, f) for k, f in sorted(groups.items()) if not wells or k[0] in wells]
    for i, ((well, site), files) in enumerate(todo, 1):
        tick = f"  [{i}/{len(todo)}] {well}_s{site}:"
        cp = cells_dir / f"{well}_s{site}_instances.png"
        npth = nuc_dir / f"{well}_s{site}_instances.png"
        if not cp.exists() or not npth.exists() or "tdTomato" not in files:
            print(f"{tick} skipped (missing cell mask, nuclear mask, or tdTomato)", flush=True)
            continue
        import tifffile
        cell_mask = imread(cp)
        nuc_mask = imread(npth)
        tdt = tifffile.imread(str(files["tdTomato"]))
        rows = join_site(cell_mask, nuc_mask, tdt, args.min_nucleus_area)
        grown_ids = set()
        if args.grow:
            bimg = None
            if args.grow_channel != "tdTomato":
                if args.grow_channel not in files:
                    print(f"  {well}_s{site}: no channel {args.grow_channel!r} — growing over tdTomato instead")
                else:
                    bimg = tifffile.imread(str(files[args.grow_channel]))
            only = None
            if args.gate is not None and not args.grow_all:
                only = {r["nucleus_id"] for r in rows if r["tdTomato_disk"] > args.gate}
            cell_mask, grown_ids = grow_orphans(cell_mask.astype(np.int32), nuc_mask.astype(np.int32), tdt, rows, args.grow_radius,
                                                boundary_image=bimg, only_nuclei=only, smooth_radius=args.grow_smooth)
            rows = join_site(cell_mask, nuc_mask, tdt, args.min_nucleus_area)      # re-join against the grown masks
            grown_masks[(well, site)] = (cell_mask.astype(np.int32), set(int(i) for i in grown_ids))
            grown_flags[(well, site)] = {int(k): bool(v) for k, v in grown_ids.items()}
            grown_rows_all.extend(grown_ids)
            for r in rows:
                if r["cell_id"] in grown_ids:
                    r["cell_source"] = "grown" if grown_ids[r["cell_id"]] else "grown_unbounded"
                else:
                    r["cell_source"] = "model" if r["cell_id"] > 0 else "none"
            if (out / "masks_grown").mkdir(exist_ok=True) is None:
                imwrite(out / "masks_grown" / f"{well}_s{site}_instances.png", cell_mask.astype(np.uint16))
        if args.overlays and "DAPI" in files:
            dapi = tifffile.imread(str(files["DAPI"]))
            draw_overlay(tdt, dapi, cell_mask.astype(np.int32), nuc_mask.astype(np.int32), rows, args.gate,
                         old_calls.get((well, site), set()), out / "overlays" / f"{well}_s{site}_nuclei.png", grown_ids)
        for r in rows:
            all_rows.append({"well": well, "site": site, **r})
        n = len(rows); unc = sum(r["cell_id"] == 0 for r in rows)
        n_cells = int(cell_mask.max())
        cells_with_nuc = len({r["cell_id"] for r in rows if r["cell_id"] > 0})
        site_rows.append({"well": well, "site": site, "n_nuclei": n, "n_cells": n_cells,
                          "nuclei_without_cell": unc, "cells_without_nucleus": n_cells - cells_with_nuc,
                          "cells_with_2plus_nuclei": sum(1 for r in rows if r["n_nuclei_in_cell"] >= 2 and r["cell_id"] > 0) and
                                                     len({r["cell_id"] for r in rows if r["n_nuclei_in_cell"] >= 2})})
        print(f"{tick} {n} nuclei, {n_cells} cells, {unc} nuclei with no cell", flush=True)

    # per-cell table: cell_metrics.csv columns + nucleus aggregates
    cm = Path(args.cells) / "cell_metrics.csv"
    if cm.exists() and all_rows:
        import pandas as pd
        cells_df = pd.read_csv(cm)
        if wells:
            cells_df = cells_df[cells_df.well.isin(wells)]
        nuc_df = pd.DataFrame(all_rows)
        inside = nuc_df[nuc_df.cell_id > 0]
        agg = (inside.groupby(["well", "site", "cell_id"])
                     .agg(n_nuclei=("nucleus_id", "size"),
                          nucleus_ids=("nucleus_id", lambda x: "|".join(str(i) for i in x)),
                          nucleus_area_sum=("nucleus_area", "sum"),
                          tdTomato_disk_max=("tdTomato_disk", "max"),
                          tdTomato_disk_mean=("tdTomato_disk", "mean"))
                     .reset_index())
        joined = cells_df.merge(agg, on=["well", "site", "cell_id"], how="left")
        joined["cell_source"] = "model"
        # grown cells are not in the model's cell_metrics.csv: measure their morphology from masks_grown/
        if args.grow and grown_rows_all:
            from skimage.measure import regionprops_table
            extra = []
            for (well, site), (gm, ids) in grown_masks.items():
                if not ids:
                    continue
                t = pd.DataFrame(regionprops_table(gm, properties=["label", "area", "perimeter", "centroid", "bbox",
                                                                     "solidity", "eccentricity", "extent",
                                                                     "axis_major_length", "axis_minor_length"]))
                t = t[t.label.isin(ids)].rename(columns={"label": "cell_id", "centroid-0": "centroid_y", "centroid-1": "centroid_x"})
                t["bbox_width"] = t["bbox-3"] - t["bbox-1"]; t["bbox_height"] = t["bbox-2"] - t["bbox-0"]
                t["aspect_ratio"] = (np.maximum(t.bbox_width, t.bbox_height) / np.maximum(np.minimum(t.bbox_width, t.bbox_height), 1)).round(4)
                t["circularity"] = (4 * np.pi * t.area / np.maximum(t.perimeter, 1) ** 2).round(4)
                t = t.drop(columns=[c for c in t.columns if c.startswith("bbox-")])
                t.insert(0, "site", site); t.insert(0, "well", well)
                t["cell_source"] = t.cell_id.map(lambda i: "grown" if grown_flags[(well, site)].get(int(i), False) else "grown_unbounded")
                extra.append(t)
            if extra:
                extra = pd.concat(extra, ignore_index=True).merge(agg, on=["well", "site", "cell_id"], how="left")
                joined = pd.concat([joined, extra], ignore_index=True)
        joined["n_nuclei"] = joined["n_nuclei"].fillna(0).astype(int)
        joined["tdTomato_disk_mean"] = joined["tdTomato_disk_mean"].round(1)
        if args.gate is not None:
            joined["tdT_gate"] = args.gate
            joined["tdT_pos"] = joined["tdTomato_disk_max"] > args.gate      # NaN (no nucleus) -> False
        joined.to_csv(out / "cell_metrics_joined.csv", index=False)
        print(f"wrote {out / 'cell_metrics_joined.csv'} ({len(joined)} cells; {int((joined.n_nuclei == 0).sum())} without a nucleus)")

    for name, rows in [("nuclei.csv", all_rows), ("site_summary.csv", site_rows)]:
        if rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out / 'nuclei.csv'} ({len(all_rows)} nuclei) and {out / 'site_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
