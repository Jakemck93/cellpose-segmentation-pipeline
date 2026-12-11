#!/usr/bin/env python3
"""
Segment AT2->AT1 organoids from RAW 16-bit, multi-channel input.

This is the corrected ingestion path (replaces 8-bit RGB composites + single-channel
segmentation). For each (well, site) it:
  1. resolves each raw single-channel TIFF to a marker via metadata (organoid_pipeline.channels),
  2. stacks the requested markers into one full-bit-depth (H, W, C) array (no 8-bit cast),
  3. segments that multi-channel stack with Cellpose,
  4. writes masks, overlays, per-cell metrics (raw 16-bit intensities, background-subtracted),
     a per-site summary (with QC), and a per-well summary (optionally gated, see --gate).

Each finished site is also recorded in ``<out>/sites/<well>_s<site>.json``, so ``--resume`` can
skip it after an interruption; the CSVs are always rebuilt from those records. Progress is printed
as ``[i/n]`` lines with a time-left estimate (the at2at1 GUI reads them).

Usage:
  python scripts/segment_raw_multichannel.py <raw TimePoint_1 dir> \
      --config configs/at2_at1_multichannel.yaml --markers tdTomato,DAPI -o <out>
  # quick local smoke test (few sites, downscaled, CPU):
  python scripts/segment_raw_multichannel.py <raw_dir> --max-sites 1 --downscale 4 --no-gpu
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from organoid_pipeline import (
    PipelineConfig, OrganoidSegmenter, SegmentationResult,
    save_segmentation_overlay, save_binary_mask, save_instance_mask,
)
import yaml

from organoid_pipeline import channels as ch
from organoid_pipeline import cell_intensity as ci

# Preferred ordering for measured markers (any others follow, sorted). Brightfield excluded.
_MARKER_ORDER = ["tdTomato", "DAPI", "MUC1", "Aqp5"]


def parse_filter_markers(s):
    """Parse 'FITC=MUC1,Cy5=Aqp5' -> {'FITC': 'MUC1', 'Cy5': 'Aqp5'}."""
    out = {}
    for part in (s or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"--filter-markers entry {part!r} must be FILTER=MARKER")
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def measure_markers_for_site(present):
    """Fluorescence markers present at a site (brightfield excluded), in a stable order."""
    markers = [m for m in present if m != ch.BRIGHTFIELD]
    known = [m for m in _MARKER_ORDER if m in markers]
    rest = sorted(m for m in markers if m not in _MARKER_ORDER)
    return known + rest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raw_dir", help="Directory of raw single-channel TIFFs (one per wavelength)")
    p.add_argument("-o", "--output", default=None, help="Output dir (overrides config)")
    p.add_argument("--config", default=None, help="Pipeline YAML config")
    p.add_argument("--markers", default="tdTomato,DAPI",
                   help="Comma-separated markers to segment on, in channel order (default tdTomato,DAPI)")
    p.add_argument("--filter-markers", default=None,
                   help="Experiment-specific filter->marker map for VARIABLE channels, e.g. "
                        "'FITC=MUC1,Cy5=Aqp5'. TRITC/DAPI/TL are fixed. Overrides config.")
    p.add_argument("--model", default=None, help="Override model_type / checkpoint path")
    p.add_argument("--no-gpu", dest="gpu", action="store_false", default=None)
    p.add_argument("--max-sites", type=int, default=None, help="Only process the first N sites")
    p.add_argument("--downscale", type=int, default=1, help="Downsample factor for a quick smoke test")
    p.add_argument("--gate", action="append", default=None,
                   help="MARKER=threshold (background-subtracted per-cell median) for per-well positive "
                        "fractions, repeatable: --gate tdTomato=300 --gate Cy5=150")
    p.add_argument("--plate-map", default=None,
                   help="CSV with a 'well' column; its other columns are joined into well_summary.csv")
    p.add_argument("--resume", action="store_true",
                   help="Skip sites an earlier run into the same output folder already finished "
                        "(failed sites are retried)")
    return p


def _jsonable(o):
    """numpy scalars -> Python numbers for json.dump."""
    return o.item() if hasattr(o, "item") else str(o)


def write_site_record(path: Path, summary: dict, cells: list) -> None:
    """One site's summary row and per-cell rows; written to a temp file first so a kill mid-write
    never leaves a truncated record that --resume would trust."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"summary": summary, "cells": cells}, default=_jsonable), encoding="utf-8")
    tmp.replace(path)


def read_site_record(path: Path):
    """(summary, cells), or None if the record is missing or unreadable."""
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
        return rec["summary"], rec["cells"]
    except (OSError, ValueError, KeyError):
        return None


def site_done(path: Path) -> bool:
    rec = read_site_record(path)
    return rec is not None and rec[0].get("status") != "failed"


def _downscale(stack: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return stack
    return stack[::factor, ::factor, ...]


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    config = (PipelineConfig.from_yaml(Path(args.config)) if args.config
              else PipelineConfig())
    if args.output:
        config.output.output_dir = Path(args.output)
    if args.model:
        config.segmentation.model_type = args.model
    if args.gpu is not None:
        config.segmentation.gpu = args.gpu

    markers = [m.strip() for m in args.markers.split(",") if m.strip()]

    # Experiment-specific filter->marker overrides: config `channel_markers`, then CLI (CLI wins).
    overrides = {}
    if args.config:
        raw_cfg = yaml.safe_load(Path(args.config).read_text()) or {}
        overrides.update(raw_cfg.get("channel_markers", {}) or {})
    if args.filter_markers:
        overrides.update(parse_filter_markers(args.filter_markers))

    out = Path(config.output.output_dir)
    masks_dir = out / config.output.masks_subdir
    overlays_dir = out / "overlays"
    sites_dir = out / "sites"
    for d in (out, masks_dir, overlays_dir, sites_dir):
        d.mkdir(parents=True, exist_ok=True)

    groups = ch.group_sites(Path(args.raw_dir), overrides=overrides)
    sites = sorted(groups)
    if args.max_sites is not None:
        sites = sites[:args.max_sites]
    print(f"Found {len(groups)} sites; processing {len(sites)}. Segmenting on: {markers}")
    print(f"Filter overrides: {overrides or '(none — variable channels use filter names)'}")

    def record(well, site):
        return sites_dir / f"{well}_s{site}.json"

    todo = [s for s in sites if not (args.resume and site_done(record(*s)))]
    if args.resume:
        print(f"{len(sites) - len(todo)} already done, {len(todo)} to go")

    segmenter = None
    if todo:
        segmenter = OrganoidSegmenter(config.segmentation)
        segmenter.initialize()

    t_start = time.time()
    for i, (well, site) in enumerate(todo, 1):
        name = f"{well}_s{site}"
        tick = f"  [{i}/{len(todo)}] {name}:"
        present = groups[(well, site)]
        missing = [m for m in markers if m not in present]
        if missing:
            print(f"{tick} SKIP (missing {missing})", flush=True)
            write_site_record(record(well, site), dict(
                well=well, site=site, status="missing_channels", markers="|".join(markers), n_cells=0,
                coverage_percent=0.0, avg_size=0.0, qc_status="missing_channels"), [])
            continue

        t0 = time.time()
        site_cells = []
        try:
            stack, idx = ch.load_site_stack(present, markers)
            stack = _downscale(stack, args.downscale)
            result: SegmentationResult = segmenter.segment(stack, name=name)
            dt = time.time() - t0
            left = round((time.time() - t_start) / i * (len(todo) - i) / 60)
            print(f"{tick} {result.organoid_count} cells  qc={result.qc_status}  "
                  f"({dt:.0f}s, ~{left} min left)", flush=True)

            if result.instances is not None and result.organoid_count > 0:
                if config.processing.save_masks:
                    save_binary_mask(result.instances, masks_dir / f"{name}_mask.png")
                    save_instance_mask(result.instances, masks_dir / f"{name}_instances.png")
                if config.processing.save_overlays and result.display_image is not None:
                    save_segmentation_overlay(result.display_image, result.instances,
                                              overlays_dir / f"{name}_overlay.png")
            # Per-cell marker intensity on the RAW 16-bit pixels (background-subtracted).
            morph_by_id = {m["cell_id"]: m for m in (result.cell_metrics or [])}
            if result.instances is not None and result.organoid_count > 0:
                meas_markers = measure_markers_for_site(present)
                meas_stack, _ = ch.load_site_stack(present, meas_markers)
                meas_stack = _downscale(meas_stack, args.downscale)
                intens, _ = ci.measure_cells(result.instances, meas_stack, meas_markers)
                for r in intens:
                    merged = {"well": well, "site": site, **morph_by_id.get(r["cell_id"], {}), **r}
                    site_cells.append(merged)
            else:
                for m in (result.cell_metrics or []):
                    site_cells.append({"well": well, "site": site, **m})

            write_site_record(record(well, site), {
                "well": well, "site": site, "status": "success", "markers": "|".join(markers),
                "n_cells": result.organoid_count, "coverage_percent": round(result.coverage_percent, 4),
                "avg_size": round(result.avg_size, 1), "qc_status": result.qc_status}, site_cells)
        except Exception as e:
            print(f"{tick} FAILED ({e})", flush=True)
            write_site_record(record(well, site), dict(
                well=well, site=site, status="failed", markers="|".join(markers), n_cells=0,
                coverage_percent=0.0, avg_size=0.0, qc_status="failed"), [])
            if not config.processing.continue_on_error:
                raise

    # every site of this run, whether segmented now or by an earlier (resumed) run
    summary_rows, cell_rows = [], []
    for (well, site) in sites:
        rec = read_site_record(record(well, site))
        if rec is not None:
            summary_rows.append(rec[0])
            cell_rows.extend(rec[1])

    # write CSVs (union of keys so heterogeneous rows — e.g. sites missing a marker — are safe)
    with open(out / config.output.csv_filename, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["well", "site", "status", "markers", "n_cells",
                                          "coverage_percent", "avg_size", "qc_status"])
        w.writeheader(); w.writerows(summary_rows)
    if cell_rows:
        fieldnames = list(dict.fromkeys(k for r in cell_rows for k in r))  # ordered union
        with open(out / "cell_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader(); w.writerows(cell_rows)

    # Per-well roll-up (counts, morphology, per-marker intensity; gates via --gate).
    from organoid_pipeline import well_summary as ws
    well_rows = ws.summarize_wells(cell_rows, summary_rows, ws.parse_gates(args.gate),
                                   ws.read_plate_map(Path(args.plate_map)) if args.plate_map else None)
    if well_rows:
        fieldnames = list(dict.fromkeys(k for r in well_rows for k in r))
        with open(out / "well_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader(); w.writerows(well_rows)

    ok = sum(r["status"] == "success" for r in summary_rows)
    total_cells = sum(r["n_cells"] for r in summary_rows)
    print(f"\nDone: {ok}/{len(summary_rows)} sites segmented, {total_cells} cells total.")
    print(f"Per site: {out / config.output.csv_filename}   per cell: {out / 'cell_metrics.csv'}   "
          f"per well: {out / 'well_summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
