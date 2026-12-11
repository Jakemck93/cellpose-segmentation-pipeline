#!/usr/bin/env python3
"""
Unified command-line interface for the organoid segmentation pipeline.

Replaces the old segment_organoids_v2/v3/v4 scripts with one installable command:

    segment-organoids run <inputs> --stack -o results/ [--well-map map.csv] [--resume]
    segment-organoids verify [--model PATH]          # check env + model loads
    segment-organoids gen-config > pipeline.yaml     # print a sample config

Designed for unattended cluster runs: writes a run_manifest.json (provenance), streams
CSV rows + per-frame status markers to disk (so a preempted job can --resume), and records
per-frame QC status.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import __version__
from .config import PipelineConfig, generate_sample_config
from .segmenter import (
    OrganoidSegmenter,
    save_segmentation_overlay,
    save_binary_mask,
    save_instance_mask,
)
from .io_utils import create_image_sources, load_image_source
from .progress import ProgressTracker, ImageResult
from .manifest import write_manifest, sha256_file

logger = logging.getLogger("organoid_pipeline")


# --------------------------------------------------------------------------- helpers

def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def load_well_map(path: str) -> dict:
    """Load an annotated well map CSV into a frame-index -> {well, site, condition} lookup."""
    well_map = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                frame_idx = int(row["frame"])
            except (KeyError, ValueError):
                continue
            well_map[frame_idx] = {
                "well": row.get("well", ""),
                "site": row.get("site", ""),
                "condition": row.get("condition", ""),
            }
    return well_map


def extract_frame_index(name: str) -> Optional[int]:
    """Extract the frame index from a stack frame name like 'stack_frame042'."""
    m = re.search(r"_frame(\d+)$", name)
    return int(m.group(1)) if m else None


def _well_cols(idx: Optional[int], well_map: dict) -> dict:
    info = well_map.get(idx, {}) if idx is not None else {}
    return {"well": info.get("well", ""), "site": info.get("site", ""),
            "condition": info.get("condition", "")}


def _reconcile_csv(path: Path, fieldnames: list, keep_names: set) -> None:
    """
    Resume-safety: rewrite a CSV keeping only rows whose image_name is in `keep_names`
    (the set of frames with a .done marker = committed). This drops rows from frames that
    were in-flight at a crash (no marker yet) and any torn trailing line, so re-processing
    them cannot create duplicate rows. Also realigns columns to the current `fieldnames`.
    """
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("image_name") in keep_names]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def build_config_from_args(args) -> PipelineConfig:
    """
    Build a PipelineConfig: start from --config YAML (or defaults), then apply any CLI flag
    that was explicitly provided. Overridable flags default to None so passing a value equal
    to a default still overrides the YAML (fixes the old sentinel-equality bug).
    """
    config = PipelineConfig.from_yaml(Path(args.config)) if args.config else PipelineConfig()
    s = config.segmentation

    def setif(attr, val):
        if val is not None:
            setattr(s, attr, val)

    setif("model_type", args.model)
    setif("gpu", args.gpu)
    setif("use_bfloat16", args.bfloat16)
    setif("diameter", args.diameter)
    setif("cellprob_threshold", args.cellprob_threshold)
    setif("flow_threshold", args.flow_threshold)
    setif("min_size", args.min_size)
    setif("niter", args.niter)
    setif("min_area", args.min_area)
    setif("min_area_frac", args.min_area_frac)
    setif("normalize", args.normalize)
    setif("normalize_percentile_low", args.norm_low)
    setif("normalize_percentile_high", args.norm_high)
    setif("invert", args.invert)
    setif("use_well_mask", args.use_well_mask)
    setif("overseg_count_threshold", args.overseg_threshold)
    setif("augment", args.augment)
    setif("seed", args.seed)

    if args.segment_channels is not None:
        s.segment_channels = [int(c) for c in args.segment_channels.split(",") if c.strip() != ""]

    if args.output is not None:
        config.output.output_dir = Path(args.output)
    if args.stack:
        config.treat_as_stack = True
    if args.no_masks:
        config.processing.save_masks = False
    if args.no_overlays:
        config.processing.save_overlays = False
    if args.fail_fast:
        config.processing.continue_on_error = False
    if args.verbose:
        config.processing.verbose = True
    return config


# --------------------------------------------------------------------------- run

SUMMARY_TAIL = ["status", "qc_status", "qc_flags", "organoid_count", "avg_size",
                "total_area", "coverage_percent", "processing_time_seconds", "error"]
CELL_TAIL = ["cell_id", "area", "perimeter", "circularity", "centroid_x", "centroid_y",
             "bbox_width", "bbox_height", "aspect_ratio", "solidity", "eccentricity",
             "extent", "axis_major_length", "axis_minor_length"]


def cmd_run(args) -> int:
    setup_logging(args.verbose)
    config = build_config_from_args(args)

    out = config.output.output_dir
    masks_dir = out / config.output.masks_subdir
    overlays_dir = out / "overlays"
    status_dir = out / "status"
    for d in (out, masks_dir, overlays_dir, status_dir):
        d.mkdir(parents=True, exist_ok=True)

    well_map = load_well_map(args.well_map) if args.well_map else None
    has_wells = well_map is not None

    # Provenance manifest (records code/model/params/env for this run).
    write_manifest(out, config, list(args.inputs), __version__,
                   extra={"resume": bool(args.resume), "well_map": args.well_map})

    # Discover frames up front (so we know the total and can skip-resume before loading).
    try:
        sources = create_image_sources(args.inputs, treat_as_stack=config.treat_as_stack)
    except Exception as e:
        logger.error("Input discovery failed: %s", e)
        return 1
    total = len(sources)
    logger.info("Discovered %d image(s)/frame(s)", total)

    # Initialize the model BEFORE opening output files, so a model-load failure can't leak
    # open file handles.
    segmenter = OrganoidSegmenter(config.segmentation)
    segmenter.initialize()

    # Streaming, resume-safe CSV setup.
    summary_path = out / config.output.csv_filename
    cells_path = out / "cell_metrics.csv"
    well_cols = ["well", "site", "condition"] if has_wells else []
    summary_fields = ["image_name"] + well_cols + SUMMARY_TAIL
    cell_fields = ["image_name"] + well_cols + CELL_TAIL

    # A .done marker is the per-frame commit point.
    done_names = {p.name[:-len(".done")] for p in status_dir.glob("*.done")}
    if args.resume:
        _reconcile_csv(summary_path, summary_fields, done_names)
        _reconcile_csv(cells_path, cell_fields, done_names)

    mode = "a" if args.resume else "w"
    sf = open(summary_path, mode, newline="")
    cf = open(cells_path, mode, newline="")
    sw = csv.DictWriter(sf, fieldnames=summary_fields, extrasaction="ignore")
    cw = csv.DictWriter(cf, fieldnames=cell_fields, extrasaction="ignore")
    if mode == "w" or summary_path.stat().st_size == 0:
        sw.writeheader(); sf.flush()
    if mode == "w" or cells_path.stat().st_size == 0:
        cw.writeheader(); cf.flush()

    tracker = ProgressTracker(output_dir=out, total_images=total,
                              log_filename=config.output.log_filename, show_progress=True)
    tracker.start()

    qc_tally: dict = {}
    n_unmatched = 0    # stack frame index present but not in the well map
    n_no_frameidx = 0  # name has no _frameNNN, so a well-map join is impossible

    for source in sources:
        name = source.name
        idx = extract_frame_index(name)
        marker = status_dir / f"{name}.done"
        if args.resume and marker.exists():
            tracker.update(ImageResult(name=name, status="skipped"))
            continue
        if has_wells:
            if idx is None:
                n_no_frameidx += 1
            elif idx not in well_map:
                n_unmatched += 1

        t0 = time.time()
        try:
            source = load_image_source(source)
            result = segmenter.segment(source.image_data, name=name)
            elapsed = time.time() - t0

            ir = ImageResult(
                name=name, status="success",
                organoid_count=result.organoid_count, avg_size=result.avg_size,
                total_area=result.total_area, coverage_percent=result.coverage_percent,
                processing_time_seconds=elapsed,
                qc_status=result.qc_status, qc_flags=result.qc_flags,
            )
            qc_tally[result.qc_status] = qc_tally.get(result.qc_status, 0) + 1

            if result.instances is not None and result.organoid_count > 0:
                if config.processing.save_masks:
                    save_binary_mask(result.instances, masks_dir / f"{name}_mask.png")
                    save_instance_mask(result.instances, masks_dir / f"{name}_instances.png")
                if config.processing.save_overlays:
                    # Draw over the image actually segmented (handles raw multi-channel /
                    # channels-first inputs), falling back to the raw frame.
                    base = result.display_image if result.display_image is not None else source.image_data
                    save_segmentation_overlay(base, result.instances,
                                              overlays_dir / f"{name}_overlay.png")

            srow = ir.to_dict()
            if has_wells:
                srow.update(_well_cols(idx, well_map))
            sw.writerow(srow); sf.flush()

            if result.cell_metrics:
                wc = _well_cols(idx, well_map) if has_wells else {}
                for m in result.cell_metrics:
                    cw.writerow({"image_name": name, **wc, **m})
                cf.flush()

            marker.write_text(json.dumps({"status": "success", "qc_status": result.qc_status,
                                          "organoid_count": result.organoid_count}))

        except Exception as e:  # noqa: BLE001 - we record and (optionally) continue
            elapsed = time.time() - t0
            logger.error("Failed to process %s: %s", name, e)
            ir = ImageResult(name=name, status="failed", error_message=str(e),
                             processing_time_seconds=elapsed, qc_status="error")
            srow = ir.to_dict()
            if has_wells:
                srow.update(_well_cols(idx, well_map))
            sw.writerow(srow); sf.flush()
            if not config.processing.continue_on_error:
                tracker.update(ir)
                sf.close(); cf.close()
                tracker.finish(); tracker.print_summary()
                return 1

        tracker.update(ir)

    tracker.finish()
    sf.close(); cf.close()
    tracker.print_summary()

    # QC + provenance summary
    if qc_tally:
        print("QC status breakdown:")
        for k in sorted(qc_tally):
            print(f"  {k}: {qc_tally[k]}")
    if has_wells and n_no_frameidx:
        logger.warning("%d frame(s) have no _frameNNN in their name; a well-map join needs "
                       "stack frame names, so well/site/condition are blank for those.", n_no_frameidx)
    if has_wells and n_unmatched:
        logger.warning("%d stack frame(s) had a frame index not present in the well map "
                       "(blank well/condition).", n_unmatched)
    logger.info("Summary CSV: %s", summary_path)
    logger.info("Cell metrics CSV: %s", cells_path)
    logger.info("Run manifest: %s", out / "run_manifest.json")
    return 0


# --------------------------------------------------------------------------- verify

def cmd_verify(args) -> int:
    setup_logging(args.verbose)
    print("=== Environment ===")
    from .manifest import _pkg_version
    for pkg in ("cellpose", "torch", "numpy", "scipy", "scikit-image",
                "opencv-python-headless", "opencv-python", "tifffile"):
        v = _pkg_version(pkg)
        if v:
            print(f"  {pkg}: {v}")
    try:
        import torch
        print(f"  torch CUDA available: {torch.cuda.is_available()}")
        mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        print(f"  torch MPS available:  {mps}")
        if torch.cuda.is_available():
            print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"  torch check failed: {e}")

    model = args.model or "cpsam"
    p = Path(model)
    if p.exists() and p.is_file():
        print(f"\n=== Model file ===\n  path: {p.resolve()}\n  sha256: {sha256_file(p)}")

    print(f"\n=== Loading model '{model}' ===")
    from .config import SegmentationConfig
    cfg = SegmentationConfig(model_type=model, gpu=args.gpu if args.gpu is not None else True)
    if args.bfloat16 is not None:
        cfg.use_bfloat16 = args.bfloat16
    seg = OrganoidSegmenter(cfg)
    try:
        t0 = time.time()
        seg.initialize()
        print(f"  loaded OK in {time.time()-t0:.1f}s; device={getattr(seg.model, 'device', '?')}")
    except Exception as e:
        print(f"  MODEL LOAD FAILED: {e}")
        return 1

    # Tiny synthetic inference so we know eval() actually runs in this environment.
    try:
        img = np.zeros((96, 96), dtype=np.uint16)
        rr, cc = np.ogrid[:96, :96]
        for cy, cx in [(30, 30), (60, 65)]:
            img[(rr - cy) ** 2 + (cc - cx) ** 2 <= 12 ** 2] = 4000
        res = seg.segment(img, name="verify")
        print(f"  synthetic inference OK: detected {res.organoid_count} object(s), qc={res.qc_status}")
    except Exception as e:
        print(f"  synthetic inference FAILED: {e}")
        return 1
    print("\nVERIFY OK")
    return 0


# --------------------------------------------------------------------------- parser

def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("inputs", nargs="+", help="Image files, directories, or glob patterns")
    p.add_argument("-o", "--output", default=None, help="Output directory (default ./results)")
    p.add_argument("--config", metavar="FILE", help="Load settings from a YAML config file")
    p.add_argument("--stack", action="store_true", help="Treat TIFF files as multi-frame stacks")
    p.add_argument("--well-map", default=None, help="Annotated well map CSV (frame->well/site/condition)")
    p.add_argument("--resume", action="store_true", help="Skip frames already completed (status/<name>.done)")
    p.add_argument("--fail-fast", dest="fail_fast", action="store_true", help="Stop on first error")
    p.add_argument("-v", "--verbose", action="store_true")

    # Model / device
    p.add_argument("--model", default=None, help="Cellpose model: cpsam (default) or a custom path")
    p.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=None, help="Use GPU (--no-gpu to disable)")
    p.add_argument("--bfloat16", action=argparse.BooleanOptionalAction, default=None,
                   help="Use bfloat16 (--no-bfloat16 forces fp32; needed off on Turing GPUs / some CPU)")

    # Detection
    p.add_argument("--diameter", type=float, default=None, help="Object diameter in px (set this to curb over-seg)")
    p.add_argument("--cellprob-threshold", dest="cellprob_threshold", type=float, default=None)
    p.add_argument("--flow-threshold", dest="flow_threshold", type=float, default=None)
    p.add_argument("--min-size", dest="min_size", type=int, default=None, help="Min mask size in px (model level)")
    p.add_argument("--niter", type=int, default=None)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=None, help="Test-time augmentation (slow)")

    # Channels / normalization
    p.add_argument("--segment-channels", dest="segment_channels", default=None,
                   help="Comma-separated channel indices to segment on, e.g. '2' or '0,2'")
    p.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--norm-low", dest="norm_low", type=float, default=None, help="Lower normalization percentile")
    p.add_argument("--norm-high", dest="norm_high", type=float, default=None, help="Upper normalization percentile")
    p.add_argument("--invert", action=argparse.BooleanOptionalAction, default=None, help="Invert (brightfield)")

    # Filtering / QC
    p.add_argument("--min-area", dest="min_area", type=int, default=None, help="Min object area in px")
    p.add_argument("--min-area-frac", dest="min_area_frac", type=float, default=None,
                   help="Min object area as a fraction of image pixels (scales across image sizes)")
    p.add_argument("--use-well-mask", dest="use_well_mask", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--overseg-threshold", dest="overseg_threshold", type=int, default=None,
                   help="Flag frames with object count above this as SUSPECT_OVERSEG")
    p.add_argument("--seed", type=int, default=None)

    # Output
    p.add_argument("--no-masks", dest="no_masks", action="store_true", help="Do not save mask images")
    p.add_argument("--no-overlays", dest="no_overlays", action="store_true", help="Do not save overlay images")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segment-organoids",
        description="Cellpose-based segmentation pipeline for fluorescence microscopy.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Segment images / stacks")
    _add_run_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_verify = sub.add_parser("verify", help="Check environment + that the model loads and runs")
    p_verify.add_argument("--model", default=None)
    p_verify.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=None)
    p_verify.add_argument("--bfloat16", action=argparse.BooleanOptionalAction, default=None)
    p_verify.add_argument("-v", "--verbose", action="store_true")
    p_verify.set_defaults(func=cmd_verify)

    p_gen = sub.add_parser("gen-config", help="Print a sample YAML config")
    p_gen.set_defaults(func=lambda a: (print(generate_sample_config()), 0)[1])

    return parser


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
