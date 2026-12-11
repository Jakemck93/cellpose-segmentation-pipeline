"""
Segmentation evaluation harness — the "measure before you tune" tool.

Turns a model + config into measured accuracy against hand-labeled ground truth, so
segmentation changes (diameter, cellprob_threshold, channel choice, custom checkpoint)
can be chosen on numbers instead of eyeballing overlays.

It ties three things together that already exist separately:
- ``io``/``tifffile`` loading of a validation image,
- ``OrganoidSegmenter`` (the exact production segmentation path), and
- ``metrics`` (AP@IoU / F1 / count error, Cellpose-convention matching).

Ground truth = Cellpose ``*_seg.npy`` files (hand-corrected in the GUI; they carry an
``ismanual`` flag). Each is matched to the image it was drawn on by filename stem: an
image ``FOO.tif`` pairs with ``FOO_seg.npy`` in the same directory.

Usage:
    # score the built-in cpsam model on a validation folder (CPU is fine, just slow)
    python -m organoid_pipeline.evaluate validation/test \\
        --model cpsam -o eval/cpsam --limit 4

    # score a fine-tuned checkpoint, feeding Cellpose a chosen diameter
    python -m organoid_pipeline.evaluate validation/test \\
        --model models/my_finetuned_checkpoint \\
        --diameter 60 --cellprob-threshold -1 -o eval/finetuned_d60_cp-1

    # sweep configs and compare (each --config is a labeled row in the summary)
    python -m organoid_pipeline.evaluate <val_dir> --config base=configs/base.yaml \\
        --config lowcp=configs/lowcp.yaml -o eval/sweep

    # re-score predictions already saved by a previous run (no model / GPU needed)
    python -m organoid_pipeline.evaluate <val_dir> --pred-dir eval/arm/pred_masks \
        --filter-gt --frames C04_s9,F03_s4,G03_s2 -o eval/arm_rescored

Scoring protocol — keep it symmetric. The segmenter drops predicted objects that are
small (``min_area``) or within ``edge_margin`` px of the frame border. Ground truth keeps
them, so an unfiltered comparison charges the model for every edge cell as a false
negative (measured: recall 0.0-0.1 on edge-touching GT cells, ~5 recall points on the
AT2->AT1 test set). Use ``--filter-gt`` so GT is filtered with the SAME min_area /
edge_margin as the predictions, or set ``--edge-margin 0`` to keep edge cells on both
sides. ``--pred-dir`` scores predictions as they were saved, so pair it with ``--filter-gt``
and the edge_margin they were saved with.

The per-frame CSV shows exactly which frames are missed (low recall / negative
count_error = under-detection, the AT1-cell problem), and the aggregate line is the single
number to optimize.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from .config import PipelineConfig, SegmentationConfig
from .segmenter import OrganoidSegmenter, save_instance_mask, save_segmentation_overlay
from . import metrics
from .channels import is_appledouble

logger = logging.getLogger(__name__)

# Suffixes that mark a ground-truth label file for a given image stem.
_GT_SUFFIXES = ("_seg",)
_IMAGE_EXTS = (".tif", ".tiff", ".png")


def _load_image(path: Path) -> np.ndarray:
    """Load a validation image at full bit depth, preserving channels (no PIL RGB cast)."""
    try:
        import tifffile
        if path.suffix.lower() in (".tif", ".tiff"):
            return np.asarray(tifffile.imread(str(path)))
    except ImportError:
        pass
    from .imagefiles import imread
    img = imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def discover_pairs(val_dir: Path) -> List[Tuple[Path, Path]]:
    """
    Find (image, ground-truth) pairs in a directory.

    An image ``FOO.<ext>`` is paired with ``FOO_seg.npy`` in the same directory. Images
    with no matching GT (and the GT/label files themselves) are skipped.
    """
    val_dir = Path(val_dir)
    gt_by_stem: Dict[str, Path] = {}
    for p in sorted(val_dir.glob("*_seg.npy")):
        if is_appledouble(p):
            continue
        gt_by_stem[p.name[: -len("_seg.npy")]] = p

    pairs: List[Tuple[Path, Path]] = []
    for p in sorted(val_dir.iterdir()):
        if p.suffix.lower() not in _IMAGE_EXTS or is_appledouble(p):
            continue
        stem = p.stem
        if stem in gt_by_stem:
            pairs.append((p, gt_by_stem[stem]))
    return pairs


def filter_labels(labels: np.ndarray, min_area: int = 0, edge_margin: int = 0) -> np.ndarray:
    """
    Relabel a mask, dropping objects with area <= ``min_area`` or whose bounding box comes
    within ``edge_margin`` px of the frame border — the same two rules
    ``OrganoidSegmenter._filter_instances`` applies to predictions. Applying them to the
    ground truth makes the GT/pred comparison symmetric.
    """
    labels = labels.astype(np.int32)
    max_label = int(labels.max())
    if max_label == 0 or (min_area <= 0 and edge_margin <= 0):
        return labels
    h, w = labels.shape[:2]
    areas = np.bincount(labels.ravel(), minlength=max_label + 1)
    slices = ndi.find_objects(labels)
    lut = np.zeros(max_label + 1, dtype=np.int32)
    new_id = 0
    for obj_id in range(1, max_label + 1):
        sl = slices[obj_id - 1]
        if sl is None or areas[obj_id] <= min_area:
            continue
        y_sl, x_sl = sl
        if edge_margin > 0 and (y_sl.start < edge_margin or y_sl.stop - 1 > h - 1 - edge_margin or
                                x_sl.start < edge_margin or x_sl.stop - 1 > w - 1 - edge_margin):
            continue
        new_id += 1
        lut[obj_id] = new_id
    return lut[labels]


def wells_in(pairs: Sequence[Tuple[Path, Path]]) -> set:
    """Well ids (e.g. 'G04') from frame stems named ``<well>_s<site>``."""
    return {p.stem.split("_s")[0] for p, _ in pairs if "_s" in p.stem}


def evaluate_config(
    val_dir: Path,
    seg_config: SegmentationConfig,
    out_dir: Optional[Path] = None,
    thresholds: Sequence[float] = metrics.DEFAULT_THRESHOLDS,
    filter_gt_min_area: bool = False,
    save_predictions: bool = True,
    limit: Optional[int] = None,
    label: str = "config",
    pred_dir_in: Optional[Path] = None,
    frames: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict], Dict]:
    """
    Run one segmentation config over a validation dir and score it against ground truth.

    Returns (per_frame_rows, aggregate). If ``out_dir`` is given, writes a per-frame CSV,
    and (when ``save_predictions``) predicted instance masks + overlays for inspection.

    ``pred_dir_in``: score existing ``<stem>_instances.png`` predictions (as written by a
    previous run's ``pred_masks/``) instead of running the model — no GPU needed. They are
    scored as saved; ``filter_gt_min_area`` then applies ``seg_config.min_area`` /
    ``seg_config.edge_margin`` to the GT, so set those to what the predictions were saved with.
    ``frames``: restrict to these stems (e.g. to exclude a frame whose well leaked into training).
    """
    pairs = discover_pairs(val_dir)
    if not pairs:
        raise ValueError(f"No (image, *_seg.npy) pairs found in {val_dir}")
    if frames:
        wanted = set(frames)
        pairs = [pr for pr in pairs if pr[0].stem in wanted]
        missing = wanted - {pr[0].stem for pr in pairs}
        if missing:
            raise ValueError(f"--frames not found in {val_dir}: {sorted(missing)}")
    if limit is not None:
        pairs = pairs[:limit]
    logger.info("[%s] evaluating %d frame(s) from %s", label, len(pairs), val_dir)
    if filter_gt_min_area:
        logger.info("[%s] GT filtered like predictions: min_area=%d edge_margin=%d",
                    label, seg_config.min_area, seg_config.edge_margin)
    else:
        logger.warning("[%s] GT is NOT filtered (predictions are: min_area=%d edge_margin=%d) — "
                       "edge/small GT cells count as misses; consider --filter-gt",
                       label, seg_config.min_area, seg_config.edge_margin)

    segmenter = None
    if pred_dir_in is None:
        segmenter = OrganoidSegmenter(seg_config)
        segmenter.initialize()

    pred_dir = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if save_predictions:
            pred_dir = out_dir / "pred_masks"
            pred_dir.mkdir(exist_ok=True)

    rows: List[Dict] = []
    for img_path, gt_path in pairs:
        gt = metrics.load_labels(gt_path)
        if filter_gt_min_area:
            gt = filter_labels(gt, seg_config.min_area, seg_config.edge_margin)

        if segmenter is not None:
            image = _load_image(img_path)
            result = segmenter.segment(image, name=img_path.stem)
            pred = result.instances
            if pred is None:
                pred = np.zeros(image.shape[:2], dtype=np.int32)
        else:
            result = None
            pred_path = Path(pred_dir_in) / f"{img_path.stem}_instances.png"
            if not pred_path.exists():
                logger.warning("No saved prediction for %s at %s — skipping", img_path.stem, pred_path)
                continue
            pred = metrics.load_labels(pred_path)

        if gt.shape != pred.shape:
            logger.warning("Shape mismatch %s: gt%s vs pred%s — skipping",
                           img_path.stem, gt.shape, pred.shape)
            continue

        row = {"image": img_path.stem, "config": label}
        row.update(metrics.evaluate_pair(gt, pred, thresholds))
        rows.append(row)
        logger.info("  %-28s n_gt=%3d n_pred=%3d recall@0.5=%.2f ap@0.5=%.2f",
                    img_path.stem, row["n_true"], row["n_pred"],
                    row["recall@0.5"], row[f"ap@{thresholds[0]}"])

        if pred_dir is not None and result is not None and result.instances is not None:
            save_instance_mask(result.instances, pred_dir / f"{img_path.stem}_instances.png")
            if result.display_image is not None:
                save_segmentation_overlay(
                    result.display_image, result.instances,
                    pred_dir / f"{img_path.stem}_overlay.png",
                )

    agg = metrics.aggregate(rows, thresholds)
    agg["config"] = label

    if out_dir is not None and rows:
        csv_path = out_dir / "per_frame_metrics.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        logger.info("[%s] wrote %s", label, csv_path)

    return rows, agg


def _seg_config_from_args(args) -> SegmentationConfig:
    """Base config: from --config YAML if given, else defaults, with CLI overrides on top."""
    if args.config_yaml:
        cfg = PipelineConfig.from_yaml(Path(args.config_yaml)).segmentation
    else:
        cfg = SegmentationConfig()
    cfg.model_type = args.model
    cfg.gpu = args.gpu
    if args.diameter is not None:
        cfg.diameter = args.diameter
    if args.cellprob_threshold is not None:
        cfg.cellprob_threshold = args.cellprob_threshold
    if args.flow_threshold is not None:
        cfg.flow_threshold = args.flow_threshold
    if args.min_area is not None:
        cfg.min_area = args.min_area
    if args.edge_margin is not None:
        cfg.edge_margin = args.edge_margin
    if args.segment_channels is not None:
        cfg.segment_channels = [int(c) for c in args.segment_channels.split(",")]
    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="organoid-evaluate",
        description="Score a segmentation model/config against hand-labeled ground truth "
                    "(*_seg.npy) in a validation directory.",
    )
    parser.add_argument("val_dir", help="Directory with image.tif + image_seg.npy pairs")
    parser.add_argument("-o", "--output", default=None, help="Output dir for metrics CSV + predicted masks")
    parser.add_argument("--config", dest="config_yaml", default=None, help="Base pipeline YAML config")
    parser.add_argument("--model", default="cpsam", help="Cellpose model type or checkpoint path (default: cpsam)")
    parser.add_argument("--diameter", type=float, default=None, help="Object diameter prior (px)")
    parser.add_argument("--cellprob-threshold", type=float, default=None, dest="cellprob_threshold")
    parser.add_argument("--flow-threshold", type=float, default=None, dest="flow_threshold")
    parser.add_argument("--min-area", type=int, default=None, dest="min_area")
    parser.add_argument("--edge-margin", type=int, default=None, dest="edge_margin",
                        help="Drop predicted objects within N px of the frame border (0 keeps them)")
    parser.add_argument("--pred-dir", default=None, dest="pred_dir",
                        help="Score saved <stem>_instances.png predictions from this dir instead of "
                             "running the model (no GPU). Pair with --filter-gt.")
    parser.add_argument("--frames", default=None,
                        help="Comma-separated frame stems to score (e.g. exclude a leaked well)")
    parser.add_argument("--segment-channels", default=None,
                        help="Comma-separated channel indices to segment on, e.g. '2' for DAPI")
    parser.add_argument("--no-gpu", dest="gpu", action="store_false", default=True)
    parser.add_argument("--filter-gt", action="store_true",
                        help="Filter ground truth with the same min_area AND edge_margin as the "
                             "predictions (symmetric, fair comparison)")
    parser.add_argument("--no-save-pred", dest="save_pred", action="store_false", default=True)
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N frames (quick smoke test)")
    parser.add_argument("--thresholds", default="0.5,0.75,0.9", help="Comma-separated IoU thresholds")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    thresholds = [float(t) for t in args.thresholds.split(",")]

    seg_config = _seg_config_from_args(args)
    label = Path(args.pred_dir).parent.name if args.pred_dir else Path(args.model).name
    _, agg = evaluate_config(
        Path(args.val_dir), seg_config,
        out_dir=Path(args.output) if args.output else None,
        thresholds=thresholds,
        filter_gt_min_area=args.filter_gt,
        save_predictions=args.save_pred,
        limit=args.limit,
        label=label,
        pred_dir_in=Path(args.pred_dir) if args.pred_dir else None,
        frames=[f.strip() for f in args.frames.split(",") if f.strip()] if args.frames else None,
    )

    print("\n=== Aggregate accuracy ===")
    for k, v in agg.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
