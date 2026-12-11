"""
Instance-segmentation accuracy metrics.

Converts the eyeball "80-90%" into measured numbers: average precision at multiple IoU
thresholds, per-object F1, and count error, for a single image pair or a directory of
ground-truth vs predicted label images.

Ground-truth label images can be:
- Cellpose ``*_seg.npy`` files (dict with a ``masks`` key), or
- label PNG/TIFF images where each object is a unique integer id (background = 0).

Usage (once you have annotations):
    python -m organoid_pipeline.metrics --gt ground_truth/ --pred results/masks/ -o metrics.csv

The matching follows the Cellpose convention (greedy optimal assignment, AP = TP/(TP+FP+FN))
so numbers are comparable to the Cellpose literature.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLDS = [0.5, 0.75, 0.9]


def _label_overlap(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pixel-overlap matrix between two label images (incl. background at index 0)."""
    x = x.ravel().astype(np.int64)
    y = y.ravel().astype(np.int64)
    overlap = np.zeros((x.max() + 1, y.max() + 1), dtype=np.int64)
    np.add.at(overlap, (x, y), 1)
    return overlap


def intersection_over_union(masks_true: np.ndarray, masks_pred: np.ndarray) -> np.ndarray:
    """
    IoU matrix between true and predicted objects (background excluded).

    Returns an array of shape (n_true, n_pred); entry [i, j] is the IoU of true object i+1
    with predicted object j+1.
    """
    overlap = _label_overlap(masks_true, masks_pred)
    n_pix_pred = overlap.sum(axis=0, keepdims=True)
    n_pix_true = overlap.sum(axis=1, keepdims=True)
    union = n_pix_pred + n_pix_true - overlap
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = overlap / union
    iou[np.isnan(iou)] = 0.0
    # Drop the background row/column.
    return iou[1:, 1:]


def _true_positives(iou: np.ndarray, threshold: float) -> int:
    """Count optimally-matched pairs with IoU >= threshold."""
    n_true, n_pred = iou.shape
    if n_true == 0 or n_pred == 0:
        return 0
    n_min = min(n_true, n_pred)
    # Cost favors above-threshold matches, with a tiny IoU tie-breaker (Cellpose trick).
    costs = -(iou >= threshold).astype(float) - iou / (2 * n_min + 1)
    true_ind, pred_ind = linear_sum_assignment(costs)
    matched = iou[true_ind, pred_ind] >= threshold
    return int(matched.sum())


def confusion_at_threshold(masks_true: np.ndarray, masks_pred: np.ndarray, threshold: float):
    """Return (tp, fp, fn) at one IoU threshold."""
    n_true = int(masks_true.max())
    n_pred = int(masks_pred.max())
    if n_true == 0 and n_pred == 0:
        return 0, 0, 0
    if n_true == 0:
        return 0, n_pred, 0
    if n_pred == 0:
        return 0, 0, n_true
    iou = intersection_over_union(masks_true, masks_pred)
    tp = _true_positives(iou, threshold)
    return tp, n_pred - tp, n_true - tp


def average_precision(
    masks_true: np.ndarray,
    masks_pred: np.ndarray,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> Dict[float, float]:
    """AP = TP / (TP + FP + FN) at each IoU threshold."""
    out = {}
    for t in thresholds:
        tp, fp, fn = confusion_at_threshold(masks_true, masks_pred, t)
        denom = tp + fp + fn
        out[t] = (tp / denom) if denom > 0 else 1.0  # both empty -> perfect
    return out


def f1_at_threshold(masks_true: np.ndarray, masks_pred: np.ndarray, threshold: float = 0.5) -> float:
    """F1 = 2TP / (2TP + FP + FN) at one IoU threshold."""
    tp, fp, fn = confusion_at_threshold(masks_true, masks_pred, threshold)
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom > 0 else 1.0


def evaluate_pair(
    masks_true: np.ndarray,
    masks_pred: np.ndarray,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> Dict[str, float]:
    """Full metric set for one image pair."""
    n_true = int(masks_true.max())
    n_pred = int(masks_pred.max())
    ap = average_precision(masks_true, masks_pred, thresholds)
    tp50, fp50, fn50 = confusion_at_threshold(masks_true, masks_pred, 0.5)
    precision = (tp50 / (tp50 + fp50)) if (tp50 + fp50) > 0 else 1.0
    recall = (tp50 / (tp50 + fn50)) if (tp50 + fn50) > 0 else 1.0
    f1 = (2 * tp50 / (2 * tp50 + fp50 + fn50)) if (2 * tp50 + fp50 + fn50) > 0 else 1.0

    row: Dict[str, float] = {
        "n_true": n_true,
        "n_pred": n_pred,
        "count_error": n_pred - n_true,
        "abs_count_error": abs(n_pred - n_true),
        "tp@0.5": tp50,
        "fp@0.5": fp50,
        "fn@0.5": fn50,
        "precision@0.5": round(precision, 4),
        "recall@0.5": round(recall, 4),
        "f1@0.5": round(f1, 4),
    }
    for t, v in ap.items():
        row[f"ap@{t}"] = round(v, 4)
    return row


def load_labels(path: Path) -> np.ndarray:
    """Load a label image from a Cellpose _seg.npy or a label PNG/TIFF (background = 0)."""
    path = Path(path)
    if path.suffix == ".npy":
        data = np.load(path, allow_pickle=True)
        if data.dtype == object:  # a Cellpose seg dict
            data = data.item()
            masks = data["masks"]
        else:
            masks = data
        return np.asarray(masks).astype(np.int32)
    # Image-based label map
    try:
        import tifffile
        if path.suffix.lower() in (".tif", ".tiff"):
            return tifffile.imread(str(path)).astype(np.int32)
    except ImportError:
        pass
    from .imagefiles import imread
    img = imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read label image: {path}")
    if img.ndim == 3:
        img = img[:, :, 0]
    return img.astype(np.int32)


def _stem_key(name: str) -> str:
    """Normalize a filename stem so GT and prediction files can be matched."""
    for suffix in ("_seg", "_masks", "_mask", "_instances", "_overlay"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def evaluate_dirs(
    gt_dir: Path,
    pred_dir: Path,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    exts: Sequence[str] = (".npy", ".png", ".tif", ".tiff"),
) -> List[Dict[str, float]]:
    """Match GT and prediction label files by normalized stem and evaluate each pair."""
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)
    def label_files(d):  # skipping macOS "._" metadata files, which carry the real files' names
        return {_stem_key(p.stem): p for p in sorted(d.iterdir())
                if p.suffix.lower() in exts and not p.name.startswith("._")}
    gt_files, pred_files = label_files(gt_dir), label_files(pred_dir)

    common = sorted(set(gt_files) & set(pred_files))
    missing_pred = sorted(set(gt_files) - set(pred_files))
    if missing_pred:
        logger.warning("%d GT frames have no matching prediction: %s",
                       len(missing_pred), missing_pred[:10])
    if not common:
        raise ValueError(
            f"No matching GT/prediction stems between {gt_dir} and {pred_dir}. "
            f"GT stems e.g. {list(gt_files)[:3]}, pred stems e.g. {list(pred_files)[:3]}"
        )

    rows = []
    for key in common:
        gt = load_labels(gt_files[key])
        pred = load_labels(pred_files[key])
        if gt.shape != pred.shape:
            logger.warning("Shape mismatch for %s: gt%s vs pred%s — skipping", key, gt.shape, pred.shape)
            continue
        row = {"image": key}
        row.update(evaluate_pair(gt, pred, thresholds))
        rows.append(row)
    return rows


def aggregate(rows: List[Dict[str, float]], thresholds: Sequence[float] = DEFAULT_THRESHOLDS) -> Dict[str, float]:
    """Mean metrics across frames (the headline numbers)."""
    if not rows:
        return {}
    agg = {"n_frames": len(rows)}
    keys = [f"ap@{t}" for t in thresholds] + ["f1@0.5", "precision@0.5", "recall@0.5", "abs_count_error"]
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        agg[f"mean_{k}"] = round(float(np.mean(vals)), 4) if vals else None
    return agg


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="organoid-metrics",
        description="Compute instance-segmentation accuracy (AP@IoU, F1, count error) "
                    "for ground-truth vs predicted label images.",
    )
    parser.add_argument("--gt", required=True, help="Directory of ground-truth label files (_seg.npy or label PNG/TIFF)")
    parser.add_argument("--pred", required=True, help="Directory of predicted label files (e.g. *_instances.png)")
    parser.add_argument("-o", "--output", default=None, help="Write per-frame metrics CSV here")
    parser.add_argument("--thresholds", default="0.5,0.75,0.9", help="Comma-separated IoU thresholds")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    thresholds = [float(t) for t in args.thresholds.split(",")]

    rows = evaluate_dirs(Path(args.gt), Path(args.pred), thresholds)
    agg = aggregate(rows, thresholds)

    if args.output:
        fieldnames = list(rows[0].keys())
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Wrote per-frame metrics: %s", args.output)

    print("\n=== Aggregate accuracy ===")
    for k, v in agg.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
