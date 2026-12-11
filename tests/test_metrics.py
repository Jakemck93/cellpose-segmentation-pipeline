"""Tests for the instance-segmentation accuracy metrics."""

import numpy as np

from organoid_pipeline import metrics


def two_squares(a_label=1, b_label=2, shift=0):
    """100x100 image with two 20x20 squares; `shift` moves the 2nd one to reduce overlap."""
    img = np.zeros((100, 100), dtype=np.int32)
    img[10:30, 10:30] = a_label
    img[60 + shift:80 + shift, 60:80] = b_label
    return img


def test_perfect_prediction():
    gt = two_squares()
    pred = gt.copy()
    row = metrics.evaluate_pair(gt, pred)
    assert row["ap@0.5"] == 1.0
    assert row["f1@0.5"] == 1.0
    assert row["count_error"] == 0
    assert row["n_true"] == 2 and row["n_pred"] == 2


def test_missed_object_hurts_recall():
    gt = two_squares()
    pred = two_squares()
    pred[pred == 2] = 0  # drop the second object
    row = metrics.evaluate_pair(gt, pred)
    assert row["n_pred"] == 1
    assert row["count_error"] == -1
    assert row["recall@0.5"] == 0.5
    assert row["precision@0.5"] == 1.0
    assert abs(row["f1@0.5"] - (2 * 1) / (2 * 1 + 0 + 1)) < 1e-3  # ~0.6667 (4-dp rounded)


def test_extra_object_hurts_precision():
    gt = two_squares()
    pred = two_squares()
    pred[85:95, 85:95] = 3  # spurious extra object
    row = metrics.evaluate_pair(gt, pred)
    assert row["n_pred"] == 3
    assert row["count_error"] == 1
    assert row["recall@0.5"] == 1.0
    assert abs(row["precision@0.5"] - 2 / 3) < 1e-3  # ~0.6667 (4-dp rounded)


def test_disjoint_masks_zero_ap():
    gt = np.zeros((100, 100), dtype=np.int32)
    gt[10:30, 10:30] = 1
    pred = np.zeros((100, 100), dtype=np.int32)
    pred[60:80, 60:80] = 1  # no overlap with gt
    row = metrics.evaluate_pair(gt, pred)
    assert row["ap@0.5"] == 0.0
    assert row["f1@0.5"] == 0.0


def test_iou_matrix_values():
    a = np.zeros((10, 10), dtype=np.int32)
    a[0:5, 0:10] = 1            # 50 px
    b = np.zeros((10, 10), dtype=np.int32)
    b[0:10, 0:10] = 1           # 100 px, fully contains a
    iou = metrics.intersection_over_union(a, b)
    assert iou.shape == (1, 1)
    assert abs(iou[0, 0] - 50 / 100) < 1e-9  # intersection 50, union 100


def test_partial_overlap_below_threshold_is_fp_fn():
    gt = np.zeros((100, 100), dtype=np.int32)
    gt[0:20, 0:20] = 1                       # 400 px
    pred = np.zeros((100, 100), dtype=np.int32)
    pred[10:30, 10:30] = 1                   # overlaps 100 px, union 700 -> IoU ~0.143
    # At IoU>=0.5 this is unmatched: 0 TP, 1 FP, 1 FN
    tp, fp, fn = metrics.confusion_at_threshold(gt, pred, 0.5)
    assert (tp, fp, fn) == (0, 1, 1)


def test_aggregate_means():
    gt = two_squares()
    rows = [metrics.evaluate_pair(gt, gt.copy()), metrics.evaluate_pair(gt, gt.copy())]
    agg = metrics.aggregate(rows)
    assert agg["n_frames"] == 2
    assert agg["mean_ap@0.5"] == 1.0
    assert agg["mean_f1@0.5"] == 1.0
