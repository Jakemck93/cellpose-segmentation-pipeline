"""
Pure-function tests for the segmenter (no Cellpose model / GPU required).

Covers preprocessing (full-bit-depth float, channel selection), instance filtering
(size/edge/background + relabeling), and the regionprops stats path — in particular the
solidity bug fix (was >1.0 for 71% of cells).
"""

import numpy as np
import pytest

from organoid_pipeline import OrganoidSegmenter, SegmentationConfig, save_segmentation_overlay


def make_segmenter(**kw) -> OrganoidSegmenter:
    return OrganoidSegmenter(SegmentationConfig(**kw))


def filled_square(size, top, left, side, label, dtype=np.int32):
    img = np.zeros((size, size), dtype=dtype)
    img[top:top + side, left:left + side] = label
    return img


# ---------------------------------------------------------------- preprocess

def test_preprocess_keeps_full_bit_depth_no_uint8_cast():
    img = np.zeros((32, 32), dtype=np.uint16)
    img[10:20, 10:20] = 4000  # value that would survive but be distorted by naive /256
    seg = make_segmenter()
    out = seg.preprocess(img)
    assert out.dtype == np.float32
    assert out.max() == 4000.0  # value preserved, NOT scaled to 8-bit
    assert out.shape == (32, 32)


def test_preprocess_transposes_channels_first():
    img = np.zeros((3, 40, 40), dtype=np.uint8)  # (C, H, W)
    seg = make_segmenter()
    out = seg.preprocess(img)
    assert out.shape == (40, 40, 3)


def test_preprocess_strips_alpha():
    img = np.zeros((40, 40, 4), dtype=np.uint8)
    seg = make_segmenter()
    out = seg.preprocess(img)
    assert out.shape[2] == 3


def test_preprocess_channel_selection_single_squeezes_to_2d():
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[..., 2] = 50  # only the 3rd channel has signal
    seg = make_segmenter(segment_channels=[2])
    out = seg.preprocess(img)
    assert out.ndim == 2
    assert out.max() == 50.0


def test_preprocess_channel_selection_pair():
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    seg = make_segmenter(segment_channels=[0, 2])
    out = seg.preprocess(img)
    assert out.shape == (40, 40, 2)


def test_preprocess_selects_4th_channel_not_treated_as_alpha():
    # A genuine 4-channel fluorescence image: the 4th channel must be selectable,
    # NOT silently dropped as an alpha plane.
    img = np.zeros((40, 40, 4), dtype=np.uint16)
    img[..., 3] = 1234  # signal only in the 4th channel
    seg = make_segmenter(segment_channels=[3])
    out = seg.preprocess(img)
    assert out.ndim == 2
    assert out.max() == 1234.0


def test_preprocess_4channel_no_selection_drops_alpha_legacy():
    img = np.zeros((40, 40, 4), dtype=np.uint8)
    seg = make_segmenter()  # no segment_channels -> legacy RGBA->RGB
    out = seg.preprocess(img)
    assert out.shape == (40, 40, 3)


def test_preprocess_two_channel_channels_first_transposed_then_selected():
    # (2, H, W) channels-first must be transposed before channel selection.
    img = np.zeros((2, 40, 40), dtype=np.uint16)
    img[1] = 77  # signal in the 2nd channel
    seg = make_segmenter(segment_channels=[1])
    out = seg.preprocess(img)
    assert out.shape == (40, 40)
    assert out.max() == 77.0


def test_build_normalize_arg_folds_invert_into_dict():
    # With custom percentiles the normalize arg is a dict; invert must live INSIDE it.
    seg = make_segmenter(invert=True, normalize_percentile_high=99.9)
    arg = seg._build_normalize_arg()
    assert isinstance(arg, dict)
    assert arg["invert"] is True
    assert arg["percentile"] == [1.0, 99.9]
    # Default percentiles -> simple bool (invert handled by the eval kwarg)
    assert make_segmenter(invert=True)._build_normalize_arg() is True


def test_preprocess_signal_fraction_tracks_dark_images():
    img = np.zeros((50, 50), dtype=np.uint8)
    img[0, 0] = 13  # very dark, like a dim RGB composite
    seg = make_segmenter()
    seg.preprocess(img)
    assert abs(seg._last_signal_frac - 13 / 255) < 1e-6


# ---------------------------------------------------------------- filtering

def test_filter_drops_small_and_edge_keeps_interior_and_relabels():
    size = 100
    inst = np.zeros((size, size), dtype=np.int32)
    inst[40:55, 40:55] = 1          # interior, area 225 (kept)
    inst[60:63, 60:63] = 2          # tiny, area 9 (dropped: small)
    inst[0:8, 70:80] = 3            # touches top edge (dropped: edge)
    seg = make_segmenter(min_area=50, edge_margin=10)
    out = seg._filter_instances(inst, size, size)
    kept = np.unique(out)
    kept = kept[kept > 0]
    assert len(kept) == 1
    assert list(kept) == [1]        # relabeled contiguously from 1
    assert (out == 1).sum() == 225


def test_filter_drops_background_blob():
    size = 100
    inst = np.zeros((size, size), dtype=np.int32)
    inst[20:90, 20:90] = 1          # area 4900 = 49% (< 60%, but big)
    inst[15:95, 15:95] = 1          # grow it past 60% of 10000
    seg = make_segmenter(min_area=50, edge_margin=2, max_area_frac=0.6)
    out = seg._filter_instances(inst, size, size)
    assert out.max() == 0           # dropped as background


def test_filter_edge_margin_zero_is_noop():
    size = 100
    inst = np.zeros((size, size), dtype=np.int32)
    inst[0:10, 40:50] = 1   # touches the top edge (row 0)
    seg = make_segmenter(min_area=20, edge_margin=0)
    out = seg._filter_instances(inst, size, size)
    assert out.max() == 1   # edge_margin=0 keeps border-touching objects


def test_filter_min_area_frac_scales_with_image():
    size = 100
    inst = np.zeros((size, size), dtype=np.int32)
    inst[45:55, 45:55] = 1          # area 100 = 1% of 10000
    seg = make_segmenter(min_area_frac=0.02, edge_margin=2)  # threshold = 200px
    out = seg._filter_instances(inst, size, size)
    assert out.max() == 0           # 100px < 200px threshold -> dropped


# ---------------------------------------------------------------- stats / solidity

def test_solidity_never_exceeds_one_for_convex_shape():
    """The historical bug produced solidity up to 1.88 for 71% of cells."""
    size = 60
    inst = filled_square(size, 15, 15, 30, label=1)
    seg = make_segmenter()
    result = seg._calculate_stats(inst, size * size)
    assert result.organoid_count == 1
    sol = result.cell_metrics[0]["solidity"]
    assert 0.9 <= sol <= 1.0001, f"solidity out of bounds: {sol}"


def test_stats_includes_richer_features():
    size = 60
    inst = filled_square(size, 10, 10, 20, label=1)
    seg = make_segmenter()
    m = seg._calculate_stats(inst, size * size).cell_metrics[0]
    for key in ("eccentricity", "extent", "axis_major_length", "axis_minor_length",
                "circularity", "solidity", "area", "perimeter"):
        assert key in m
    assert m["area"] == 400  # 20x20


def test_stats_area_and_coverage():
    size = 100
    inst = np.zeros((size, size), dtype=np.int32)
    inst[10:30, 10:30] = 1   # 400
    inst[50:70, 50:70] = 2   # 400
    seg = make_segmenter()
    r = seg._calculate_stats(inst, size * size)
    assert r.organoid_count == 2
    assert r.total_area == 800
    assert r.avg_size == 400
    assert abs(r.coverage_percent - 8.0) < 1e-6


def test_overlay_handles_channels_first_and_2d(tmp_path):
    # Regression: drawing an overlay over a raw channels-first (C,H,W) frame or a 2D float
    # display image must not crash (was: "boolean index did not match" on multi-channel input).
    inst = np.zeros((64, 64), np.int32)
    inst[20:40, 20:40] = 1
    cf = np.zeros((4, 64, 64), np.uint16)   # channels-first 4-channel frame
    cf[2, 20:40, 20:40] = 5000
    save_segmentation_overlay(cf, inst, tmp_path / "cf.png")
    assert (tmp_path / "cf.png").exists()

    f2d = np.zeros((64, 64), np.float32)     # 2D float display image (segment_channels path)
    f2d[20:40, 20:40] = 5000.0
    save_segmentation_overlay(f2d, inst, tmp_path / "f2d.png")
    assert (tmp_path / "f2d.png").exists()


def test_empty_instances_returns_empty_result():
    seg = make_segmenter()
    r = seg._calculate_stats(np.zeros((20, 20), dtype=np.int32), 400)
    assert r.organoid_count == 0


# ---------------------------------------------------------------- QC

def test_qc_status_overseg_and_empty():
    seg = make_segmenter(overseg_count_threshold=5)
    status, flags = seg._assess_qc(organoid_count=10, low_signal=False)
    assert status == "suspect_overseg"
    status, flags = seg._assess_qc(organoid_count=0, low_signal=False)
    assert status == "empty"
    status, flags = seg._assess_qc(organoid_count=3, low_signal=True)
    assert status == "suspect_lowsignal"
    status, flags = seg._assess_qc(organoid_count=3, low_signal=False)
    assert status == "ok"
