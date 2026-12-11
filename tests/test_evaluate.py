"""Tests for the evaluation harness helpers (no Cellpose / GPU needed)."""
import numpy as np
import pytest

from organoid_pipeline.evaluate import filter_labels, wells_in
from pathlib import Path


def _labels():
    lab = np.zeros((100, 100), dtype=np.int32)
    lab[2:12, 40:50] = 1        # touches the top margin (min_y=2 < 10)
    lab[40:60, 40:60] = 2       # interior, area 400
    lab[70:75, 70:75] = 3       # interior, area 25 (small)
    lab[50:70, 92:99] = 4       # within 10 px of the right edge (max_x=98 > 89)
    return lab


def test_filter_labels_noop_when_disabled():
    lab = _labels()
    out = filter_labels(lab, min_area=0, edge_margin=0)
    assert out.max() == 4
    np.testing.assert_array_equal(out, lab)


def test_filter_labels_drops_small_and_edge_and_relabels_contiguously():
    out = filter_labels(_labels(), min_area=200, edge_margin=10)
    assert out.max() == 1                    # only the interior 400-px object survives
    assert (out == 1).sum() == 400
    assert out[45, 45] == 1


def test_filter_labels_edge_margin_only():
    out = filter_labels(_labels(), min_area=0, edge_margin=10)
    kept = {int(v) for v in np.unique(out) if v}
    assert len(kept) == 2                    # objects 2 and 3 (small one kept: no area filter)
    assert (out > 0).sum() == 400 + 25


def test_filter_labels_matches_segmenter_edge_rule():
    """edge_margin uses the same strict comparisons as OrganoidSegmenter._filter_instances."""
    lab = np.zeros((50, 50), dtype=np.int32)
    lab[10:20, 10:20] = 1                    # min=10, max=19 -> exactly at margin 10: kept
    lab[9:20, 30:39] = 2                     # min_y=9 < 10: dropped
    out = filter_labels(lab, edge_margin=10)
    assert out.max() == 1 and out[15, 15] == 1 and out[15, 35] == 0


def test_wells_in_parses_well_from_stem():
    pairs = [(Path("x/C04_s9.tif"), Path("x/C04_s9_seg.npy")),
             (Path("x/G04_s2.tif"), Path("x/G04_s2_seg.npy")),
             (Path("x/G04_s8.tif"), Path("x/G04_s8_seg.npy"))]
    assert wells_in(pairs) == {"C04", "G04"}


def test_discover_pairs_and_image_listing_skip_macos_appledouble_files(tmp_path):
    from organoid_pipeline.evaluate import discover_pairs
    from organoid_pipeline.io_utils import discover_images
    for name in ("C04_s9.tif", "C04_s9_seg.npy"):
        (tmp_path / name).write_bytes(b"real")
        (tmp_path / f"._{name}").write_bytes(b"\x00\x05\x16\x07")   # macOS metadata on exFAT
    assert discover_pairs(tmp_path) == [(tmp_path / "C04_s9.tif", tmp_path / "C04_s9_seg.npy")]
    assert discover_images(tmp_path) == [tmp_path / "C04_s9.tif"]
