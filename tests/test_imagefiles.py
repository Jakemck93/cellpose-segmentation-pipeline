"""PNG masks/overlays are written and read on any path, and a failed write is never silent."""
import cv2
import numpy as np
import pytest

from organoid_pipeline.imagefiles import imread, imwrite


def test_same_bytes_as_cv2_and_round_trip(tmp_path):
    labels = (np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) % 700)
    rgb = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    for name, img in (("instances.png", labels), ("overlay.png", rgb)):
        imwrite(tmp_path / f"new_{name}", img)
        cv2.imwrite(str(tmp_path / f"cv2_{name}"), img)
        assert (tmp_path / f"new_{name}").read_bytes() == (tmp_path / f"cv2_{name}").read_bytes()
        back = imread(tmp_path / f"new_{name}")
        assert back.dtype == img.dtype and np.array_equal(back, img)


def test_any_folder_name(tmp_path):
    # names cv2.imwrite can't open on Windows: outside the code page, as macOS often makes them
    d = tmp_path / "AT2→AT1 µm “test” – run"
    d.mkdir()
    img = np.full((8, 8), 513, np.uint16)
    imwrite(d / "C04_s1_instances.png", img)
    assert np.array_equal(imread(d / "C04_s1_instances.png"), img)


def test_failures_are_loud_for_writes_and_none_for_reads(tmp_path):
    with pytest.raises(OSError):
        imwrite(tmp_path / "missing_folder" / "x.png", np.zeros((4, 4), np.uint8))
    assert imread(tmp_path / "missing.png") is None
    (tmp_path / "empty.png").write_bytes(b"")
    assert imread(tmp_path / "empty.png") is None
