"""Tests for organoid_pipeline.channels (channel->marker resolution + multi-channel load)."""
import numpy as np
import pytest
import tifffile

from organoid_pipeline import channels as ch


@pytest.mark.parametrize("illum,expected", [
    # fixed assignments (no overrides needed)
    ("TRITC", "tdTomato"),
    ("DAPI-PS", "DAPI"),
    ("DAPI", "DAPI"),
    ("TL 20", "brightfield"),
    ("tl", "brightfield"),        # any TL* is brightfield
    ("  TRITC  ", "tdTomato"),    # whitespace tolerant
    # variable channels with NO override -> fall back to the filter name (never mislabelled)
    ("FITC", "FITC"),
    ("Cy5-PS", "Cy5"),
    ("bogus", "bogus"),
    (None, None),
])
def test_marker_from_filter_fixed_and_fallback(illum, expected):
    assert ch.marker_from_filter(illum) == expected


@pytest.mark.parametrize("illum,expected", [
    ("FITC", "MUC1"),
    ("Cy5-PS", "Aqp5"),   # override key 'Cy5' matches normalized 'Cy5-PS'
    ("cy5", "Aqp5"),      # case-insensitive
    ("TRITC", "tdTomato"),  # fixed still wins over any override
])
def test_marker_from_filter_with_overrides(illum, expected):
    overrides = {"FITC": "MUC1", "Cy5": "Aqp5", "TRITC": "SHOULD_BE_IGNORED"}
    assert ch.marker_from_filter(illum, overrides) == expected


@pytest.mark.parametrize("name,expected", [
    ("imagingplate-fixed--Muc1-AQP5-10x_C04_s1_w1ABCD.tif", ("C04", 1)),
    ("AT2toAT1-RAGE-tdTomato-AQP5-4wel_D08_s12_w5XYZ.tif", ("D08", 12)),
    ("no_site_here.tif", None),
])
def test_site_key(name, expected):
    from pathlib import Path
    assert ch.site_key(Path(name)) == expected


def _write_tiff(path, value, illum):
    """Write a 2D uint16 TIFF with a minimal MetaSeries-style _IllumSetting_ tag."""
    desc = f'<MetaData><prop id="_IllumSetting_" type="string" value="{illum}"/></MetaData>'
    tifffile.imwrite(str(path), np.full((8, 8), value, np.uint16), description=desc)


def test_resolve_marker_and_group_and_load(tmp_path):
    # three channels for one site; FITC is experiment-specific (needs an override)
    _write_tiff(tmp_path / "exp_C04_s1_w1a.tif", 100, "TRITC")    # tdTomato (fixed)
    _write_tiff(tmp_path / "exp_C04_s1_w3b.tif", 200, "DAPI-PS")   # DAPI (fixed)
    _write_tiff(tmp_path / "exp_C04_s1_w2c.tif", 400, "FITC")      # variable
    _write_tiff(tmp_path / "exp_C05_s2_w1c.tif", 300, "TRITC")

    assert ch.resolve_marker(tmp_path / "exp_C04_s1_w1a.tif") == "tdTomato"

    # without overrides: FITC falls back to its filter name
    groups = ch.group_sites(tmp_path)
    assert set(groups[("C04", 1)]) == {"tdTomato", "DAPI", "FITC"}

    # with an experiment override: FITC -> MUC1
    groups_ov = ch.group_sites(tmp_path, overrides={"FITC": "MUC1"})
    assert set(groups_ov[("C04", 1)]) == {"tdTomato", "DAPI", "MUC1"}
    assert set(groups_ov) == {("C04", 1), ("C05", 2)}

    stack, idx = ch.load_site_stack(groups_ov[("C04", 1)], ["tdTomato", "DAPI"])
    assert stack.shape == (8, 8, 2)
    assert stack.dtype == np.uint16
    assert idx == {"tdTomato": 0, "DAPI": 1}
    assert stack[0, 0, 0] == 100 and stack[0, 0, 1] == 200  # channel order preserved


def test_load_site_stack_missing_marker_raises(tmp_path):
    _write_tiff(tmp_path / "exp_C04_s1_w1a.tif", 100, "TRITC")
    groups = ch.group_sites(tmp_path)
    with pytest.raises(ch.ChannelResolutionError):
        ch.load_site_stack(groups[("C04", 1)], ["tdTomato", "DAPI"])


def test_group_sites_ignores_metaseries_thumbnails(tmp_path):
    """A "_w<n>_thumb" preview must never stand in for its full-size plane.

    MetaSeries writes both files side by side and "_thumb" sorts after the full-size file's
    UUID, so a last-wins grouping silently downgraded every plane to a ~64x80 thumbnail.
    """
    _write_tiff(tmp_path / "exp_C04_s1_w1A86B6772.tif", 100, "TRITC")
    _write_tiff(tmp_path / "exp_C04_s1_w1_thumbA81EE3EB.tif", 100, "TRITC")
    _write_tiff(tmp_path / "exp_C04_s1_w2112D4C39.tif", 400, "FITC")
    _write_tiff(tmp_path / "exp_C04_s1_w2_thumbAAD1F780.tif", 400, "FITC")

    groups = ch.group_sites(tmp_path)
    assert set(groups) == {("C04", 1)}
    assert set(groups[("C04", 1)]) == {"tdTomato", "FITC"}
    for path in groups[("C04", 1)].values():
        assert "_thumb" not in path.name


def test_group_sites_skips_macos_appledouble_files(tmp_path):
    # macOS writes "._<name>" next to every file it copies onto an exFAT drive; it has the
    # real file's name and .tif extension but is not a TIFF, and used to crash group_sites
    _write_tiff(tmp_path / "exp_C04_s1_w1a.tif", 100, "TRITC")
    (tmp_path / "._exp_C04_s1_w1a.tif").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 4092)
    assert ch.is_appledouble(tmp_path / "._exp_C04_s1_w1a.tif")
    assert not ch.is_appledouble(tmp_path / "exp_C04_s1_w1a.tif")
    groups = ch.group_sites(tmp_path)
    assert groups == {("C04", 1): {"tdTomato": tmp_path / "exp_C04_s1_w1a.tif"}}
