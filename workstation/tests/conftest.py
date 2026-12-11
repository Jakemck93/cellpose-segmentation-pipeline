"""Shared fixtures for the at2at1 runner and GUI tests: a small synthetic plate and a fake Cellpose.

The plate has wells C04 (6 cells per field) and D04 (3), two sites each, with TRITC (tdTomato),
DAPI and FITC planes carrying MetaSeries filter metadata. Every field also has one lineage nucleus
whose tdTomato is too dim for the (fake) cell model: an orphan the join can grow a body for.
"""
import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

SIZE = 192
CELLS = [(30, 30), (30, 80), (30, 130), (80, 30), (80, 80), (80, 130)]
ORPHAN = (150, 80)
CELLS_PER_WELL = {"C04": 6, "D04": 3}


def _disk(shape, center, r):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= r * r


def _write(path, img, illum):
    desc = f'<MetaData><prop id="_IllumSetting_" type="string" value="{illum}"/></MetaData>'
    tifffile.imwrite(str(path), img.astype(np.uint16), description=desc)


@pytest.fixture
def raw_plate(tmp_path):
    raw = tmp_path / "plate" / "2026-11-04" / "999" / "TimePoint_1"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(0)
    shape = (SIZE, SIZE)
    for well, n in CELLS_PER_WELL.items():
        for site in (1, 2):
            tdt = 100 + rng.normal(0, 5, shape)
            dapi = 50 + rng.normal(0, 5, shape)
            fitc = 80 + rng.normal(0, 5, shape)
            for c in CELLS[:n]:
                tdt[_disk(shape, c, 12)] = 2000
                fitc[_disk(shape, c, 12)] = 500
                dapi[_disk(shape, c, 6)] = 3000
            tdt[_disk(shape, ORPHAN, 12)] = 600          # lineage cell too dim for the cell model
            dapi[_disk(shape, ORPHAN, 6)] = 3000
            stem = f"plate_{well}_s{site}"
            _write(raw / f"{stem}_w1AAAA.tif", tdt, "TRITC")
            _write(raw / f"{stem}_w2BBBB.tif", dapi, "DAPI-PS")
            _write(raw / f"{stem}_w3CCCC.tif", fitc, "FITC")
            _write(raw / f"{stem}_w3_thumbDDDD.tif", fitc[::8, ::8], "FITC")   # MetaSeries preview: ignored
    return raw


@pytest.fixture
def validation_images(tmp_path):
    """Like the labeled validation images: 2-channel stacks named <well>_s<site>.tif, with labels,
    and no MetaXpress names or filter metadata. Not a plate."""
    d = tmp_path / "validation_images"
    d.mkdir()
    for stem in ("C04_s9", "F03_s4"):
        tifffile.imwrite(str(d / f"{stem}.tif"), np.zeros((32, 32, 2), np.uint16))
        np.save(d / f"{stem}_seg.npy", np.zeros((32, 32), np.int32))
    return d


class FakeSegmenter:
    """Stands in for OrganoidSegmenter (Cellpose): labels channel 0 above 1000 counts."""
    calls = []

    def __init__(self, config):
        self.config = config

    def initialize(self):
        pass

    def segment(self, stack, name=None):
        from organoid_pipeline import SegmentationResult
        FakeSegmenter.calls.append((str(self.config.model_type), name))
        img = stack[..., 0] if stack.ndim == 3 else stack
        lab, n = ndi.label(img > 1000)
        areas = np.bincount(lab.ravel())[1:].astype(float)
        return SegmentationResult(
            organoid_count=int(n), organoid_sizes=list(areas), avg_size=float(areas.mean()) if n else 0.0,
            total_area=float(areas.sum()), coverage_percent=float(100 * areas.sum() / img.size),
            instances=lab.astype(np.int32),
            cell_metrics=[{"cell_id": i + 1, "area": int(a)} for i, a in enumerate(areas)])


@pytest.fixture
def fake_cellpose(monkeypatch):
    """Make at2at1 run with FakeSegmenter and a pretend GPU."""
    from at2at1 import cli
    real = cli._script

    def patched(name):
        mod = real(name)
        if hasattr(mod, "OrganoidSegmenter"):
            mod.OrganoidSegmenter = FakeSegmenter
        return mod

    monkeypatch.setattr(cli, "_script", patched)
    monkeypatch.setattr(cli, "gpu_name", lambda: "fake GPU")
    FakeSegmenter.calls = []
    return FakeSegmenter


@pytest.fixture
def model_file(tmp_path):
    p = tmp_path / "models" / "test_model"
    p.parent.mkdir()
    p.write_bytes(b"not really a model")
    return p


@pytest.fixture
def finished_run(tmp_path, raw_plate, fake_cellpose, model_file):
    """An at2at1 output folder: fake cells + nuclei, joined with a gate, with a plate map."""
    from at2at1 import cli
    pm = tmp_path / "plate_map.csv"
    pm.write_text("well,condition\nC04,control\nD04,tdT KO\n")
    out = tmp_path / "out"
    assert cli.main(["run", str(raw_plate), str(out), "--model", str(model_file),
                        "--filter-markers", "FITC=Ki67", "--plate-map", str(pm), "--gate", "300"]) == 0
    return out
