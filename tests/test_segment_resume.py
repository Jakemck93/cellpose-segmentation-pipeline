"""segment_raw_multichannel.py: per-site records in <out>/sites/, --resume, and [i/n] progress lines.
Cellpose is replaced by a threshold so this runs without a GPU or model."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import segment_raw_multichannel as srm  # noqa: E402

from organoid_pipeline import SegmentationResult  # noqa: E402


class _Threshold:
    calls = []

    def __init__(self, config):
        pass

    def initialize(self):
        pass

    def segment(self, stack, name=None):
        _Threshold.calls.append(name)
        lab, n = ndi.label(stack[..., 0] > 1000)
        areas = np.bincount(lab.ravel())[1:].astype(float)
        return SegmentationResult(organoid_count=int(n), organoid_sizes=list(areas),
                                  avg_size=float(areas.mean()) if n else 0.0, total_area=float(areas.sum()),
                                  coverage_percent=float(100 * areas.sum() / lab.size), instances=lab.astype(np.int32),
                                  cell_metrics=[{"cell_id": i + 1, "area": int(a)} for i, a in enumerate(areas)])


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "TimePoint_1"
    d.mkdir()
    for site, n in ((1, 2), (2, 3)):
        tdt = np.full((64, 64), 100, np.uint16)
        for k in range(n):
            tdt[5 + 20 * k:15 + 20 * k, 5:15] = 2000
        for w, (img, illum) in enumerate(((tdt, "TRITC"), (np.full((64, 64), 50, np.uint16), "DAPI"))):
            desc = f'<MetaData><prop id="_IllumSetting_" type="string" value="{illum}"/></MetaData>'
            tifffile.imwrite(str(d / f"p_C04_s{site}_w{w + 1}X.tif"), img, description=desc)
    return d


def _run(raw, out, *extra):
    return srm.main([str(raw), "--markers", "tdTomato,DAPI", "--no-gpu", "-o", str(out), *extra])


def _n_cells(out):
    with open(out / "summary.csv", newline="") as f:
        return [int(r["n_cells"]) for r in csv.DictReader(f)]


def test_resume_skips_finished_sites_and_retries_failed(raw, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(srm, "OrganoidSegmenter", _Threshold)
    _Threshold.calls = []
    out = tmp_path / "out"
    _run(raw, out)
    assert _Threshold.calls == ["C04_s1", "C04_s2"] and _n_cells(out) == [2, 3]
    assert sorted(p.name for p in (out / "sites").iterdir()) == ["C04_s1.json", "C04_s2.json"]
    assert "[2/2] C04_s2: 3 cells" in capsys.readouterr().out

    _Threshold.calls = []
    _run(raw, out, "--resume")
    assert _Threshold.calls == [] and _n_cells(out) == [2, 3]      # CSVs rebuilt from the records
    assert "2 already done, 0 to go" in capsys.readouterr().out

    rec = out / "sites" / "C04_s1.json"                            # a failed site is retried
    r = json.loads(rec.read_text())
    r["summary"]["status"] = "failed"
    rec.write_text(json.dumps(r))
    _run(raw, out, "--resume")
    assert _Threshold.calls == ["C04_s1"] and _n_cells(out) == [2, 3]

    _Threshold.calls = []
    _run(raw, out)                                                 # without --resume, everything again
    assert _Threshold.calls == ["C04_s1", "C04_s2"]


def test_truncated_record_is_not_trusted(tmp_path):
    p = tmp_path / "C04_s1.json"
    p.write_text('{"summary": {"status": "success"}, "cel')
    assert srm.read_site_record(p) is None and not srm.site_done(p)
    srm.write_site_record(p, {"status": "success", "n_cells": np.int64(3)}, [{"area": np.float32(2.5)}])
    assert srm.site_done(p) and srm.read_site_record(p)[1] == [{"area": 2.5}]
