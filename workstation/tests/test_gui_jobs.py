"""The GUI's job logic without Qt: command lines, input checks, warnings, progress parsing."""
import json

import pytest

from at2at1 import cli
from at2at1.gui.jobs import (FULL, JOIN_ONLY, Job, Progress, find_timepoint_dirs,
                                        image_files, plate_filters)


@pytest.fixture
def model_present(monkeypatch, model_file):
    monkeypatch.setattr(cli, "MODEL", model_file)


def test_full_command_is_the_cli(raw_plate, tmp_path):
    j = Job(str(raw_plate), str(tmp_path / "out"), filter_markers="FITC = Ki67, Cy5=YAP", gate="834")
    assert j.command(python="py") == ["py", "-u", "-m", "at2at1", "run", str(raw_plate),
                                      str(tmp_path / "out"), "--filter-markers", "FITC=Ki67,Cy5=YAP",
                                      "--gate", "834"]
    j = Job("", str(tmp_path / "out"), mode=JOIN_ONLY, gate="812.5")
    assert j.command(python="py")[4:] == ["join", str(tmp_path / "out"), "--gate", "812.5"]


def test_problems_in_plain_words(raw_plate, tmp_path, model_present):
    assert Job(str(raw_plate), str(tmp_path / "out")).problems() == []
    p = Job("", "").problems()
    assert any("raw images folder" in s for s in p) and any("output folder" in s for s in p)
    plate = raw_plate.parents[2]                       # the plate folder above TimePoint_1
    assert any("Did you mean" in s for s in Job(str(plate), str(tmp_path / "o")).problems())
    assert any("FILTER=ANTIBODY" in s for s in
               Job(str(raw_plate), str(tmp_path / "o"), filter_markers="FITC Ki67").problems())
    assert any("not a number" in s for s in Job(str(raw_plate), str(tmp_path / "o"), gate="high").problems())
    bad_map = tmp_path / "map.csv"
    bad_map.write_text("Well,condition\nC04,x\n")
    assert any("'well'" in s for s in Job(str(raw_plate), str(tmp_path / "o"), plate_map=str(bad_map)).problems())
    assert any("Run the full pipeline first" in s
               for s in Job("", str(tmp_path / "o"), mode=JOIN_ONLY).problems())


def test_validation_images_are_not_a_plate(validation_images, tmp_path, model_present):
    p = Job(str(validation_images), str(tmp_path / "o")).problems()
    assert len(p) == 1 and "none is named like a raw MetaXpress image" in p[0] and "at2at1 validate" in p[0]


def test_quick_test_command(raw_plate, tmp_path):
    cmd = Job(str(raw_plate), str(tmp_path / "o"), max_sites=2).command(python="py")
    assert cmd[-2:] == ["--max-sites", "2"]


def test_missing_model_is_a_problem(raw_plate, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "MODEL", tmp_path / "models" / "missing")
    assert any("model is missing" in s and "step 8" in s
               for s in Job(str(raw_plate), str(tmp_path / "o")).problems())


def test_warnings_for_another_plate_or_other_antibodies(raw_plate, tmp_path):
    out = tmp_path / "out"
    (out / "cells" / "sites").mkdir(parents=True)
    (out / "cells" / "sites" / "C04_s1.json").write_text("{}")
    (out / "run.json").write_text(json.dumps({"raw_dir": str(tmp_path / "other"), "filter_markers": {"FITC": "Ki67"}}))
    w = Job(str(raw_plate), str(out), filter_markers="FITC=Ki67").warnings()
    assert len(w) == 1 and "different raw folder" in w[0]
    (out / "run.json").write_text(json.dumps({"raw_dir": str(raw_plate), "filter_markers": {"FITC": "Ki67"}}))
    assert Job(str(raw_plate), str(out), filter_markers="FITC=Ki67").warnings() == []
    w = Job(str(raw_plate), str(out), filter_markers="FITC=MUC1").warnings()
    assert len(w) == 1 and "mixed column" in w[0]


def test_reading_the_raw_folder(raw_plate):
    assert len(image_files(raw_plate)) == 12                 # 4 fields x 3 channels; thumbnails skipped
    assert plate_filters(raw_plate) == ["TRITC", "DAPI", "FITC"]
    assert find_timepoint_dirs(raw_plate.parents[2]) == [raw_plate]


def test_progress_from_pipeline_output():
    p = Progress.for_job(Job("r", "o", mode=FULL))
    assert p.stage_label == "Starting..."
    assert p.update("== 1/3 cells")
    assert p.stage_label == "Step 1/3: Whole cells (tdTomato + DAPI)"
    assert p.update("12 already done, 33 to go") and p.total == 33
    assert p.update("  [3/33] C05_s4: 412 cells  qc=ok  (6s, ~4 min left)")
    assert (p.done, p.total, p.eta_min) == (3, 33, 4)
    assert p.detail == "3/33 fields, about 4 min left"
    p.update("  [4/33] C05_s5: FAILED (CUDA out of memory)")
    assert len(p.failed_fields) == 1
    assert p.update("== 3/3 join") and p.total == 0
    assert not p.update("wrote /x/nuclei.csv (21330 nuclei)")
    q = Progress.for_job(Job("r", "o", mode=JOIN_ONLY))
    q.update("== 1/1 join")
    assert q.stage_label == "Step 1/1: Matching nuclei to cells"
