"""The at2at1 runner (segment cells, nuclei, join) with a fake Cellpose, and its resume."""
import json

import pandas as pd
import pytest

from at2at1 import cli


def _run(raw, out, model, *extra):
    return cli.main(["run", str(raw), str(out), "--model", str(model), *extra])


def test_run_writes_cells_nuclei_and_join(raw_plate, tmp_path, fake_cellpose, model_file, capsys):
    out = tmp_path / "out"
    assert _run(raw_plate, out, model_file, "--filter-markers", "FITC=Ki67") == 0

    cells = pd.read_csv(out / "cells" / "summary.csv")
    assert list(cells.n_cells) == [6, 6, 3, 3] and set(cells.status) == {"success"}
    metrics = pd.read_csv(out / "cells" / "cell_metrics.csv")
    assert len(metrics) == 18 and "Ki67_median" in metrics and "FITC_median" not in metrics
    nuclei = pd.read_csv(out / "nuclei" / "summary.csv")
    assert list(nuclei.n_cells) == [7, 7, 4, 4]                  # every cell's nucleus + the orphan
    site = pd.read_csv(out / "joined" / "site_summary.csv")
    assert list(site.nuclei_without_cell) == [1, 1, 1, 1]
    assert not (out / "joined" / "masks_grown").exists()          # no gate: nothing grown

    meta = json.loads((out / "run.json").read_text())
    assert meta["raw_dir"] == str(raw_plate.resolve()) and meta["filter_markers"] == {"FITC": "Ki67"}
    assert meta["gate"] is None and meta["finished"] and len(meta["model_sha256"]) == 64
    # each Cellpose step saw all four fields, the cell step with the given model
    assert len(fake_cellpose.calls) == 8 and fake_cellpose.calls[0][0] == str(model_file)
    assert fake_cellpose.calls[4][0] == "cpsam"

    text = capsys.readouterr().out
    assert "== 1/3 cells" in text and "== 3/3 join" in text
    assert "[4/4] D04_s2: 3 cells" in text and "min left" in text
    assert "at2at1 join" in text                                  # the hint to add a gate


def test_rerun_resumes_and_retries_failed_fields(raw_plate, tmp_path, fake_cellpose, model_file, capsys):
    out = tmp_path / "out"
    _run(raw_plate, out, model_file)
    fake_cellpose.calls.clear()
    assert _run(raw_plate, out, model_file) == 0
    assert fake_cellpose.calls == []                              # everything was done
    assert "4 already done, 0 to go" in capsys.readouterr().out
    assert len(pd.read_csv(out / "cells" / "cell_metrics.csv")) == 18   # rebuilt from the records

    # a stop mid-run leaves no record for that field; a failed field is retried
    (out / "cells" / "sites" / "D04_s2.json").unlink()
    rec = out / "nuclei" / "sites" / "C04_s1.json"
    r = json.loads(rec.read_text())
    r["summary"]["status"] = "failed"
    rec.write_text(json.dumps(r))
    _run(raw_plate, out, model_file)
    assert [n for _, n in fake_cellpose.calls] == ["D04_s2", "C04_s1"]
    assert list(pd.read_csv(out / "cells" / "summary.csv").n_cells) == [6, 6, 3, 3]


def test_join_with_gate_grows_orphans_and_clears_stale_output(raw_plate, tmp_path, fake_cellpose, model_file):
    out = tmp_path / "out"
    _run(raw_plate, out, model_file)
    assert cli.main(["join", str(out), "--gate", "300"]) == 0
    joined = pd.read_csv(out / "joined" / "cell_metrics_joined.csv")
    assert (joined.cell_source == "grown").sum() == 4             # one orphan per field
    assert joined.tdT_pos.sum() == 22                             # 18 model cells + 4 grown, all bright
    assert json.loads((out / "run.json").read_text())["gate"] == 300
    nuclei = pd.read_csv(out / "joined" / "nuclei.csv")
    assert (nuclei.cell_id == 0).sum() == 0                       # every nucleus now has a body

    cli.main(["join", str(out)])                               # back to no gate
    assert not (out / "joined" / "masks_grown").exists()
    assert set(pd.read_csv(out / "joined" / "cell_metrics_joined.csv").cell_source) == {"model"}


def test_run_refuses_bad_inputs(raw_plate, tmp_path, fake_cellpose, model_file, monkeypatch):
    with pytest.raises(SystemExit, match="no .tif files"):
        _run(raw_plate.parent, tmp_path / "o", model_file)
    with pytest.raises(SystemExit, match="FILTER=ANTIBODY"):
        _run(raw_plate, tmp_path / "o", model_file, "--filter-markers", "FITC Ki67")
    with pytest.raises(SystemExit, match="model not found"):
        _run(raw_plate, tmp_path / "o", tmp_path / "nope")
    monkeypatch.setattr(cli, "gpu_name", lambda: None)
    with pytest.raises(SystemExit, match="no GPU"):
        _run(raw_plate, tmp_path / "o", model_file)


def test_run_refuses_a_folder_that_is_not_a_raw_plate(validation_images, raw_plate, tmp_path,
                                                      fake_cellpose, model_file):
    with pytest.raises(SystemExit, match="none is named like a raw MetaXpress image"):
        _run(validation_images, tmp_path / "o", model_file)
    assert fake_cellpose.calls == [] and not (tmp_path / "o").exists()     # stopped before anything ran
    for f in raw_plate.glob("*_w[12]*.tif"):                                 # leave only the FITC planes
        f.unlink()
    with pytest.raises(SystemExit, match="none has both TRITC .tdTomato. and DAPI"):
        _run(raw_plate, tmp_path / "o", model_file)


def test_quick_test_segments_and_joins_only_the_first_fields(raw_plate, tmp_path, fake_cellpose, model_file, capsys):
    out = tmp_path / "out"
    assert _run(raw_plate, out, model_file, "--max-sites", "1") == 0
    text = capsys.readouterr().out
    assert "Plate: 4 fields in 2 wells (C04-D04); channels: DAPI, FITC, tdTomato" in text
    assert [n for _, n in fake_cellpose.calls] == ["C04_s1", "C04_s1"]     # cells, then nuclei
    assert list(pd.read_csv(out / "joined" / "site_summary.csv").site) == [1]
    assert "D04" not in text.split("== 3/3 join")[1]                         # the join stayed in C04
    fake_cellpose.calls.clear()
    _run(raw_plate, out, model_file)                                         # the full run continues
    assert [n for _, n in fake_cellpose.calls][:3] == ["C04_s2", "D04_s1", "D04_s2"]
    assert len(pd.read_csv(out / "joined" / "site_summary.csv")) == 4


def test_production_model_checksum_is_enforced(raw_plate, tmp_path, fake_cellpose, model_file, monkeypatch):
    monkeypatch.setattr(cli, "MODEL", model_file)          # the default model, but the wrong bytes
    with pytest.raises(SystemExit, match="SHA256 differs"):
        cli.main(["run", str(raw_plate), str(tmp_path / "o")])
    assert "damaged or incomplete" in cli.check_model(model_file)
    assert "not found" in cli.check_model(tmp_path / "missing")
    monkeypatch.setattr(cli, "MODEL_SHA256", cli.sha256(model_file))
    assert cli.check_model(model_file) is None


@pytest.mark.parametrize("text,expected", [
    ("", {}),
    ("FITC=Ki67, Cy5=YAP", {"FITC": "Ki67", "Cy5": "YAP"}),
    ("FITC=Ki67;Cy7=phalloidin\n", {"FITC": "Ki67", "Cy7": "phalloidin"}),
])
def test_parse_filter_markers(text, expected):
    assert cli.parse_filter_markers(text) == expected


@pytest.mark.parametrize("text", ["FITC", "FITC=", "TRITC=tdTomato", "DAPI-PS=DAPI", "TL 20=bf"])
def test_parse_filter_markers_rejects(text):
    with pytest.raises(ValueError):
        cli.parse_filter_markers(text)
