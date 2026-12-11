"""The napari widget end to end. Skipped where napari is not installed (pip install -e .[gui])."""
import sys

import pytest

napari = pytest.importorskip("napari")

from qtpy.QtCore import QEventLoop, QTimer  # noqa: E402
from qtpy.QtWidgets import QMessageBox  # noqa: E402

from at2at1.gui import widget as W  # noqa: E402


@pytest.fixture(autouse=True)
def private_settings(tmp_path, monkeypatch):
    """Keep the GUI's remembered folders in a temp file, not the user's real settings."""
    from qtpy.QtCore import QSettings
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(W, "QSettings", lambda *a: QSettings(ini, QSettings.Format.IniFormat))


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


def _wait_for_finish(run_tab, timeout_ms=120000):
    got = []
    loop = QEventLoop()
    run_tab.finished.connect(lambda out, stopped: (got.append(stopped), loop.quit()))
    QTimer.singleShot(timeout_ms, loop.quit)
    return loop, got


def test_results_tab_shows_fields_and_updates_layers_in_place(viewer, finished_run):
    w = W.AT2AT1Widget(viewer)
    w.open_results(finished_run)
    assert [ly.name for ly in viewer.layers] == ["raw tdTomato", "raw DAPI", "raw Ki67",
                                                 "Cells", "Grown bodies", "Nuclei"]
    assert not viewer.layers["raw Ki67"].visible               # only tdTomato + DAPI start visible
    assert viewer.title == "AT2→AT1: C04 s1  control"
    assert viewer.layers["Cells"].data.max() == 6
    assert viewer.layers["Grown bodies"].data.max() > 6         # grown ids sit above the model's
    cells = viewer.layers["Cells"]

    rt = w.results_tab
    rt.grid.select("D04")
    assert viewer.title.startswith("AT2→AT1: D04 s1")
    assert viewer.layers["Cells"] is cells                      # same layer, new data
    assert viewer.layers["Cells"].data.max() == 3
    rt.site.setCurrentIndex(rt.site.findData(2))
    assert "Nuclei: 4 (4 after dropping fragments under 100 px; 0 of those have no cell mask)" in rt.info.text()
    assert "tdTomato+ nuclei: 4 of 4 (gate 300)" in rt.info.text()
    tip = rt.grid.item(3, 3).toolTip()                          # D04
    assert "tdT KO" in tip and "Cells per site: 3" in tip and "2 site(s)" in tip
    assert rt.grid.item(0, 0).flags() == W.Qt.ItemFlag.NoItemFlags   # A01 was not imaged


def test_output_folder_fills_in_the_earlier_run(viewer, finished_run, raw_plate):
    w = W.AT2AT1Widget(viewer)
    rt = w.run_tab
    rt.out.set_text(str(finished_run))
    assert rt.raw.text() == str(raw_plate.resolve())
    assert rt.antibodies.text() == "FITC=Ki67" and rt.gate.text() == "300"
    assert "4 fields segmented" in rt.out_info.text()
    assert "Filters: TRITC, DAPI, FITC" in rt.raw_info.text()


def test_raw_folder_info_and_quick_test(viewer, raw_plate, validation_images, tmp_path):
    w = W.AT2AT1Widget(viewer)
    rt = w.run_tab
    rt.raw.set_text(str(raw_plate))
    assert rt.raw_info.text().startswith("12 image files: 4 fields in 2 wells.")
    rt.raw.set_text(str(validation_images))
    assert "none is named like a raw MetaXpress image" in rt.raw_info.text()
    rt.quick.setChecked(True)
    assert rt.current_job().max_sites == W.QUICK_TEST_FIELDS
    rt.mode_join.setChecked(True)
    assert not rt.quick.isEnabled()                              # re-join doesn't segment anything


def test_rejoin_runs_in_a_child_process_and_opens_results(viewer, finished_run):
    w = W.AT2AT1Widget(viewer)
    rt = w.run_tab
    rt.out.set_text(str(finished_run))
    rt.gate.setText("5000")                                     # above every nucleus: none positive
    rt.mode_join.setChecked(True)
    loop, stopped = _wait_for_finish(rt)
    rt.start()
    loop.exec()
    assert stopped == [False] and not rt.running
    assert rt.stage_label.text() == "Finished."
    log = (finished_run / "at2at1-gui.log").read_text(encoding="utf-8")
    assert "[4/4] D04_s2" in log and "Finished." in log
    assert w.tabs.currentWidget() is w.results_tab
    assert "Grown bodies" not in [ly.name for ly in viewer.layers]   # nothing above the gate to grow
    assert "tdTomato+ nuclei: 0 of 7 (gate 5000)" in w.results_tab.info.text()


def test_stop_kills_the_run(viewer, raw_plate, tmp_path, monkeypatch, model_file):
    slow = [sys.executable, "-u", "-c",
            "import time; print('== 1/3 cells'); print('  [10/45] C05_s1: 300 cells'); time.sleep(60)"]
    monkeypatch.setattr(W.Job, "command", lambda self, python=None: slow)
    monkeypatch.setattr(W.runner, "MODEL", model_file)
    monkeypatch.setattr(W.QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    w = W.AT2AT1Widget(viewer)
    rt = w.run_tab
    rt.gpu_state = "ok"
    rt.raw.set_text(str(raw_plate))
    rt.out.set_text(str(tmp_path / "out"))
    loop, stopped = _wait_for_finish(rt, timeout_ms=30000)
    rt.start()
    QTimer.singleShot(1500, rt.stop)
    loop.exec()
    assert stopped == [True] and not rt.running
    assert rt.stage_label.text().startswith("Stopped.")
    assert rt.progress.stage == 1 and rt.progress.done == 10
    assert w.tabs.currentWidget() is rt                         # a stopped run does not switch tabs
