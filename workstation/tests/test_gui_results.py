"""Reading an AT2->AT1 output folder for the GUI's Results tab (no Qt)."""
import shutil

import pytest

from at2at1.gui.results import (Results, format_value, plate_shape, ramp_color,
                                           text_color_for, well_position)


def test_full_run_folder(finished_run, raw_plate):
    r = Results(finished_run)
    assert r.fields() == [("C04", 1), ("C04", 2), ("D04", 1), ("D04", 2)]
    assert r.raw_dir == raw_plate.resolve()                    # from run.json
    assert r.metrics() == ["cells_per_site", "nuclei_per_site", "tdt_pos_frac", "area_median", "orphan_frac"]
    wt = r.well_table()
    assert wt.at["C04", "cells_per_site"] == 6 and wt.at["D04", "nuclei_per_site"] == 4
    assert wt.at["C04", "condition"] == "control" and wt.at["D04", "condition"] == "tdT KO"
    assert wt.at["D04", "orphan_frac"] == 0                     # the grown bodies took the orphans
    assert wt.at["D04", "tdt_pos_frac"] == 1.0
    st = r.field_stats("D04", 2)
    assert st["n_cells"] == 3 and st["n_nuclei"] == 4 and st["n_tdt_pos"] == 4 and st["gate"] == 300
    f = r.field_files("C04", 1)
    assert set(f.raw) == {"tdTomato", "DAPI", "Ki67"}            # FITC named with the plate's antibody
    assert f.cells_mask.exists() and f.nuclei_mask.exists() and f.grown_mask.exists()


def test_cluster_run_folders(finished_run, tmp_path):
    # run_plate.slurm writes <run> and <run>_nuclei side by side, with no run.json or join
    shutil.copytree(finished_run / "cells", tmp_path / "cluster" / "run1")
    shutil.copytree(finished_run / "nuclei", tmp_path / "cluster" / "run1_nuclei")
    for opened in ("run1", "run1_nuclei"):
        r = Results(tmp_path / "cluster" / opened)
        assert r.cells_dir.name == "run1" and r.nuclei_dir.name == "run1_nuclei"
        assert r.joined_dir is None and r.raw_dir is None
        assert r.metrics() == ["cells_per_site", "nuclei_per_site", "area_median"]
    assert Results(tmp_path / "cluster" / "run1", raw_dir=finished_run).raw_dir == finished_run


def test_not_a_results_folder(tmp_path):
    with pytest.raises(ValueError, match="no AT2->AT1 results"):
        Results(tmp_path)


def test_plate_helpers():
    assert plate_shape(["C04", "H12"]) == (8, 12)
    assert plate_shape(["C04", "P24"]) == (16, 24)
    assert well_position("C04") == (2, 3) and well_position("junk") is None
    assert format_value("cells_per_site", 412.4) == "412"
    assert format_value("cells_per_site", 2412) == "2.4k"
    assert format_value("tdt_pos_frac", 0.4321) == "43%" and format_value("orphan_frac", 0.052) == "5.2%"
    assert format_value("area_median", 8706) == "8.7k" and format_value("area_median", float("nan")) == ""
    assert ramp_color(0, dark=False) == "#cde2fb" and ramp_color(1, dark=True) == "#cde2fb"
    assert text_color_for("#0d366b") == "#ffffff" and text_color_for("#cde2fb") == "#000000"
