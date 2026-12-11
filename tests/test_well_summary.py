"""Per-well aggregation of per-cell / per-site rows."""
import pytest
from organoid_pipeline.well_summary import summarize_wells, parse_gates


def _cells():
    # well A: 3 cells; well B: 1 cell. tdTomato/Cy5 medians chosen so gates are unambiguous.
    return [
        {"well": "A", "site": 1, "cell_id": 1, "area": 100, "tdTomato_median": 500, "tdTomato_integrated": 1000, "tdTomato_frac_sat": 0.0, "Cy5_median": 10,  "Cy5_integrated": 5,  "Cy5_frac_sat": 0.0},
        {"well": "A", "site": 1, "cell_id": 2, "area": 300, "tdTomato_median": 400, "tdTomato_integrated": 2000, "tdTomato_frac_sat": 0.1, "Cy5_median": 200, "Cy5_integrated": 50, "Cy5_frac_sat": 0.0},
        {"well": "A", "site": 2, "cell_id": 1, "area": 200, "tdTomato_median": 0,   "tdTomato_integrated": 0,    "tdTomato_frac_sat": 0.0, "Cy5_median": 300, "Cy5_integrated": 60, "Cy5_frac_sat": 0.0},
        {"well": "B", "site": 1, "cell_id": 1, "area": 150, "tdTomato_median": 50,  "tdTomato_integrated": 10,   "tdTomato_frac_sat": 0.0, "Cy5_median": 0,   "Cy5_integrated": 0,  "Cy5_frac_sat": 0.0},
    ]


def _sites():
    return [
        {"well": "A", "site": 1, "status": "success", "coverage_percent": 10.0},
        {"well": "A", "site": 2, "status": "success", "coverage_percent": 20.0},
        {"well": "A", "site": 3, "status": "failed",  "coverage_percent": 0.0},
        {"well": "B", "site": 1, "status": "success", "coverage_percent": 5.0},
    ]


def test_counts_and_morphology():
    rows = {r["well"]: r for r in summarize_wells(_cells(), _sites())}
    a = rows["A"]
    assert a["n_sites"] == 2 and a["n_sites_failed"] == 1
    assert a["n_cells"] == 3 and a["cells_per_site"] == 1.5
    assert a["coverage_percent_mean"] == 15.0      # failed site excluded
    assert a["area_median"] == 200.0
    assert rows["B"]["n_cells"] == 1


def test_marker_summaries_are_discovered_from_columns():
    a = {r["well"]: r for r in summarize_wells(_cells(), _sites())}["A"]
    assert a["tdTomato_median_of_medians"] == 400.0
    assert a["Cy5_integrated_mean"] == pytest.approx((5 + 50 + 60) / 3, abs=0.1)
    assert a["tdTomato_frac_sat_max"] == 0.1


def test_gates_and_conditional_fraction():
    gates = parse_gates(["tdTomato=100", "Cy5=100"])
    a = {r["well"]: r for r in summarize_wells(_cells(), _sites(), gates)}["A"]
    assert a["n_tdTomato_pos"] == 2 and a["frac_tdTomato_pos"] == pytest.approx(2 / 3, abs=1e-4)
    assert a["n_Cy5_pos"] == 2
    # Cy5+ among tdTomato+: of the two tdTomato+ cells, only cell 2 is Cy5+
    assert a["frac_Cy5_pos_among_tdTomato_pos"] == 0.5
    assert a["frac_tdTomato_pos_among_Cy5_pos"] == 0.5


def test_plate_map_join_and_missing_wells():
    pm = {"A": {"well": "A", "condition": "ctrl"}, "B": {"well": "B", "condition": "KO1"}}
    rows = {r["well"]: r for r in summarize_wells(_cells(), _sites(), plate_map=pm)}
    assert rows["A"]["condition"] == "ctrl" and rows["B"]["condition"] == "KO1"
    # a well with sites but no cells still appears with zero counts
    rows = {r["well"]: r for r in summarize_wells([], _sites())}
    assert rows["A"]["n_cells"] == 0 and rows["A"]["cells_per_site"] == 0.0


def test_parse_gates_rejects_bad_entry():
    with pytest.raises(ValueError):
        parse_gates(["tdTomato"])
