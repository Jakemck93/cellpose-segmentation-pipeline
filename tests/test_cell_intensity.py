"""Tests for organoid_pipeline.cell_intensity — synthetic image with known answers."""
import numpy as np

from organoid_pipeline import cell_intensity as ci


def _synthetic():
    """64x64, background=100 everywhere; two cells with known raw intensities in 2 channels."""
    H = W = 64
    instances = np.zeros((H, W), np.int32)
    instances[10:20, 10:20] = 1     # cell 1: 100 px
    instances[40:50, 40:50] = 2     # cell 2: 100 px
    stack = np.full((H, W, 2), 100, np.uint16)   # background 100 in both channels
    # channel 0 (say tdTomato): cell1=600, cell2=200
    stack[10:20, 10:20, 0] = 600
    stack[40:50, 40:50, 0] = 200
    # channel 1 (say Aqp5): cell1=150, cell2=1100
    stack[10:20, 10:20, 1] = 150
    stack[40:50, 40:50, 1] = 1100
    return instances, stack


def test_background_is_median_outside_cells():
    instances, stack = _synthetic()
    bgs = ci.background_per_channel(stack, instances)
    assert bgs.tolist() == [100.0, 100.0]


def test_measure_cells_background_subtracted():
    instances, stack = _synthetic()
    rows, bgs = ci.measure_cells(instances, stack, ["tdTomato", "Aqp5"])
    rows = sorted(rows, key=lambda r: r["cell_id"])
    c1, c2 = rows
    assert c1["area"] == 100 and c2["area"] == 100
    # corrected median = raw - background(100); intensities are uniform per cell so median==value
    assert c1["tdTomato_median"] == 500.0 and c1["Aqp5_median"] == 50.0
    assert c2["tdTomato_median"] == 100.0 and c2["Aqp5_median"] == 1000.0
    # integrated = corrected sum = corrected_value * area
    assert c2["Aqp5_integrated"] == 100000.0
    # raw median retained
    assert c1["tdTomato_median_raw"] == 600.0


def test_saturation_flag():
    instances, stack = _synthetic()
    stack[10:20, 10:20, 1] = 65535   # saturate cell 1, channel 1
    rows, _ = ci.measure_cells(instances, stack, ["tdTomato", "Aqp5"])
    rows = sorted(rows, key=lambda r: r["cell_id"])
    assert rows[0]["Aqp5_frac_sat"] == 1.0
    assert rows[1]["Aqp5_frac_sat"] == 0.0


def test_log2_ratio_direction():
    instances, stack = _synthetic()
    rows, _ = ci.measure_cells(instances, stack, ["tdTomato", "Aqp5"])
    ci.log2_ratio(rows, "Aqp5", "tdTomato")
    rows = sorted(rows, key=lambda r: r["cell_id"])
    # cell1: Aqp5 low / tdTomato high -> negative; cell2: Aqp5 high / tdTomato low -> positive
    assert rows[0]["log2_Aqp5_over_tdTomato"] < 0
    assert rows[1]["log2_Aqp5_over_tdTomato"] > 0


def test_p90_and_mean_columns_match_numpy():
    import numpy as np
    from organoid_pipeline.cell_intensity import measure_cells
    rng = np.random.default_rng(1)
    inst = np.zeros((40, 40), dtype=np.int32)
    inst[5:15, 5:15] = 1          # 100 px
    inst[20:35, 20:38] = 2        # 270 px
    raw = rng.integers(100, 2000, size=(40, 40)).astype(np.uint16)
    rows, bgs = measure_cells(inst, raw[:, :, None], ["m"])
    bg = np.median(raw[inst == 0])
    for r in rows:
        px = np.clip(raw[inst == r["cell_id"]].astype(float) - bg, 0, None)
        assert abs(r["m_mean"] - px.mean()) < 0.01
        assert abs(r["m_p90"] - np.sort(px)[int(round((len(px) - 1) * 0.9))]) < 0.01
        assert set(k for k in r if k.startswith("m_")) == {"m_median", "m_median_raw", "m_mean", "m_p90", "m_integrated", "m_frac_sat"}
