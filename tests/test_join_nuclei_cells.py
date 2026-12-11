import numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from join_nuclei_cells import join_site


def test_join_site_cases():
    cell = np.zeros((60, 60), np.int32); nuc = np.zeros((60, 60), np.int32)
    cell[5:25, 5:25] = 1            # cell 1: one nucleus
    cell[30:55, 5:55] = 2           # cell 2: two nuclei (merged or binucleate)
    cell[5:15, 40:55] = 3           # cell 3: no nucleus
    nuc[10:18, 10:18] = 1           # in cell 1
    nuc[35:43, 10:18] = 2           # in cell 2
    nuc[35:43, 40:48] = 3           # in cell 2
    nuc[50:58, 56:60] = 4           # outside every cell (missed cell)
    nuc[1:3, 1:3] = 5               # 4-px fragment -> dropped by min area
    tdt = np.full((60, 60), 100.0); tdt[cell == 2] = 600.0
    rows = {r["nucleus_id"]: r for r in join_site(cell, nuc, tdt, min_nucleus_area=10)}
    assert set(rows) == {1, 2, 3, 4}
    assert rows[1]["cell_id"] == 1 and rows[1]["cell_area"] == 400 and rows[1]["n_nuclei_in_cell"] == 1
    assert rows[2]["cell_id"] == 2 and rows[3]["cell_id"] == 2 and rows[2]["n_nuclei_in_cell"] == 2
    assert rows[4]["cell_id"] == 0 and rows[4]["cell_area"] == 0
    assert rows[2]["tdTomato_disk"] > rows[1]["tdTomato_disk"]       # bright cell reads higher at its nuclei
