"""
Per-well aggregation of the per-cell + per-site outputs of segment_raw_multichannel.py.

Input is the two CSVs every run writes (``cell_metrics.csv`` and ``summary.csv``); output
is one row per well with counts, morphology, and per-marker intensity summaries, plus
optional marker gates (fraction of cells above a threshold, and the conditional fraction —
e.g. Aqp5⁺ among tdTomato⁺ — which is the AT2→AT1 conversion readout).

Usage (standalone, on an existing run directory):
    python -m organoid_pipeline.well_summary <run_dir>
    python -m organoid_pipeline.well_summary <run_dir> --gate tdTomato=300 --gate Cy5=150 \\
        --plate-map metadata/plate_map.csv

Gate thresholds are on the background-subtracted per-cell median (``<marker>_median``) in
raw 16-bit counts. Choose them from the per-cell distributions (e.g. a control well), not
by eye — they are a biology decision, so nothing is gated unless you ask.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_INTENSITY_SUFFIXES = ("_median", "_integrated", "_frac_sat")


def parse_gates(items: Optional[Iterable[str]]) -> Dict[str, float]:
    """['tdTomato=300', 'Cy5=150'] -> {'tdTomato': 300.0, 'Cy5': 150.0}."""
    gates: Dict[str, float] = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--gate entry {it!r} must be MARKER=threshold")
        k, v = it.split("=", 1)
        gates[k.strip()] = float(v)
    return gates


def _markers_in(rows: Sequence[Dict]) -> List[str]:
    """Marker names present in per-cell rows, from their ``<marker>_median`` columns."""
    seen: List[str] = []
    for r in rows:
        for k in r:
            if k.endswith("_median") and not k.endswith("_median_raw"):
                m = k[: -len("_median")]
                if m not in seen:
                    seen.append(m)
    return seen


def _f(v) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def summarize_wells(
    cell_rows: Sequence[Dict],
    site_rows: Sequence[Dict],
    gates: Optional[Dict[str, float]] = None,
    plate_map: Optional[Dict[str, Dict[str, str]]] = None,
) -> List[Dict]:
    """
    One row per well.

    Columns: well, n_sites (segmented), n_sites_failed, n_cells, cells_per_site,
    coverage_percent_mean, area_median; per marker: ``<m>_median_of_medians``,
    ``<m>_integrated_mean``, ``<m>_frac_sat_max``; per gate: ``frac_<m>_pos``; and for
    every ordered pair of gates ``frac_<b>_pos_among_<a>_pos`` (conditional fraction).
    Plate-map columns (any except ``well``) are joined on the well id.
    """
    gates = gates or {}
    cells_by_well: Dict[str, List[Dict]] = defaultdict(list)
    for r in cell_rows:
        cells_by_well[str(r["well"])].append(r)
    sites_by_well: Dict[str, List[Dict]] = defaultdict(list)
    for r in site_rows:
        sites_by_well[str(r["well"])].append(r)

    markers = _markers_in(cell_rows)
    out: List[Dict] = []
    for well in sorted(set(cells_by_well) | set(sites_by_well)):
        cells = cells_by_well.get(well, [])
        sites = sites_by_well.get(well, [])
        ok_sites = [s for s in sites if s.get("status") == "success"]
        row: Dict = {"well": well}
        if plate_map and well in plate_map:
            row.update({k: v for k, v in plate_map[well].items() if k != "well"})
        row["n_sites"] = len(ok_sites)
        row["n_sites_failed"] = len(sites) - len(ok_sites)
        row["n_cells"] = len(cells)
        row["cells_per_site"] = round(len(cells) / len(ok_sites), 2) if ok_sites else 0.0
        cov = [_f(s.get("coverage_percent")) for s in ok_sites]
        cov = [c for c in cov if c is not None]
        row["coverage_percent_mean"] = round(statistics.fmean(cov), 4) if cov else 0.0
        areas = [_f(c.get("area")) for c in cells]
        areas = [a for a in areas if a is not None]
        row["area_median"] = round(statistics.median(areas), 1) if areas else 0.0

        for m in markers:
            med = [_f(c.get(f"{m}_median")) for c in cells]
            med = [x for x in med if x is not None]
            integ = [_f(c.get(f"{m}_integrated")) for c in cells]
            integ = [x for x in integ if x is not None]
            sat = [_f(c.get(f"{m}_frac_sat")) for c in cells]
            sat = [x for x in sat if x is not None]
            row[f"{m}_median_of_medians"] = round(statistics.median(med), 2) if med else 0.0
            row[f"{m}_integrated_mean"] = round(statistics.fmean(integ), 1) if integ else 0.0
            row[f"{m}_frac_sat_max"] = round(max(sat), 4) if sat else 0.0

        # gates: positive = background-subtracted median > threshold
        pos: Dict[str, List[bool]] = {}
        for m, thr in gates.items():
            flags = []
            for c in cells:
                v = _f(c.get(f"{m}_median"))
                flags.append(v is not None and v > thr)
            pos[m] = flags
            row[f"n_{m}_pos"] = int(sum(flags))
            row[f"frac_{m}_pos"] = round(sum(flags) / len(flags), 4) if flags else 0.0
        for a in gates:
            for b in gates:
                if a == b:
                    continue
                both = sum(1 for x, y in zip(pos[a], pos[b]) if x and y)
                na = sum(pos[a])
                row[f"frac_{b}_pos_among_{a}_pos"] = round(both / na, 4) if na else 0.0
        out.append(row)
    return out


def read_csv(path: Path) -> List[Dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_plate_map(path: Path) -> Dict[str, Dict[str, str]]:
    """CSV with a ``well`` column (case-insensitive) -> {well: {other columns}}."""
    rows = read_csv(path)
    if not rows:
        return {}
    key = next((k for k in rows[0] if k.strip().lower() == "well"), None)
    if key is None:
        raise ValueError(f"{path}: no 'well' column (have {list(rows[0])})")
    return {r[key].strip().upper(): {("well" if k == key else k): v for k, v in r.items()} for r in rows}


def write_well_summary(run_dir: Path, gates: Optional[Dict[str, float]] = None,
                       plate_map_path: Optional[Path] = None,
                       out_name: str = "well_summary.csv") -> Path:
    run_dir = Path(run_dir)
    cells = read_csv(run_dir / "cell_metrics.csv") if (run_dir / "cell_metrics.csv").exists() else []
    sites = read_csv(run_dir / "summary.csv") if (run_dir / "summary.csv").exists() else []
    if not cells and not sites:
        raise FileNotFoundError(f"{run_dir}: neither cell_metrics.csv nor summary.csv found")
    pm = read_plate_map(plate_map_path) if plate_map_path else None
    rows = summarize_wells(cells, sites, gates, pm)
    dst = run_dir / out_name
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return dst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="directory holding cell_metrics.csv and summary.csv")
    ap.add_argument("--gate", action="append", default=None,
                    help="MARKER=threshold on the background-subtracted per-cell median; repeatable")
    ap.add_argument("--plate-map", default=None, help="CSV with a 'well' column to join (condition names etc.)")
    ap.add_argument("-o", "--out-name", default="well_summary.csv")
    args = ap.parse_args(argv)
    dst = write_well_summary(Path(args.run_dir), parse_gates(args.gate),
                             Path(args.plate_map) if args.plate_map else None, args.out_name)
    print(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
