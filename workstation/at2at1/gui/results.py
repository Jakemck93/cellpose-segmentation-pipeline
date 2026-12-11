"""What an AT2->AT1 output folder holds, for the GUI (no Qt): fields, per-well numbers, file paths.

Works on an ``at2at1 run`` folder (cells/, nuclei/, joined/, run.json) and on a cluster
``run_plate.slurm`` result: a cell run folder (summary.csv + masks/) whose nuclear run sits next
to it as ``<name>_nuclei``.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# column in the well table -> label in the GUI; the first one present is the default
METRICS = {
    "cells_per_site": "Cells per site",
    "nuclei_per_site": "Nuclei per site",
    "tdt_pos_frac": "tdTomato+ nuclei (gated)",
    "area_median": "Median cell area (px)",
    "orphan_frac": "Nuclei with no cell mask",
}
_FRACTIONS = ("tdt_pos_frac", "orphan_frac")

# Sequential ramp (one hue, light -> dark) from the dataviz reference palette, steps 100..700.
RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
        "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]

_WELL_RE = re.compile(r"^([A-P])(\d{2})$")


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _read_csv(p: Optional[Path]) -> Optional[pd.DataFrame]:
    return pd.read_csv(p) if p is not None and p.exists() else None


def _is_run(d: Path) -> bool:
    return (d / "summary.csv").exists()


@dataclass
class FieldFiles:
    cells_mask: Optional[Path] = None
    nuclei_mask: Optional[Path] = None
    grown_mask: Optional[Path] = None
    raw: Dict[str, Path] = field(default_factory=dict)


class Results:
    def __init__(self, out_dir, raw_dir=None):
        self.out = Path(out_dir)
        self.meta = _read_json(self.out / "run.json")
        if _is_run(self.out / "cells"):                       # at2at1 run
            self.cells_dir = self.out / "cells"
            self.nuclei_dir = self.out / "nuclei" if _is_run(self.out / "nuclei") else None
            self.joined_dir = self.out / "joined" if (self.out / "joined" / "site_summary.csv").exists() else None
        elif _is_run(self.out) and (self.out / "masks").is_dir():   # a single cluster run folder
            if self.out.name.endswith("_nuclei") and _is_run(self.out.parent / self.out.name[:-7]):
                self.cells_dir, self.nuclei_dir = self.out.parent / self.out.name[:-7], self.out
            else:
                sib = self.out.parent / f"{self.out.name}_nuclei"
                self.cells_dir, self.nuclei_dir = self.out, (sib if _is_run(sib) else None)
            self.joined_dir = None
        else:
            raise ValueError(f"no AT2->AT1 results in {self.out} (expected cells/summary.csv, "
                             "or a run folder with summary.csv and masks/)")
        self.cells_summary = self._ok(_read_csv(self.cells_dir / "summary.csv"))
        self.nuclei_summary = self._ok(_read_csv(self.nuclei_dir / "summary.csv" if self.nuclei_dir else None))
        self.cells_wells = _read_csv(self.cells_dir / "well_summary.csv")
        self.site_summary = _read_csv(self.joined_dir / "site_summary.csv" if self.joined_dir else None)
        self.gate = self.meta.get("gate")
        self.nuclei = None
        if self.joined_dir is not None and self.gate is not None:
            self.nuclei = pd.read_csv(self.joined_dir / "nuclei.csv",
                                      usecols=["well", "site", "tdTomato_disk"])
        self.filter_markers = self.meta.get("filter_markers") or {}
        self.raw_dir = self._find_raw(raw_dir)
        self._raw_groups = None
        self.raw_error: Optional[str] = None

    @staticmethod
    def _ok(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if df is None:
            return None
        df = df[df["status"] == "success"].copy()
        df["site"] = df["site"].astype(int)
        return df

    def _find_raw(self, fallback) -> Optional[Path]:
        # the folder recorded when the results were made, if it is still there; else the GUI's
        for p in (self.meta.get("raw_dir"), fallback):
            if p and Path(p).is_dir():
                return Path(p)
        return None

    def fields(self) -> List[Tuple[str, int]]:
        keys = set()
        for df in (self.cells_summary, self.nuclei_summary):
            if df is not None:
                keys |= {(str(w), int(s)) for w, s in zip(df["well"], df["site"])}
        return sorted(keys)

    def sites(self, well: str) -> List[int]:
        return [s for w, s in self.fields() if w == well]

    def well_table(self) -> pd.DataFrame:
        """One row per well (index = well) with whichever metrics exist, plus condition."""
        wells = sorted({w for w, _ in self.fields()})
        df = pd.DataFrame(index=pd.Index(wells, name="well"))
        if self.cells_summary is not None:
            df["cells_per_site"] = self.cells_summary.groupby("well")["n_cells"].mean()
        if self.nuclei_summary is not None:
            df["nuclei_per_site"] = self.nuclei_summary.groupby("well")["n_cells"].mean()
        if self.nuclei is not None:
            df["tdt_pos_frac"] = (self.nuclei["tdTomato_disk"] > float(self.gate)).groupby(self.nuclei["well"]).mean()
        if self.cells_wells is not None:
            cw = self.cells_wells.set_index("well")
            if "area_median" in cw:
                df["area_median"] = cw["area_median"]
            # plate-map columns (any names) sit between 'well' and 'n_sites' in well_summary.csv
            cols = list(cw.columns)
            pm = cols[:cols.index("n_sites")] if "n_sites" in cols else []
            if pm:
                text = cw[pm].fillna("").astype(str).agg(lambda r: "  ".join(v for v in r if v), axis=1)
                df["condition"] = text.reindex(df.index).fillna("")
        if self.site_summary is not None:
            g = self.site_summary.groupby("well")[["nuclei_without_cell", "n_nuclei"]].sum()
            df["orphan_frac"] = g["nuclei_without_cell"] / g["n_nuclei"].where(g["n_nuclei"] > 0)
        return df

    def metrics(self) -> List[str]:
        wt = self.well_table()
        return [m for m in METRICS if m in wt and wt[m].notna().any()]

    def field_stats(self, well: str, site: int) -> Dict[str, float]:
        out = {}

        def row(df):
            if df is None:
                return None
            r = df[(df["well"] == well) & (df["site"] == site)]
            return r.iloc[0] if len(r) else None

        r = row(self.cells_summary)
        if r is not None:
            out.update(n_cells=r["n_cells"], coverage_percent=r["coverage_percent"], qc_status=r["qc_status"])
        r = row(self.nuclei_summary)
        if r is not None:
            out["n_nuclei"] = r["n_cells"]
        r = row(self.site_summary)
        if r is not None:
            out["nuclei_without_cell"] = r["nuclei_without_cell"]
            out["n_nuclei_joined"] = r["n_nuclei"]
        if self.nuclei is not None:
            n = self.nuclei[(self.nuclei["well"] == well) & (self.nuclei["site"] == site)]
            out["n_tdt_pos"] = int((n["tdTomato_disk"] > float(self.gate)).sum())
            out["gate"] = self.gate
        return out

    def raw_planes(self, well: str, site: int) -> Dict[str, Path]:
        """{marker: path} for every raw channel of the field, named with this plate's antibodies."""
        if self.raw_dir is None:
            return {}
        if self._raw_groups is None:
            try:
                from organoid_pipeline.channels import group_sites
                self._raw_groups = group_sites(self.raw_dir, overrides=self.filter_markers)
            except Exception as e:
                self.raw_error = f"{type(e).__name__}: {e}"
                self._raw_groups = {}
        return dict(self._raw_groups.get((well, site), {}))

    def field_files(self, well: str, site: int) -> FieldFiles:
        stem = f"{well}_s{site}_instances.png"
        f = FieldFiles(raw=self.raw_planes(well, site))
        for attr, d in (("cells_mask", self.cells_dir / "masks"),
                        ("nuclei_mask", self.nuclei_dir / "masks" if self.nuclei_dir else None),
                        ("grown_mask", self.joined_dir / "masks_grown" if self.joined_dir else None)):
            if d is not None and (d / stem).exists():
                setattr(f, attr, d / stem)
        return f


def plate_shape(wells) -> Tuple[int, int]:
    """(rows, columns): 96-well unless a well needs the 384-well layout."""
    for w in wells:
        m = _WELL_RE.match(str(w))
        if m and (m.group(1) > "H" or int(m.group(2)) > 12):
            return 16, 24
    return 8, 12


def well_position(well: str) -> Optional[Tuple[int, int]]:
    m = _WELL_RE.match(str(well))
    return (ord(m.group(1)) - ord("A"), int(m.group(2)) - 1) if m else None


def format_value(metric: str, v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    v = float(v)
    if metric in _FRACTIONS:
        pct = 100 * v
        return f"{pct:.1f}%" if pct < 10 else f"{pct:.0f}%"
    if metric in ("cells_per_site", "nuclei_per_site"):
        return f"{v / 1000:.1f}k" if 1000 <= v < 10000 else f"{v / 1000:.0f}k" if v >= 10000 else f"{v:.0f}"
    if metric == "area_median":
        return f"{v / 1000:.1f}k" if v >= 1000 else f"{v:.0f}"
    return f"{v:.0f}"


def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def ramp_color(t: float, dark: bool = True) -> str:
    """Color for a value at position t in [0, 1] of the range. Low values recede toward the
    background: lightest step on a light theme, darkest step on napari's (default) dark theme."""
    t = min(max(float(t), 0.0), 1.0)
    steps = RAMP[::-1] if dark else RAMP
    x = t * (len(steps) - 1)
    i = min(int(x), len(steps) - 2)
    a, b = _hex_to_rgb(steps[i]), _hex_to_rgb(steps[i + 1])
    f = x - i
    return "#%02x%02x%02x" % tuple(round(p + (q - p) * f) for p, q in zip(a, b))


def text_color_for(bg_hex: str) -> str:
    """Black or white, whichever contrasts more with the cell color (WCAG relative luminance)."""
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in _hex_to_rgb(bg_hex))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#000000" if (lum + 0.05) / 0.05 > 1.05 / (lum + 0.05) else "#ffffff"
