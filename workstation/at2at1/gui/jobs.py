"""What the GUI runs, without any Qt: a job's command line, input checks, and reading its progress.

The pipeline runs as a child process (``python -m at2at1 ...``) so the CLI stays
the single source of truth: the GUI runs exactly what ``at2at1 run`` would.
"""
from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from organoid_pipeline.channels import _display_filter, is_thumbnail, read_illum_setting, site_key

from .. import cli as runner

FULL = "full"        # cells + nuclei (GPU), then the join
JOIN_ONLY = "join"   # the join only (CPU, minutes): e.g. after choosing a tdTomato gate

STAGE_NAMES = {"cells": "Whole cells (tdTomato + DAPI)", "nuclei": "Nuclei (DAPI)",
               "join": "Matching nuclei to cells"}

# One line, printed by a child python: which device Cellpose will get.
GPU_CHECK = (
    "import torch\n"
    "if torch.cuda.is_available():\n"
    "    print('GPU: ' + torch.cuda.get_device_name(0))\n"
    "elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():\n"
    "    print('GPU: Apple (MPS)')\n"
    "else:\n"
    "    print('NO GPU: Cellpose would run on the CPU. See WORKSTATION_SETUP.md step 7.')\n"
)


def find_timepoint_dirs(folder: Path, depth: int = 4) -> List[Path]:
    """TimePoint_* folders up to ``depth`` levels below ``folder`` (MetaXpress nests them)."""
    found = []
    for d in range(1, depth + 1):
        found += [p for p in Path(folder).glob("/".join(["*"] * (d - 1) + ["TimePoint_*"])) if p.is_dir()]
    return sorted(found)


def image_files(folder: Path) -> List[Path]:
    """Image planes in a folder: .tif files that are not MetaSeries thumbnails or macOS ._ files."""
    return [p for p in sorted(Path(folder).iterdir())
            if p.suffix.lower() in (".tif", ".tiff") and not p.name.startswith("._") and not is_thumbnail(p)]


NOT_A_PLATE = ("none is named like a raw MetaXpress image (<plate>_C04_s1_w1<ID>.tif: one file per "
               "channel per field). Pick the plate's TimePoint_1 folder. The labeled validation images "
               "are 2-channel stacks for `at2at1 validate`, not a plate.")


def plate_fields(files: List[Path]) -> set:
    """{(well, site)} from MetaXpress file names (no file is opened)."""
    return {k for k in (site_key(p) for p in files) if k is not None}


def plate_filters(folder: Path) -> List[str]:
    """The filters imaged on a plate (e.g. DAPI, TRITC, FITC, Cy5), read from one field's metadata."""
    by_site: Dict = {}
    for p in image_files(folder):
        k = site_key(p)
        if k is not None:
            by_site.setdefault(k, []).append(p)
    if not by_site:
        return []
    names = []
    for p in by_site[min(by_site)]:
        try:
            illum = read_illum_setting(p)
        except Exception:
            illum = None
        if illum:
            names.append(_display_filter(illum))
    return names


def plate_map_columns(path: Path) -> List[str]:
    """Header of a plate-map CSV; raises ValueError when it has no 'well' column."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        header = next(csv.reader(f), [])
    if "well" not in header:
        raise ValueError("the first row needs a column named 'well' (e.g. C04)")
    return [c for c in header if c != "well"]


def parse_gate(text: str) -> Optional[float]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"tdTomato gate {text!r} is not a number") from None


@dataclass
class Job:
    raw_dir: str
    out_dir: str
    filter_markers: str = ""
    gate: str = ""
    plate_map: Optional[str] = None
    mode: str = FULL
    model: Optional[str] = None     # None = the production model
    max_sites: Optional[int] = None # a quick test: segment only the first N fields

    def problems(self) -> List[str]:
        """Reasons not to start, in plain words; empty when the job can run."""
        out = []
        raw = Path(self.raw_dir) if self.raw_dir else None
        if self.mode == FULL or raw:
            if not raw or not raw.is_dir():
                out.append("Pick the raw images folder (the TimePoint_1 folder with the .tif files).")
            elif not image_files(raw):
                hint = find_timepoint_dirs(raw)
                out.append("No .tif files in the raw images folder."
                           + (f" Did you mean {hint[0]}?" if hint else ""))
            elif not plate_fields(image_files(raw)):
                out.append(f"The raw images folder has .tif files, but {NOT_A_PLATE}")
        if not self.out_dir:
            out.append("Pick an output folder.")
        elif raw and Path(self.out_dir).resolve() == raw.resolve():
            out.append("The output folder must not be the raw images folder.")
        try:
            runner.parse_filter_markers(self.filter_markers)
        except ValueError as e:
            out.append(f"Antibodies: {e}")
        try:
            parse_gate(self.gate)
        except ValueError as e:
            out.append(str(e) + ".")
        if self.plate_map:
            if not Path(self.plate_map).is_file():
                out.append(f"Plate map not found: {self.plate_map}")
            else:
                try:
                    plate_map_columns(Path(self.plate_map))
                except (ValueError, OSError) as e:
                    out.append(f"Plate map: {e}")
        if self.mode == FULL:
            model = Path(self.model) if self.model else runner.MODEL
            if not model.is_file():
                out.append(f"The AT2->AT1 model is missing: {model}\nCopy it there "
                           "(WORKSTATION_SETUP.md step 8).")
        elif self.mode == JOIN_ONLY and self.out_dir:
            o = Path(self.out_dir)
            if not ((o / "cells" / "masks").is_dir() and (o / "nuclei" / "masks").is_dir()):
                out.append("Re-join needs a finished run in the output folder (cells/ and nuclei/). "
                           "Run the full pipeline first.")
            elif not raw and not runner.read_meta(o).get("raw_dir"):
                out.append("Pick the raw images folder: the join reads tdTomato from it.")
        elif self.mode not in (FULL, JOIN_ONLY):
            out.append(f"Unknown mode {self.mode!r}.")
        return out

    def warnings(self) -> List[str]:
        """Things worth a confirmation before resuming into an existing output folder."""
        if self.mode != FULL or not (self.raw_dir and self.out_dir):
            return []
        prev = runner.read_meta(Path(self.out_dir))
        if not prev:
            return []
        out = []
        if prev.get("raw_dir") and Path(prev["raw_dir"]).resolve() != Path(self.raw_dir).resolve():
            out.append(f"This output folder already holds results made from a different raw folder:\n"
                       f"{prev['raw_dir']}\n\nRunning would mix two plates. Pick a new output folder, "
                       f"unless the raw folder only moved (for example a new drive letter).")
        try:
            now = runner.parse_filter_markers(self.filter_markers)
        except ValueError:
            now = None
        before = prev.get("filter_markers") or {}
        if now is not None and now != before and (self.output_has_fields()):
            show = lambda fm: runner.format_filter_markers(fm) or "(none)"  # noqa: E731
            out.append(f"Fields already in this folder were measured with antibodies {show(before)}; "
                       f"you entered {show(now)}. Resuming would give cell_metrics.csv mixed column "
                       f"names. Use the same antibodies, or a new output folder.")
        return out

    def output_has_fields(self) -> bool:
        sites = Path(self.out_dir) / "cells" / "sites"
        return sites.is_dir() and any(sites.glob("*.json"))

    @property
    def n_stages(self) -> int:
        return 3 if self.mode == FULL else 1

    def command(self, python: str = sys.executable) -> List[str]:
        base = [python, "-u", "-m", "at2at1"]
        gate = parse_gate(self.gate)
        if self.mode == FULL:
            cmd = base + ["run", self.raw_dir, self.out_dir]
            fm = runner.parse_filter_markers(self.filter_markers)
            if fm:
                cmd += ["--filter-markers", runner.format_filter_markers(fm)]
            if self.plate_map:
                cmd += ["--plate-map", self.plate_map]
            if self.model:
                cmd += ["--model", self.model]
            if self.max_sites:
                cmd += ["--max-sites", str(self.max_sites)]
        else:
            cmd = base + ["join", self.out_dir]
            if self.raw_dir:
                cmd += ["--raw", self.raw_dir]
        if gate is not None:
            cmd += ["--gate", f"{gate:g}"]
        return cmd


_STAGE_RE = re.compile(r"^== (\d+)/(\d+) (\S+)")
_TICK_RE = re.compile(r"^\s*\[(\d+)/(\d+)\]")
_TO_GO_RE = re.compile(r"(\d+) already done, (\d+) to go")
_ETA_RE = re.compile(r"~(\d+) min left")


@dataclass
class Progress:
    """Running state of a job, updated one output line at a time."""
    n_stages: int = 3
    stage: int = 0
    stage_key: str = ""
    done: int = 0
    total: int = 0
    eta_min: Optional[int] = None
    failed_fields: List[str] = field(default_factory=list)

    @classmethod
    def for_job(cls, job: Job) -> "Progress":
        return cls(n_stages=job.n_stages)

    def update(self, line: str) -> bool:
        """Read one output line; True if anything shown in the GUI changed."""
        m = _STAGE_RE.match(line)
        if m:
            self.stage, self.n_stages, self.stage_key = int(m.group(1)), int(m.group(2)), m.group(3)
            self.done, self.total, self.eta_min = 0, 0, None
            return True
        m = _TICK_RE.match(line)
        if m:
            self.done, self.total = int(m.group(1)), int(m.group(2))
            eta = _ETA_RE.search(line)
            self.eta_min = int(eta.group(1)) if eta else None
            if "FAILED" in line:
                self.failed_fields.append(line.strip())
            return True
        m = _TO_GO_RE.search(line)
        if m:
            self.done, self.total = 0, int(m.group(2))
            return True
        return False

    @property
    def stage_label(self) -> str:
        name = STAGE_NAMES.get(self.stage_key, self.stage_key or "Starting")
        return f"Step {self.stage}/{self.n_stages}: {name}" if self.stage else "Starting..."

    @property
    def detail(self) -> str:
        if not self.total:
            return ""
        s = f"{self.done}/{self.total} fields"
        if self.eta_min is not None:
            s += f", about {self.eta_min} min left"
        return s
