"""napari dock widget: run an AT2->AT1 plate and browse the results.

The pipeline runs in a separate process (``python -m at2at1 run ...``). The viewer
stays responsive, a Cellpose crash cannot take it down, Stop is a clean kill (re-running resumes),
and the GPU memory is released when the run ends. Progress comes from the ``[i/n]`` lines the
pipeline prints (see jobs.py). Every run's output is also appended to ``OUT_DIR/at2at1-gui.log``.
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile
from organoid_pipeline.imagefiles import imread
from qtpy.QtCore import QProcess, QProcessEnvironment, QRect, QSettings, Qt, Signal
from qtpy.QtGui import QColor, QFont, QPen
from qtpy.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout,
                            QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                            QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QSizePolicy,
                            QStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QTabWidget,
                            QVBoxLayout, QWidget)

from .. import cli as runner
from .jobs import (FULL, GPU_CHECK, JOIN_ONLY, NOT_A_PLATE, Job, Progress, find_timepoint_dirs,
                   image_files, plate_fields, plate_filters, plate_map_columns)
from .results import (METRICS, Results, format_value, plate_shape, ramp_color, text_color_for,
                      well_position)

SETTINGS = ("at2at1", "gui")
TITLE = "AT2→AT1"
MARKER_COLORMAPS = {"tdtomato": "red", "dapi": "blue", "brightfield": "gray"}
EXTRA_COLORMAPS = ["green", "magenta", "cyan", "yellow"]
LABEL_LAYERS = ("Cells", "Grown bodies", "Nuclei")
QUICK_TEST_FIELDS = 2


def _muted(label: QLabel) -> QLabel:
    """Secondary text: smaller, in the theme's normal ink (palette greys vanish on napari's dark theme)."""
    label.setWordWrap(True)
    font = label.font()
    font.setPointSizeF(font.pointSizeF() * 0.9)
    label.setFont(font)
    return label


def _set_info(label: QLabel, text: str) -> None:
    label.setText(text)
    label.setVisible(bool(text))


def _is_dark(viewer) -> bool:
    try:
        from napari.utils.theme import get_theme
        r, g, b = get_theme(viewer.theme).background.as_rgb_tuple()[:3]
        return (r + g + b) < 384
    except Exception:
        return getattr(viewer, "theme", "dark") != "light"


class PathRow(QWidget):
    """A path box with a Browse button. Remembers where it last browsed to."""
    changed = Signal(str)

    def __init__(self, key: str, kind: str = "dir", file_filter: str = "", placeholder: str = ""):
        super().__init__()
        self.key, self.kind, self.file_filter = key, kind, file_filter
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.editingFinished.connect(lambda: self.changed.emit(self.text()))
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.edit, 1)
        lay.addWidget(browse)

    def text(self) -> str:
        # Explorer's "Copy as path" wraps the path in quotes
        return self.edit.text().strip().strip('"')

    def set_text(self, text: str, emit: bool = True) -> None:
        self.edit.setText(text)
        if emit:
            self.changed.emit(self.text())

    def _browse(self) -> None:
        s = QSettings(*SETTINGS)
        start = self.text() or str(s.value(f"last/{self.key}", "") or "")
        if self.kind == "dir":
            p = QFileDialog.getExistingDirectory(self, "Choose a folder", start)
        else:
            p, _ = QFileDialog.getOpenFileName(self, "Choose a file", start, self.file_filter)
        if p:
            p = str(Path(p))  # native separators
            s.setValue(f"last/{self.key}", str(Path(p).parent) if self.kind == "file" else p)
            self.set_text(p)


# ----------------------------------------------------------------------------------------- run tab

class RunTab(QWidget):
    finished = Signal(str, bool)  # output folder, stopped by the user

    def __init__(self):
        super().__init__()
        self.proc: Optional[QProcess] = None
        self.job: Optional[Job] = None
        self.progress: Optional[Progress] = None
        self.gpu_state = "checking"  # checking | ok | none | unknown
        self._buf, self._log_file, self._stopping = "", None, False

        self.raw = PathRow("raw", placeholder=r"D:\data\<plate>\TimePoint_1")
        self.raw.changed.connect(self._raw_changed)
        self.raw_info = _muted(QLabel())
        self.antibodies = QLineEdit()
        self.antibodies.setPlaceholderText("e.g. FITC=Ki67, Cy5=YAP, Cy7=phalloidin")
        self.antibodies.setToolTip(
            "The antibody on each variable filter for THIS plate. TRITC is always tdTomato and DAPI\n"
            "always DAPI, so leave them out. Filters you don't list keep their filter name\n"
            "(FITC_median, ...) in the tables. Same as FILTER_MARKERS in run_plate.slurm.")
        self.out = PathRow("out", placeholder=r"D:\results\<plate>")
        self.out.changed.connect(self._out_changed)
        self.out_info = _muted(QLabel())
        self.plate_map = PathRow("platemap", kind="file", placeholder="optional",
                                 file_filter="Plate maps (*.csv);;All files (*)")
        self.plate_map.changed.connect(self._plate_map_changed)
        self.plate_map_info = _muted(QLabel())
        self.gate = QLineEdit()
        self.gate.setPlaceholderText("optional, e.g. 834")
        self.gate.setToolTip(
            "tdTomato gate in raw counts (tdTomato_disk, read in a disc at each nucleus).\n"
            "With a gate, nuclei above it are called tdTomato+ and lineage nuclei the cell model\n"
            "missed get a body grown over tdTomato (radius 150 px). Without one, nuclei are only\n"
            "matched to cells. Choose it after a run from joined/nuclei.csv, e.g. the 97th\n"
            "percentile in the tdTomato-KO well, then use 'Re-join only'.")

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.addRow("Raw images", self.raw)
        form.addRow("", self.raw_info)
        form.addRow("Antibodies", self.antibodies)
        form.addRow("Output folder", self.out)
        form.addRow("", self.out_info)
        form.addRow("Plate map", self.plate_map)
        form.addRow("", self.plate_map_info)
        form.addRow("tdTomato gate", self.gate)
        for w in (self.raw_info, self.out_info, self.plate_map_info):
            w.hide()

        self.mode_full = QRadioButton("Segment cells and nuclei, then match them (GPU)")
        self.mode_join = QRadioButton("Re-join only, e.g. with a new tdTomato gate (no GPU, minutes)")
        self.mode_full.setChecked(True)
        self.quick = QCheckBox(f"Quick test: only the first {QUICK_TEST_FIELDS} fields")
        self.quick.setToolTip(
            f"Segments just {QUICK_TEST_FIELDS} fields, so you can check the setup and the outputs in a\n"
            "minute or two. Running again without it, into the same output folder, continues with\n"
            "the rest of the plate.")
        self.mode_join.toggled.connect(lambda on: self.quick.setEnabled(not on))
        what = QGroupBox("What to run")
        wl = QVBoxLayout(what)
        wl.addWidget(self.mode_full)
        wl.addWidget(self.quick)
        wl.addWidget(self.mode_join)

        self.run_btn = QPushButton("Run")
        self.run_btn.setDefault(True)
        self.run_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        buttons = QHBoxLayout()
        buttons.addWidget(self.run_btn, 1)
        buttons.addWidget(self.stop_btn)
        self.gpu_label = _muted(QLabel("Checking GPU..."))

        self.stage_label = QLabel("")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setMaximumHeight(10)
        self.detail_label = _muted(QLabel(""))
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFont(QFont("Consolas" if sys.platform == "win32" else "Menlo", 9))
        self.log.setMinimumHeight(160)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(what)
        lay.addLayout(buttons)
        lay.addWidget(self.gpu_label)
        lay.addWidget(self.stage_label)
        lay.addWidget(self.bar)
        lay.addWidget(self.detail_label)
        lay.addWidget(self.log, 1)
        self._inputs = [self.raw, self.antibodies, self.out, self.plate_map, self.gate,
                        self.mode_full, self.quick, self.mode_join]
        self.check_gpu()

    # --- inputs

    def current_job(self) -> Job:
        return Job(raw_dir=self.raw.text(), out_dir=self.out.text(),
                   filter_markers=self.antibodies.text(), gate=self.gate.text(),
                   plate_map=self.plate_map.text() or None,
                   mode=FULL if self.mode_full.isChecked() else JOIN_ONLY,
                   max_sites=QUICK_TEST_FIELDS if self.quick.isChecked() else None)

    def _raw_changed(self, text: str) -> None:
        _set_info(self.raw_info, "")
        if not text:
            return
        p = Path(text)
        if not p.is_dir():
            _set_info(self.raw_info, "Folder not found.")
            return
        note, files = "", image_files(p)
        if not files:
            tps = find_timepoint_dirs(p)
            if len(tps) == 1:
                p = tps[0]
                self.raw.set_text(str(p), emit=False)
                note, files = "Using the TimePoint folder inside it. ", image_files(p)
            else:
                _set_info(self.raw_info, "No .tif files here." + (
                    f" It holds {len(tps)} TimePoint folders: pick one." if tps else ""))
                return
        fields = plate_fields(files)
        if not fields:
            _set_info(self.raw_info, f"{note}{len(files):,} .tif files, but {NOT_A_PLATE}")
            return
        filters = plate_filters(p)
        variable = [f for f in filters if f.upper() not in ("TRITC", "DAPI") and not f.upper().startswith("TL")]
        n_wells = len({w for w, _ in fields})
        msg = f"{note}{len(files):,} image files: {len(fields)} fields in {n_wells} well{'s' * (n_wells != 1)}."
        if filters:
            msg += f" Filters: {', '.join(filters)}."
            if variable:
                msg += f" Name the antibody on {', '.join(variable)} below."
        _set_info(self.raw_info, msg)

    def _out_changed(self, text: str) -> None:
        """An output folder that holds an earlier run: say so, and fill in that run's settings."""
        _set_info(self.out_info, "")
        if not text:
            return
        out = Path(text)
        meta = runner.read_meta(out)
        if not meta:
            return
        n = len(list((out / "cells" / "sites").glob("*.json"))) if (out / "cells" / "sites").is_dir() else 0
        when = (meta.get("finished") or meta.get("started") or "")[:16].replace("T", " ")
        state = "finished" if meta.get("finished") else "not finished"
        filled = []
        if not self.raw.text() and meta.get("raw_dir"):
            self.raw.set_text(meta["raw_dir"])
            filled.append("raw folder")
        if not self.antibodies.text() and meta.get("filter_markers"):
            self.antibodies.setText(", ".join(f"{k}={v}" for k, v in meta["filter_markers"].items()))
            filled.append("antibodies")
        if not self.gate.text() and meta.get("gate") is not None:
            self.gate.setText(f"{meta['gate']:g}")
            filled.append("gate")
        msg = (f"Holds a run ({state}, {when}): {n} fields segmented. "
               + ("Running again skips the fields already done." if meta.get("finished")
                  else "Run resumes it."))
        if filled:
            msg += f" Filled in its {', '.join(filled)}."
        _set_info(self.out_info, msg)

    def _plate_map_changed(self, text: str) -> None:
        _set_info(self.plate_map_info, "")
        if not text:
            return
        try:
            cols = plate_map_columns(Path(text))
            with open(text, encoding="utf-8-sig") as f:
                n = max(sum(1 for line in f if line.strip()) - 1, 0)
        except (OSError, ValueError) as e:
            _set_info(self.plate_map_info, f"Could not use this plate map: {e}")
            return
        _set_info(self.plate_map_info, f"{n} wells; adds {', '.join(cols) or 'no columns'} to well_summary.csv.")

    # --- GPU check (in a child process, so torch never loads into the viewer)

    def check_gpu(self) -> None:
        # a bound method, not a lambda: PyQt drops the connection if the widget is closed first
        self._gpu_proc = QProcess(self)
        self._gpu_proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._gpu_proc.finished.connect(self._gpu_done)
        self._gpu_proc.start(sys.executable, ["-c", GPU_CHECK])

    def _gpu_done(self, *_) -> None:
        lines = bytes(self._gpu_proc.readAll()).decode("utf-8", errors="replace").strip().splitlines()
        line = next((ln for ln in reversed(lines) if ln.startswith(("GPU:", "NO GPU"))), None)
        if line is None:
            self.gpu_state = "unknown"
            line = "GPU check failed: " + (lines[-1] if lines else "no output")
        else:
            self.gpu_state = "ok" if line.startswith("GPU:") else "none"
        self.gpu_label.setText(line)

    # --- running

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.state() != QProcess.ProcessState.NotRunning

    def start(self) -> None:
        if self.running:
            return
        job = self.current_job()
        problems = job.problems()
        if job.mode == FULL and self.gpu_state == "none":
            problems.append("No GPU found, so Cellpose would run on the CPU (about 20 minutes per "
                            "field). Fix the install first (WORKSTATION_SETUP.md step 7).")
        if problems:
            QMessageBox.warning(self, "Can't start yet", "\n\n".join(problems))
            return
        warnings = job.warnings()
        if warnings and QMessageBox.question(
                self, "Check before running", "\n\n".join(warnings) + "\n\nRun anyway?"
        ) != QMessageBox.StandardButton.Yes:
            return

        out = Path(job.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._log_file = open(out / "at2at1-gui.log", "a", encoding="utf-8")
        cmd = job.command()
        self.log.clear()
        self._line(f"=== {datetime.now():%Y-%m-%d %H:%M}  {subprocess.list2cmdline(cmd)}")

        self.job, self.progress = job, Progress.for_job(job)
        self._buf, self._stopping = "", False
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        self.proc.setProcessEnvironment(env)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._done)
        self.proc.errorOccurred.connect(self._error)
        self._set_running(True)
        self._refresh()
        self.proc.start(cmd[0], cmd[1:])

    def stop(self) -> None:
        if not self.running:
            return
        if QMessageBox.question(
                self, "Stop the run?",
                "Fields that are already segmented are kept. Running again with the same folders "
                "picks up where it stopped.") != QMessageBox.StandardButton.Yes:
            return
        self._stopping = True
        self.proc.kill()

    def _set_running(self, running: bool) -> None:
        for w in self._inputs:
            w.setEnabled(not running)
        self.run_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)

    def _read(self) -> None:
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._buf += text.replace("\r\n", "\n").replace("\r", "\n")
        *lines, self._buf = self._buf.split("\n")
        for line in lines:
            self._line(line)

    def _line(self, line: str) -> None:
        if not line.strip():
            return
        self.log.appendPlainText(line)
        if self._log_file:
            self._log_file.write(line + "\n")
            self._log_file.flush()
        if self.progress and self.progress.update(line):
            self._refresh()

    def _refresh(self) -> None:
        p = self.progress
        self.stage_label.setText(p.stage_label)
        if p.total:
            self.bar.setRange(0, p.total)
            self.bar.setValue(p.done)
        else:
            self.bar.setRange(0, 0)  # busy
        self.detail_label.setText(p.detail)

    def _error(self, err) -> None:
        if err == QProcess.ProcessError.FailedToStart:
            self._line(f"Could not start {sys.executable}: {self.proc.errorString()}")
            self._finish(f"Could not start the pipeline: {self.proc.errorString()}")

    def _done(self, code: int, status) -> None:
        if self._buf:
            self._line(self._buf)
            self._buf = ""
        failed = len(self.progress.failed_fields) if self.progress else 0
        if self._stopping:
            msg = "Stopped. Run again with the same folders to pick up where it left off."
        elif status == QProcess.ExitStatus.CrashExit:
            msg = "The pipeline crashed: see the log below."
        elif code == 0:
            msg = "Finished."
        elif failed:
            msg = (f"Finished, but {failed} field(s) failed in Cellpose (FAILED lines in the log). "
                   "Run again to retry them.")
        else:
            msg = f"Stopped with an error (exit code {code}): see the end of the log below."
        self._finish(msg)

    def _finish(self, msg: str) -> None:
        self._line(f"=== {datetime.now():%Y-%m-%d %H:%M}  {msg}")
        if self._log_file:
            self._log_file.close()
            self._log_file = None
        self.stage_label.setText(msg)
        self.bar.setRange(0, 1)
        self.bar.setValue(0 if self._stopping else 1)
        self.detail_label.setText("")
        self._set_running(False)
        self.finished.emit(self.job.out_dir, self._stopping)


# ------------------------------------------------------------------------------------- results tab

class _CellDelegate(QStyledItemDelegate):
    """Paints a plate cell: its color with a 1 px inset (so cells are separated by the surface),
    the value in contrasting ink, and a 2 px ring on the selected well."""

    def paint(self, painter, option, index):
        bg, fg = index.data(Qt.ItemDataRole.BackgroundRole), index.data(Qt.ItemDataRole.ForegroundRole)
        text = index.data(Qt.ItemDataRole.DisplayRole)
        r: QRect = option.rect.adjusted(1, 1, -1, -1)
        painter.save()
        if bg is not None:
            painter.fillRect(r, bg)
        if text:
            painter.setPen(fg.color() if fg is not None else QColor("#ffffff"))
            painter.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
        if option.state & QStyle.StateFlag.State_Selected and bg is not None:
            ring = QColor(text_color_for(bg.color().name()))
            painter.setPen(QPen(ring, 2))
            painter.drawRect(r.adjusted(1, 1, -1, -1))
        painter.restore()


class PlateGrid(QTableWidget):
    well_selected = Signal(str)

    def __init__(self):
        super().__init__(8, 12)
        self.setItemDelegate(_CellDelegate(self))
        self.setShowGrid(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QTableWidget.Shape.NoFrame)
        for h in (self.horizontalHeader(), self.verticalHeader()):
            h.setHighlightSections(False)
        # columns share the dock's width; rows have a fixed height
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.horizontalHeader().setMinimumSectionSize(14)
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.currentCellChanged.connect(self._current_changed)
        self._wells = {}

    def _current_changed(self, row, col, *_):
        well = self._wells.get((row, col))
        if well:
            self.well_selected.emit(well)

    def fill(self, wells, values, metric, tooltips, dark: bool):
        """wells: imaged wells; values: {well: value or nan}; tooltips: {well: text}."""
        rows, cols = plate_shape(wells)
        small = cols > 12
        self.blockSignals(True)
        self.clear()
        self.setRowCount(rows)
        self.setColumnCount(cols)
        self.setVerticalHeaderLabels([chr(65 + r) for r in range(rows)])
        self.setHorizontalHeaderLabels([str(c + 1) for c in range(cols)])
        self.verticalHeader().setDefaultSectionSize(16 if small else 26)
        vals = np.array([v for v in values.values() if np.isfinite(v)], float)
        lo, hi = (vals.min(), vals.max()) if vals.size else (0.0, 1.0)
        missing = QColor("#4a4b52" if dark else "#d6d3d1")
        self._wells = {}
        for well in wells:
            pos = well_position(well)
            if pos is None or pos[0] >= rows or pos[1] >= cols:
                continue
            v = values.get(well, np.nan)
            item = QTableWidgetItem("" if small else (format_value(metric, v) or "-"))
            if np.isfinite(v):
                c = ramp_color((v - lo) / (hi - lo) if hi > lo else 0.5, dark)
                item.setBackground(QColor(c))
                item.setForeground(QColor(text_color_for(c)))
            else:
                item.setBackground(missing)
                item.setForeground(QColor(text_color_for(missing.name())))
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            item.setToolTip(tooltips.get(well, well))
            self.setItem(pos[0], pos[1], item)
            self._wells[pos] = well
        for r in range(rows):  # wells that were not imaged: empty, not selectable
            for c in range(cols):
                if (r, c) not in self._wells:
                    it = QTableWidgetItem()
                    it.setFlags(Qt.ItemFlag.NoItemFlags)
                    self.setItem(r, c, it)
        self.setFixedHeight(self.horizontalHeader().height() + rows * self.verticalHeader().defaultSectionSize() + 2)
        self.blockSignals(False)
        return lo, hi

    def select(self, well: str) -> None:
        pos = well_position(well)
        if pos and pos in self._wells:
            self.setCurrentCell(*pos)


class ResultsTab(QWidget):
    def __init__(self, viewer, raw_hint=lambda: None):
        super().__init__()
        self.viewer, self.raw_hint = viewer, raw_hint
        self.results: Optional[Results] = None
        self.well: Optional[str] = None
        self._owned = set()       # layer names this widget manages
        self._viewed = False

        self.folder = _muted(QLabel("No results open."))
        open_btn = QPushButton("Open results folder...")
        open_btn.clicked.connect(self._browse)
        self.metric = QComboBox()
        self.metric.currentIndexChanged.connect(self._redraw)
        self.grid = PlateGrid()
        self.grid.well_selected.connect(self._well_selected)
        self.legend_bar = QLabel()
        self.legend_bar.setFixedHeight(10)
        self.legend_lo, self.legend_hi = _muted(QLabel()), _muted(QLabel())
        self.legend_hi.setAlignment(Qt.AlignmentFlag.AlignRight)
        legend = QHBoxLayout()
        legend.addWidget(self.legend_lo)
        legend.addWidget(self.legend_bar, 1)
        legend.addWidget(self.legend_hi)

        self.site = QComboBox()
        self.site.currentIndexChanged.connect(self._site_changed)
        self.keep_contrast = QCheckBox("Keep contrast when changing field")
        self.keep_contrast.setToolTip("Off: each field is auto-scaled. On: the contrast you set "
                                      "stays, so wells can be compared by eye.")
        site_row = QHBoxLayout()
        site_row.addWidget(QLabel("Site"))
        site_row.addWidget(self.site)
        site_row.addStretch(1)
        site_row.addWidget(self.keep_contrast)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.note = _muted(QLabel())

        lay = QVBoxLayout(self)
        lay.addWidget(open_btn)
        lay.addWidget(self.folder)
        mr = QHBoxLayout()
        mr.addWidget(QLabel("Color wells by"))
        mr.addWidget(self.metric, 1)
        lay.addLayout(mr)
        lay.addWidget(self.grid)
        lay.addLayout(legend)
        lay.addWidget(_muted(QLabel("Click a well (or use the arrow keys) to show it. "
                                    "Hover a well for its numbers.")))
        lay.addLayout(site_row)
        lay.addWidget(self.info)
        lay.addWidget(self.note)
        lay.addStretch(1)
        try:
            viewer.events.theme.connect(lambda e: self._redraw())
        except AttributeError:
            pass

    # --- opening

    def _browse(self) -> None:
        s = QSettings(*SETTINGS)
        p = QFileDialog.getExistingDirectory(self, "Open an AT2->AT1 output folder",
                                             str(s.value("last/out", "") or ""))
        if p:
            s.setValue("last/out", str(Path(p)))
            try:
                self.open(p)
            except ValueError as e:
                QMessageBox.warning(self, "Not a results folder", str(e))

    def open(self, folder) -> None:
        self.results = Results(folder, raw_dir=self.raw_hint() or None)
        self.folder.setText(str(Path(folder)))
        self.metric.blockSignals(True)
        self.metric.clear()
        for m in self.results.metrics():
            self.metric.addItem(METRICS[m], m)
        self.metric.blockSignals(False)
        notes = []
        if not self.results.raw_dir:
            notes.append("Raw images not found, so only the masks are shown. Set the raw folder on "
                         "the Run tab and reopen to see the images.")
        if self.results.joined_dir is not None and self.results.gate is None:
            notes.append("No tdTomato gate yet: add one on the Run tab and use 'Re-join only' to "
                         "call tdTomato+ nuclei and grow missed lineage cells.")
        self.note.setText("\n".join(notes))
        self._redraw()
        fields = self.results.fields()
        if fields:
            self.grid.select(self.well if self.well in {w for w, _ in fields} else fields[0][0])

    # --- plate view

    def _redraw(self) -> None:
        if self.results is None:
            return
        wt = self.results.well_table()
        metric = self.metric.currentData()
        wells = sorted({w for w, _ in self.results.fields()})
        values = {w: float(wt.at[w, metric]) if metric in wt and w in wt.index else np.nan for w in wells}
        tips = {}
        for w in wells:
            lines = [w + (f"  {wt.at[w, 'condition']}" if "condition" in wt and wt.at[w, "condition"] else "")]
            lines += [f"{METRICS[m]}: {format_value(m, wt.at[w, m]) or 'n/a'}"
                      for m in METRICS if m in wt and w in wt.index]
            lines.append(f"{len(self.results.sites(w))} site(s)")
            tips[w] = "\n".join(lines)
        dark = _is_dark(self.viewer)
        lo, hi = self.grid.fill(wells, values, metric, tips, dark)
        if metric:
            stops = ", ".join(f"stop:{t} {ramp_color(t, dark)}" for t in (0, 0.25, 0.5, 0.75, 1))
            self.legend_bar.setStyleSheet(f"border-radius: 2px; background: qlineargradient("
                                          f"x1:0, y1:0, x2:1, y2:0, {stops});")
            self.legend_lo.setText(format_value(metric, lo))
            self.legend_hi.setText(format_value(metric, hi))
        if self.well:
            self.grid.select(self.well)

    def _well_selected(self, well: str) -> None:
        self.well = well
        keep = self.site.currentData()
        self.site.blockSignals(True)
        self.site.clear()
        for s in self.results.sites(well):
            self.site.addItem(str(s), s)
        i = self.site.findData(keep)
        self.site.setCurrentIndex(i if i >= 0 else 0)
        self.site.blockSignals(False)
        self._site_changed()

    def _site_changed(self, *_):
        site = self.site.currentData()
        if self.results is not None and self.well and site is not None:
            self.show_field(self.well, int(site))

    # --- layers

    def show_field(self, well: str, site: int) -> None:
        r = self.results
        files = r.field_files(well, site)
        wt = r.well_table()
        cond = str(wt.at[well, "condition"]) if "condition" in wt and well in wt.index else ""
        wanted = []
        order = {"tdtomato": 0, "dapi": 1, "brightfield": 9}
        raw = sorted(files.raw.items(), key=lambda kv: (order.get(kv[0].lower(), 2), kv[0].lower()))
        extra = iter(EXTRA_COLORMAPS)
        for m, p in raw:
            a = np.asarray(tifffile.imread(str(p)))
            cmap = MARKER_COLORMAPS.get(m.lower()) or next(extra, "gray")
            bf = m.lower() == "brightfield"
            self._image(f"raw {m}", a, cmap, "translucent" if bf else "additive",
                        visible=m.lower() in ("tdtomato", "dapi"), limits=_auto_limits(a))
            wanted.append(f"raw {m}")
        cells = _read_mask(files.cells_mask)
        if cells is not None:
            self._labels("Cells", cells, visible=True)
            wanted.append("Cells")
        grown = _read_mask(files.grown_mask)
        if grown is not None and cells is not None and grown.shape == cells.shape:
            grown = np.where(cells == 0, grown, 0)      # masks_grown/ holds the model cells too
        if grown is not None and grown.any():           # empty when no orphan passed the gate
            self._labels("Grown bodies", grown, visible=True)
            wanted.append("Grown bodies")
        nuclei = _read_mask(files.nuclei_mask)
        if nuclei is not None:
            self._labels("Nuclei", nuclei, visible=True)
            wanted.append("Nuclei")
        for name in sorted(self._owned - set(wanted)):
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)
            self._owned.discard(name)
        if wanted and not self._viewed:
            self.viewer.reset_view()
            self._viewed = True
        title = f"{well} s{site}" + (f"  {cond}" if cond else "")
        self.viewer.title = f"{TITLE}: {title}"
        overlay = _text_overlay(self.viewer)
        if overlay is not None:
            overlay.text, overlay.visible = title, True
        self.info.setText(_describe(title, r.field_stats(well, site)))
        if r.raw_error:
            self.note.setText(f"Could not read the raw channels ({r.raw_error}).")

    def _image(self, name, data, cmap, blending, visible, limits):
        layers = self.viewer.layers
        if name in layers:
            layer = layers[name]
            layer.data = data
            if not self.keep_contrast.isChecked():
                layer.reset_contrast_limits_range()
                layer.contrast_limits = limits
        else:
            self.viewer.add_image(data, name=name, colormap=cmap, blending=blending,
                                  visible=visible, contrast_limits=limits)
            masks = [layers.index(n) for n in LABEL_LAYERS if n in layers]
            if masks:  # an image added after the masks goes under them
                layers.move(len(layers) - 1, min(masks))
        self._owned.add(name)

    def _labels(self, name, data, visible):
        data = np.asarray(data)
        if name in self.viewer.layers:
            self.viewer.layers[name].data = data
        else:
            layer = self.viewer.add_labels(data, name=name, visible=visible, opacity=0.8)
            layer.contour = 1
        self._owned.add(name)


def _read_mask(p: Optional[Path]):
    """A 16-bit label PNG as written by the pipeline (pixel value = cell / nucleus id)."""
    if p is None:
        return None
    a = imread(p)
    return None if a is None else a.astype(np.int32)


def _text_overlay(viewer):
    """The canvas text overlay: viewer.canvas.overlays['text'] on napari 0.9+, viewer.text_overlay before."""
    try:
        return viewer.canvas.overlays["text"]
    except (AttributeError, KeyError, TypeError):
        return getattr(viewer, "text_overlay", None)


def _auto_limits(a: np.ndarray):
    lo, hi = np.percentile(a[::4, ::4], (0.5, 99.8))
    return float(lo), float(hi if hi > lo else lo + 1)


def _describe(title: str, st: dict) -> str:
    parts = [f"<b>{title}</b>"]
    if "n_cells" in st:
        qc = "" if st.get("qc_status") == "ok" else f", QC: {st['qc_status']}"
        parts.append(f"Cells: {int(st['n_cells']):,} ({st['coverage_percent']:.1f}% of the field{qc})")
    if "n_nuclei" in st:
        s = f"Nuclei: {int(st['n_nuclei']):,}"
        if "n_nuclei_joined" in st:   # the join drops DAPI fragments under 100 px first
            s += (f" ({int(st['n_nuclei_joined']):,} after dropping fragments under 100 px; "
                  f"{int(st['nuclei_without_cell']):,} of those have no cell mask)")
        parts.append(s)
    if "n_tdt_pos" in st:
        of = f" of {int(st['n_nuclei_joined']):,}" if "n_nuclei_joined" in st else ""
        parts.append(f"tdTomato+ nuclei: {st['n_tdt_pos']:,}{of} (gate {st['gate']:g})")
    return "<br>".join(parts)


# ---------------------------------------------------------------------------------------- the dock

class AT2AT1Widget(QWidget):
    """The dock widget: a Run tab and a Results tab. Also the napari plugin's widget."""

    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.run_tab = RunTab()
        self.results_tab = ResultsTab(napari_viewer, raw_hint=self.run_tab.raw.text)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.run_tab, "Run")
        self.tabs.addTab(self.results_tab, "Results")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.tabs)
        self.setMinimumWidth(480)
        self.run_tab.finished.connect(self._run_finished)

    def open_results(self, folder) -> None:
        self.results_tab.open(folder)
        self.tabs.setCurrentWidget(self.results_tab)

    def _run_finished(self, out: str, stopped: bool) -> None:
        if stopped:
            return
        try:
            self.open_results(out)
        except ValueError:
            pass  # failed before writing anything; the log says why
