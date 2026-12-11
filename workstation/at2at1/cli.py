"""at2at1: run an AT2->AT1 plate on a GPU workstation in one command.

    at2at1 run RAW_DIR OUT_DIR [--filter-markers FITC=Ki67,Cy5=YAP] [--gate N] [--plate-map MAP.csv]
    at2at1 join OUT_DIR --gate N       # redo only the nucleus join (CPU, minutes), e.g. with a gate
    at2at1 check-model                 # is the production model file the right one (SHA256)?
    at2at1 validate TEST_DIR           # score the model on the labeled test frames (expect AP@0.5 0.78)
    at2at1 gui [OUT_DIR]               # napari GUI: run plates, browse results

`run` does what cluster/run_plate.slurm does on a SLURM cluster, then the join, all into OUT_DIR:
  1. cells/   whole cells: the fine-tuned Cellpose-SAM model on raw 16-bit [tdTomato, DAPI]
  2. nuclei/  nuclei: base Cellpose-SAM on raw 16-bit DAPI
  3. joined/  each nucleus matched to its cell, tdTomato read in a disc at the nucleus
              (scripts/join_nuclei_cells.py). With --gate, nuclei above it are called tdTomato+
              and lineage nuclei the cell model missed get a body grown over tdTomato.
Re-running the same command resumes: fields that are already segmented are skipped.

This is a thin layer over the pipeline repo, which it finds through the installed organoid_pipeline
package: it runs that repo's scripts/ with its production configs (configs/at2_at1_multichannel.yaml,
configs/at2_at1_dapi_nuclei.yaml) and model (models/cpsam_at2at1_tdt_dapi_20260902).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    import organoid_pipeline
except ImportError as e:  # pragma: no cover - install order problem, explained for the user
    raise SystemExit(f"at2at1 needs the segmentation pipeline installed ({e}). From the repo folder: "
                     "pip install -e .") from None

IMAGING = Path(organoid_pipeline.__file__).resolve().parent.parent   # the pipeline repo
MODEL = IMAGING / "models" / "cpsam_at2at1_tdt_dapi_20260902"
MODEL_SHA256 = "776975a14caf275c8e2dda2d5ac4beb078cbc20fbc6578254f91094154f51d46"  # models/CHECKPOINTS.md
CELL_CONFIG = IMAGING / "configs" / "at2_at1_multichannel.yaml"
NUC_CONFIG = IMAGING / "configs" / "at2_at1_dapi_nuclei.yaml"
DEFAULT_TEST_DIR = IMAGING / "validation" / "test"

# Held-out score of MODEL on the 5 labeled test frames (--filter-gt, segmenter defaults), from
# models/CHECKPOINTS.md. The cluster GPU and a laptop agreed within one cell per frame; another GPU
# should too.
EXPECTED_AP50 = 0.784
AP50_TOLERANCE = 0.02

GROW_RADIUS = 150   # px; the radius the lineage-size analysis settled on
META = "run.json"


def _script(name: str):
    """Load the pipeline repo's scripts/<name>.py as a module (they are scripts, not a package)."""
    spec = importlib.util.spec_from_file_location(f"_at2at1_{name}", IMAGING / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def gpu_name() -> Optional[str]:
    """The device Cellpose will use, or None if PyTorch sees no GPU."""
    import torch
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "Apple (MPS)"
    return None


def _free_gpu() -> None:
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for pkg in ("cellpose", "torch"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    try:
        out["imaging_commit"] = subprocess.run(
            ["git", "-C", str(IMAGING), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
            timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        out["imaging_commit"] = None
    return out


def read_meta(out: Path) -> dict:
    try:
        return json.loads((Path(out) / META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_meta(out: Path, meta: dict) -> None:
    (Path(out) / META).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def parse_filter_markers(text: Optional[str]) -> dict:
    """'FITC=Ki67, Cy5=YAP' (commas, semicolons or new lines) -> {'FITC': 'Ki67', 'Cy5': 'YAP'}."""
    out = {}
    for part in (text or "").replace(";", ",").replace("\n", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"{part!r}: write each one as FILTER=ANTIBODY, e.g. FITC=Ki67")
        k, v = (x.strip() for x in part.split("=", 1))
        if not k or not v:
            raise ValueError(f"{part!r}: write each one as FILTER=ANTIBODY, e.g. FITC=Ki67")
        from organoid_pipeline.channels import _norm_filter
        if _norm_filter(k) in ("TRITC", "DAPI", "TL"):
            raise ValueError(f"{k} is fixed (TRITC is tdTomato, DAPI is DAPI, TL is brightfield): "
                             "list only the other filters")
        out[k] = v
    return out


def format_filter_markers(fm: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in fm.items())


def scan_plate(raw: Path):
    """(fields, problem): {(well, site): {marker: path}} for a raw plate folder, and None if the
    pipeline can segment it, else what is wrong in plain words. Reads each file's filter metadata."""
    from organoid_pipeline.channels import group_sites, is_appledouble, is_thumbnail, site_key
    tifs = [p for p in raw.iterdir() if p.suffix.lower() in (".tif", ".tiff")
            and not is_appledouble(p) and not is_thumbnail(p)]
    if not tifs:
        return {}, f"no .tif files in {raw}. Point at the plate's TimePoint_1 folder that holds them."
    if not any(site_key(p) for p in tifs):
        return {}, (f"{raw} has {len(tifs)} .tif files, but none is named like a raw MetaXpress image "
                    "(<plate>_C04_s1_w1<ID>.tif: one file per channel per field). Point at the plate's "
                    "TimePoint_1 folder. The labeled validation images are 2-channel stacks for "
                    "`at2at1 validate`, not a plate.")
    fields = group_sites(raw)
    if not fields:
        return {}, (f"the .tif files in {raw} are named like MetaXpress images, but none has its filter "
                    "(TRITC, DAPI, ...) in its metadata, so the channels can't be told apart. Use the "
                    "files as MetaXpress exported them.")
    if not any({"tdTomato", "DAPI"} <= set(m) for m in fields.values()):
        found = sorted({m for f in fields.values() for m in f})
        return fields, (f"found {len(fields)} fields in {raw}, but none has both TRITC (tdTomato) and "
                        f"DAPI, which the cell model needs. Channels found: {', '.join(found)}.")
    return fields, None


def _clear_join(joined: Path) -> None:
    """The join's outputs are fully derived: clear them so a re-join never mixes in stale files
    (e.g. grown bodies from an earlier gate)."""
    for name in ("nuclei.csv", "cell_metrics_joined.csv", "site_summary.csv"):
        (joined / name).unlink(missing_ok=True)
    for d in ("masks_grown", "overlays"):
        if (joined / d).is_dir():
            shutil.rmtree(joined / d)


def _join(out: Path, raw: Path, gate: Optional[float], wells=None) -> int:
    joined = out / "joined"
    joined.mkdir(parents=True, exist_ok=True)
    _clear_join(joined)
    argv = ["--cells", str(out / "cells"), "--nuclei", str(out / "nuclei"), "--raw", str(raw),
            "-o", str(joined), "--overlays"]
    if wells:
        argv += ["--wells", ",".join(sorted(wells))]
    if gate is not None:
        argv += ["--gate", str(gate), "--grow-orphans", "--grow-radius", str(GROW_RADIUS)]
    return _script("join_nuclei_cells").main(argv) or 0


def _gate_hint(out: Path) -> str:
    return ("No tdTomato gate given, so nuclei were matched to cells but not called tdTomato+/-, "
            "and no bodies were grown. Choose the gate from joined/nuclei.csv (e.g. the 97th "
            "percentile of tdTomato_disk in the tdTomato-KO well), then run:\n"
            f"  at2at1 join \"{out}\" --gate <value>")


def _failed_sites(out: Path) -> int:
    n = 0
    for run in ("cells", "nuclei"):
        p = out / run / "summary.csv"
        if p.exists():
            import csv
            with open(p, newline="") as f:
                n += sum(r.get("status") == "failed" for r in csv.DictReader(f))
    return n


def cmd_run(a) -> int:
    raw, out = Path(a.raw_dir), Path(a.out_dir)
    if not raw.is_dir():
        sys.exit(f"error: raw folder not found: {raw}")
    fields, problem = scan_plate(raw)
    if problem:
        sys.exit(f"error: {problem}")
    wells = sorted({w for w, _ in fields})
    channels = sorted({m for f in fields.values() for m in f})
    print(f"Plate: {len(fields)} fields in {len(wells)} wells ({wells[0]}-{wells[-1]}); "
          f"channels: {', '.join(channels)}", flush=True)
    try:
        filter_markers = parse_filter_markers(a.filter_markers)
    except ValueError as e:
        sys.exit(f"error: --filter-markers: {e}")
    if a.plate_map and not Path(a.plate_map).is_file():
        sys.exit(f"error: plate map not found: {a.plate_map}")
    model = Path(a.model) if a.model else MODEL
    if not model.is_file():
        sys.exit(f"error: model not found: {model}\n"
                 "Copy the production model there (WORKSTATION_SETUP.md step 8), or pass --model.")
    gpu = gpu_name()
    if gpu is None and not a.allow_cpu:
        sys.exit("error: PyTorch sees no GPU, so Cellpose would run on the CPU (about 20 minutes per "
                 "field). Fix the install (WORKSTATION_SETUP.md step 7), or pass --allow-cpu.")
    print(f"GPU: {gpu or 'none, running on the CPU'}", flush=True)
    print("Checking the model file...", flush=True)
    digest = sha256(model)
    if model.resolve() == MODEL.resolve() and digest != MODEL_SHA256:
        sys.exit(f"error: {model.name} is not the file recorded in models/CHECKPOINTS.md "
                 "(SHA256 differs): the copy is damaged or incomplete. Copy it again.")

    out.mkdir(parents=True, exist_ok=True)
    prev = read_meta(out)
    meta = {"raw_dir": str(raw.resolve()), "filter_markers": filter_markers, "gate": a.gate,
            "plate_map": str(Path(a.plate_map).resolve()) if a.plate_map else None,
            "model": str(model.resolve()), "model_sha256": digest,
            "cell_config": str(CELL_CONFIG), "nuclear_config": str(NUC_CONFIG),
            "created": prev.get("created") or datetime.now().isoformat(timespec="seconds"),
            "started": datetime.now().isoformat(timespec="seconds"), "gpu": gpu, **_versions()}
    write_meta(out, meta)

    common = ["--resume"]
    if filter_markers:
        common += ["--filter-markers", format_filter_markers(filter_markers)]
    if a.plate_map:
        common += ["--plate-map", str(a.plate_map)]
    if a.max_sites:
        common += ["--max-sites", str(a.max_sites)]
    seg = _script("segment_raw_multichannel")

    print("== 1/3 cells", flush=True)
    seg.main([str(raw), "--config", str(CELL_CONFIG), "--model", str(model),
              "--markers", "tdTomato,DAPI", "-o", str(out / "cells"), *common])
    _free_gpu()
    print("== 2/3 nuclei", flush=True)
    seg.main([str(raw), "--config", str(NUC_CONFIG), "--model", "cpsam",
              "--markers", "DAPI", "-o", str(out / "nuclei"), *common])
    _free_gpu()
    print("== 3/3 join", flush=True)
    # a quick test segments only the first fields: join just their wells, not the whole plate
    _join(out, raw, a.gate, wells={w for w, _ in sorted(fields)[:a.max_sites]} if a.max_sites else None)

    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    write_meta(out, meta)
    print(f"\nResults in {out}:\n"
          f"  cells/cell_metrics.csv, cells/well_summary.csv   one row per cell / per well\n"
          f"  nuclei/                                          the nuclear segmentation\n"
          f"  joined/nuclei.csv, joined/cell_metrics_joined.csv   one row per nucleus / per cell")
    if a.gate is None:
        print("\n" + _gate_hint(out))
    failed = _failed_sites(out)
    if failed:
        print(f"\n{failed} field(s) FAILED in Cellpose: see the FAILED lines above. "
              "Re-running the same command retries them.")
        return 1
    return 0


def cmd_join(a) -> int:
    out = Path(a.out_dir)
    meta = read_meta(out)
    raw = Path(a.raw) if a.raw else Path(meta["raw_dir"]) if meta.get("raw_dir") else None
    if raw is None or not raw.is_dir():
        sys.exit(f"error: raw folder not found ({raw}); pass --raw (the join reads tdTomato from it)")
    for run in ("cells", "nuclei"):
        if not (out / run / "masks").is_dir():
            sys.exit(f"error: no {run}/masks in {out}: run `at2at1 run` first")
    print("== 1/1 join", flush=True)
    _join(out, raw, a.gate)
    if meta:
        meta.update(gate=a.gate, joined=datetime.now().isoformat(timespec="seconds"))
        write_meta(out, meta)
    if a.gate is None:
        print("\n" + _gate_hint(out))
    return 0


def check_model(path: Path = MODEL) -> Optional[str]:
    """None if the file is the production model, else what is wrong with it."""
    if not path.is_file():
        return (f"{path} not found. Copy the model file {MODEL.name} there: "
                "WORKSTATION_SETUP.md step 8.")
    digest = sha256(path)
    if digest != MODEL_SHA256:
        return (f"{path.name} has SHA256 {digest[:12]}..., expected {MODEL_SHA256[:12]}... "
                "(models/CHECKPOINTS.md). The copy is damaged or incomplete: copy it again.")
    return None


def cmd_check_model(a) -> int:
    path = Path(a.model) if a.model else MODEL
    problem = check_model(path)
    if problem:
        print(f"PROBLEM: {problem}")
        return 1
    print(f"OK: {path} is the production model ({MODEL_SHA256[:12]}..., models/CHECKPOINTS.md).")
    return 0


def cmd_validate(a) -> int:
    import logging

    from organoid_pipeline.config import SegmentationConfig
    from organoid_pipeline.evaluate import evaluate_config

    test_dir = Path(a.test_dir) if a.test_dir else DEFAULT_TEST_DIR
    if not test_dir.is_dir():
        sys.exit(f"error: test folder not found: {test_dir}\n"
                 "Copy the labeled test frames into validation/test (WORKSTATION_SETUP.md step 8).")
    problem = check_model(MODEL)
    if problem:
        sys.exit(f"error: {problem}")
    gpu = gpu_name()
    if gpu is None and not a.allow_cpu:
        sys.exit("error: PyTorch sees no GPU (WORKSTATION_SETUP.md step 7), or pass --allow-cpu.")
    print(f"GPU: {gpu or 'none, running on the CPU'}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # exactly the scoring recorded in models/CHECKPOINTS.md: segmenter defaults, channels 0,1, --filter-gt
    cfg = SegmentationConfig()
    cfg.model_type, cfg.gpu, cfg.segment_channels = str(MODEL), True, [0, 1]
    _, agg = evaluate_config(test_dir, cfg, out_dir=Path(a.output) if a.output else None,
                             thresholds=(0.5, 0.75, 0.9), filter_gt_min_area=True,
                             save_predictions=bool(a.output), label=MODEL.name)
    if not agg:
        sys.exit(f"error: no image + _seg.npy pairs in {test_dir}")
    ap = agg["mean_ap@0.5"]
    print(f"\n{agg['n_frames']} frames: AP@0.5 {ap:.3f}, recall {agg['mean_recall@0.5']:.3f}, "
          f"precision {agg['mean_precision@0.5']:.3f}")
    print(f"Expected AP@0.5 {EXPECTED_AP50:.3f} (cluster and laptop, models/CHECKPOINTS.md).")
    if abs(ap - EXPECTED_AP50) <= AP50_TOLERANCE:
        print("PASS: this machine segments like the cluster.")
        return 0
    print(f"FAIL: more than {AP50_TOLERANCE} away. Check the model (at2at1 check-model), the test "
          "frames, and that the GPU build of PyTorch is installed before running plates.")
    return 1


def cmd_gui(a) -> int:
    from .gui import main as gui
    return gui(a.results)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="at2at1", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="segment cells and nuclei on one plate, then join them")
    r.add_argument("raw_dir", help="raw TimePoint_1 folder (one .tif per channel per field)")
    r.add_argument("out_dir")
    r.add_argument("--filter-markers", default=None,
                   help="antibody on each variable filter FOR THIS PLATE, e.g. 'FITC=Ki67,Cy5=YAP,Cy7=phalloidin' "
                        "(TRITC=tdTomato and DAPI are fixed). Names the intensity columns.")
    r.add_argument("--gate", type=float, default=None,
                   help="tdTomato gate (raw counts, tdTomato_disk): call nuclei above it tdTomato+ and grow "
                        "bodies for lineage nuclei the cell model missed")
    r.add_argument("--plate-map", default=None, help="CSV with a 'well' column; other columns join well_summary.csv")
    r.add_argument("--model", default=None, help=f"whole-cell model (default models/{MODEL.name})")
    r.add_argument("--allow-cpu", action="store_true", help="run even if PyTorch sees no GPU (very slow)")
    r.add_argument("--max-sites", type=int, default=None,
                   help="only the first N fields: a quick test. Running again without it continues the plate.")
    r.set_defaults(func=cmd_run)

    j = sub.add_parser("join", help="redo only the nucleus join of a finished run (no GPU)")
    j.add_argument("out_dir")
    j.add_argument("--gate", type=float, default=None, help="tdTomato gate, as for run")
    j.add_argument("--raw", default=None, help="raw folder, if it moved since the run")
    j.set_defaults(func=cmd_join)

    c = sub.add_parser("check-model", help="check the production model file against its SHA256")
    c.add_argument("--model", default=None, help=f"file to check (default models/{MODEL.name})")
    c.set_defaults(func=cmd_check_model)

    v = sub.add_parser("validate", help="score the model on the labeled test frames")
    v.add_argument("test_dir", nargs="?", default=None, help="folder of <frame>.tif + <frame>_seg.npy")
    v.add_argument("-o", "--output", default=None, help="also save the predicted masks and a per-frame CSV here")
    v.add_argument("--allow-cpu", action="store_true")
    v.set_defaults(func=cmd_validate)

    g = sub.add_parser("gui", help="open the napari GUI")
    g.add_argument("results", nargs="?", default=None, help="an output folder to open")
    g.set_defaults(func=cmd_gui)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
