#!/usr/bin/env python3
"""
Render viewable, cell-by-cell images from saved instance masks.

Every segmentation run writes ``masks/<site>_instances.png``: a 16-bit PNG where each cell
is one integer id (the same ``cell_id`` as in cell_metrics.csv). Image viewers show it as
almost black, and the binary ``_mask.png`` merges touching cells into one blob — so it is
hard to tell which mask is which cell. This script draws each cell in its own colour with an
outline between neighbours, and can stamp the cell id on each cell.

Usage:
  # one run: every *_instances.png in masks/ -> <run>/outlines/<site>_cells.png
  python scripts/outline_masks.py results/run1/masks

  # with cell ids written on the cells (to match cell_metrics.csv rows)
  python scripts/outline_masks.py results/run1/masks --ids

  # outlines on the raw image instead of a colour fill (needs the raw TimePoint dir)
  python scripts/outline_masks.py results/run1/masks --raw <TimePoint_1 dir> --markers tdTomato,DAPI

  # hide objects under 400 px (small round DAPI-only objects) and draw on the raw image
  python scripts/outline_masks.py <run>/masks --raw <TimePoint_1 dir> --min-area 400 -o <run>/outlines_min400

  # a single file
  python scripts/outline_masks.py results/run1/masks/C04_s14_instances.png -o out/
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


MASK_SUFFIXES = ("_instances.png", "_masks.tif", "_masks.tiff")


def load_instances(path: Path) -> np.ndarray:
    # cv2 cannot read 16-bit label TIFFs reliably; tifffile can, and cellpose writes those
    if path.suffix.lower() in (".tif", ".tiff"):
        lab = np.asarray(tifffile.imread(str(path)))
    else:
        lab = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if lab is None:
        raise FileNotFoundError(path)
    if lab.ndim == 3:
        lab = lab[:, :, 0]
    return lab.astype(np.int32)


def drop_small(lab: np.ndarray, min_area: int) -> np.ndarray:
    """Remove objects with area < min_area (ids are kept so they still match cell_metrics.csv)."""
    if min_area <= 0:
        return lab
    areas = np.bincount(lab.ravel(), minlength=int(lab.max()) + 1)
    keep = areas >= min_area
    keep[0] = False
    return np.where(keep[lab], lab, 0)


def colour_fill(lab: np.ndarray, seed: int = 0) -> np.ndarray:
    """Each cell a distinct random colour (shuffled so neighbours differ), background black."""
    rng = np.random.default_rng(seed)
    palette = rng.integers(60, 256, size=(int(lab.max()) + 1, 3), dtype=np.uint8)
    palette[0] = 0
    return palette[lab]


def raw_background(raw_dir: Path, stem: str, markers) -> np.ndarray:
    """Load the raw channels for this site and render them as an RGB base (percentile-stretched)."""
    from organoid_pipeline import channels as ch
    well, site = stem.split("_s")
    groups = ch.group_sites(raw_dir)
    key = (well.upper(), int(site))
    if key not in groups:
        raise KeyError(f"{stem}: not found in {raw_dir}")
    stack, _ = ch.load_site_stack(groups[key], markers)          # (H, W, C) uint16
    rgb = np.zeros((*stack.shape[:2], 3), np.float32)
    # first marker -> red, second -> blue, third -> green (tdTomato red, DAPI blue by default)
    slots = [0, 2, 1]
    for i in range(min(stack.shape[2], 3)):
        c = stack[:, :, i].astype(np.float32)
        lo, hi = np.percentile(c, [1, 99.5])
        rgb[:, :, slots[i]] = np.clip((c - lo) / max(hi - lo, 1), 0, 1)
    return (rgb * 255).astype(np.uint8)


def composite_background(comp_dir: Path, stem: str) -> np.ndarray:
    """Grey RGB base from an already-built 8-bit composite, <comp_dir>/<stem>.tif.

    For runs segmented from composites rather than raw channels: the composite IS what the
    model saw, so outlining on it shows exactly the evidence the segmentation had.
    """
    f = Path(comp_dir) / f"{stem}.tif"
    if not f.exists():
        raise FileNotFoundError(f)
    a = np.asarray(tifffile.imread(str(f)))
    if a.ndim == 3:                      # keep the populated plane; empty ones would darken it
        a = a[:, :, int(np.argmax(a.reshape(-1, a.shape[2]).max(axis=0)))]
    a = a.astype(np.float32)
    if a.max() > 255:                    # 16-bit input: stretch for display only
        lo, hi = np.percentile(a, [1, 99.5])
        a = np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 255
    return np.repeat(a.astype(np.uint8)[:, :, None], 3, axis=2)


def render(lab: np.ndarray, base: np.ndarray = None, ids: bool = False,
           outline=(255, 255, 255), thickness: int = 2, font_scale: float = 0.5) -> np.ndarray:
    img = base.copy() if base is not None else colour_fill(lab)
    if base is not None:
        # translucent per-cell tint over the raw image so touching cells read as separate
        fill = colour_fill(lab)
        cells = lab > 0
        img[cells] = (0.55 * img[cells] + 0.45 * fill[cells]).astype(np.uint8)
    b = find_boundaries(lab, mode="inner")
    if thickness > 1:
        b = cv2.dilate(b.astype(np.uint8), np.ones((thickness, thickness), np.uint8)).astype(bool)
    img[b] = outline
    if ids:
        labels = np.arange(1, int(lab.max()) + 1)
        areas = ndi.sum(np.ones_like(lab), lab, labels)
        cents = ndi.center_of_mass(np.ones_like(lab), lab, labels)
        for cid, area, (cy, cx) in zip(labels, areas, cents):
            if area == 0:
                continue
            txt = str(int(cid))
            (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            org = (int(cx - w / 2), int(cy + h / 2))
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="a masks/ directory or a single *_instances.png")
    ap.add_argument("-o", "--output", default=None,
                    help="output dir (default: <run>/outlines next to masks/)")
    ap.add_argument("--ids", action="store_true", help="write the cell_id on each cell")
    ap.add_argument("--raw", default=None, help="raw TimePoint dir: draw on the image instead of a colour fill")
    ap.add_argument("--background", default=None,
                    help="dir of built composites (<stem>.tif): draw on what the model actually saw")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="resize the written PNG by this factor (0.5 halves it; outlines are drawn "
                         "at full resolution first, so thin boundaries survive)")
    ap.add_argument("--markers", default="tdTomato,DAPI", help="raw channels to show (with --raw)")
    ap.add_argument("--thickness", type=int, default=2, help="outline width in px")
    ap.add_argument("--font-scale", type=float, default=0.5, help="id label size (with --ids)")
    ap.add_argument("--min-area", type=int, default=0,
                    help="drop objects smaller than this many px before drawing (e.g. 400 to hide the small "
                         "round DAPI-only objects); cell ids are unchanged so --ids still match the CSV")
    args = ap.parse_args(argv)

    src = Path(args.src)
    if src.is_dir():
        files = sorted(f for pat in MASK_SUFFIXES for f in src.glob(f"*{pat}"))
    else:
        files = [src]
    if not files:
        print(f"no {' / '.join(MASK_SUFFIXES)} in {src}"); return 1
    out = Path(args.output) if args.output else (src if src.is_dir() else src.parent).parent / "outlines"
    out.mkdir(parents=True, exist_ok=True)
    markers = [m.strip() for m in args.markers.split(",") if m.strip()]

    for f in files:
        stem = next((f.name[: -len(x)] for x in MASK_SUFFIXES if f.name.endswith(x)), f.stem)
        lab = load_instances(f)
        n_all = len(np.unique(lab)) - 1
        lab = drop_small(lab, args.min_area)
        if args.background:
            base = composite_background(Path(args.background), stem)
        elif args.raw:
            base = raw_background(Path(args.raw), stem, markers)
        else:
            base = None
        img = render(lab, base, ids=args.ids, thickness=args.thickness, font_scale=args.font_scale)
        dst = out / f"{stem}_cells{'_ids' if args.ids else ''}.png"
        if args.scale != 1.0:
            img = cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        n_kept = len(np.unique(lab)) - 1
        dropped = f" ({n_all - n_kept} < {args.min_area} px dropped)" if args.min_area else ""
        print(f"  {stem}: {n_kept} cells{dropped} -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
