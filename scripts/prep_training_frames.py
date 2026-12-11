#!/usr/bin/env python3
"""
Prepare AT2->AT1 frames for annotation / fine-tuning.

For each selected (well, site) frame it writes into an output folder:
  <well>_s<site>.tif        — the [tdTomato, DAPI] 16-bit stack the model segments on
  <well>_s<site>_seg.npy    — a Cellpose seed mask (from your best run), so you OPEN-AND-CORRECT
                              in the Cellpose GUI instead of drawing from scratch.

Corrected `_seg.npy` files are BOTH the training labels and the eval ground truth.

Usage:
  python scripts/prep_training_frames.py \
      --frames frames.txt \
      --raw "<raw TimePoint_1 dir>" \
      --masks <masks dir of your best run so far> \
      -o annotation_set/
Then in the GUI:  python -m cellpose  ->  open a .tif  ->  masks auto-load  ->  fix  ->  save.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import tifffile

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from organoid_pipeline import channels as ch


def load_frame_list(path):
    out = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        m = re.match(r"([A-H]\d{2})_s(\d+)", s)
        if m:
            out.append((m.group(1), int(m.group(2))))
    return out


def find_mask(masks_dir, well, site):
    """Locate an instance-mask PNG for this frame (e.g. <...>_instances.png)."""
    if masks_dir is None:
        return None
    for p in Path(masks_dir).glob(f"*{well}_s{site}_*instances*.png"):
        return p
    for p in Path(masks_dir).glob(f"*{well}_s{site}*.png"):
        if "mask" not in p.name.lower() or "instances" in p.name.lower():
            return p
    return None


def make_seed(masks, img, tif_path):
    """Build a minimal Cellpose _seg.npy dict the GUI will load."""
    from cellpose.utils import masks_to_outlines
    masks = masks.astype(np.uint16)
    return {
        "masks": masks,
        "outlines": masks_to_outlines(masks).astype(np.uint16),
        "img": img,
        "filename": str(tif_path),
        "chan_choose": [0, 0],
        "ismanual": np.zeros(int(masks.max()), dtype=bool),
        "flows": [],
        "est_diam": 0.0,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="text file, one 'WELL_sN' per line")
    ap.add_argument("--raw", required=True, help="raw TimePoint_1 dir (single-channel TIFFs)")
    ap.add_argument("--masks", default=None, help="dir of instance-mask PNGs to seed from (optional)")
    ap.add_argument("--markers", default="tdTomato,DAPI", help="channels for the annotation image")
    ap.add_argument("-o", "--output", required=True, help="output folder for the annotation set")
    args = ap.parse_args(argv)

    markers = [m.strip() for m in args.markers.split(",")]
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    groups = ch.group_sites(Path(args.raw))
    frames = load_frame_list(args.frames)

    n_img = n_seed = 0
    for well, site in frames:
        key = (well, site)
        if key not in groups:
            print(f"  {well}_s{site}: SKIP (not found in raw dir)")
            continue
        stack, _ = ch.load_site_stack(groups[key], markers)   # (H, W, C) uint16
        name = f"{well}_s{site}"
        tif_path = out / f"{name}.tif"
        tifffile.imwrite(str(tif_path), np.moveaxis(stack, -1, 0))  # (C, H, W) for the GUI
        n_img += 1

        mask_png = find_mask(args.masks, well, site)
        if mask_png is not None:
            import cv2
            masks = cv2.imread(str(mask_png), cv2.IMREAD_UNCHANGED)
            if masks is not None:
                if masks.ndim == 3:
                    masks = masks[:, :, 0]
                seed = make_seed(masks.astype(np.int32), stack[:, :, 0], tif_path)
                np.save(out / f"{name}_seg.npy", seed)
                n_seed += 1
                print(f"  {name}: image + seed ({int(masks.max())} objects)")
            else:
                print(f"  {name}: image (mask unreadable)")
        else:
            print(f"  {name}: image (no seed mask found — will segment in the GUI)")

    print(f"\nDone: {n_img} images, {n_seed} seed masks -> {out}")
    print("Annotate:  python -m cellpose   (open a .tif; masks auto-load; correct; save)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
