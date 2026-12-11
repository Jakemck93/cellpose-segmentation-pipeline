#!/usr/bin/env python3
"""Build 8-bit RGB composites (the old pipeline's input) from raw channel TIFFs.

Each channel is per-image percentile-normalized to 8-bit, then stacked R,G,B. Channels are
resolved by metadata (organoid_pipeline.channels), so the same --rgb spec works across
experiments regardless of w-order.

  python scripts/make_rgb_composites.py <raw_TimePoint_1_dir> -o <out_dir> --rgb tdTomato,DAPI,Cy5
"""
import argparse, sys
from pathlib import Path
import numpy as np, tifffile
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from organoid_pipeline import channels as ch


def to_uint8(a, lo=1.0, hi=99.5):
    """Per-image percentile stretch to 8-bit.

    Defaults are this script's historical values, kept so the AT2 pipeline is unchanged.
    On a different assay (dense, brightly dye-stained cells) lo=0, hi=98 worked better --
    reverse-engineered from a Fiji export that segmented markedly better than raw
    16-bit input (86% vs 76% recall on the same well): Fiji's auto-contrast used min -> p98.
    Saturating the brightest ~2% is deliberate -- it flattens brightness differences between
    cells so Cellpose stops preferentially finding only the brightest ones. A higher cut
    (p99.5, p99.7) measurably underperforms.
    """
    a = a.astype(np.float32)
    l, h = np.percentile(a, [lo, hi])
    return np.clip((a - l) / max(h - l, 1) * 255.0, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--rgb", default="tdTomato,DAPI,Cy5",
                    help="channels for R,G,B (use 'none' for a black plane)")
    ap.add_argument("--lo", type=float, default=1.0,
                    help="low percentile for the 8-bit stretch (default 0 = image min)")
    ap.add_argument("--hi", type=float, default=99.5,
                    help="high percentile; brighter pixels saturate (default 98, matches Fiji)")
    args = ap.parse_args()
    rgb = [c.strip() for c in args.rgb.split(",")]
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    groups = ch.group_sites(Path(args.raw_dir))
    n = 0
    for (well, site), present in sorted(groups.items()):
        planes = []
        ok = True
        for c in rgb:
            if c.lower() == "none":
                planes.append(None); continue
            if c not in present:
                print(f"  {well}_s{site}: SKIP (missing {c})"); ok = False; break
            planes.append(to_uint8(np.asarray(tifffile.imread(str(present[c]))),
                                   lo=args.lo, hi=args.hi))
        if not ok:
            continue
        shape = next(p.shape for p in planes if p is not None)
        planes = [p if p is not None else np.zeros(shape, np.uint8) for p in planes]
        rgb_img = np.stack(planes, axis=-1)  # (H, W, 3) uint8
        tifffile.imwrite(str(out / f"{well}_s{site}_rgb.tif"), rgb_img)
        n += 1
    print(f"wrote {n} RGB composites -> {out}  (R,G,B = {rgb})")


if __name__ == "__main__":
    main()
