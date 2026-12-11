"""
Channel → marker resolution for raw MetaSeries/MetaMorph acquisitions.

The raw microscope exports one single-channel 16-bit TIFF per wavelength, named
``..._<well>_s<site>_w<n><UUID>.tif``. Rather than trust the ``w<n>`` index (which can be
reordered between acquisitions), we read the **illumination filter** from each file's
embedded MetaSeries metadata (`_IllumSetting_`) and map that to a biological marker. This is
the authoritative channel→marker mapping and the fix for the long-standing channel-label
ambiguity.

Only some filter→marker assignments are fixed across experiments; the rest are supplied
per run (via ``overrides``), because e.g. FITC and Cy5 carry different antibodies in
different experiments.

FIXED (always true for this microscope/assay design):
    TRITC   -> tdTomato    (AT2 lineage reporter, always this fluorophore)
    DAPI    -> DAPI         (nuclei)  [metadata may say "DAPI-PS"]
    TL*     -> brightfield  (transmitted light — not a fluorophore)

VARIABLE (must be given per experiment, e.g. overrides={"FITC": "MUC1", "Cy5": "Aqp5"}):
    FITC, Cy5, and any other fluorescence filter. If no override is supplied, the channel is
    labelled by its filter name (e.g. "FITC") so it is never silently mislabelled.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Filter->marker assignments that are constant across experiments. Keys are the NORMALIZED
# filter name (see _norm_filter): uppercased, trailing "-PS" stripped, TL* -> "TL".
FIXED_FILTER_TO_MARKER: Dict[str, str] = {
    "TRITC": "tdTomato",
    "DAPI": "DAPI",
}
BRIGHTFIELD = "brightfield"


def _norm_filter(illum: str) -> str:
    """Normalize an illumination string for matching: TL*->'TL', strip trailing -PS, upper."""
    s = illum.strip()
    if s.upper().startswith("TL"):
        return "TL"
    s = re.sub(r"[-_ ]?PS$", "", s, flags=re.IGNORECASE)  # 'Cy5-PS'->'Cy5', 'DAPI-PS'->'DAPI'
    return s.upper()


def _display_filter(illum: str) -> str:
    """Human-readable filter name (for unmapped channels): strip -PS, keep original case."""
    s = illum.strip()
    return re.sub(r"[-_ ]?PS$", "", s, flags=re.IGNORECASE)

# Filename pattern: ..._<well>_s<site>_w<n><rest>.tif  (well like C04 / D08)
_SITE_RE = re.compile(r"_(?P<well>[A-Z]\d{1,2})_s(?P<site>\d+)_w(?P<w>\d)", re.IGNORECASE)
# MetaSeries writes a downsampled preview alongside each plane, named "..._w<n>_thumb<UUID>.tif".
# It is not an acquisition plane, and because "_thumb" sorts AFTER the UUID of the full-size
# file, an unfiltered last-wins grouping silently replaces every real plane with a ~64x80
# thumbnail. Excluded here so no caller has to know about it.
_THUMB_RE = re.compile(r"_w\d_thumb", re.IGNORECASE)
_ILLUM_RE = re.compile(r'id="_IllumSetting_"[^>]*value="([^"]*)"')


class ChannelResolutionError(Exception):
    """Raised when a file's marker cannot be determined."""


def read_illum_setting(path: Path) -> Optional[str]:
    """Return the `_IllumSetting_` string from a TIFF's MetaSeries metadata, or None."""
    import tifffile
    with tifffile.TiffFile(str(path)) as t:
        tag = t.pages[0].tags.get("ImageDescription")
        if tag is None:
            return None
        m = _ILLUM_RE.search(tag.value or "")
        return m.group(1) if m else None


def _normalize_overrides(overrides: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Normalize user-supplied filter->marker keys so 'Cy5'/'cy5-ps' etc. all match."""
    return {_norm_filter(k): v for k, v in (overrides or {}).items()}


def marker_from_filter(illum: Optional[str],
                       overrides: Optional[Dict[str, str]] = None) -> Optional[str]:
    """
    Map an illumination-filter string to a marker name.

    Resolution order: brightfield (TL*) → fixed map (TRITC/DAPI) → per-experiment
    ``overrides`` (e.g. {"FITC": "MUC1", "Cy5": "Aqp5"}) → fall back to the filter's own
    name so a fluorescence channel is never silently mislabelled. Returns None only for
    empty input.
    """
    if not illum:
        return None
    n = _norm_filter(illum)
    if n == "TL":
        return BRIGHTFIELD
    if n in FIXED_FILTER_TO_MARKER:
        return FIXED_FILTER_TO_MARKER[n]
    ov = _normalize_overrides(overrides)
    if n in ov:
        return ov[n]
    return _display_filter(illum)  # unmapped fluorescence channel -> its filter name


def resolve_marker(path: Path,
                   overrides: Optional[Dict[str, str]] = None) -> str:
    """Resolve a file's marker from its metadata. Raises only if no illumination is found."""
    illum = read_illum_setting(path)
    marker = marker_from_filter(illum, overrides)
    if marker is None:
        raise ChannelResolutionError(
            f"Cannot resolve marker for {Path(path).name}: no illumination setting in metadata"
        )
    return marker


def site_key(path: Path) -> Optional[Tuple[str, int]]:
    """Extract (well, site) from a filename, e.g. ('C04', 1). None if unparseable."""
    m = _SITE_RE.search(Path(path).name)
    if not m:
        return None
    return (m.group("well").upper(), int(m.group("site")))


def is_thumbnail(path: Path) -> bool:
    """True for a MetaSeries "_w<n>_thumb<UUID>.tif" preview rather than a real acquisition plane."""
    return bool(_THUMB_RE.search(Path(path).name))


def is_appledouble(path: Path) -> bool:
    """True for a macOS "._<name>" metadata file. macOS writes one next to each file it copies onto
    a drive that can't hold Mac metadata (exFAT, e.g. a portable SSD, or a network share). It has the real
    file's name and extension but is not an image: reading it raises TiffFileError."""
    return Path(path).name.startswith("._")


def load_site_stack(
    markers_paths: Dict[str, Path],
    markers: List[str],
) -> Tuple["object", Dict[str, int]]:
    """
    Load selected markers for one site into a single (H, W, C) 16-bit array.

    Returns ``(stack, index_map)`` where ``index_map[marker]`` is that marker's channel
    index in the stack (i.e. what to pass as ``segment_channels``). No 8-bit cast, no
    compositing — planes are stacked at full bit depth in the requested order.
    """
    import numpy as np
    import tifffile

    planes = []
    index_map: Dict[str, int] = {}
    for i, m in enumerate(markers):
        if m not in markers_paths:
            raise ChannelResolutionError(
                f"marker {m!r} not present for this site (have {sorted(markers_paths)})"
            )
        a = np.asarray(tifffile.imread(str(markers_paths[m])))
        if a.ndim != 2:
            raise ChannelResolutionError(
                f"{markers_paths[m].name}: expected 2D single-channel, got shape {a.shape}"
            )
        planes.append(a)
        index_map[m] = i

    shapes = {p.shape for p in planes}
    if len(shapes) != 1:
        raise ChannelResolutionError(f"channel shape mismatch across markers: {shapes}")
    stack = np.stack(planes, axis=-1)  # (H, W, C), preserves dtype (uint16)
    return stack, index_map


def group_sites(
    raw_dir: Path,
    overrides: Optional[Dict[str, str]] = None,
    exts: Tuple[str, ...] = (".tif", ".tiff"),
) -> Dict[Tuple[str, int], Dict[str, Path]]:
    """
    Group a directory of single-channel TIFFs into {(well, site): {marker: path}}.

    Markers are read from each file's metadata; ``overrides`` supplies the experiment-specific
    filter→marker names (e.g. {"FITC": "MUC1", "Cy5": "Aqp5"}). Files that don't parse to a
    (well, site), have no illumination metadata, are MetaSeries "_thumb" previews or are macOS "._"
    metadata files are skipped.
    """
    raw_dir = Path(raw_dir)
    groups: Dict[Tuple[str, int], Dict[str, Path]] = defaultdict(dict)
    for p in sorted(raw_dir.iterdir()):
        if p.suffix.lower() not in exts:
            continue
        if is_thumbnail(p) or is_appledouble(p):
            continue
        key = site_key(p)
        if key is None:
            continue
        try:
            marker = resolve_marker(p, overrides)
        except ChannelResolutionError:
            continue
        groups[key][marker] = p
    return dict(groups)
