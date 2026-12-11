"""Reading and writing PNG masks and overlays on any path, Windows included.

OpenCV opens files itself, and on Windows it can't open a path with characters outside the system
code page (accents, µ, →, the curly quotes and long dashes macOS puts into names) or one longer
than 260 characters. cv2.imwrite then returns False without any message, so a run "finishes" with
its CSVs but no masks or overlays; cv2.imread returns None. Here OpenCV only encodes and decodes in
memory, and Python, which handles any path, reads and writes the file. The bytes written are the
same as cv2.imwrite's.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def imwrite(path, img: np.ndarray) -> None:
    """Like cv2.imwrite (format from the extension), but works on any path and raises an error
    instead of failing silently."""
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise OSError(f"could not encode the image for {path}")
    buf.tofile(str(path))     # Python file I/O: raises if the folder is missing or not writable


def imread(path, flags: int = cv2.IMREAD_UNCHANGED) -> Optional[np.ndarray]:
    """Like cv2.imread: the image, or None if the file is missing or isn't an image. Works on any path."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None
