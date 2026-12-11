"""
Per-channel fluorescence intensity measurement using segmentation masks.

Measures intensity metrics for each cell in each raw fluorescence channel
by aligning instance masks (from RGB composite segmentation) with the
raw multi-channel TIFF stack.
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Default channel names matching the raw stack dimension order (W4, W2, W3, W1)
DEFAULT_CHANNEL_NAMES = ["Aqp5_W4", "MUC1_W2", "DAPI_W3", "TdTomato_W1"]


def load_raw_channel(
    raw_tiff_path: str,
    rgb_frame_idx: int,
    channel_offset: int,
    n_channels: int = 4,
) -> np.ndarray:
    """
    Load a single raw channel for a given RGB composite frame.

    Args:
        raw_tiff_path: Path to the raw multi-channel TIFF stack
        rgb_frame_idx: Frame index in the RGB composite (0-based)
        channel_offset: Channel offset (0=W1, 1=W2, 2=W3, 3=W4)
        n_channels: Number of channels per imaging site

    Returns:
        2D numpy array (single channel, single frame)
    """
    import tifffile

    with tifffile.TiffFile(raw_tiff_path) as tif:
        series = tif.series[0]
        shape = series.shape
        data = series.asarray(out='memmap')

        if data.ndim == 4 and shape[1] == n_channels:
            # Shape is (frames, channels, H, W) — channels are a dimension
            if rgb_frame_idx >= shape[0]:
                raise IndexError(
                    f"Frame {rgb_frame_idx} out of range "
                    f"(stack has {shape[0]} frames)"
                )
            frame = np.array(data[rgb_frame_idx, channel_offset])
        else:
            # Shape is (total_frames, H, W) — channels are interleaved
            raw_frame_idx = rgb_frame_idx * n_channels + channel_offset
            if raw_frame_idx >= shape[0]:
                raise IndexError(
                    f"Raw frame {raw_frame_idx} out of range "
                    f"(stack has {shape[0]} frames)"
                )
            frame = np.array(data[raw_frame_idx])

        del data

    # If frame has extra dimensions (e.g., (H, W, 1)), squeeze
    if frame.ndim > 2:
        frame = frame.squeeze()
    if frame.ndim != 2:
        raise ValueError(
            f"Expected 2D frame, got shape {frame.shape}"
        )

    return frame


def measure_cell_intensities(
    instance_mask: np.ndarray,
    channel_image: np.ndarray,
    channel_name: str,
) -> List[Dict]:
    """
    Measure intensity metrics for each cell in a single channel.

    Args:
        instance_mask: 2D integer array where each cell has a unique ID (>0)
        channel_image: 2D array of raw fluorescence intensity values
        channel_name: Name prefix for the metric columns

    Returns:
        List of dicts, one per cell, with intensity metrics
    """
    unique_ids = np.unique(instance_mask)
    unique_ids = unique_ids[unique_ids > 0]

    results = []
    for cell_id in unique_ids:
        pixels = channel_image[instance_mask == cell_id]

        # Convert to float64 for calculations
        pixels = pixels.astype(np.float64)

        results.append({
            'cell_id': int(cell_id),
            f'{channel_name}_mean': round(float(np.mean(pixels)), 2),
            f'{channel_name}_median': round(float(np.median(pixels)), 2),
            f'{channel_name}_integrated': round(float(np.sum(pixels)), 2),
            f'{channel_name}_max': int(np.max(pixels)),
            f'{channel_name}_min': int(np.min(pixels)),
            f'{channel_name}_std': round(float(np.std(pixels)), 2),
        })

    return results


def measure_frame_intensities(
    instance_mask: np.ndarray,
    raw_tiff_path: str,
    rgb_frame_idx: int,
    n_channels: int = 4,
    channel_names: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Measure intensity across all channels for all cells in a single frame.

    Args:
        instance_mask: 2D instance mask for this frame
        raw_tiff_path: Path to the raw multi-channel TIFF stack
        rgb_frame_idx: Frame index in the RGB composite
        n_channels: Number of channels per site in the raw stack
        channel_names: List of channel names (length must match n_channels)

    Returns:
        List of dicts, one per cell, with all channel intensity metrics merged
    """
    if channel_names is None:
        channel_names = DEFAULT_CHANNEL_NAMES[:n_channels]

    if len(channel_names) != n_channels:
        raise ValueError(
            f"Got {len(channel_names)} channel names but n_channels={n_channels}"
        )

    unique_ids = np.unique(instance_mask)
    unique_ids = unique_ids[unique_ids > 0]

    if len(unique_ids) == 0:
        return []

    # Start with cell_id for each cell
    merged = {int(cid): {'cell_id': int(cid)} for cid in unique_ids}

    for ch_offset, ch_name in enumerate(channel_names):
        logger.debug(f"  Loading channel {ch_offset} ({ch_name})")
        raw_channel = load_raw_channel(
            raw_tiff_path, rgb_frame_idx, ch_offset, n_channels
        )

        # Verify dimensions match
        if raw_channel.shape != instance_mask.shape[:2]:
            logger.warning(
                f"Shape mismatch: mask={instance_mask.shape[:2]}, "
                f"channel={raw_channel.shape}. Skipping {ch_name}."
            )
            continue

        ch_metrics = measure_cell_intensities(instance_mask, raw_channel, ch_name)

        for m in ch_metrics:
            cid = m.pop('cell_id')
            merged[cid].update(m)

    return list(merged.values())
