"""
Core organoid segmentation engine using Cellpose.

Targets Cellpose 4.x (Cellpose-SAM / cpsam). Key design points:
- Images are fed to Cellpose at FULL bit depth (float32, no lossy 8-bit pre-cast);
  Cellpose performs per-channel percentile normalization internally.
- Cellpose-SAM is agnostic to which wavelength sits in each channel — `segment_channels`
  controls which channel(s) we hand it.
- Per-instance morphology is computed in a single vectorized `regionprops_table` pass.
"""

import inspect
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List
import numpy as np
import cv2

from skimage.measure import regionprops_table
from skimage.segmentation import find_boundaries
from scipy import ndimage as ndi

from .imagefiles import imwrite
from .config import SegmentationConfig
from .exceptions import ModelLoadError, SegmentationError

logger = logging.getLogger(__name__)

# QC status values written alongside each result.
QC_OK = "ok"
QC_EMPTY = "empty"
QC_SUSPECT_OVERSEG = "suspect_overseg"
QC_SUSPECT_LOWSIGNAL = "suspect_lowsignal"


@dataclass
class SegmentationResult:
    """Results from segmenting a single image."""

    organoid_count: int
    organoid_sizes: List[float]  # Area of each organoid in pixels
    avg_size: float  # Average organoid area
    total_area: float  # Sum of all organoid areas
    coverage_percent: float  # Percentage of image covered by organoids
    instances: Optional[np.ndarray] = None  # Instance segmentation mask (optional)
    cell_metrics: Optional[List[dict]] = None  # Per-cell morphology metrics
    qc_status: str = QC_OK  # ok / empty / suspect_overseg / suspect_lowsignal
    qc_flags: List[str] = field(default_factory=list)  # All QC flags raised (may be >1)
    # The preprocessed image actually fed to the model (H,W) or (H,W,C) — the correct base
    # for overlays. Avoids drawing masks over the raw channels-first multi-channel array.
    display_image: Optional[np.ndarray] = None

    @classmethod
    def empty(cls, qc_status: str = QC_EMPTY, qc_flags: Optional[List[str]] = None) -> 'SegmentationResult':
        """Create an empty result (no organoids detected)."""
        return cls(
            organoid_count=0,
            organoid_sizes=[],
            avg_size=0.0,
            total_area=0.0,
            coverage_percent=0.0,
            instances=None,
            cell_metrics=None,
            qc_status=qc_status,
            qc_flags=qc_flags if qc_flags is not None else [qc_status],
        )


class OrganoidSegmenter:
    """
    Segments organoids from microscopy images using Cellpose.

    Usage:
        segmenter = OrganoidSegmenter(config)
        result = segmenter.segment(image)
    """

    def __init__(self, config: SegmentationConfig):
        self.config = config
        self.model = None
        self._initialized = False
        # Fraction of the dtype range used by the last preprocessed image (for QC).
        self._last_signal_frac = 1.0

    def initialize(self) -> None:
        """Initialize the segmentation model (call once before processing)."""
        if self._initialized:
            return

        self._set_seeds()

        logger.info(f"Loading Cellpose model ({self.config.model_type}, gpu={self.config.gpu})...")
        self.model = self._load_model()
        self._initialized = True
        logger.info("Model loaded successfully")

    def _set_seeds(self) -> None:
        """Seed RNGs for best-effort reproducibility (GPU ops may still be nondeterministic)."""
        seed = self.config.seed
        if seed is None:
            return
        import random
        random.seed(seed)
        np.random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:  # pragma: no cover - torch always present in practice
            pass

    def _load_model(self):
        """Load the Cellpose model."""
        try:
            from cellpose import models

            kwargs = dict(
                gpu=self.config.gpu,
                pretrained_model=self.config.model_type,
            )
            if self.config.use_bfloat16 is not None:
                kwargs["use_bfloat16"] = self.config.use_bfloat16
            model = models.CellposeModel(**kwargs)
            return model

        except ImportError:
            raise ModelLoadError(
                self.config.model_type,
                "cellpose not installed. Install with: pip install cellpose"
            )
        except Exception as e:
            raise ModelLoadError(self.config.model_type, str(e))

    def segment(self, image: np.ndarray, name: str = "image") -> SegmentationResult:
        """
        Segment organoids in an image.

        Args:
            image: Input image (grayscale or multi-channel, uint8/uint16/float)
            name: Image name for logging

        Returns:
            SegmentationResult with organoid statistics, mask, and QC status
        """
        if not self._initialized:
            self.initialize()

        try:
            # Preprocess (channel selection + float conversion, NO normalization here)
            processed = self.preprocess(image, name)

            low_signal = (
                self.config.lowsignal_max_frac > 0.0
                and self._last_signal_frac < self.config.lowsignal_max_frac
            )

            if processed is None or processed.size == 0 or float(processed.max()) == 0.0:
                logger.warning(f"{name}: Image is blank after preprocessing")
                return SegmentationResult.empty()

            # Run Cellpose segmentation
            instances = self._run_cellpose(processed, name)

            if instances is None or instances.max() == 0:
                logger.info(f"{name}: No cells detected")
                result = SegmentationResult.empty()
                if low_signal:
                    result.qc_flags.append(QC_SUSPECT_LOWSIGNAL)
                return result

            # Optional well-edge mask to drop out-of-well debris
            h, w = processed.shape[:2]
            well_mask = self._build_well_mask(processed, name) if self.config.use_well_mask else None

            # Filter instances (size / background / edge / well)
            instances = self._filter_instances(instances, h, w, well_mask)

            # Calculate statistics + per-cell morphology
            result = self._calculate_stats(instances, h * w)

            # QC assessment
            result.qc_status, result.qc_flags = self._assess_qc(result.organoid_count, low_signal)
            result.display_image = processed  # correct base for overlays (matches instances H,W)
            return result

        except SegmentationError:
            raise
        except Exception as e:
            raise SegmentationError(name, str(e))

    def preprocess(self, image: np.ndarray, name: str = "image") -> np.ndarray:
        """
        Preprocess an image for segmentation.

        Converts channels-first to channels-last, strips alpha, selects the configured
        segmentation channel(s), and returns float32 at FULL bit depth. Normalization is
        delegated to Cellpose (per-channel percentile) so faint signal is not destroyed by
        an early 8-bit cast.
        """
        logger.debug(f"{name}: Input shape={image.shape}, dtype={image.dtype}, "
                     f"range={image.min()}-{image.max()}")

        # Handle channels-first format (C, H, W) -> (H, W, C). Includes 2-channel stacks
        # (e.g. [nuclear, cyto]); the spatial guard (>4) prevents misfiring on tiny images.
        if image.ndim == 3 and image.shape[0] in (1, 2, 3, 4) and image.shape[1] > 4 and image.shape[2] > 4:
            image = np.transpose(image, (1, 2, 0))
            logger.debug(f"{name}: Transposed channels-first to {image.shape}")

        # Determine the dtype's max value for the low-signal QC heuristic.
        if np.issubdtype(image.dtype, np.integer):
            dtype_max = float(np.iinfo(image.dtype).max)
        else:
            dtype_max = float(image.max()) if image.size and image.max() > 0 else 1.0

        # Channel selection / alpha handling. Explicit `segment_channels` wins and is
        # applied to the raw channel axis — so the 4th channel of a genuine 4-channel
        # fluorescence image (e.g. Aqp5/MUC1/DAPI/Tdt) is NOT mistaken for an alpha plane.
        if image.ndim == 3:
            if self.config.segment_channels is not None:
                idx = list(self.config.segment_channels)
                n_ch = image.shape[2]
                if any(c >= n_ch or c < 0 for c in idx):
                    raise SegmentationError(
                        name, f"segment_channels={idx} out of range for {n_ch}-channel image"
                    )
                image = image[:, :, idx]
                if image.shape[2] == 1:
                    image = image[:, :, 0]  # squeeze to 2D grayscale
            elif image.shape[2] == 4:
                # No explicit selection: treat a 4-channel image as RGBA and drop alpha
                # (legacy RGB-composite behavior). Specify segment_channels for raw stacks.
                image = image[:, :, :3]

        # A single-channel stack (H, W, 1) -> 2D grayscale (e.g. segmenting on tdTomato alone).
        if image.ndim == 3 and image.shape[2] == 1:
            image = image[:, :, 0]

        img = image.astype(np.float32)

        # Low-signal assessment (fraction of dtype range used by the image).
        self._last_signal_frac = (float(img.max()) / dtype_max) if dtype_max > 0 else 0.0

        logger.debug(f"{name}: Preprocessed shape={img.shape}, "
                     f"range={img.min():.3g}-{img.max():.3g}, signal_frac={self._last_signal_frac:.4f}")

        return img

    def _build_normalize_arg(self):
        """Build the Cellpose `normalize` argument from config."""
        if not self.config.normalize:
            return False
        low, high = self.config.normalize_percentile_low, self.config.normalize_percentile_high
        if (low, high) == (1.0, 99.0):
            return True  # Cellpose default percentiles — use the simple bool form
        # Custom percentiles (Cellpose 4.x accepts a normalize dict). `invert` MUST be
        # folded into the dict: Cellpose only merges the separate eval(invert=...) kwarg
        # in the bool branch, so it would otherwise be silently dropped here.
        return {"normalize": True, "percentile": [low, high], "invert": self.config.invert}

    def _run_cellpose(self, image: np.ndarray, name: str) -> np.ndarray:
        """Run Cellpose instance segmentation (Cellpose 4.x API)."""
        try:
            kwargs = dict(
                diameter=self.config.diameter,
                flow_threshold=self.config.flow_threshold,
                cellprob_threshold=self.config.cellprob_threshold,
                normalize=self._build_normalize_arg(),
                invert=self.config.invert,
                augment=self.config.augment,
            )
            if self.config.min_size is not None:
                kwargs["min_size"] = self.config.min_size
            if self.config.niter is not None:
                kwargs["niter"] = self.config.niter

            # Cellpose's eval() signature drifts across 4.x releases (e.g. `invert` was removed
            # and folded into normalize). Only pass kwargs the installed version accepts so a
            # newer/older Cellpose doesn't crash with "unexpected keyword argument".
            kwargs = self._filter_eval_kwargs(kwargs, name)

            masks, flows, styles = self.model.eval(image, **kwargs)

            if masks is None:
                logger.debug(f"{name}: Cellpose returned no masks")
                return np.zeros(image.shape[:2], dtype=np.int32)

            logger.debug(f"{name}: Cellpose found {int(masks.max())} instances")
            return masks.astype(np.int32)

        except Exception as e:
            raise SegmentationError(name, f"Cellpose segmentation failed: {e}")

    def _filter_eval_kwargs(self, kwargs: dict, name: str) -> dict:
        """Drop kwargs the installed Cellpose ``eval`` doesn't accept (version robustness)."""
        try:
            params = inspect.signature(self.model.eval).parameters
        except (TypeError, ValueError):
            return kwargs  # can't introspect (C-extension?) — pass through unchanged
        if any(p.kind == p.VAR_KEYWORD for p in params.values()):
            return kwargs  # eval takes **kwargs — nothing to filter
        accepted = set(params)
        dropped = [k for k in kwargs if k not in accepted]
        if dropped:
            logger.warning("%s: Cellpose eval() does not accept %s in this version; ignoring",
                           name, dropped)
        return {k: v for k, v in kwargs.items() if k in accepted}

    def _build_well_mask(self, image: np.ndarray, name: str) -> Optional[np.ndarray]:
        """
        Detect the well interior and return a binary mask.

        Uses heavy blur + low threshold to find the illuminated region, then keeps only the
        largest connected component. Kernel sizes scale with image size so the same logic
        works across 1843/1966/2048-px images. Returns None if (nearly) the entire image is
        inside the well.
        """
        # Grayscale, scaled to 0-255 for a dtype-independent threshold.
        gray = np.mean(image, axis=2) if image.ndim == 3 else image
        gmax = float(gray.max())
        gray8 = (gray / gmax * 255).astype(np.uint8) if gmax > 0 else np.zeros_like(gray, dtype=np.uint8)

        h, w = gray8.shape[:2]
        m = min(h, w)

        def _odd(x: int) -> int:
            x = max(1, int(x))
            return x if x % 2 == 1 else x + 1

        blur_k = _odd(0.05 * m)
        close_k = max(1, int(0.04 * m))
        erode_k = max(1, int(0.015 * m))

        blurred = cv2.GaussianBlur(gray8, (blur_k, blur_k), 0)
        _, mask = cv2.threshold(blurred, 10, 255, cv2.THRESH_BINARY)

        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))
        mask = cv2.erode(mask, kernel_erode)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        well_mask = np.zeros_like(mask)
        cv2.drawContours(well_mask, [largest], -1, 255, -1)

        well_pct = (well_mask > 0).sum() / well_mask.size * 100
        if well_pct > 99.0:
            logger.debug(f"{name}: No well edge detected (well covers {well_pct:.1f}%)")
            return None

        logger.debug(f"{name}: Well mask covers {well_pct:.1f}% of image")
        return well_mask

    def _filter_instances(
        self,
        instances: np.ndarray,
        h: int,
        w: int,
        well_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Filter the integer instance mask by size, background fraction, edge position, and
        (optionally) well containment. Vectorized: areas via bincount, bboxes via
        find_objects — no per-object full-image scan.
        """
        config = self.config
        total_pixels = h * w
        max_label = int(instances.max())
        if max_label == 0:
            return np.zeros_like(instances)

        # Resolve the minimum area (absolute or fraction of the image).
        if config.min_area_frac is not None:
            min_area = config.min_area_frac * total_pixels
        else:
            min_area = config.min_area
        max_area_bg = total_pixels * config.max_area_frac
        margin = config.edge_margin

        areas = np.bincount(instances.ravel(), minlength=max_label + 1)
        slices = ndi.find_objects(instances)

        # Build a label remap (old id -> new id) for kept objects.
        lut = np.zeros(max_label + 1, dtype=np.int32)
        new_id = 0
        dropped = {"small": 0, "max_area": 0, "background": 0, "edge": 0, "well": 0}

        for obj_id in range(1, max_label + 1):
            area = int(areas[obj_id])
            if area == 0:
                continue
            sl = slices[obj_id - 1]
            if sl is None:
                continue

            if area <= min_area:
                dropped["small"] += 1
                continue
            if config.max_area and area > config.max_area:
                dropped["max_area"] += 1
                continue
            if area > max_area_bg:
                dropped["background"] += 1
                continue

            y_sl, x_sl = sl
            min_y, max_y = y_sl.start, y_sl.stop - 1
            min_x, max_x = x_sl.start, x_sl.stop - 1

            # Drop objects within `margin` px of any edge. Strict comparisons make
            # edge_margin=0 a true no-op (the `<=`/`>=` form dropped row/col-0 objects).
            if margin > 0 and (min_y < margin or max_y > (h - 1 - margin) or
                               min_x < margin or max_x > (w - 1 - margin)):
                dropped["edge"] += 1
                continue

            if well_mask is not None:
                region = instances[sl] == obj_id
                inside = int(np.count_nonzero(region & (well_mask[sl] > 0)))
                if inside < area * 0.5:
                    dropped["well"] += 1
                    continue

            new_id += 1
            lut[obj_id] = new_id

        filtered = lut[instances]
        logger.debug(
            f"Filtered {max_label} instances to {new_id} (dropped: "
            f"{dropped['small']} small, {dropped['max_area']} max_area, "
            f"{dropped['background']} background, {dropped['edge']} edge, "
            f"{dropped['well']} outside-well)"
        )
        return filtered

    def _calculate_stats(self, instances: np.ndarray, total_pixels: int) -> SegmentationResult:
        """Compute organoid statistics + per-cell morphology via a single regionprops pass."""
        if int(instances.max()) == 0:
            return SegmentationResult.empty()

        props = regionprops_table(
            instances,
            properties=[
                'label', 'area', 'perimeter',
                'centroid', 'bbox',
                'eccentricity', 'solidity', 'extent',
                'axis_major_length', 'axis_minor_length',
            ],
        )

        labels = props['label']
        areas = props['area']
        perims = props['perimeter']
        cy, cx = props['centroid-0'], props['centroid-1']
        min_row, min_col = props['bbox-0'], props['bbox-1']
        max_row, max_col = props['bbox-2'], props['bbox-3']

        cell_metrics = []
        sizes = []
        for i in range(len(labels)):
            area = float(areas[i])
            sizes.append(area)
            perimeter = float(perims[i])
            # Circularity = 4*pi*area / perimeter^2 — NOT clamped, so values >1 flag
            # digitization artifacts / very small objects instead of being hidden.
            circularity = (4.0 * math.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0
            bbox_w = int(max_col[i] - min_col[i])
            bbox_h = int(max_row[i] - min_row[i])
            aspect_ratio = max(bbox_w, bbox_h) / max(min(bbox_w, bbox_h), 1)

            cell_metrics.append({
                'cell_id': int(labels[i]),
                'area': int(area),
                'perimeter': round(perimeter, 2),
                'circularity': round(circularity, 4),
                'centroid_x': round(float(cx[i]), 2),
                'centroid_y': round(float(cy[i]), 2),
                'bbox_width': bbox_w,
                'bbox_height': bbox_h,
                'aspect_ratio': round(aspect_ratio, 4),
                'solidity': round(float(props['solidity'][i]), 4),
                'eccentricity': round(float(props['eccentricity'][i]), 4),
                'extent': round(float(props['extent'][i]), 4),
                'axis_major_length': round(float(props['axis_major_length'][i]), 2),
                'axis_minor_length': round(float(props['axis_minor_length'][i]), 2),
            })

        total_area = float(sum(sizes))
        avg_size = float(np.mean(sizes))
        coverage = (total_area / total_pixels) * 100

        return SegmentationResult(
            organoid_count=len(labels),
            organoid_sizes=sizes,
            avg_size=avg_size,
            total_area=total_area,
            coverage_percent=coverage,
            instances=instances,
            cell_metrics=cell_metrics,
        )

    def _assess_qc(self, organoid_count: int, low_signal: bool):
        """Return (qc_status, qc_flags) for a completed segmentation."""
        flags = []
        status = QC_OK
        if organoid_count == 0:
            status = QC_EMPTY
            flags.append(QC_EMPTY)
        thr = self.config.overseg_count_threshold
        if thr is not None and organoid_count > thr:
            status = QC_SUSPECT_OVERSEG
            flags.append(QC_SUSPECT_OVERSEG)
        if low_signal:
            flags.append(QC_SUSPECT_LOWSIGNAL)
            if status == QC_OK:
                status = QC_SUSPECT_LOWSIGNAL
        return status, flags


def save_segmentation_overlay(
    original: np.ndarray,
    instances: np.ndarray,
    output_path: Path,
    alpha: float = 0.5,
    draw_outlines: bool = True,
    outline_color: tuple = (255, 255, 0),
    outline_thickness: int = 2,
) -> None:
    """
    Save a colored overlay visualization.

    Each cell gets a randomized (but reproducible) fill color plus a bright outline, so
    touching cells are always visually distinct — an ordered colormap gives adjacent cells
    near-identical colors and makes crowded regions look like one blob.

    Args:
        original: Original image (RGB)
        instances: Instance segmentation mask
        output_path: Path to save the overlay
        alpha: Fill transparency (0-1)
        draw_outlines: Draw a boundary on every cell (default True)
        outline_color: RGB outline color (default yellow)
        outline_thickness: Outline width in px (default 2)
    """
    # Defensive: if a channels-first (C,H,W) array is passed, move channels last so the
    # mask (H,W) indexing below is valid.
    if original.ndim == 3 and original.shape[0] in (1, 2, 3, 4) and \
            original.shape[1] > 4 and original.shape[2] > 4:
        original = np.transpose(original, (1, 2, 0))

    # Ensure uint8 for original
    if original.dtype == np.uint16:
        actual_max = original.max() if original.max() > 0 else 1
        original_uint8 = cv2.convertScaleAbs(original, alpha=(255.0 / actual_max))
    elif original.dtype != np.uint8:
        actual_max = original.max() if original.max() > 0 else 1
        original_uint8 = cv2.convertScaleAbs(original.astype(np.float32), alpha=(255.0 / actual_max))
    else:
        original_uint8 = original.copy()

    # Ensure RGB
    if len(original_uint8.shape) == 2:
        original_uint8 = cv2.cvtColor(original_uint8, cv2.COLOR_GRAY2RGB)
    elif original_uint8.shape[2] == 1:
        original_uint8 = cv2.cvtColor(original_uint8[:, :, 0], cv2.COLOR_GRAY2RGB)
    elif original_uint8.shape[2] == 2:
        # 2-channel input: pad to RGB for visualization
        pad = np.zeros_like(original_uint8[:, :, :1])
        original_uint8 = np.concatenate([original_uint8, pad], axis=2)
    elif original_uint8.shape[2] > 3:
        original_uint8 = original_uint8[:, :, :3]

    overlay = original_uint8.copy()

    # Get unique organoid IDs
    unique_ids = np.unique(instances)
    unique_ids = unique_ids[unique_ids > 0]

    if len(unique_ids) > 0:
        # Randomized, reproducible per-cell colors. Adjacent cells get consecutive label IDs,
        # so an ordered colormap makes them look alike; a shuffled palette avoids that. Fill is
        # vectorized (palette lookup) rather than a per-object loop.
        max_id = int(instances.max())
        rng = np.random.default_rng(0)
        palette = rng.integers(64, 256, size=(max_id + 1, 3), dtype=np.uint8)
        cell_mask = instances > 0
        overlay[cell_mask] = palette[instances[cell_mask]]

        blended = cv2.addWeighted(original_uint8, 1 - alpha, overlay, alpha, 0)

        if draw_outlines:
            # Bright boundary on every cell so touching cells are always separable.
            boundaries = find_boundaries(instances, mode='inner')
            if outline_thickness > 1:
                k = np.ones((outline_thickness, outline_thickness), np.uint8)
                boundaries = cv2.dilate(boundaries.astype(np.uint8), k).astype(bool)
            blended[boundaries] = np.array(outline_color, dtype=np.uint8)
    else:
        blended = original_uint8

    # Save (convert RGB to BGR for OpenCV)
    imwrite(output_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))


def save_binary_mask(instances: np.ndarray, output_path: Path) -> None:
    """Save binary mask (white organoids on black background)."""
    mask_binary = (instances > 0).astype(np.uint8) * 255
    imwrite(output_path, mask_binary)


def save_instance_mask(instances: np.ndarray, output_path: Path) -> None:
    """Save instance segmentation mask as 16-bit PNG (each cell = unique ID)."""
    imwrite(output_path, instances.astype(np.uint16))
