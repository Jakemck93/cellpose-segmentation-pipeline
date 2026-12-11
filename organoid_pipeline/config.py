"""
Configuration management with YAML support and CLI argument parsing.

Supports:
- Loading from YAML config files
- Building from CLI arguments
- Default values for all settings
- Optional plate-map mode for legacy workflow
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, List, Any, Dict
import yaml


@dataclass
class SegmentationConfig:
    """Segmentation model and filtering settings."""

    model_type: str = "cpsam"  # Cellpose 4.x built-in (Cellpose-SAM), or a custom model path
    gpu: bool = True  # Use GPU if available (cellpose auto-fallback)
    # Cellpose-SAM uses bfloat16 by default, which Turing GPUs (GTX2080TI) and some
    # CPU/MPS setups don't support. None = Cellpose default (True); set False to force fp32.
    use_bfloat16: Optional[bool] = None

    # Cellpose detection parameters
    diameter: Optional[float] = None  # Object diameter in px (None = auto-estimate).
    # NOTE: leaving this None lets Cellpose re-estimate scale per frame, which is a
    # major source of over-segmentation on heterogeneous data — set it per experiment.
    flow_threshold: float = 0.4  # Mask quality (higher = stricter)
    cellprob_threshold: float = 0.0  # Detection sensitivity (lower = more)
    min_size: Optional[int] = None  # Min mask size in px at the MODEL level (None = Cellpose default 15)
    niter: Optional[int] = None  # Dynamics iterations (None = Cellpose default; was hardcoded 200)
    augment: bool = False  # Test-time augmentation (4x flip/rotate); ~2-4x slower, off by default

    # Channel handling. Cellpose-SAM (4.x) is agnostic to which wavelength is in each
    # channel — what matters is which channel(s) we hand it. `segment_channels` selects
    # the channel index/indices (from a multi-channel image) to feed the model.
    segment_channels: Optional[List[int]] = None  # e.g. [2] = segment on the 3rd channel; None = use all

    # Normalization. Cellpose normalizes internally with per-channel percentiles; we feed
    # it FULL bit-depth float (no lossy 8-bit pre-cast) so faint signal is preserved.
    normalize: bool = True
    normalize_percentile_low: float = 1.0
    normalize_percentile_high: float = 99.0

    # Preprocessing
    invert: bool = False  # Invert intensities (for brightfield / dark objects on bright bg)

    # Area filtering
    min_area: int = 200  # Minimum object area in pixels (post-segmentation filter)
    min_area_frac: Optional[float] = None  # If set, min_area = frac * image_pixels (scales across image sizes)
    max_area: Optional[int] = None  # Maximum area in px (None = no absolute limit)
    max_area_frac: float = 0.6  # Drop objects larger than this fraction of the image (background)

    # Edge exclusion
    edge_margin: int = 10  # Pixels from edge to exclude

    # Well-edge masking (drops out-of-well debris). Off by default — tune per dataset.
    use_well_mask: bool = False

    # QC flagging thresholds (surface dubious frames instead of silently calling them OK)
    overseg_count_threshold: Optional[int] = None  # Flag SUSPECT_OVERSEG above this count (None = off)
    lowsignal_max_frac: float = 0.0  # Flag SUSPECT_LOWSIGNAL if image max < frac*dtype_max (0 = off)

    # Reproducibility
    seed: Optional[int] = None  # Seed numpy/torch before inference (None = unseeded)


@dataclass
class ProcessingConfig:
    """Processing behavior settings."""

    save_masks: bool = True  # Save binary mask images
    save_overlays: bool = True  # Save colored overlay images
    continue_on_error: bool = True  # Continue if individual images fail
    dry_run: bool = False  # Validate without processing
    verbose: bool = False  # Extra logging output


@dataclass
class OutputConfig:
    """Output file settings."""

    output_dir: Path = field(default_factory=lambda: Path("./results"))
    csv_filename: str = "summary.csv"
    masks_subdir: str = "masks"
    log_filename: str = "processing.log"


@dataclass
class PlateConfig:
    """Plate layout configuration (for legacy plate-map mode)."""

    plate_number: int = 1
    rows: List[str] = field(default_factory=lambda: ['B', 'C', 'D', 'E', 'F', 'G'])
    columns: List[int] = field(default_factory=lambda: list(range(2, 12)))
    replicates: List[str] = field(default_factory=lambda: ['A', 'B', 'C', 'D'])

    @property
    def expected_wells(self) -> int:
        """Number of wells in the plate layout."""
        return len(self.rows) * len(self.columns)

    @property
    def well_mapping(self) -> List[str]:
        """Generate well names in order (B2, B3, ..., G11)."""
        wells = []
        for row in self.rows:
            for col in self.columns:
                wells.append(f"{row}{col}")
        return wells


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""

    # Core settings
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    # Optional plate-map mode
    plate_map_path: Optional[Path] = None
    plate: Optional[PlateConfig] = None

    # Input handling
    treat_as_stack: bool = False  # Treat TIFF files as multi-frame stacks

    # Experiment metadata (optional)
    experiment_name: Optional[str] = None

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> 'PipelineConfig':
        """Load configuration from YAML file."""
        with open(yaml_path) as f:
            data = yaml.safe_load(f)

        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> 'PipelineConfig':
        """Create configuration from dictionary."""
        # Parse nested configs
        seg_data = data.get('segmentation', {})
        proc_data = data.get('processing', {})
        out_data = data.get('output', {})
        plate_data = data.get('plate', None)

        segmentation = SegmentationConfig(**seg_data) if seg_data else SegmentationConfig()
        processing = ProcessingConfig(**proc_data) if proc_data else ProcessingConfig()

        # Handle output config with Path conversion
        if out_data:
            if 'output_dir' in out_data:
                out_data['output_dir'] = Path(out_data['output_dir'])
            output = OutputConfig(**out_data)
        else:
            output = OutputConfig()

        # Handle plate config if present
        plate = None
        if plate_data:
            plate = PlateConfig(**plate_data)

        # Handle plate_map_path
        plate_map_path = None
        if 'plate_map_path' in data and data['plate_map_path']:
            plate_map_path = Path(data['plate_map_path'])

        return cls(
            segmentation=segmentation,
            processing=processing,
            output=output,
            plate_map_path=plate_map_path,
            plate=plate,
            treat_as_stack=data.get('treat_as_stack', False),
            experiment_name=data.get('experiment_name', None)
        )

    @classmethod
    def from_cli_args(cls, args) -> 'PipelineConfig':
        """Create configuration from CLI arguments."""
        segmentation = SegmentationConfig(
            model_type=getattr(args, 'model', 'cyto3'),
            gpu=getattr(args, 'gpu', True),
            min_area=getattr(args, 'min_area', 200),
            diameter=getattr(args, 'diameter', None),
            cellprob_threshold=getattr(args, 'cellprob_threshold', 0.0),
            flow_threshold=getattr(args, 'flow_threshold', 0.4),
            invert=getattr(args, 'invert', False),
        )

        processing = ProcessingConfig(
            save_masks=getattr(args, 'save_masks', True),
            save_overlays=getattr(args, 'save_overlays', True),
            continue_on_error=getattr(args, 'continue_on_error', True),
            dry_run=getattr(args, 'dry_run', False),
            verbose=getattr(args, 'verbose', False),
        )

        output = OutputConfig(
            output_dir=Path(getattr(args, 'output', './results')),
        )

        # Handle plate-map mode
        plate_map_path = None
        plate = None
        if getattr(args, 'plate_map', None):
            plate_map_path = Path(args.plate_map)
            plate_num = getattr(args, 'plate', 1)
            plate = PlateConfig(plate_number=plate_num)

        return cls(
            segmentation=segmentation,
            processing=processing,
            output=output,
            plate_map_path=plate_map_path,
            plate=plate,
            treat_as_stack=getattr(args, 'stack', False),
            experiment_name=getattr(args, 'experiment_name', None),
        )

    def to_yaml(self, path: Path) -> None:
        """Export configuration to YAML file."""
        data = self._to_dict()
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def _to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for YAML export."""
        data = {
            'segmentation': asdict(self.segmentation),
            'processing': asdict(self.processing),
            'output': {
                'output_dir': str(self.output.output_dir),
                'csv_filename': self.output.csv_filename,
                'masks_subdir': self.output.masks_subdir,
                'log_filename': self.output.log_filename,
            },
        }

        if self.plate_map_path:
            data['plate_map_path'] = str(self.plate_map_path)

        if self.plate:
            data['plate'] = asdict(self.plate)

        if self.treat_as_stack:
            data['treat_as_stack'] = True

        if self.experiment_name:
            data['experiment_name'] = self.experiment_name

        return data

    @property
    def is_plate_mode(self) -> bool:
        """Check if running in plate-map mode."""
        return self.plate_map_path is not None and self.plate is not None


def generate_sample_config() -> str:
    """Generate a sample YAML configuration string."""
    return """# Organoid Segmentation Pipeline Configuration
# =============================================

# Segmentation model settings (Cellpose 4.x / Cellpose-SAM)
segmentation:
  model_type: "cpsam"         # cpsam (Cellpose-SAM built-in), or a custom fine-tuned model path
  gpu: true                   # Use GPU if available (auto-fallback to CPU)
  use_bfloat16: null          # null = Cellpose default (true); false forces fp32 (GTX2080TI/CPU)
  diameter: null              # Object diameter in px. SET THIS per experiment to curb over-seg
                              # (null = auto-estimate, which fragments debris on mixed data)
  flow_threshold: 0.4         # Mask quality (higher = stricter)
  cellprob_threshold: 0.0     # Detection sensitivity (lower = more)
  min_size: null              # Min mask size in px at the model level (null = Cellpose default 15)
  niter: null                 # Dynamics iterations (null = Cellpose default)
  augment: false              # Test-time augmentation (4x slower; off by default)
  segment_channels: null      # Channel index/indices to segment on, e.g. [2] or [0, 2] (null = all)
  normalize: true             # Per-channel percentile normalization (done by Cellpose at full depth)
  normalize_percentile_low: 1.0
  normalize_percentile_high: 99.0
  invert: false               # Invert intensities (brightfield / dark-on-bright)
  min_area: 200               # Minimum object area in pixels (post-filter)
  min_area_frac: null         # If set, min_area = frac * image_pixels (scales across image sizes)
  max_area: null              # Maximum area in px (null = no absolute limit)
  max_area_frac: 0.6          # Drop objects larger than this fraction of the image (background)
  edge_margin: 10             # Pixels from edge to exclude (0 = keep border objects)
  use_well_mask: false        # Drop out-of-well debris (tune per dataset)
  overseg_count_threshold: null  # Flag frames with object count above this as SUSPECT_OVERSEG
  lowsignal_max_frac: 0.0     # Flag frames whose max < frac*dtype_max as SUSPECT_LOWSIGNAL (0 = off)
  seed: null                  # Seed numpy/torch before inference (null = unseeded)

# Processing behavior
processing:
  save_masks: true            # Save binary mask images
  save_overlays: true         # Save colored overlay images
  continue_on_error: true     # Continue if individual images fail
  dry_run: false              # Validate without processing
  verbose: false              # Extra logging output

# Output settings
output:
  output_dir: "./results"
  csv_filename: "summary.csv"
  masks_subdir: "masks"
  log_filename: "processing.log"

# Treat TIFF files as multi-frame stacks
treat_as_stack: false

# Experiment name (optional, for logging)
experiment_name: null

# ----- OPTIONAL: Plate-map mode -----
# Uncomment to enable legacy plate-map workflow:
#
# plate_map_path: "./plate_map.xlsx"
# plate:
#   plate_number: 1
#   rows: ['B', 'C', 'D', 'E', 'F', 'G']
#   columns: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
#   replicates: ['A', 'B', 'C', 'D']
"""
