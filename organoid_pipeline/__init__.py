"""
Organoid Segmentation Pipeline

A general-purpose tool for segmenting organoids from microscopy images.

Example usage:
    from organoid_pipeline import OrganoidSegmenter, SegmentationConfig

    config = SegmentationConfig(model_type="cyto3", gpu=True)
    segmenter = OrganoidSegmenter(config)
    segmenter.initialize()

    result = segmenter.segment(image)
    print(f"Found {result.organoid_count} organoids")
"""

from .config import (
    PipelineConfig,
    SegmentationConfig,
    ProcessingConfig,
    OutputConfig,
    PlateConfig,
    generate_sample_config,
)

from .segmenter import (
    OrganoidSegmenter,
    SegmentationResult,
    save_segmentation_overlay,
    save_binary_mask,
    save_instance_mask,
    QC_OK,
    QC_EMPTY,
    QC_SUSPECT_OVERSEG,
    QC_SUSPECT_LOWSIGNAL,
)

from . import metrics
from . import channels

from .io_utils import (
    ImageSource,
    discover_images,
    load_image,
    load_tiff_stack,
    create_image_sources,
    load_image_source,
    iterate_images,
)

from .validators import (
    PipelineValidator,
    ValidationResult,
    run_validation,
)

from .progress import (
    ProgressTracker,
    ImageResult,
    ProcessingStats,
    create_progress_tracker,
)

from .exceptions import (
    OrganoidPipelineError,
    ValidationError,
    ImageValidationError,
    ConfigurationError,
    PlateMapValidationError,
    ProcessingError,
    SegmentationError,
    ImageLoadError,
    ImageProcessingError,
    ResourceError,
    ModelLoadError,
    GPUError,
)

__version__ = "7.0.0"
__all__ = [
    # Config
    "PipelineConfig",
    "SegmentationConfig",
    "ProcessingConfig",
    "OutputConfig",
    "PlateConfig",
    "generate_sample_config",
    # Segmenter
    "OrganoidSegmenter",
    "SegmentationResult",
    "save_segmentation_overlay",
    "save_binary_mask",
    "save_instance_mask",
    "QC_OK",
    "QC_EMPTY",
    "QC_SUSPECT_OVERSEG",
    "QC_SUSPECT_LOWSIGNAL",
    "metrics",
    "channels",
    # I/O
    "ImageSource",
    "discover_images",
    "load_image",
    "load_tiff_stack",
    "create_image_sources",
    "load_image_source",
    "iterate_images",
    # Validation
    "PipelineValidator",
    "ValidationResult",
    "run_validation",
    # Progress
    "ProgressTracker",
    "ImageResult",
    "ProcessingStats",
    "create_progress_tracker",
    # Exceptions
    "OrganoidPipelineError",
    "ValidationError",
    "ImageValidationError",
    "ConfigurationError",
    "PlateMapValidationError",
    "ProcessingError",
    "SegmentationError",
    "ImageLoadError",
    "ImageProcessingError",
    "ResourceError",
    "ModelLoadError",
    "GPUError",
]
