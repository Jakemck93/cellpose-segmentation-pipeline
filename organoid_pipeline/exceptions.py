"""
Custom exception hierarchy for organoid segmentation pipeline.

Exception Categories:
- ValidationError: Pre-processing failures (fail fast before GPU load)
- ProcessingError: During-processing failures (may continue with other images)
- ResourceError: Terminal failures (GPU, model loading)
"""

from typing import Optional, Dict, Any


class OrganoidPipelineError(Exception):
    """Base exception for all pipeline errors."""

    def __init__(self, message: str, context: Optional[Dict[str, Any]] = None):
        self.message = message
        self.context = context or {}
        super().__init__(self.message)

    def __str__(self) -> str:
        if self.context:
            context_str = ", ".join(f"{k}={v}" for k, v in self.context.items())
            return f"{self.message} [{context_str}]"
        return self.message


# =============================================================================
# Validation Errors - Fail fast before GPU/model loading
# =============================================================================

class ValidationError(OrganoidPipelineError):
    """Base class for validation failures."""
    pass


class ImageValidationError(ValidationError):
    """Image file validation failed."""

    def __init__(self, path: str, reason: str, **kwargs):
        self.path = path
        self.reason = reason
        super().__init__(
            f"Invalid image '{path}': {reason}",
            context={"path": path, **kwargs}
        )


class ConfigurationError(ValidationError):
    """Configuration file or parameter validation failed."""

    def __init__(self, param: str, reason: str, **kwargs):
        self.param = param
        self.reason = reason
        super().__init__(
            f"Configuration error for '{param}': {reason}",
            context={"param": param, **kwargs}
        )


class PlateMapValidationError(ValidationError):
    """Plate map file validation failed (for legacy plate-map mode)."""

    def __init__(self, path: str, reason: str, **kwargs):
        self.path = path
        self.reason = reason
        super().__init__(
            f"Invalid plate map '{path}': {reason}",
            context={"path": path, **kwargs}
        )


# =============================================================================
# Processing Errors - May continue with other images
# =============================================================================

class ProcessingError(OrganoidPipelineError):
    """Base class for processing failures."""
    pass


class SegmentationError(ProcessingError):
    """Segmentation model failed on an image."""

    def __init__(self, image_name: str, reason: str, **kwargs):
        self.image_name = image_name
        self.reason = reason
        super().__init__(
            f"Segmentation failed for '{image_name}': {reason}",
            context={"image_name": image_name, **kwargs}
        )


class ImageLoadError(ProcessingError):
    """Failed to load an image file."""

    def __init__(self, path: str, reason: str, **kwargs):
        self.path = path
        self.reason = reason
        super().__init__(
            f"Failed to load image '{path}': {reason}",
            context={"path": path, **kwargs}
        )


class ImageProcessingError(ProcessingError):
    """Failed during image preprocessing."""

    def __init__(self, image_name: str, stage: str, reason: str, **kwargs):
        self.image_name = image_name
        self.stage = stage
        self.reason = reason
        super().__init__(
            f"Processing failed for '{image_name}' at {stage}: {reason}",
            context={"image_name": image_name, "stage": stage, **kwargs}
        )


# =============================================================================
# Resource Errors - Terminal failures
# =============================================================================

class ResourceError(OrganoidPipelineError):
    """Resource availability issues."""
    pass


class ModelLoadError(ResourceError):
    """Failed to load segmentation model."""

    def __init__(self, model_type: str, reason: str, **kwargs):
        self.model_type = model_type
        self.reason = reason
        super().__init__(
            f"Failed to load model '{model_type}': {reason}",
            context={"model_type": model_type, **kwargs}
        )


class GPUError(ResourceError):
    """GPU not available or insufficient memory."""

    def __init__(self, requested_device: str, reason: str, **kwargs):
        self.requested_device = requested_device
        self.reason = reason
        super().__init__(
            f"GPU error ({requested_device}): {reason}",
            context={"requested_device": requested_device, **kwargs}
        )
