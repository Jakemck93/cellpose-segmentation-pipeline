"""
Input validation for dry-run mode and pre-processing checks.

Validates all inputs before loading the GPU model to fail fast on errors.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

from .config import PipelineConfig
from .io_utils import discover_images, get_tiff_frame_count, IMAGE_EXTENSIONS
from .exceptions import (
    ValidationError,
    ImageValidationError,
    PlateMapValidationError,
    ConfigurationError,
)

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of validation checks."""

    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.valid

    def add_error(self, message: str) -> None:
        """Add an error and mark as invalid."""
        self.errors.append(message)
        self.valid = False

    def add_warning(self, message: str) -> None:
        """Add a warning (doesn't affect validity)."""
        self.warnings.append(message)

    def merge(self, other: 'ValidationResult') -> None:
        """Merge another validation result into this one."""
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.info.update(other.info)
        if not other.valid:
            self.valid = False


class PipelineValidator:
    """Validates pipeline inputs before processing."""

    def __init__(self, config: PipelineConfig, inputs: List[str]):
        self.config = config
        self.inputs = inputs

    def validate_all(self) -> ValidationResult:
        """Run all validation checks."""
        result = ValidationResult(valid=True)

        # Core validations
        result.merge(self.validate_inputs())
        result.merge(self.validate_device())
        result.merge(self.validate_output_directory())

        # Plate-map mode validations (if applicable)
        if self.config.is_plate_mode:
            result.merge(self.validate_plate_map())

        return result

    def validate_inputs(self) -> ValidationResult:
        """Validate input files/directories."""
        result = ValidationResult(valid=True)

        if not self.inputs:
            result.add_error("No input files or directories specified")
            return result

        total_images = 0
        image_info = []

        for input_path in self.inputs:
            path = Path(input_path)

            # Check existence
            if not path.exists():
                # Could be a glob pattern
                if '*' in str(path) or '?' in str(path):
                    try:
                        images = discover_images(path)
                        total_images += len(images)
                        image_info.append(f"Pattern '{input_path}': {len(images)} images")
                    except ImageValidationError as e:
                        result.add_error(f"Pattern '{input_path}': {e.reason}")
                else:
                    result.add_error(f"Path does not exist: {input_path}")
                continue

            # Single file
            if path.is_file():
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    result.add_error(
                        f"Unsupported file type '{path.suffix}' for {path.name}. "
                        f"Supported: {', '.join(IMAGE_EXTENSIONS)}"
                    )
                else:
                    # Check TIFF stack info
                    if self.config.treat_as_stack and path.suffix.lower() in {'.tiff', '.tif'}:
                        try:
                            frame_count = get_tiff_frame_count(path)
                            total_images += frame_count
                            image_info.append(f"{path.name}: {frame_count} frames (TIFF stack)")
                        except Exception as e:
                            result.add_error(f"Cannot read TIFF {path.name}: {e}")
                    else:
                        total_images += 1
                        image_info.append(f"{path.name}: single image")

            # Directory
            elif path.is_dir():
                try:
                    images = discover_images(path)
                    total_images += len(images)
                    image_info.append(f"Directory '{path.name}': {len(images)} images")
                except ImageValidationError as e:
                    result.add_error(f"Directory '{path.name}': {e.reason}")

        result.info['total_images'] = total_images
        result.info['image_sources'] = image_info

        if total_images == 0:
            result.add_error("No valid images found in inputs")

        return result

    def validate_device(self) -> ValidationResult:
        """Validate compute device availability."""
        result = ValidationResult(valid=True)

        gpu = self.config.segmentation.gpu

        try:
            import torch

            result.info['torch_version'] = torch.__version__
            cuda_available = torch.cuda.is_available()
            mps_available = getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()
            result.info['cuda_available'] = cuda_available
            result.info['mps_available'] = mps_available

            if gpu:
                if cuda_available:
                    result.info['cuda_device'] = torch.cuda.get_device_name(0)
                    mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    result.info['cuda_memory_gb'] = round(mem_gb, 1)
                elif mps_available:
                    result.add_warning(
                        "CUDA not available, but MPS (Apple Metal) detected. "
                        "Cellpose will use MPS acceleration."
                    )
                else:
                    result.add_warning(
                        "GPU requested but no CUDA or MPS device found. "
                        "Cellpose will fall back to CPU. This may be slow for large datasets."
                    )
            else:
                result.add_warning(
                    "GPU disabled (gpu=false). Processing may be slow for large datasets."
                )

        except ImportError:
            result.add_error("PyTorch not installed. Please install with: pip install torch")

        return result

    def validate_output_directory(self) -> ValidationResult:
        """Validate output directory."""
        result = ValidationResult(valid=True)

        output_dir = self.config.output.output_dir

        # Check if parent exists
        if not output_dir.parent.exists():
            result.add_error(
                f"Parent directory for output does not exist: {output_dir.parent}"
            )
            return result

        # Check if output exists and is not empty
        if output_dir.exists():
            existing_files = list(output_dir.glob("*"))
            if existing_files:
                result.add_warning(
                    f"Output directory already exists with {len(existing_files)} files. "
                    "Existing files may be overwritten."
                )

        # Check write permissions
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            test_file = output_dir / ".write_test"
            test_file.touch()
            test_file.unlink()
        except PermissionError:
            result.add_error(f"No write permission for output directory: {output_dir}")
        except Exception as e:
            result.add_error(f"Cannot create output directory: {e}")

        result.info['output_dir'] = str(output_dir.absolute())

        return result

    def validate_plate_map(self) -> ValidationResult:
        """Validate plate map file (for legacy plate-map mode)."""
        result = ValidationResult(valid=True)

        plate_map_path = self.config.plate_map_path

        if not plate_map_path:
            result.add_error("Plate-map mode enabled but no plate_map_path specified")
            return result

        if not plate_map_path.exists():
            result.add_error(f"Plate map file not found: {plate_map_path}")
            return result

        if plate_map_path.suffix.lower() not in {'.xlsx', '.xls'}:
            result.add_error(
                f"Plate map must be an Excel file (.xlsx or .xls), got: {plate_map_path.suffix}"
            )
            return result

        # Try to load and validate structure
        try:
            import pandas as pd
            df = pd.read_excel(plate_map_path, header=None)

            result.info['plate_map_shape'] = df.shape

            # Check minimum dimensions
            plate = self.config.plate
            expected_rows = len(plate.rows)
            expected_cols = len(plate.columns)

            if df.shape[0] < expected_rows:
                result.add_error(
                    f"Plate map has {df.shape[0]} rows, expected at least {expected_rows}"
                )

            if df.shape[1] < expected_cols + 1:
                result.add_error(
                    f"Plate map has {df.shape[1]} columns, expected at least {expected_cols + 1}"
                )

            # Count knockouts
            knockouts = set()
            empty_wells = 0

            for row_idx in range(min(expected_rows, df.shape[0])):
                for col_idx in range(1, min(expected_cols + 1, df.shape[1])):
                    val = df.iloc[row_idx, col_idx]
                    if pd.isna(val) or str(val).strip() == "":
                        empty_wells += 1
                    else:
                        knockouts.add(str(val).strip())

            result.info['knockouts'] = sorted(list(knockouts))
            result.info['knockout_count'] = len(knockouts)
            result.info['empty_wells'] = empty_wells

            if empty_wells > 0:
                result.add_warning(
                    f"Plate map has {empty_wells} empty wells (will default to 'tdTomato')"
                )

            # Check for control
            has_control = any(('ctrl' in k.lower() or 'control' in k.lower()) for k in knockouts)
            if not has_control:
                result.add_warning(
                    "No control condition (a name containing 'ctrl' or 'control') found in plate map. "
                    "Comparisons against a control will have nothing to compare to."
                )

        except ImportError:
            result.add_error("pandas not installed. Required for plate-map mode.")
        except Exception as e:
            result.add_error(f"Failed to read plate map: {e}")

        return result


def run_validation(
    config: PipelineConfig,
    inputs: List[str],
    verbose: bool = True
) -> ValidationResult:
    """
    Run all validations and print results.

    Args:
        config: Pipeline configuration
        inputs: List of input paths
        verbose: Print detailed output

    Returns:
        ValidationResult
    """
    validator = PipelineValidator(config, inputs)
    result = validator.validate_all()

    if verbose:
        print("\n" + "=" * 60)
        print("INPUT VALIDATION")
        print("=" * 60 + "\n")

        # Print info
        if result.info:
            print("Configuration Summary:")
            if 'total_images' in result.info:
                print(f"  Total images to process: {result.info['total_images']}")
            if 'image_sources' in result.info:
                for src in result.info['image_sources']:
                    print(f"    - {src}")
            if 'cuda_device' in result.info:
                print(f"  GPU: {result.info['cuda_device']} ({result.info.get('cuda_memory_gb', '?')} GB)")
            elif result.info.get('cuda_available'):
                print("  GPU: CUDA available")
            if 'output_dir' in result.info:
                print(f"  Output: {result.info['output_dir']}")
            if 'knockouts' in result.info:
                print(f"  Knockouts: {result.info['knockouts']}")
            print()

        # Print warnings
        if result.warnings:
            print("Warnings:")
            for w in result.warnings:
                print(f"  [!] {w}")
            print()

        # Print errors
        if result.errors:
            print("Errors:")
            for e in result.errors:
                print(f"  [X] {e}")
            print()

        # Summary
        if result.valid:
            print("[OK] All validation checks passed - ready for processing\n")
        else:
            print(f"[FAILED] Validation failed with {len(result.errors)} error(s)\n")

    return result
