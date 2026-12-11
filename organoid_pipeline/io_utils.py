"""
Image I/O utilities for flexible input handling.

Supports:
- Single images (TIFF, PNG, JPG)
- Multi-frame TIFF stacks
- Directories of images
- Glob patterns
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Iterator, Union
import numpy as np
from PIL import Image
import logging

from .exceptions import ImageLoadError, ImageValidationError

logger = logging.getLogger(__name__)

# Supported image extensions
IMAGE_EXTENSIONS = {'.tiff', '.tif', '.png', '.jpg', '.jpeg', '.bmp'}


@dataclass
class ImageSource:
    """Unified representation of an image source."""

    path: Path  # Source file path
    name: str  # Display name (filename or filename:frame)
    frame_index: Optional[int] = None  # Frame index if from TIFF stack
    image_data: Optional[np.ndarray] = None  # Loaded image data (lazy loaded)

    @property
    def is_loaded(self) -> bool:
        """Check if image data has been loaded."""
        return self.image_data is not None

    def __repr__(self) -> str:
        loaded = "loaded" if self.is_loaded else "not loaded"
        if self.frame_index is not None:
            return f"ImageSource({self.path.name}:frame{self.frame_index}, {loaded})"
        return f"ImageSource({self.path.name}, {loaded})"


def is_image_file(path: Path) -> bool:
    """Check if a path is a supported image file."""
    return path.suffix.lower() in IMAGE_EXTENSIONS


def discover_images(path: Union[str, Path]) -> List[Path]:
    """
    Discover image files from a path.

    Args:
        path: Can be a single file, directory, or glob pattern

    Returns:
        List of image file paths
    """
    path = Path(path)

    # Single file
    if path.is_file():
        if is_image_file(path):
            return [path]
        else:
            raise ImageValidationError(
                str(path),
                f"Unsupported file type '{path.suffix}'. "
                f"Supported: {', '.join(IMAGE_EXTENSIONS)}"
            )

    # Directory - find all images
    if path.is_dir():
        images = []
        for ext in IMAGE_EXTENSIONS:
            images.extend(path.glob(f"*{ext}"))
            images.extend(path.glob(f"*{ext.upper()}"))
        # Remove duplicates and macOS "._" metadata files (not images, despite the extension); sort
        images = sorted(p for p in set(images) if not p.name.startswith("._"))
        if not images:
            raise ImageValidationError(
                str(path),
                "No image files found in directory"
            )
        return images

    # Glob pattern (contains * or ?)
    if '*' in str(path) or '?' in str(path):
        # Get parent directory and pattern
        parent = path.parent if path.parent != path else Path('.')
        pattern = path.name
        images = sorted(parent.glob(pattern))
        images = [p for p in images if is_image_file(p) and not p.name.startswith("._")]
        if not images:
            raise ImageValidationError(
                str(path),
                "No image files match the pattern"
            )
        return images

    # Path doesn't exist
    raise ImageValidationError(str(path), "Path does not exist")


def load_image(path: Path) -> np.ndarray:
    """
    Load a single image file.

    Args:
        path: Path to image file

    Returns:
        Image as numpy array (RGB, uint8 or uint16)
    """
    try:
        with Image.open(path) as img:
            # Convert to numpy, preserving bit depth
            img_array = np.array(img)

            # Handle grayscale -> RGB conversion
            if len(img_array.shape) == 2:
                img_array = np.stack([img_array, img_array, img_array], axis=2)
            elif len(img_array.shape) == 3 and img_array.shape[2] == 1:
                img_array = np.repeat(img_array, 3, axis=2)
            elif len(img_array.shape) == 3 and img_array.shape[2] == 4:
                # RGBA -> RGB
                img_array = img_array[:, :, :3]

            logger.debug(
                f"Loaded {path.name}: shape={img_array.shape}, "
                f"dtype={img_array.dtype}, range={img_array.min()}-{img_array.max()}"
            )

            return img_array

    except Exception as e:
        raise ImageLoadError(str(path), str(e))


def load_tiff_stack(path: Path) -> List[np.ndarray]:
    """
    Load a multi-frame TIFF stack.

    Uses tifffile for reliable handling of large multi-frame TIFFs.

    Args:
        path: Path to TIFF file

    Returns:
        List of images (one per frame)
    """
    try:
        import tifffile
    except ImportError:
        raise ImageLoadError(str(path), "tifffile not installed. Install with: pip install tifffile")

    try:
        stack = tifffile.imread(str(path))
        logger.debug(f"TIFF stack raw shape: {stack.shape}, dtype: {stack.dtype}")

        # Handle different shapes:
        #   (frames, H, W) - grayscale stack
        #   (frames, H, W, C) - RGB stack
        #   (H, W) or (H, W, C) - single frame
        if stack.ndim == 2:
            # Single grayscale frame
            frames = [stack]
        elif stack.ndim == 3:
            if stack.shape[2] in (3, 4):
                # Single RGB/RGBA frame: (H, W, C)
                frames = [stack]
            else:
                # Grayscale stack: (frames, H, W)
                frames = [stack[i] for i in range(stack.shape[0])]
        elif stack.ndim == 4:
            # RGB stack: (frames, H, W, C)
            frames = [stack[i] for i in range(stack.shape[0])]
        else:
            raise ImageLoadError(str(path), f"Unexpected TIFF shape: {stack.shape}")

        logger.info(f"Loaded TIFF stack {path.name}: {len(frames)} frames")
        return frames

    except ImageLoadError:
        raise
    except Exception as e:
        raise ImageLoadError(str(path), f"Failed to read TIFF stack: {e}")


def get_tiff_frame_count(path: Path) -> int:
    """Get the number of frames in a TIFF file without loading all data."""
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tif:
            # Use series shape for ImageJ hyperstacks where all frames
            # are packed into a single page
            if tif.series:
                shape = tif.series[0].shape
                # (frames, H, W, C) or (frames, H, W)
                if len(shape) == 4 and shape[0] > 1:
                    return shape[0]
                if len(shape) == 3 and shape[2] not in (3, 4) and shape[0] > 1:
                    return shape[0]
            return len(tif.pages)
    except ImportError:
        # Fallback to Pillow
        try:
            with Image.open(path) as img:
                frame_count = 0
                while True:
                    try:
                        img.seek(frame_count)
                        frame_count += 1
                    except EOFError:
                        break
                return frame_count
        except Exception as e:
            raise ImageLoadError(str(path), f"Failed to read TIFF: {e}")
    except Exception as e:
        raise ImageLoadError(str(path), f"Failed to read TIFF: {e}")


def create_image_sources(
    inputs: List[Union[str, Path]],
    treat_as_stack: bool = False
) -> List[ImageSource]:
    """
    Create ImageSource objects from input paths.

    Args:
        inputs: List of paths (files, directories, or patterns)
        treat_as_stack: If True, TIFF files are treated as multi-frame stacks

    Returns:
        List of ImageSource objects (not yet loaded)
    """
    sources = []

    for input_path in inputs:
        # Discover image files
        image_paths = discover_images(input_path)

        for img_path in image_paths:
            # Check if this is a TIFF stack
            if treat_as_stack and img_path.suffix.lower() in {'.tiff', '.tif'}:
                frame_count = get_tiff_frame_count(img_path)

                if frame_count > 1:
                    # Create one source per frame
                    for i in range(frame_count):
                        sources.append(ImageSource(
                            path=img_path,
                            name=f"{img_path.stem}_frame{i:03d}",
                            frame_index=i
                        ))
                else:
                    # Single frame TIFF
                    sources.append(ImageSource(
                        path=img_path,
                        name=img_path.stem
                    ))
            else:
                # Regular image
                sources.append(ImageSource(
                    path=img_path,
                    name=img_path.stem
                ))

    return sources


def load_image_source(source: ImageSource) -> ImageSource:
    """
    Load image data for an ImageSource.

    Args:
        source: ImageSource to load

    Returns:
        Same ImageSource with image_data populated
    """
    if source.frame_index is not None:
        # Load specific frame from TIFF stack using memory-mapped access
        try:
            import tifffile
            with tifffile.TiffFile(str(source.path)) as tif:
                series = tif.series[0]
                data = series.asarray(out='memmap')
                if source.frame_index >= data.shape[0]:
                    raise ImageLoadError(
                        str(source.path),
                        f"Frame {source.frame_index} does not exist (only {data.shape[0]} frames)"
                    )
                # Copy single frame into memory, then discard the memmap
                source.image_data = np.array(data[source.frame_index])
                del data
        except ImportError:
            frames = load_tiff_stack(source.path)
            if source.frame_index >= len(frames):
                raise ImageLoadError(
                    str(source.path),
                    f"Frame {source.frame_index} does not exist (only {len(frames)} frames)"
                )
            source.image_data = frames[source.frame_index]
    else:
        # Load single image
        source.image_data = load_image(source.path)

    return source


def iterate_images(
    inputs: List[Union[str, Path]],
    treat_as_stack: bool = False
) -> Iterator[ImageSource]:
    """
    Iterate over images, loading them one at a time.

    This is memory-efficient for large datasets as it doesn't
    load all images at once.

    Args:
        inputs: List of paths
        treat_as_stack: Treat TIFFs as stacks

    Yields:
        ImageSource objects with loaded image data
    """
    sources = create_image_sources(inputs, treat_as_stack)

    for source in sources:
        yield load_image_source(source)
