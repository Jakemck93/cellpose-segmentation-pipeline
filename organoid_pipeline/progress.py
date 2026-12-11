"""
Progress tracking with tqdm and structured JSONL logging.

Provides:
- Real-time progress bars during processing
- Structured log output (JSONL) for cluster job monitoring
- Processing statistics and summaries
"""

import json
import time
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from tqdm import tqdm

logger = logging.getLogger(__name__)


@dataclass
class ImageResult:
    """Result for a single processed image."""

    name: str  # Image name/identifier
    status: str  # run status: 'success', 'failed', 'skipped'
    organoid_count: int = 0
    avg_size: float = 0.0
    total_area: float = 0.0
    coverage_percent: float = 0.0
    processing_time_seconds: float = 0.0
    error_message: Optional[str] = None
    qc_status: str = "ok"  # segmentation QC: ok / empty / suspect_overseg / suspect_lowsignal
    qc_flags: Optional[List[str]] = None  # all QC flags raised

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for CSV/JSON output."""
        return {
            'image_name': self.name,
            'status': self.status,
            'qc_status': self.qc_status,
            'qc_flags': ';'.join(self.qc_flags) if self.qc_flags else '',
            'organoid_count': self.organoid_count,
            'avg_size': round(self.avg_size, 2),
            'total_area': round(self.total_area, 2),
            'coverage_percent': round(self.coverage_percent, 2),
            'processing_time_seconds': round(self.processing_time_seconds, 2),
            'error': self.error_message or ''
        }


@dataclass
class ProcessingStats:
    """Aggregate statistics for a processing run."""

    total_images: int = 0
    processed: int = 0
    successful: int = 0
    failed: int = 0
    skipped: int = 0
    total_organoids: int = 0
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None

    @property
    def elapsed_seconds(self) -> float:
        """Elapsed processing time in seconds."""
        end = self.end_time or time.time()
        return end - self.start_time

    @property
    def success_rate(self) -> float:
        """Success rate as a fraction (0-1)."""
        if self.processed == 0:
            return 0.0
        return self.successful / self.processed

    @property
    def images_per_second(self) -> float:
        """Processing throughput."""
        if self.elapsed_seconds == 0:
            return 0.0
        return self.processed / self.elapsed_seconds

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging/output."""
        return {
            'total_images': self.total_images,
            'processed': self.processed,
            'successful': self.successful,
            'failed': self.failed,
            'skipped': self.skipped,
            'success_rate': round(self.success_rate * 100, 1),
            'total_organoids': self.total_organoids,
            'elapsed_seconds': round(self.elapsed_seconds, 1),
            'images_per_second': round(self.images_per_second, 2)
        }


class ProgressTracker:
    """
    Tracks processing progress with tqdm and JSONL logging.

    Usage:
        tracker = ProgressTracker(output_dir, total_images=100)
        tracker.start()

        for image in images:
            result = process(image)
            tracker.update(result)

        tracker.finish()
        summary = tracker.get_summary()
    """

    def __init__(
        self,
        output_dir: Path,
        total_images: int,
        log_filename: str = "processing.log",
        show_progress: bool = True
    ):
        self.output_dir = Path(output_dir)
        self.log_file = self.output_dir / log_filename
        self.show_progress = show_progress

        self.stats = ProcessingStats(total_images=total_images)
        self.results: List[ImageResult] = []
        self._pbar: Optional[tqdm] = None
        self._started = False

    def start(self) -> None:
        """Start tracking (create progress bar, log start event)."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stats.start_time = time.time()
        self._started = True

        if self.show_progress:
            self._pbar = tqdm(
                total=self.stats.total_images,
                desc="Processing",
                unit="image",
                ncols=100,
                leave=True
            )

        self._log_event('processing_start', {
            'total_images': self.stats.total_images,
            'timestamp': datetime.now().isoformat()
        })

    def update(self, result: ImageResult) -> None:
        """Update progress with a processed image result."""
        if not self._started:
            self.start()

        self.results.append(result)
        self.stats.processed += 1

        if result.status == 'success':
            self.stats.successful += 1
            self.stats.total_organoids += result.organoid_count
        elif result.status == 'failed':
            self.stats.failed += 1
        else:
            self.stats.skipped += 1

        # Update progress bar
        if self._pbar:
            self._pbar.update(1)
            self._pbar.set_postfix({
                'OK': self.stats.successful,
                'Fail': self.stats.failed,
                'Org': result.organoid_count if result.status == 'success' else '-'
            })

        # Log event
        self._log_event('image_complete', result.to_dict())

    def finish(self) -> None:
        """Finish tracking (close progress bar, log completion)."""
        self.stats.end_time = time.time()

        if self._pbar:
            self._pbar.close()

        self._log_event('processing_complete', self.stats.to_dict())

    def get_summary(self) -> Dict[str, Any]:
        """Get processing summary."""
        return {
            'stats': self.stats.to_dict(),
            'results': [r.to_dict() for r in self.results]
        }

    def print_summary(self) -> None:
        """Print human-readable summary to console."""
        stats = self.stats

        print("\n" + "=" * 60)
        print("PROCESSING COMPLETE")
        print("=" * 60)
        print(f"  Total images: {stats.total_images}")
        print(f"  Processed:    {stats.processed}")
        print(f"  Successful:   {stats.successful}")
        print(f"  Failed:       {stats.failed}")
        if stats.skipped > 0:
            print(f"  Skipped:      {stats.skipped}")
        print(f"  Success rate: {stats.success_rate * 100:.1f}%")
        print()
        print(f"  Total organoids detected: {stats.total_organoids}")
        print(f"  Processing time: {stats.elapsed_seconds:.1f}s")
        print(f"  Throughput: {stats.images_per_second:.2f} images/sec")
        print("=" * 60 + "\n")

        # List failed images if any
        if stats.failed > 0:
            print("Failed images:")
            for r in self.results:
                if r.status == 'failed':
                    print(f"  - {r.name}: {r.error_message}")
            print()

    def _log_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Write structured log entry (JSONL format)."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'event': event_type,
            **data
        }

        with open(self.log_file, 'a') as f:
            f.write(json.dumps(entry) + '\n')


def create_progress_tracker(
    output_dir: Path,
    total_images: int,
    verbose: bool = True
) -> ProgressTracker:
    """
    Factory function to create a progress tracker.

    Args:
        output_dir: Directory for log files
        total_images: Total number of images to process
        verbose: Show progress bar (disable for non-interactive use)

    Returns:
        ProgressTracker instance
    """
    return ProgressTracker(
        output_dir=output_dir,
        total_images=total_images,
        show_progress=verbose
    )
