import logging
import time

from celery.exceptions import Ignore

logger = logging.getLogger(__name__)


class ProgressReporter:
    """Map progress within pipeline stages to throttled Celery updates."""

    INIT_STAGE_WEIGHTS = (
        ("prepare_metadata", 5),
        ("read_exif", 3),
        ("read_ocr", 18),
        ("normalize_media", 4),
        ("video_previews", 15),
        ("detection", 20),
        ("classification", 15),
        ("previews", 10),
        ("finalize", 10),
    )
    RESUME_STAGE_WEIGHTS = (
        ("load_metadata", 5),
        ("detection", 30),
        ("classification", 20),
        ("previews", 25),
        ("finalize", 20),
    )

    def __init__(self, task, do_init: bool, *, cancellation_marker=None, retry=False):
        weights = self.INIT_STAGE_WEIGHTS if do_init else self.RESUME_STAGE_WEIGHTS
        if retry:
            weights = (("detection", 20), ("classification", 15))
        self.objects = {}
        self.stage_started = time.monotonic()
        self.configure(weights)
        self.task = task
        self.cancellation_marker = cancellation_marker
        self.stage_name = weights[0][0]
        self.message = "Starting processing"
        self.last_percent = -1
        self.last_update_at = 0.0

    def configure(self, weights):
        """Divide the progress range among the weighted stages."""
        self.weights = weights
        total_weight = sum(weight for _, weight in weights)
        offset = 0.0
        self.ranges = {}
        for name, weight in weights:
            width = 99.0 * weight / total_weight
            self.ranges[name] = (offset, offset + width)
            offset += width

    def omit(self, stage):
        """Drop a stage and redistribute its share of the progress range."""
        self.configure([(key, weight) for key, weight in self.weights if key != stage])

    def object_callback(self, metadata, key):
        """Count each finished row once, including multiple objects per media file."""
        previous = 0
        self.objects[key] = 0
        message = self.message

        def report(completed, total):
            nonlocal previous
            for boxes in metadata["detection_results"].iloc[previous:completed]:
                if isinstance(boxes, list):
                    self.objects[key] += len(boxes)
            previous = completed
            self.update(completed, total, force=completed == total, message=message)

        return report

    def stage(self, name: str, message: str):
        """Start a named stage and publish its initial progress."""
        self.stage_started = time.monotonic()
        self.stage_name = name
        self.message = message
        self.update(0, 0, force=True)

    def callback(self, message: str):
        """Return a progress callback for work inside the current stage."""
        return lambda completed, total: self.update(completed, total, message=message)

    def report_sam3_download(self):
        """Show why progress may remain at the current detection percentage."""
        self.update(0, 0, message="Downloading SAM3 model weights", force=True)

    def update(self, completed, total, message: str = None, force: bool = False, *, current_file=None):
        """Check for cancellation and publish progress when due."""
        if self.cancellation_marker is not None and self.cancellation_marker.exists():
            raise Ignore("Taxon processing was reset by an administrator.")
        start, end = self.ranges[self.stage_name]
        fraction = 0.0 if not total else min(max(float(completed) / float(total), 0.0), 1.0)
        percent = min(int(start + ((end - start) * fraction)), 99)
        now = time.monotonic()
        if not force and percent < self.last_percent + 1 and now - self.last_update_at < 1.0:
            return
        elapsed = now - self.stage_started
        remaining = None
        if elapsed >= 5 and 0 < completed < total:
            remaining = max(1, round(elapsed * (total - completed) / completed))
        self.message = message or self.message
        try:
            self.task.update_state(
                state="PROGRESS",
                meta={
                    "percent": max(percent, self.last_percent),
                    "stage": self.stage_name,
                    "message": self.message,
                    "completed": completed,
                    "total": total,
                    "current_file": current_file,
                    "stages": list(self.ranges),
                    "stage_remaining": remaining,
                    **self.objects,
                },
            )
        except Exception:
            logger.warning("Could not publish taxon worker progress", exc_info=True)
        self.last_percent = max(percent, self.last_percent)
        self.last_update_at = now
