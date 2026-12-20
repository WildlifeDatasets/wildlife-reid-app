import logging
import time

logger = logging.getLogger(__name__)


class PhaseTimer:
    """Estimate from work completed since the first checkpoint of this phase."""

    def __init__(self):
        self.key = None
        self.estimate = {}

    def sample(self, phase, completed, total, now):
        """Update the remaining-time estimate from the work completed in this phase."""
        key = (phase, total)
        if key != self.key or completed < self.last:
            self.key = key
            self.start = now
            self.first = self.last = completed
            self.estimate = {}
        if completed > self.last:
            self.last = completed
            elapsed = now - self.start
            self.estimate = {}
            if elapsed >= 5 and completed < total:
                remaining = elapsed * (total - completed) / (completed - self.first)
                self.estimate = {"estimated_seconds": remaining, "estimated_at": time.time()}
        return self.estimate


class ProgressReporter:
    """Map identification worker stages to throttled Celery progress updates."""

    INIT_STAGE_WEIGHTS = (
        ("load_metadata", 5),
        ("prepare_database", 5),
        ("init_models", 15),
        ("encode_embeddings", 60),
        ("store_embeddings", 10),
        ("finalize", 5),
    )
    IDENTIFY_STAGE_WEIGHTS = (
        ("load_metadata", 5),
        ("load_references", 10),
        ("prepare_sequences", 5),
        ("identify", 65),
        ("save_output", 10),
        ("finalize", 5),
    )

    IMAGE_COPIES_STAGE_WEIGHTS = (
        ("load_metadata", 2),
        ("fingerprint", 30),
        ("compare", 63),
        ("save_output", 5),
    )

    def __init__(self, task, operation: str):
        weights = {"init": self.INIT_STAGE_WEIGHTS, "image_copies": self.IMAGE_COPIES_STAGE_WEIGHTS}.get(
            operation, self.IDENTIFY_STAGE_WEIGHTS
        )
        total_weight = sum(weight for _, weight in weights)
        offset = 0.0
        self.ranges = {}
        for name, weight in weights:
            width = 99.0 * weight / total_weight
            self.ranges[name] = (offset, offset + width)
            offset += width
        self.task = task
        self.stage_name = weights[0][0]
        self.message = "Starting identification"
        self.last_percent = -1
        self.last_update_at = 0.0
        self.work = None
        self.timer = PhaseTimer()

    def stage(self, name: str, message: str):
        """Switch to a new stage and publish its start immediately."""
        self.stage_name = name
        self.message = message
        self.work = None
        self.timer = PhaseTimer()
        self.update(0, 1, force=True)

    def update(self, completed, total, message: str = None, force: bool = False, *, work=None):
        """Publish progress within the current stage, throttled unless forced."""
        if work is not None:
            work_completed, work_total, unit = work
            self.work = {"completed": work_completed, "total": work_total, "unit": unit}
        start, end = self.ranges[self.stage_name]
        fraction = 0.0 if not total else min(max(float(completed) / float(total), 0.0), 1.0)
        percent = min(int(start + ((end - start) * fraction)), 99)
        now = time.monotonic()
        if work is not None:
            self.timer.sample(unit, work_completed, work_total, now)
        if not force and percent < self.last_percent + 1 and now - self.last_update_at < 1.0:
            return
        self.message = message or self.message
        try:
            self.task.update_state(
                state="PROGRESS",
                meta={
                    "percent": max(percent, self.last_percent),
                    **self.timer.estimate,
                    "stage": self.stage_name,
                    "message": self.message,
                    **({"work": self.work} if self.work else {}),
                },
            )
        except Exception:
            logger.warning("Could not publish identification worker progress", exc_info=True)
        self.last_percent = max(percent, self.last_percent)
        self.last_update_at = now
