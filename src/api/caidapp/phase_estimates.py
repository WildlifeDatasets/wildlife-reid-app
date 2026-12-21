"""Presentation of live worker estimates shared by task and dashboard polling."""

import math
import time
from statistics import median

from django.utils import timezone

from .models import TaskRun


def add_estimate(phase, metadata):
    """Add the remaining time to a phase when the worker's estimate is recent and valid."""
    seconds = metadata.get("estimated_seconds")
    measured = metadata.get("estimated_at")
    if not all(type(value) in (float, int) and math.isfinite(value) for value in (seconds, measured)):
        return
    age = time.time() - measured
    if not 0 <= age < 90 or seconds <= age:
        return
    scope = "this phase of the batch" if metadata.get("batch_phase") else "this phase"
    phase["remaining_seconds"] = seconds - age
    phase["estimate"] = f"{_duration(seconds - age)} left in {scope}"


def _duration(seconds):
    minutes = math.ceil(seconds / 60)
    duration = "under 1 min" if minutes == 1 else f"about {minutes} min"
    if minutes >= 60:
        hours, rest = divmod(minutes, 60)
        duration = f"about {hours} h" + (f" {rest} min" if rest else "")
    return duration


def task_estimate(run, phase=None, counts=None):
    """Project the remaining runtime from comparable successful tasks, including later steps."""
    if not run.workgroup_id or not run.started_at or run.status not in {"preparing", "running", "finalizing"}:
        return None
    history = (
        TaskRun.objects.filter(
            workgroup_id=run.workgroup_id,
            kind=run.kind,
            status="succeeded",
            started_at__isnull=False,
            finished_at__isnull=False,
        )
        .order_by("-finished_at")
        .only("started_at", "finished_at", "model_snapshot", "result")[:20]
    )
    now = timezone.now()
    steps = run.result.get("steps", {})
    current = next((key for key, step in steps.items() if step["status"] == "running"), None)
    model_key = "model_id" if run.kind == "embedding" else "id"
    samples = []
    for previous in history:
        if previous.model_snapshot.get(model_key) != run.model_snapshot.get(model_key):
            continue
        duration = (previous.finished_at - previous.started_at).total_seconds()
        elapsed = (now - run.started_at).total_seconds()
        if run.kind == "embedding":
            # Use similarly sized selections until the worker reports actual cache misses.
            size = sum((counts or {}).values())
            prior = sum(previous.result.get(key, 0) for key in ("computed", "cached", "skipped", "stale"))
            live = getattr(run, "execution_progress", None) or {}
            if type(live.get("features_total")) is int:
                size, prior = live["features_total"], previous.result.get("computed", 0)
            if not size or not size / 2 <= prior <= size * 2:
                continue
            duration *= size / prior
        else:
            earlier = previous.result.get("steps", {})
            if not current or not earlier.get(current, {}).get("record_id"):
                continue
            start = steps[current].get("started_ts")
            prior_start = earlier[current].get("started_ts")
            if start and prior_start:
                # Re-anchor at each transition so a slow early step doesn't erase the remaining work.
                duration = previous.finished_at.timestamp() - prior_start
                elapsed = now.timestamp() - start
            elif bool(earlier.get("features", {}).get("record_id")) != bool(steps.get("features", {}).get("record_id")):
                continue
        if duration > 0 and elapsed >= 0:
            samples.append(duration - elapsed)
    if not samples:
        return None
    remaining = median(samples)
    if remaining <= 0 or remaining < (phase or {}).get("remaining_seconds", 0):
        return None
    return f"Whole task · {_duration(remaining)} left (based on past runs)"
