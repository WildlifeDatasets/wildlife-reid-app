from unittest.mock import Mock

from progress import ProgressReporter


def test_identification_progress_reports_weighted_stage():
    """Progress inside a stage is mapped into that stage's weighted range."""
    task = Mock()
    reporter = ProgressReporter(task, operation="identify")

    reporter.stage("identify", "Comparing images")
    reporter.update(1, 2, force=True)

    task.update_state.assert_called_with(
        state="PROGRESS",
        meta={
            "percent": 51,
            "stage": "identify",
            "message": "Comparing images",
        },
    )


def test_identification_progress_is_monotonic():
    """A later update for an earlier stage never lowers the reported percent."""
    task = Mock()
    reporter = ProgressReporter(task, operation="init")

    reporter.stage("finalize", "Finalizing")
    reporter.update(1, 1, force=True)
    reporter.stage("load_metadata", "Late stale update")
    reporter.update(0, 1, force=True)

    last_meta = task.update_state.call_args.kwargs["meta"]
    assert last_meta["percent"] == 99


def test_phase_estimate_updates_only_on_progress_and_resets():
    """Return an estimate only after measurable progress and reset it when the phase ends or changes."""
    from progress import PhaseTimer

    timer = PhaseTimer()
    assert not timer.sample("pairs", 0, 100, 0)
    assert not timer.sample("pairs", 1, 100, 2)
    estimate = timer.sample("pairs", 10, 100, 10)
    assert estimate["estimated_seconds"] == 90
    assert timer.sample("pairs", 10, 100, 15) == estimate
    assert timer.sample("pairs", 50, 100, 20)["estimated_seconds"] == 20
    assert not timer.sample("pairs", 100, 100, 30)
    assert not timer.sample("batches", 1, 100, 40)
    assert not timer.sample("batches", 0, 100, 50)
