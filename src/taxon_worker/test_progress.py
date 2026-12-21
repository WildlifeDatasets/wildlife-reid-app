from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from celery.exceptions import Ignore
from progress import ProgressReporter


def test_progress_is_monotonic_and_stops_below_completion():
    """Report monotonic progress without claiming the upload is complete."""
    task = Mock()
    reporter = ProgressReporter(task, do_init=True)

    reporter.stage("detection", "Detecting animals")
    reporter.update(8, 10)
    reporter.update(3, 10, force=True)
    reporter.stage("finalize", "Building output archive")
    reporter.update(1, 1, force=True)

    percentages = [call.kwargs["meta"]["percent"] for call in task.update_state.call_args_list]
    assert percentages == sorted(percentages)
    assert percentages[-1] == 99


def test_resume_profile_omits_initialization_stages():
    """Start a resumed run with its metadata loading stage."""
    reporter = ProgressReporter(Mock(), do_init=False)

    assert "prepare_metadata" not in reporter.ranges
    assert "video_previews" not in reporter.ranges
    assert reporter.ranges["load_metadata"][0] == 0


def test_backend_failure_does_not_interrupt_processing():
    """Keep processing when the Celery result backend is unavailable."""
    task = Mock()
    task.update_state.side_effect = RuntimeError("Redis unavailable")
    reporter = ProgressReporter(task, do_init=True)

    reporter.stage("prepare_metadata", "Preparing uploaded media")

    assert reporter.last_percent == 0


def test_reset_is_detected_between_media_files():
    """Check cancellation even when the next progress update would be throttled."""
    with TemporaryDirectory() as directory:
        marker = Path(directory) / "cancelled"
        task = Mock()
        reporter = ProgressReporter(task, do_init=True, cancellation_marker=marker)
        reporter.stage("detection", "Detecting animals")
        marker.touch()
        try:
            reporter.update(0, 20)
        except Ignore:
            pass
        else:
            raise AssertionError("A cancelled run should stop at its next progress check")
        assert task.update_state.call_count == 1


def test_sam3_download_explains_why_detection_progress_is_waiting():
    """Show the download message at the current detection percentage."""
    task = Mock()
    reporter = ProgressReporter(task, do_init=True)
    reporter.stage("detection", "Detecting animals")
    reporter.update(1, 20, force=True)
    percentage = reporter.last_percent
    reporter.report_sam3_download()
    payload = task.update_state.call_args.kwargs["meta"]
    assert payload["percent"] == percentage
    assert payload["message"] == "Downloading SAM3 model weights"


def test_ocr_progress_counts_attempts_and_reports_current_file():
    """Count failed and successful OCR attempts and report the file currently being read."""
    from taxon_utils.sequence_identification import get_datetime_from_ocr

    task = Mock()
    reporter = ProgressReporter(task, do_init=True)
    reporter.stage("read_ocr", "Reading timestamps with OCR")
    paths = [Path("camera/a.jpg"), Path("camera/b.jpg")]
    with patch("taxon_utils.sequence_identification.get_datetime_from_easyocr") as read_timestamp:
        read_timestamp.side_effect = [ValueError("Invalid date"), ("2026-01-02 12:00:00", "OCR")]
        timestamps, errors, _ = get_datetime_from_ocr(paths, progress=reporter)

    updates = [call.kwargs["meta"] for call in task.update_state.call_args_list]
    assert updates[1]["current_file"] == "a.jpg"
    assert updates[1]["completed"] == 0
    assert updates[-1]["completed"] == updates[-1]["total"] == 2
    assert updates[-1]["current_file"] is None
    assert timestamps == ["", "2026-01-02 12:00:00"]
    assert errors == ["OCR failed", ""]


def test_optional_ocr_preserves_embedded_timestamps_and_only_scans_media():
    """Keep embedded timestamps without OCR and run OCR only on media files with opted-in suffixes."""
    from taxon_utils.sequence_identification import add_datetime

    paths = [Path("metadata.csv"), Path("camera.JPG")]
    exif_dates = ["2026-01-02 12:00:00", "2026-01-03 12:00:00"]
    exif_sources = ["EXIF:CreateDate", "EXIF:DateTimeOriginal"]
    with (
        patch(
            "taxon_utils.sequence_identification.get_datetime_from_exif",
            return_value=(exif_dates, ["", ""], exif_sources, [{}, {}]),
        ),
        patch("taxon_utils.sequence_identification.get_datetime_from_ocr") as read_ocr,
    ):
        reporter = ProgressReporter(Mock(), do_init=True)
        dates, _, sources, _ = add_datetime(paths, ocr_suffixes=(), progress=reporter)
        read_ocr.assert_not_called()
        assert dates == exif_dates
        assert sources == exif_sources

        read_ocr.return_value = (["2026-01-04 12:00:00"], [""], ["OCR"])
        dates, _, sources, _ = add_datetime(paths, ocr_suffixes=(".jpg",), progress=reporter)
        read_ocr.assert_called_once_with([paths[1]], progress=reporter)
        assert dates == [exif_dates[0], "2026-01-04 12:00:00"]
        assert sources == [exif_sources[0], "OCR"]


def test_retry_counts_objects_separately_and_estimates_current_stage():
    """Count detected and classified objects separately on a retry and estimate the stage's remaining time."""
    import pandas as pd

    task = Mock()
    reporter = ProgressReporter(task, do_init=False, retry=True)
    metadata = pd.DataFrame({"detection_results": [[{}, {}], [], [{}]]})
    with patch("progress.time.monotonic", return_value=10) as clock:
        reporter.stage("detection", "Detecting objects")
        detect = reporter.object_callback(metadata, "detected")
        clock.return_value = 20
        detect(2, 3)
        info = task.update_state.call_args.kwargs["meta"]
        assert info["stages"] == ["detection", "classification"]
        assert info["stage_remaining"] == 5
        detect(3, 3)
        reporter.stage("classification", "Classifying taxa")
        classify = reporter.object_callback(metadata, "classified")
        classify(2, 3)
        info = task.update_state.call_args.kwargs["meta"]
        assert info["detected"] == 3 and info["classified"] == 2
        classify(3, 3)
        assert task.update_state.call_args.kwargs["meta"]["percent"] == 99


def test_image_only_plan_excludes_skipped_work():
    """Drop omitted OCR and video preview stages from the progress plan."""
    reporter = ProgressReporter(Mock(), do_init=True)
    reporter.omit("read_ocr")
    reporter.omit("video_previews")
    assert reporter.ranges["detection"][0] < 20
    assert "video_previews" not in reporter.ranges


def test_archive_preparation_uses_explicit_timestamp_options(tmp_path):
    """Honor explicit timestamp options even if task headers are unavailable."""
    import pandas as pd
    import worker

    with patch.object(worker, "_prepare_archive_metadata", return_value=pd.DataFrame({"image_path": ["a.jpg"]})) as prepare:
        worker.prepare_taxon_archive.run(
            "source.zip",
            str(tmp_path),
            str(tmp_path / "metadata.csv"),
            str(tmp_path / "manifest.csv"),
            read_timestamp_ocr=False,
            defer_timestamps=True,
        )

    assert prepare.call_args.kwargs["read_timestamp_ocr"] is False
    assert prepare.call_args.kwargs["defer_timestamps"] is True


def test_registered_manifest_carries_plan_but_exports_only_media_results():
    """Read the progress plan from the manifest but pass only media results to the finishing step."""
    import pandas as pd
    import worker

    def detect(metadata, progress_callback, **kwargs):
        metadata.at[0, "detection_results"] = [{}, {}]
        metadata.at[1, "detection_results"] = []
        progress_callback(2, 2)
        return metadata

    def classify(metadata, progress_callback):
        progress_callback(2, 2)

    task = Mock()
    task.request.id = None
    stages = ["prepare_metadata", "read_exif", "normalize_media", "detection", "classification", "previews", "finalize"]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "manifest.csv"
        pd.DataFrame({"media_id": [1, 2], "_progress_stages": ",".join(stages)}).to_csv(path)
        with (
            patch.object(worker.inference_detection, "detect_animal_on_metadata", detect),
            patch.object(worker.data_processing_pipeline, "run_taxon_classification_inference", classify),
            patch.object(worker, "_finish_archive_metadata") as finish,
        ):
            result = worker._predict_prepared_manifest(task, path, directory, "output.zip", "metadata.csv")
        assert result == {"status": "DONE", "stages": stages, "detected": 2, "classified": 2}
        assert "_progress_stages" not in finish.call_args.args[0]
        assert task.update_state.call_args_list[0].kwargs["meta"]["percent"] == 17
