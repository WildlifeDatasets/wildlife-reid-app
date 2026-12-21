"""Combine independent import jobs for display without changing their lifecycle."""

from .capture_time_tasks import ACTIVE


def upload_capture_status(archive, capture):
    """Report the scheduled timestamp branch even before media registration."""
    mapping = archive.import_mapping or {}
    if not capture and archive.taxon_status == "TAIP" and not archive.import_finished:
        if "read_timestamp_ocr" in mapping:
            return {"state": "queued", "initial": True, "read_ocr": mapping["read_timestamp_ocr"]}
    if capture.get("initial") and "read_ocr" not in capture:
        return dict(capture, read_ocr=mapping.get("read_timestamp_ocr", False))
    return capture


def upload_processing_status(archive, status, capture):
    """Keep the upload active until both processing branches finish."""
    active = archive.taxon_status == "TAIP" or capture.get("state") in ACTIVE
    if archive.taxon_status != "TAIP":
        if capture.get("state") in ACTIVE:
            status = dict(status, status="Processing", status_style="info", status_message="Extracting capture times")
        elif capture.get("state") == "failed":
            status = dict(
                status,
                status="Needs attention",
                status_style="warning",
                status_message=capture.get("error") or "Capture time extraction failed",
            )
    return active, status


def combined_upload_progress(archive, progress, capture):
    """Estimate overall progress and expose individual branch status."""
    if not capture:
        return progress

    classification_active = archive.taxon_status == "TAIP"
    classification_failed = archive.taxon_status == "F" or (progress or {}).get("stage") == "failed"
    classification_done = archive.import_finished and not classification_active and not classification_failed
    classification_percent = 100 if classification_done else (progress or {}).get("percent")
    state = capture["state"]
    total = capture.get("total", 0)
    capture_percent = 100 if state == "done" else min(99, 100 * capture.get("processed", 0) / total) if total else 0
    read_ocr = capture.get("read_ocr", (archive.import_mapping or {}).get("read_timestamp_ocr", False))
    capture_weight = 35 if read_ocr else 10
    capture_only = not capture.get("initial") and not classification_active
    if capture_only:
        percent = int(capture_percent)
    elif classification_percent is None:
        percent = None
    else:
        percent = int((classification_percent * (100 - capture_weight) + capture_percent * capture_weight) / 100)

    failed = state == "failed" or classification_failed
    complete = state == "done" and (capture_only or classification_done) and not failed
    if percent is not None and not complete:
        percent = min(99, percent)
    result = dict(
        progress or {"stage": "starting", "message": "Waiting for processing updates"},
        percent=100 if complete else percent,
        classification_percent=classification_percent,
        classification_state="failed" if classification_failed else "done" if classification_done else "running",
        capture_times=capture,
    )
    if not classification_active:
        result.update(
            stage="complete" if complete else "failed" if failed and state not in ACTIVE else "capture_times",
            message=(
                "Processing complete"
                if complete
                else "Processing requires attention" if failed and state not in ACTIVE else "Extracting capture times"
            ),
        )
    return result
