"""Optimistic concurrency checks for observation spreadsheets."""

from hashlib import sha256

from .models import AnimalObservation, MediaFile


def detection_status(row):
    """Describe whether a row is missing, a detected object, or a pending or confirmed absence."""
    if row is None:
        return "missing"
    if not row.is_no_detection_placeholder:
        return "detected"
    return "confirmed_absence" if row.taxon_verified else "pending"


def revision(media, row):
    """Cover both the editable file values and the exact observation, including absences."""
    file_state = (
        media.pk,
        media.parent_id,
        media.locality_id,
        str(media.location or ""),
        media.note,
        media.updated_by_id,
        media.updated_at,
    )
    row_state = (
        None
        if row is None
        else (
            row.pk,
            row.uuid,
            row.mediafile_id,
            row.is_no_detection_placeholder,
            row.taxon_id,
            row.taxon_verified,
            row.taxon_verified_at,
            row.taxon_confidence,
            row.predicted_taxon_id,
            row.predicted_taxon_confidence,
            row.identity_id,
            row.identity_is_representative,
            row.orientation,
            row.bbox_x_center,
            row.bbox_y_center,
            row.bbox_width,
            row.bbox_height,
            row.updated_by_id,
            row.updated_at,
        )
    )
    return "v1-" + sha256(repr((file_state, row_state)).encode()).hexdigest()


def validate_rows(frame, accessible, parse_id, has_value):
    """Lock in stable order and check all siblings against the same pre-import state."""
    if "record_revision" not in frame.columns:
        if "detection_status" in frame.columns or {
            "observation_id",
            "taxon_verified",
            "identity_is_representative",
            "original_path",
        }.issubset(frame.columns):
            raise ValueError("This export has no record_revision. Export again and reapply your edits.")
        # Hand-authored partial imports have no export snapshot to compare.
        return

    entries = []
    for number, data in enumerate(frame.to_dict(orient="records"), 2):
        try:
            file_id = parse_id(data.get("mediafile_id"), "mediafile_id", required=True)
            row_id = parse_id(data.get("observation_id"), "observation_id")
        except ValueError as exc:
            raise ValueError(f"Row {number}: {exc}") from exc
        token = data.get("record_revision")
        if not has_value(token):
            raise ValueError(f"Row {number}: missing record_revision. Export again and reapply your edits.")
        entries.append((number, file_id, row_id, token, data.get("detection_status")))

    ids = {entry[1] for entry in entries}
    files = {
        media.pk: media
        for media in MediaFile.objects.filter(pk__in=accessible.filter(pk__in=ids).order_by().values("pk"))
        .order_by("pk")
        .select_for_update()
    }
    rows = {}
    occupied = set()
    for row in AnimalObservation.objects.filter(mediafile_id__in=files).order_by("pk").select_for_update():
        occupied.add(row.mediafile_id)
        rows[row.mediafile_id, None if row.is_no_detection_placeholder else row.pk] = row

    for number, file_id, row_id, token, status in entries:
        media = files.get(file_id)
        row = rows.get((file_id, row_id))
        if (
            media is None
            or (row is None and (row_id is not None or file_id in occupied))
            or token != revision(media, row)
        ):
            raise ValueError(
                f"Row {number}: media file #{file_id} or its observation changed since export. "
                "No rows were saved. Export again and reapply your edits."
            )
        if has_value(status) and status != detection_status(row):
            raise ValueError(f"Row {number}: detection_status is read-only. Review detections in the editor.")
