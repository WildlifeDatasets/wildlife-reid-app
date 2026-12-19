"""Capture-time worker tests independent of taxon models."""

from unittest.mock import patch
from zipfile import ZipFile

from capture_times import read_capture_times


def test_original_and_legacy_zip_read_timestamps(tmp_path):
    """Use originals and the exact ZIP member, retaining ZIP fallback provenance."""
    original = tmp_path / "media_originals" / "1" / "a.jpg"
    original.parent.mkdir(parents=True)
    original.write_bytes(b"first")
    archive_path = tmp_path / "media" / "source.zip"
    archive_path.parent.mkdir()
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("camera/a.jpg", b"second")
        archive.writestr("other/a.jpg", b"wrong")
    entries = [
        {"id": 1, "original_file": "1/a.jpg"},
        {
            "id": 2,
            "archive_file": "source.zip",
            "member": "camera/a.jpg",
            "zip_datetime": "2020-01-02",
            "zip_source": "ZIP",
        },
    ]

    def extract(paths, ocr_suffixes):
        assert ocr_suffixes == (".jpg",)
        if paths[0].read_bytes() == b"first":
            return ["2020-02-01"], [""], ["OCR"], [{}]
        assert paths[0].read_bytes() == b"second"
        return ["2026-01-01"], [""], ["File system"], [{}]

    with patch("taxon_utils.sequence_identification.add_datetime", side_effect=extract):
        results = read_capture_times(entries, tmp_path, read_ocr=True)
    assert results == [
        {"id": 1, "datetime": "2020-02-01", "source": "OCR", "exif": {}},
        {"id": 2, "datetime": "2020-01-02", "source": "ZIP", "exif": {}},
    ]


def test_deferred_preparation_does_not_read_timestamps(tmp_path):
    """Enumerate media without invoking EXIF or OCR during deferred registration."""
    from PIL import Image
    from taxon_utils.dataset_tools import prepare_media_directory

    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (40, 40), "red").save(source / "a.jpg")
    with patch("taxon_utils.dataset_tools.SumavaInitialProcessing.add_datetime_from_exif_in_parallel") as read:
        result, _ = prepare_media_directory(source, tmp_path / "output", num_cores=1, defer_timestamps=True)
    read.assert_not_called()
    assert len(result) == 1
    assert result["datetime"].isna().all()


def test_combined_iso_ocr_token_preserves_seconds():
    """A date and time recognized as one OCR token must not match the month-first pattern."""
    from taxon_utils.datetime_identification_ocr import extract_best_datetime

    result = extract_best_datetime(["2024-06-07 12:34:56"])
    assert result.isoformat() == "2024-06-07T12:34:56"
