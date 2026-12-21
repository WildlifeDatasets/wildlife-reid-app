import io
import json
import logging
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from shutil import copyfileobj
from typing import Any

import pandas as pd
from django.conf import settings
from django.core.files.base import File
from django.utils import timezone

from .fs_data import IMAGE_SUFFIXES, VIDEO_SUFFIXES
from .zip_media_times import read_zip_file_times, zip_info_with_times

logger = logging.getLogger(__name__)

SPREADSHEET_SUFFIXES = {".csv", ".xlsx"}
MEDIA_SUFFIXES = IMAGE_SUFFIXES + VIDEO_SUFFIXES
NORMALIZED_SPREADSHEET_FILENAME = "mediafile.post_update.csv"
MULTIPLE_SPREADSHEETS_ERROR = "Keep one CSV or XLSX spreadsheet per upload."

COLUMN_ALIASES = {
    "original path": "original_path",
    "original_path": "original_path",
    "mediafile": "original_path",
    "media file": "original_path",
    "unique name": "unique_name",
    "unique_name": "unique_name",
    "identity": "unique_name",
    "identity name": "unique_name",
    "category": "taxon",
    "taxon": "taxon",
    "location_name": "locality_name",
    "locality name": "locality_name",
    "locality_name": "locality_name",
    "lat": "latitude",
    "latitude": "latitude",
    "lon": "longitude",
    "longitude": "longitude",
    "datetime": "datetime",
    "code": "code",
    "juv_code": "juv_code",
}


@dataclass
class SpreadsheetSummary:
    filename: str = ""
    columns: list[str] = field(default_factory=list)
    normalized_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ZipBuildResult:
    file: Any
    filename: str
    archive_name: str
    import_mapping: dict[str, Any]
    import_log: str
    spreadsheet_summary: SpreadsheetSummary


@dataclass
class ZipSpreadsheetSource:
    filename: str
    frame: pd.DataFrame


def load_relative_path_manifest(raw_manifest: str) -> list[dict[str, Any]]:
    """Parse dictionary entries from a JSON manifest, returning an empty list for invalid input."""
    if not raw_manifest:
        return []
    try:
        data = json.loads(raw_manifest)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def _safe_zip_path(path: str) -> str:
    path = str(path).replace("\\", "/").strip("/")
    pure_path = PurePosixPath(path)
    safe_parts = [part for part in pure_path.parts if part not in ("", ".", "..")]
    return "/".join(safe_parts)


def _manifest_path_for_file(manifest: list[dict[str, Any]], index: int, filename: str) -> str:
    if index < len(manifest):
        entry = manifest[index]
        path = _safe_zip_path(entry.get("relative_path") or entry.get("filename") or "")
        if entry.get("filename", filename) == filename and PurePosixPath(path).name == filename:
            return path
    return _safe_zip_path(filename)


def _read_spreadsheet_dataframe(spreadsheet_file, filename: str, nrows: int | None = 20) -> pd.DataFrame:
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in SPREADSHEET_SUFFIXES:
        raise ValueError("Only CSV and XLSX spreadsheets are supported.")
    if suffix == ".csv":
        return pd.read_csv(spreadsheet_file, encoding="utf-8-sig", nrows=nrows)
    return pd.read_excel(spreadsheet_file, nrows=nrows)


def _build_spreadsheet_summary(filename: str, df: pd.DataFrame) -> SpreadsheetSummary:
    summary = SpreadsheetSummary(filename=filename)
    summary.columns = [str(column) for column in df.columns]
    summary.normalized_columns = [COLUMN_ALIASES.get(column.strip().lower(), column) for column in summary.columns]
    if "original_path" not in summary.normalized_columns:
        summary.warnings.append("Spreadsheet has no recognized media path column.")
    return summary


def read_spreadsheet_summary(spreadsheet_file) -> SpreadsheetSummary:
    """Summarize the first 20 spreadsheet rows and rewind the uploaded file."""
    spreadsheet_file.seek(0)
    df = _read_spreadsheet_dataframe(spreadsheet_file, spreadsheet_file.name, nrows=20)
    spreadsheet_file.seek(0)
    return _build_spreadsheet_summary(spreadsheet_file.name, df)


def _normalize_spreadsheet_columns(df: pd.DataFrame, spreadsheet_column_mapping: dict[str, Any]) -> pd.DataFrame:
    rename_map: dict[str, str] = {}
    for column in df.columns:
        column_name = str(column)
        normalized_name = COLUMN_ALIASES.get(column_name.strip().lower())
        if normalized_name:
            rename_map[column_name] = normalized_name

    for target_name, source_name in spreadsheet_column_mapping.items():
        if source_name:
            normalized_target_name = COLUMN_ALIASES.get(
                str(target_name).strip().lower(),
                str(target_name),
            )
            rename_map[str(source_name)] = normalized_target_name

    if not rename_map:
        return df.copy()
    return df.rename(columns=rename_map)


def _apply_path_adjustment(value: Any, spreadsheet_path_adjustment: dict[str, Any]) -> Any:
    if value is None or pd.isna(value):
        return value
    normalized_value = str(value).replace("\\", "/").strip()
    remove_prefix = str(spreadsheet_path_adjustment.get("remove_prefix") or "").replace("\\", "/")
    add_prefix = str(spreadsheet_path_adjustment.get("add_prefix") or "").replace("\\", "/")

    if remove_prefix:
        normalized_remove_prefix = remove_prefix.strip("/")
        if normalized_value == normalized_remove_prefix:
            normalized_value = ""
        elif normalized_value.startswith(f"{normalized_remove_prefix}/"):
            normalized_value = normalized_value[len(normalized_remove_prefix) + 1 :]

    if add_prefix:
        normalized_add_prefix = add_prefix.strip("/")
        if normalized_value:
            normalized_value = f"{normalized_add_prefix}/{normalized_value}"
        else:
            normalized_value = normalized_add_prefix

    return normalized_value


def _apply_spreadsheet_path_adjustment(
    df: pd.DataFrame,
    spreadsheet_path_adjustment: dict[str, Any],
) -> pd.DataFrame:
    if "original_path" not in df.columns:
        return df
    if not spreadsheet_path_adjustment:
        return df
    adjusted_df = df.copy()
    adjusted_df["original_path"] = adjusted_df["original_path"].apply(
        lambda value: _apply_path_adjustment(value, spreadsheet_path_adjustment)
    )
    return adjusted_df


def _copy_upload_member(archive, name, upload):
    """Stream a request file into the archive and leave it ready for reuse."""
    upload.seek(0)
    try:
        with archive.open(name, "w", force_zip64=True) as target:
            copyfileobj(upload, target, length=File.DEFAULT_CHUNK_SIZE)
    finally:
        upload.seek(0)


def split_upload_files(upload_files, spreadsheet_file=None):
    """Validate the selection and separate its payload files from the external spreadsheet."""
    payload_files = []
    archive_count = 0
    media_count = 0
    auxiliary_files = []
    if spreadsheet_file is not None and PurePosixPath(spreadsheet_file.name).suffix.lower() not in SPREADSHEET_SUFFIXES:
        raise ValueError("Only CSV and XLSX spreadsheets are supported.")

    for upload_file in upload_files:
        suffix = PurePosixPath(upload_file.name).suffix.lower()
        if suffix == ".xls":
            raise ValueError("XLS spreadsheets are no longer supported. Please convert them to XLSX or CSV.")
        if suffix in SPREADSHEET_SUFFIXES:
            if spreadsheet_file is not None:
                raise ValueError(MULTIPLE_SPREADSHEETS_ERROR)
            spreadsheet_file = upload_file
            continue
        if suffix == ".zip":
            archive_count += 1
        elif suffix in MEDIA_SUFFIXES:
            media_count += 1
        else:
            auxiliary_files.append(upload_file)
        payload_files.append(upload_file)

    if archive_count > 1:
        raise ValueError("Choose only one ZIP archive per upload.")
    if archive_count and len(payload_files) > 1:
        raise ValueError("Upload a ZIP archive or individual media files. Choose one of these options.")
    if not archive_count and not media_count and auxiliary_files:
        raise ValueError(
            f"Unsupported file type: {auxiliary_files[0].name}. Include at least one media file with auxiliary files."
        )
    if not payload_files:
        raise ValueError("Upload must contain a ZIP archive or at least one media file.")
    return payload_files, spreadsheet_file


def _preferred_zip_spreadsheet_name(names: list[str]) -> str | None:
    normalized_candidates = [name for name in names if PurePosixPath(name).name == NORMALIZED_SPREADSHEET_FILENAME]
    if normalized_candidates:
        return normalized_candidates[0]
    for suffix in (".csv", ".xlsx"):
        for name in names:
            if PurePosixPath(name).suffix.lower() == suffix:
                return name
    return None


def _inspect_upload_zip(upload_file, *, read_spreadsheet: bool) -> ZipSpreadsheetSource | None:
    """Require media entries and read the preferred spreadsheet when there is no external one."""
    upload_file.seek(0)
    try:
        with zipfile.ZipFile(upload_file, "r") as source_zip:
            names = [info.filename for info in source_zip.infolist() if not info.is_dir()]
            if not any(PurePosixPath(name).suffix.lower() in MEDIA_SUFFIXES for name in names):
                raise ValueError("The ZIP archive must contain at least one media file.")
            if read_spreadsheet and (preferred_name := _preferred_zip_spreadsheet_name(names)):
                with source_zip.open(preferred_name) as source:
                    frame = _read_spreadsheet_dataframe(source, preferred_name, nrows=None)
                return ZipSpreadsheetSource(filename=preferred_name, frame=frame)
    finally:
        upload_file.seek(0)
    return None


def parse_json_mapping(raw_mapping: str) -> dict[str, Any]:
    """Parse a JSON object, returning an empty mapping for invalid or non-object input."""
    if not raw_mapping:
        return {}
    try:
        data = json.loads(raw_mapping)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def parse_directory_structure(structure: str) -> list[str]:
    """Split a slash-delimited directory template and strip braces from each non-empty component."""
    if not structure:
        return []
    return [part.strip("{}") for part in structure.strip("/").split("/") if part]


def validate_directory_mapping(relative_paths: list[str], structure: str) -> list[str]:
    """Warn about paths too shallow for the directory template, limiting detailed warnings to five."""
    if not structure:
        return []
    parts = parse_directory_structure(structure)
    if not parts:
        return []
    warnings = []
    for path in relative_paths:
        path_parts = [part for part in _safe_zip_path(path).split("/") if part]
        directory_parts = path_parts[:-1]
        if len(directory_parts) < len(parts):
            warnings.append(f"Path '{path}' is too shallow for '{structure}'.")
            if len(warnings) >= 5:
                warnings.append("Further directory mapping warnings omitted.")
                break
    return warnings


def build_archive_name(has_single_zip_upload: bool, upload_files, relative_paths: list[str]) -> str:
    """Choose the ZIP stem or shared top-level directory, falling back to a timestamped name."""
    timestamp = timezone.now().strftime("%Y%m%d-%H%M%S")
    fallback_name = f"upload_{timestamp}"

    if has_single_zip_upload and upload_files:
        stem = PurePosixPath(upload_files[0].name).stem.strip()
        return stem or fallback_name

    top_level_parts = []
    for path in relative_paths:
        safe_path = _safe_zip_path(path)
        path_parts = [part for part in safe_path.split("/") if part]
        if len(path_parts) > 1:
            top_level_parts.append(path_parts[0])

    unique_top_level_parts = {part for part in top_level_parts if part}
    if len(unique_top_level_parts) == 1:
        return next(iter(unique_top_level_parts))

    return fallback_name


def build_path_regex_from_directory_mapping(
    directory_mapping: dict[str, Any], *, directory_count: int | None = None, allow_identity_codes: bool = False
) -> str:
    """Build a path regex from directory roles, including ignored folders at a known depth."""
    if not directory_mapping:
        return ""

    normalized_mapping: dict[str, int] = {}
    for role, raw_position in directory_mapping.items():
        try:
            position = int(raw_position)
        except (TypeError, ValueError):
            continue
        if position < 0 or (directory_count is not None and position >= directory_count):
            continue
        normalized_mapping[str(role)] = position

    if not normalized_mapping:
        return ""

    role_patterns = {
        "check_date": r"(?P<check_date>\d{4}-?\d{2}-?\d{2})",
        "locality": r"(?P<locality>[^/]+)",
        "taxon": r"(?P<taxon>[^/]+)",
        "identity": r"(?P<identity>[^/]+)",
        # Keep accepting mappings saved by older upload forms.
        "unique_name": r"(?P<unique_name>[^/]+)",
    }
    if allow_identity_codes:
        # The selected-file extraction preview resolves both codes before applying assignments.
        role_patterns.update(code=r"(?P<code>[^/]+)", juv_code=r"(?P<juv_code>[^/]+)")
    path_depth = directory_count if directory_count is not None else max(normalized_mapping.values()) + 1
    parts = []
    for position in range(path_depth):
        role = next((name for name, mapped_position in normalized_mapping.items() if mapped_position == position), None)
        parts.append(role_patterns.get(role, r"[^/]+"))
    return "^" + "/".join(parts) + r"/[^/]+$"


def build_upload_zip(
    upload_files,
    spreadsheet_file=None,
    relative_path_manifest=None,
    directory_structure="",
    directory_mapping=None,
    path_regex="",
    spreadsheet_column_mapping=None,
    spreadsheet_path_adjustment=None,
):
    """Build or reuse a ZIP. The caller must close the returned file after storage."""
    upload_files, spreadsheet_file = split_upload_files(upload_files, spreadsheet_file)
    has_single_zip_upload = PurePosixPath(upload_files[0].name).suffix.lower() == ".zip"
    # The wizard sends payload-only rows. Also accept manifests that list the external spreadsheet.
    relative_path_manifest = relative_path_manifest or []
    if spreadsheet_file:
        relative_path_manifest = [
            entry
            for entry in relative_path_manifest
            if PurePosixPath(str(entry.get("filename") or entry.get("relative_path") or "")).suffix.lower()
            not in SPREADSHEET_SUFFIXES
        ]
    relative_paths = [
        _manifest_path_for_file(relative_path_manifest, index, upload_file.name)
        for index, upload_file in enumerate(upload_files)
    ]
    directory_mapping = directory_mapping or {}
    if not path_regex:
        path_regex = build_path_regex_from_directory_mapping(directory_mapping)
    spreadsheet_column_mapping = spreadsheet_column_mapping or {}
    spreadsheet_path_adjustment = spreadsheet_path_adjustment or {}
    directory_warnings = (
        [] if has_single_zip_upload else validate_directory_mapping(relative_paths, directory_structure)
    )
    if directory_structure and not has_single_zip_upload and not any("/" in path for path in relative_paths):
        directory_warnings.append("Directory structure was selected, but no relative paths were detected.")

    spreadsheet_summary = SpreadsheetSummary()
    sheet = None
    if has_single_zip_upload:
        sheet = _inspect_upload_zip(upload_files[0], read_spreadsheet=spreadsheet_file is None)
    if spreadsheet_file:
        spreadsheet_file.seek(0)
        try:
            frame = _read_spreadsheet_dataframe(spreadsheet_file, spreadsheet_file.name, nrows=None)
            sheet = ZipSpreadsheetSource(filename=spreadsheet_file.name, frame=frame)
        finally:
            spreadsheet_file.seek(0)

    normalized = None
    if sheet is not None:
        spreadsheet_summary = _build_spreadsheet_summary(sheet.filename, sheet.frame)
        normalized = _normalize_spreadsheet_columns(sheet.frame, spreadsheet_column_mapping)
        normalized = _apply_spreadsheet_path_adjustment(normalized, spreadsheet_path_adjustment)

    import_mapping = {
        "spreadsheet": {
            "filename": spreadsheet_summary.filename,
            "columns": spreadsheet_summary.columns,
            "normalized_columns": spreadsheet_summary.normalized_columns,
            "column_mapping": spreadsheet_column_mapping,
            "path_adjustment": spreadsheet_path_adjustment,
            "normalized_csv_filename": NORMALIZED_SPREADSHEET_FILENAME if normalized is not None else "",
        },
        "directory_structure": directory_structure,
        "directory_mapping": directory_mapping,
        "path_regex": path_regex,
        "path_source": (
            "archive_path"
            if has_single_zip_upload
            else ("relative_path" if any("/" in path for path in relative_paths) else "filename")
        ),
    }
    log_messages = [*directory_warnings, *spreadsheet_summary.warnings]

    if has_single_zip_upload and normalized is None:
        archive_name = build_archive_name(has_single_zip_upload, upload_files, relative_paths)
        return ZipBuildResult(
            file=upload_files[0],
            filename=upload_files[0].name,
            archive_name=archive_name,
            import_mapping=import_mapping,
            import_log="\n".join(log_messages),
            spreadsheet_summary=spreadsheet_summary,
        )

    archive_name = build_archive_name(has_single_zip_upload, upload_files, relative_paths)
    filename = f"{archive_name}.zip"
    # Storage consumes File.chunks() after the ZIP central directory is complete.
    buffer = tempfile.TemporaryFile(dir=settings.FILE_UPLOAD_TEMP_DIR)
    try:
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            if has_single_zip_upload:
                upload_files[0].seek(0)
                with zipfile.ZipFile(upload_files[0], "r") as source_zip:
                    for source_info in source_zip.infolist():
                        name = source_info.filename
                        if normalized is not None and PurePosixPath(name).name == NORMALIZED_SPREADSHEET_FILENAME:
                            continue
                        times = read_zip_file_times(upload_files[0], source_info)
                        info = zip_info_with_times(name, times)
                        info.compress_type = zipfile.ZIP_DEFLATED
                        info.external_attr = source_info.external_attr
                        with source_zip.open(source_info) as source, zip_file.open(
                            info, "w", force_zip64=True
                        ) as target:
                            copyfileobj(source, target)
                upload_files[0].seek(0)
            else:
                for name, upload in zip(relative_paths, upload_files):
                    _copy_upload_member(zip_file, name, upload)

            if spreadsheet_file:
                _copy_upload_member(zip_file, _safe_zip_path(spreadsheet_file.name), spreadsheet_file)

            if normalized is not None:
                with zip_file.open(NORMALIZED_SPREADSHEET_FILENAME, "w", force_zip64=True) as target:
                    with io.TextIOWrapper(target, encoding="utf-8-sig", newline="") as text:
                        normalized.to_csv(text, index=False)

        buffer.seek(0)
    except BaseException:
        buffer.close()
        raise

    return ZipBuildResult(
        file=File(buffer, name=filename),
        filename=filename,
        archive_name=archive_name,
        import_mapping=import_mapping,
        import_log="\n".join(log_messages),
        spreadsheet_summary=spreadsheet_summary,
    )
