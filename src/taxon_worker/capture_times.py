"""Read capture times without loading the detection or classification models."""

import logging
import shutil
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

logger = logging.getLogger(__name__)


def _file(root, name):
    root = root.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Source media unavailable.")
    return path


@contextmanager
def _source(shared_root, entry):
    if entry.get("original_file"):
        yield _file(shared_root / "media_originals", entry["original_file"])
    elif entry.get("archive_file"):
        member = entry["member"]
        with ZipFile(_file(shared_root / "media", entry["archive_file"])) as archive:
            matches = [
                info
                for info in archive.infolist()
                if not info.is_dir() and PurePosixPath(info.filename.replace("\\", "/")).as_posix() == member
            ]
            if len(matches) != 1:
                raise ValueError("Source ZIP member unavailable or ambiguous.")
            with TemporaryDirectory() as directory:
                path = Path(directory) / PurePosixPath(member).name
                with archive.open(matches[0]) as source, path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                yield path
    else:
        yield _file(shared_root / "media", entry["media_file"])


def read_capture_times(entries, shared_root, read_ocr=False):
    """Return time, provenance and EXIF metadata independently for each registered file."""
    from taxon_utils.sequence_identification import add_datetime

    def read_batch(batch):
        results = []
        paths = []
        available = []
        with ExitStack() as stack:
            for entry in batch:
                try:
                    paths.append(stack.enter_context(_source(shared_root, entry)))
                    available.append(entry)
                except Exception:
                    logger.exception("Could not open original media %s", entry["id"])
                    results.append({"id": entry["id"], "error": "Could not read original media."})
            if not paths:
                return results
            dates, errors, sources, exifs = add_datetime(
                paths, ocr_suffixes=tuple({path.suffix.lower() for path in paths}) if read_ocr else ()
            )
            for entry, path, value, error, source, exif in zip(
                available, paths, dates, errors, sources, exifs, strict=True
            ):
                exif = {key: value for key, value in exif.items() if key not in {"SourceFile", "File:Directory"}}
                if source == "File system" and entry.get("archive_file"):
                    value, source = entry.get("zip_datetime"), entry.get("zip_source")
                elif source == "File system":
                    times = path.stat()
                    value = datetime.fromtimestamp(
                        min(times.st_mtime, times.st_ctime, times.st_atime), timezone.utc
                    ).isoformat()
                result = {"id": entry["id"], "datetime": value, "source": source, "exif": exif}
                if error:
                    result["warning"] = error
                results.append(result)
        return results

    def safely_read(batch):
        try:
            return read_batch(batch)
        except Exception:
            logger.exception("Could not read capture time for batch")
            if len(batch) == 1:
                return [{"id": batch[0]["id"], "error": "Could not read original media."}]
            return [result for entry in batch for result in safely_read([entry])]

    direct = [entry for entry in entries if not entry.get("archive_file")]
    results = safely_read(direct) if direct else []
    # Legacy videos may be large; stage only one ZIP member at a time.
    for entry in entries:
        if entry.get("archive_file"):
            results.extend(safely_read([entry]))
    return results
