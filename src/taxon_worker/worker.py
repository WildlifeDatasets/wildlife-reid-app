import json
import logging
import shutil
import time
import traceback
from functools import partial
from hashlib import sha256
from pathlib import Path

import pandas as pd

# Celery adds the working directory to sys.path only while loading this module.
from bbox_detection import detect_file
from celery import Celery
from celery.exceptions import Ignore
from detection_utils import inference_detection
from detection_utils.errors import DetectorUnavailableError
from detection_utils.inference_detection import ORIENTATION_MODEL_SOURCE, get_orientation_model
from detection_utils.inference_video import create_image_from_video
from detection_utils.model_cache import get_megadetector_checkpoint
from progress import ProgressReporter

from wildlife_model_cache import download_sam3_checkpoint_if_missing, prepare_model_weights

try:
    from taxon_utils import data_processing_pipeline, dataset_tools
    from taxon_utils.config import RABBITMQ_URL, REDIS_URL
    from taxon_utils.log import setup_logging
except ModuleNotFoundError as exc:
    if exc.name != "taxon_utils":
        raise
    from .taxon_utils import data_processing_pipeline, dataset_tools
    from .taxon_utils.config import RABBITMQ_URL, REDIS_URL
    from .taxon_utils.log import setup_logging

setup_logging()
logger = logging.getLogger("app")
logger = logging.getLogger(__file__)
logger.debug(f"{RABBITMQ_URL=}")
logger.debug(f"{REDIS_URL=}")
logger.debug("--------------------worker.py------------------logger.debug-------------")
try:
    taxon_worker = Celery("taxon_worker", broker=RABBITMQ_URL, backend=REDIS_URL)
except Exception as e:
    print(traceback.format_exc())
    raise e

MEDIA_DIR_PATH = Path("/shared_data/media")


@taxon_worker.task(bind=True, name="download_taxon_model_weights", track_started=True)
def download_taxon_model_weights(self):
    """Prepare the detection, OCR, orientation and species classification caches."""
    from taxon_utils.datetime_identification_ocr import cache_english_ocr_weights
    from taxon_utils.speciesnet_classifier import prepare_speciesnet

    steps = [("MegaDetector", get_megadetector_checkpoint)]
    if inference_detection.SAM3_ENABLED:
        steps.append(("SAM3", download_sam3_checkpoint_if_missing))
    steps += [
        ("EasyOCR (English)", cache_english_ocr_weights),
        ("Lynx orientation", partial(get_orientation_model, ORIENTATION_MODEL_SOURCE, device="cpu")),
        ("SpeciesNet", prepare_speciesnet),
    ]
    return prepare_model_weights(self, steps)


@taxon_worker.task(name="speciesnet_taxon_paths", soft_time_limit=600, time_limit=660)
def speciesnet_taxon_paths():
    """List rank paths for the whole SpeciesNet vocabulary so the API can backfill taxon ranks."""
    from taxon_utils.speciesnet_classifier import speciesnet_taxon_paths as taxon_paths

    return taxon_paths()


@taxon_worker.task(bind=True, name="redetect_bboxes", soft_time_limit=300, time_limit=360)
def redetect_bboxes(self, relative_path, options):
    """Run bbox detection for one media file."""
    task_id = self.request.id
    logger.info(
        "BBox detection started task_id=%s source=%s detector=%s confidence=%s",
        task_id,
        Path(relative_path).name,
        options.get("detector"),
        options.get("confidence"),
    )
    try:
        result = detect_file(relative_path, options, task_id=task_id)
        logger.info(
            "BBox detection finished task_id=%s status=%s detector=%s detections=%d",
            task_id,
            result.get("status"),
            result.get("detector"),
            len(result.get("detections", [])),
        )
        return result
    except DetectorUnavailableError as exc:
        logger.exception("BBox detector unavailable task_id=%s source=%s", task_id, Path(relative_path).name)
        return {"status": "error", "message": str(exc)}
    except Exception:
        logger.exception("BBox detection failed task_id=%s source=%s", task_id, Path(relative_path).name)
        return {"status": "error", "message": "Detection failed. Check the taxon worker logs and model availability."}
    finally:
        try:
            if not inference_detection.KEEP_DETECTION_MODEL_LOADED:
                inference_detection.del_detection_model()
            inference_detection.del_sam3_model()
            logger.info("BBox model cleanup finished task_id=%s", task_id)
        except Exception:
            logger.exception("BBox model cleanup failed task_id=%s", task_id)


def infer_prepared_media(metadata, progress=None, *, save_detection_images=True):
    """Detect and classify only the prepared media rows supplied by the caller."""
    if metadata.empty:
        raise ValueError("No prepared media files to process.")
    metadata = metadata.reset_index(drop=True).copy()
    metadata["detection_results"] = None
    on_sam3_download = None
    if progress is not None:
        progress.stage("detection", "Detecting objects")
        on_sam3_download = progress.report_sam3_download
    metadata = inference_detection.detect_animal_on_metadata(
        metadata,
        progress_callback=progress.object_callback(metadata, "detected") if progress is not None else None,
        save_detection_images=save_detection_images,
        on_sam3_download=on_sam3_download,
    )
    if progress is not None:
        progress.stage("classification", "Classifying taxa")
    data_processing_pipeline.run_taxon_classification_inference(
        metadata, progress_callback=progress.object_callback(metadata, "classified") if progress is not None else None
    )
    return metadata


@taxon_worker.task(bind=True, name="predict_prepared_media")
def predict_prepared_media(self, files=None, *, archive=None):
    """Return inference for selected media IDs and their prepared image paths."""
    if archive is not None:
        if files is not None:
            raise ValueError("Supply either media entries or an archive manifest.")
        return _predict_prepared_manifest(self, **archive)

    media_root = MEDIA_DIR_PATH.resolve()
    rows = []
    seen = set()

    def resolve_path(value, media_id):
        relative_path = Path(value)
        path = (media_root / relative_path).resolve()
        if relative_path.is_absolute() or not path.is_relative_to(media_root) or not path.is_file():
            raise ValueError(f"Missing or invalid prepared path for media ID {media_id}.")
        return str(path)

    for entry in files:
        media_id = entry["media_id"]
        if type(media_id) is not int or media_id <= 0 or media_id in seen:
            raise ValueError("Media IDs must be positive and unique.")
        media_type = entry["media_type"]
        if media_type not in {"image", "video"}:
            raise ValueError(f"Unsupported media type for media ID {media_id}.")
        image_path = resolve_path(entry["image_path"], media_id)
        media_path = resolve_path(entry["media_path"], media_id) if media_type == "video" else image_path
        if media_type == "video" and media_path == image_path:
            raise ValueError(f"A prepared video frame is required for media ID {media_id}.")
        seen.add(media_id)
        rows.append(
            {
                "media_id": media_id,
                "media_type": media_type,
                "full_image_path": image_path,
                "absolute_media_path": media_path,
            }
        )

    metadata = infer_prepared_media(
        pd.DataFrame(rows), ProgressReporter(self, do_init=False, retry=True), save_detection_images=False
    )
    results = metadata.drop(columns=["full_image_path", "absolute_media_path"])
    return json.loads(results.to_json(orient="records", double_precision=15))


@taxon_worker.task(bind=True, name="reclassify_observations")
def reclassify_observations(self, files):
    """Classify normalized boxes on prepared images without running detection."""
    if not isinstance(files, list) or not files:
        raise ValueError("At least one prepared image is required.")
    media_root = MEDIA_DIR_PATH.resolve()
    rows = []
    seen = set()
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("image_path"), str):
            raise ValueError("A relative prepared image path is required.")
        relative_path = Path(entry["image_path"])
        path = (media_root / relative_path).resolve()
        if relative_path.is_absolute() or not path.is_relative_to(media_root) or not path.is_file():
            raise ValueError("Missing or invalid prepared image path.")
        observations = entry.get("observations")
        if not isinstance(observations, list) or not observations:
            raise ValueError("At least one observation is required per image.")
        boxes = []
        for observation in observations:
            if not isinstance(observation, dict):
                raise ValueError("Invalid observation entry.")
            observation_id = observation.get("observation_id")
            if type(observation_id) is not int or observation_id <= 0 or observation_id in seen:
                raise ValueError("Observation IDs must be positive and unique.")
            bbox = observation.get("bbox")
            if (
                not isinstance(bbox, (list, tuple))
                or len(bbox) != 4
                or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in bbox)
                or bbox[0] >= bbox[2]
                or bbox[1] >= bbox[3]
            ):
                raise ValueError(f"Invalid normalized bbox for observation {observation_id}.")
            seen.add(observation_id)
            boxes.append({"observation_id": observation_id, "bbox": list(bbox)})
        rows.append({"full_image_path": str(path), "detection_results": boxes})

    metadata = pd.DataFrame(rows)
    data_processing_pipeline.run_taxon_classification_inference(metadata, existing_boxes=True)
    return [
        {"observation_id": box["observation_id"], "classification": box["classification"]}
        for boxes in metadata.detection_results
        for box in boxes
    ]


def _prepare_archive_metadata(
    input_archive_file,
    output_dir,
    output_metadata_file,
    progress,
    *,
    do_init,
    contains_identities,
    sequence_time_limit_s=None,
    path_structure_regex=None,
    path_structure_mapping=None,
    read_timestamp_ocr=True,
    defer_timestamps=False,
    allowed_original_paths=None,
):
    output_images_dir = output_dir / "images"
    post_update_csv_path = output_dir / "mediafile.post_update.csv"
    num_cores = 1
    logger.info("Import pipeline stage: prepare metadata")
    if do_init:
        if defer_timestamps:
            progress.omit("read_exif")
        if defer_timestamps or not read_timestamp_ocr:
            progress.omit("read_ocr")
        progress.stage("prepare_metadata", "Extracting uploaded archive")
        shutil.rmtree(output_images_dir, ignore_errors=True)
        post_update_csv_path.unlink(missing_ok=True)
        metadata, _ = data_processing_pipeline.data_preprocessing(
            input_archive_file,
            media_dir_path=output_images_dir,
            num_cores=num_cores,
            contains_identities=contains_identities,
            post_update_csv_path=post_update_csv_path,
            sequence_time_limit_s=sequence_time_limit_s,
            path_structure_regex=path_structure_regex,
            path_structure_mapping=path_structure_mapping,
            allowed_original_paths=allowed_original_paths,
            progress=progress,
            read_timestamp_ocr=read_timestamp_ocr,
            defer_timestamps=defer_timestamps,
        )
        metadata, df_failing0 = data_processing_pipeline.keep_correctly_loaded_images(metadata)
        logger.debug("Prepared metadata from archive: %s rows", len(metadata))
        logger.info("Import pipeline stage: build video previews")
        metadata["full_image_path"] = metadata["image_path"].apply(lambda x: str(output_images_dir / x))
        metadata["absolute_media_path"] = [pth for pth in metadata["full_image_path"]]
        metadata["detection_results"] = [None] * len(metadata)
        if metadata["media_type"].eq("video").any():
            progress.stage("video_previews", "Extracting preview images from videos")
            metadata = create_image_from_video(
                metadata,
                progress_callback=progress.callback("Extracting preview images from videos"),
            )
        else:
            progress.omit("video_previews")
        metadata, df_failing1 = data_processing_pipeline.keep_correctly_loaded_images(metadata)
        pd.concat([df_failing0, df_failing1]).to_csv(
            output_metadata_file.with_suffix(".failed.csv"), encoding="utf-8-sig"
        )
    else:
        progress.stage("load_metadata", "Loading prepared metadata")
        logger.info("Using existing metadata file: %s", output_metadata_file)
        logger.debug(f"{output_metadata_file=}, {output_metadata_file.stat().st_size=}")
        metadata = pd.read_csv(output_metadata_file, index_col=0)
        if allowed_original_paths is not None:
            allowed = set(allowed_original_paths)
            metadata = metadata[metadata["original_path"].map(lambda path: str(path).replace("\\", "/") in allowed)]
        metadata["full_image_path"] = metadata["image_path"].apply(lambda x: str(output_images_dir / x))
        if "absolute_media_path" not in metadata:
            metadata["absolute_media_path"] = metadata["full_image_path"]
        metadata["detection_results"] = None
        metadata, df_failing = data_processing_pipeline.keep_correctly_loaded_images(metadata)
        if not df_failing.empty:
            df_failing.to_csv(output_metadata_file.with_suffix(".failed.csv"), encoding="utf-8-sig")
        logger.debug("Loaded existing metadata rows: %s", len(metadata))

    if metadata.empty:
        raise FileNotFoundError("No readable media files remain after preparing the upload.")

    return metadata


def _finish_archive_metadata(metadata, output_dir, output_archive_file, output_metadata_file, progress, *, do_init):
    progress.stage("previews", "Creating media previews")
    data_processing_pipeline.make_previews(
        metadata, output_dir, force=do_init, progress_callback=progress.callback("Creating media previews")
    )
    spreadsheet = output_dir / "mediafile.post_update.csv"
    if spreadsheet.exists():
        metadata = post_update_with_spreadsheet(metadata, spreadsheet)
    progress.stage("finalize", "Writing metadata and output archive")
    metadata.to_csv(output_metadata_file, encoding="utf-8-sig")
    dataset_tools.make_zipfile_with_categories(output_archive_file, output_dir / "images", metadata)
    progress.update(1, 1, message="Handing results back for import", force=True)


def _archive_progress(task, output_dir, *, do_init):
    task_id = task.request.id
    marker = None
    if task_id:
        marker = Path(output_dir) / f".taxon-cancelled-{sha256(task_id.encode()).hexdigest()}"
    return ProgressReporter(task, do_init=do_init, cancellation_marker=marker)


@taxon_worker.task(bind=True, name="prepare_taxon_archive")
def prepare_taxon_archive(
    self,
    input_archive_file,
    output_dir,
    output_metadata_file,
    manifest_path,
    contains_identities=False,
    force_init=False,
    path_structure_regex=None,
    path_structure_mapping=None,
    allowed_original_paths=None,
    read_timestamp_ocr=None,
    defer_timestamps=None,
):
    """Prepare archive media and hand the manifest to the API for registration."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_metadata_file = Path(output_metadata_file)
    do_init = force_init or not output_metadata_file.exists()
    # Accept queued tasks from API versions that passed these flags in headers.
    if read_timestamp_ocr is None:
        read_timestamp_ocr = (self.request.headers or {}).get("read_timestamp_ocr", False) is True
    if defer_timestamps is None:
        defer_timestamps = (self.request.headers or {}).get("defer_timestamps", False) is True
    progress = _archive_progress(self, output_dir, do_init=do_init)
    metadata = _prepare_archive_metadata(
        Path(input_archive_file),
        output_dir,
        output_metadata_file,
        progress,
        do_init=do_init,
        contains_identities=contains_identities,
        path_structure_regex=path_structure_regex,
        path_structure_mapping=path_structure_mapping,
        allowed_original_paths=allowed_original_paths,
        read_timestamp_ocr=read_timestamp_ocr,
        defer_timestamps=defer_timestamps,
    )
    # Explicit spreadsheet times and localities must be registered before the independent jobs start.
    spreadsheet = output_dir / "mediafile.post_update.csv"
    if defer_timestamps and do_init and spreadsheet.exists():
        metadata = post_update_with_spreadsheet(
            metadata.assign(media_id=range(len(metadata))),
            spreadsheet,
            columns={"datetime", "locality_name", "vanilla_location"},
        ).drop(columns="media_id")
    # Carry the plan across registration in the internal manifest only.
    metadata["_progress_stages"] = ",".join(progress.ranges)
    metadata.to_csv(manifest_path, encoding="utf-8-sig")
    return {"status": "PREPARED", "percent": int(progress.ranges["detection"][0]), "stages": list(progress.ranges)}


def _predict_prepared_manifest(task, manifest_path, output_dir, output_archive_file, output_metadata_file):
    """Run inference and produce legacy export artifacts from the registered media manifest."""
    metadata = pd.read_csv(manifest_path, index_col=0)
    if metadata["media_id"].isna().any() or not metadata["media_id"].is_unique:
        raise ValueError("Each prepared media row must have a unique registered media ID.")
    stages = metadata.pop("_progress_stages").iloc[0].split(",") if "_progress_stages" in metadata else []
    progress = _archive_progress(task, output_dir, do_init="load_metadata" not in stages)
    for optional in ("read_ocr", "video_previews"):
        if stages and optional in progress.ranges and optional not in stages:
            progress.omit(optional)
    metadata = infer_prepared_media(metadata, progress)
    if metadata["detection_results"].isna().any():
        raise ValueError("Detection did not produce results for all registered media.")
    _finish_archive_metadata(
        metadata,
        Path(output_dir),
        Path(output_archive_file),
        Path(output_metadata_file),
        progress,
        do_init=True,
    )
    return {"status": "DONE", "stages": list(progress.ranges), **progress.objects}


# TODO(remove-legacy-predict): Remove this block with the cleanup in TODO.md.
# @taxon_worker.task(bind=True, name="predict")
def predict_legacy_archive(
    self,
    input_archive_file: str,
    output_dir: str,
    output_archive_file: str,
    output_metadata_file: str,
    contains_identities: bool = False,
    force_init: bool = False,
    sequence_time_limit_s: int | None = None,
    detection_model_path: str = None,
    detection_model_architecture: str = None,
    path_structure_regex: str = None,
    path_structure_mapping: dict = None,
    **kwargs,
):
    """Prepare import data and species classification inference.

    What it does:
    - unzips input_archive_file
    - prepares metadata dataframe
    - extract date/time from EXIF if possible
    - runs species classification inference
    - save images into .webp format
    - creates preview images
    - saves output archive and metadata

    If the output_metadata_file does not exist, the metadata is
    created based on the content of input_archive_file and saved to output_metadata_file.
    If the output_metadata_file exists, it is directly used as input for the inference.
    """
    # TODO implement detection_model_path and detection_model_architecture parameters
    # if empty string is given, select whole media file for detection.
    # detection_model_path=r"https://github.com/ecologize/CameraTraps/releases/download/v5.0/md_v5a.0.0.pt",
    # detection_model_architecture="ultralytics/yolov5:915bbf2",
    try:
        task_started_at = time.monotonic()
        logger.info(
            "Applying species identification task with args: "
            + f"{input_archive_file=}, {output_dir=}, {contains_identities=}."
        )
        logger.debug(f"celery {self.request.id=}")
        # prepare input and output file names
        input_archive_file = Path(input_archive_file)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_archive_file = Path(output_archive_file)
        output_metadata_file = Path(output_metadata_file)
        do_init = force_init or (not output_metadata_file.exists())
        progress = _archive_progress(self, output_dir, do_init=do_init)

        metadata = _prepare_archive_metadata(
            input_archive_file,
            output_dir,
            output_metadata_file,
            progress,
            do_init=do_init,
            contains_identities=contains_identities,
            sequence_time_limit_s=sequence_time_limit_s,
            path_structure_regex=path_structure_regex,
            path_structure_mapping=path_structure_mapping,
        )
        metadata = infer_prepared_media(metadata, progress)
        _finish_archive_metadata(
            metadata,
            output_dir,
            output_archive_file,
            output_metadata_file,
            progress,
            do_init=do_init,
        )
        logger.info("Finished processing in %.1fs", time.monotonic() - task_started_at)
        out = {"status": "DONE"}
    except Ignore:
        raise
    except Exception:
        error = traceback.format_exc()
        logger.critical(f"Returning unexpected error output: '{error}'.")
        out = {"status": "ERROR", "error": error}
    return out


def post_update_with_spreadsheet(metadata, post_update_csv_path, *, columns=None):
    """Update metadata dataframe with values from post_update_csv_path."""
    # this is not well tested
    metadata_post_update = pd.read_csv(post_update_csv_path, index_col=0).drop(columns=["media_id"], errors="ignore")
    # Exported spreadsheets can contain paths and inference results from an older
    # upload. Only import user metadata, never replace the prepared media paths.
    if columns is None:
        columns = {
            "datetime",
            "locality_name",
            "vanilla_location",
            "latitude",
            "longitude",
            "unique_name",
            "code",
            "juv_code",
            "taxon",
            "predicted_category",
        }
    metadata_post_update = metadata_post_update[
        [column for column in metadata_post_update if column in columns or column == "original_path"]
    ]
    if "original_path" in metadata_post_update.columns:
        if "media_id" in metadata:
            metadata_post_update = metadata_post_update.drop_duplicates("original_path", keep="last")
        # join on column "original_path" if the column exists, use the column from post_update_metadata
        logger.debug(f"{metadata['original_path']=}")
        logger.debug(f"{metadata_post_update['original_path']=}")
        logger.debug(f"{metadata.columns=}")
        logger.debug(f"{metadata_post_update.columns=}")

        # Perform an inner join to ensure only rows from metadata are retained
        merged_df = metadata.merge(
            metadata_post_update,
            on="original_path",
            how="left",  # Keeps all rows from `metadata`, matching only from `metadata_post_update`
            suffixes=("", "_post_update"),
        )
        logger.debug("Merging metadata with post_update_csv.")
        logger.debug(f"{merged_df.shape=}")
        # print sample of 5 records
        logger.debug(f"{merged_df.head(5)=}")

        # Overwrite columns from `metadata` with those from `metadata_post_update` if they exist
        for col in metadata_post_update.columns:
            if col != "original_path":  # Skip the join column
                if col in metadata.columns:  # Only overwrite common columns
                    if col == "predicted_category":
                        merged_df["taxon_from_spreadsheet"] = merged_df["predicted_category_post_update"].notna()
                        merged_df.loc[merged_df["taxon_from_spreadsheet"], "predicted_prob"] = None
                    if col == "datetime" and "datetime_source" in metadata.columns:
                        merged_df.loc[merged_df["datetime_post_update"].notna(), "datetime_source"] = "Spreadsheet"
                    merged_df[col] = merged_df[f"{col}_post_update"].combine_first(merged_df[col])
                    merged_df.drop(columns=[f"{col}_post_update"], inplace=True)
        metadata = merged_df
        logger.debug("Merged metadata with post_update_csv.")
        logger.debug(f"{metadata.shape=}")
    else:
        logger.warning("Column 'original_path' not found in post_update_csv. Skipping.")
        logger.debug(f"{post_update_csv_path=}")
        logger.debug(f"{metadata_post_update.columns=}")
    return metadata
