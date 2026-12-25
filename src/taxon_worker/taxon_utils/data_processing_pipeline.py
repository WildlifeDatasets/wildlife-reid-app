import logging
import traceback
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import skimage.io
from PIL import Image
from tqdm import tqdm

from .dataset_tools import data_preprocessing
from .speciesnet_classifier import run_taxon_classification_inference

try:
    from ..infrastructure_utils import log_tools
except ImportError:
    from infrastructure_utils import log_tools


logger = logging.getLogger("app")
logger.setLevel(logging.DEBUG)


def data_processing(
    zip_path: Path,
    media_dir_path: Path,
    csv_path: Path,
    *,
    num_cores: Optional[int] = None,
    sequence_time_limit_s: Optional[int] = None,
    contains_identities: bool = False,
) -> pd.DataFrame:
    """Preprocessing and prediction on data in ZIP file.

    Files are renamed according to the hash based on input path.

    Parameters
    ----------
    zip_path
        Path to input zip file.
    media_dir_path
        Path to content of zip. The file names are hashed.
    csv_path
        Path to output CSV file.
    """
    if sequence_time_limit_s is None:
        sequence_time_limit_s = 120
    logger.debug(f"{media_dir_path=}, {zip_path=}, {csv_path=}")
    # create metadata dataframe
    metadata, _ = data_preprocessing(
        zip_path,
        media_dir_path,
        num_cores=num_cores,
        contains_identities=contains_identities,
        sequence_time_limit_s=sequence_time_limit_s,
    )
    metadata, df_failing = keep_correctly_loaded_images(metadata)
    df_failing.to_csv(csv_path.with_suffix(".failed.csv"), encoding="utf-8-sig")

    # This standalone entry point needs the same prepared frames and boxes as the worker.
    try:
        from ..detection_utils.inference_detection import detect_animal_on_metadata
        from ..detection_utils.inference_video import create_image_from_video
    except ImportError:
        from detection_utils.inference_detection import detect_animal_on_metadata
        from detection_utils.inference_video import create_image_from_video

    metadata["full_image_path"] = metadata["image_path"].map(lambda path: str(media_dir_path / path))
    metadata["absolute_media_path"] = metadata["full_image_path"]
    metadata["detection_results"] = None
    metadata = detect_animal_on_metadata(create_image_from_video(metadata))
    run_taxon_classification_inference(metadata)

    # move_files_from_temp(media_dir_path, metadata)

    # save metadata file
    metadata.to_csv(csv_path, encoding="utf-8-sig")
    return metadata


def keep_correctly_loaded_images(metadata) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split readable media from failed rows, including missing converted files."""
    metadata = metadata.copy()
    supported_media = metadata["media_type"].isin(("image", "video"))
    metadata.loc[~supported_media, "read_error"] = "Unsupported media type"

    if "read_error" not in metadata:
        metadata["read_error"] = ""
    metadata["read_error"] = metadata["read_error"].fillna("").astype(str)

    if "full_image_path" in metadata:
        missing_file = ~metadata["full_image_path"].apply(lambda path: Path(path).is_file())
        metadata.loc[missing_file & (metadata["read_error"] == ""), "read_error"] = metadata.loc[
            missing_file & (metadata["read_error"] == ""), "full_image_path"
        ].apply(lambda path: f"Prepared media file does not exist: {path}")

    failing = metadata[metadata["read_error"] != ""].copy().reset_index(drop=True)
    correct = metadata[metadata["read_error"] == ""].copy().reset_index(drop=True)
    return correct, failing


# new function


def _variant_rel_path(path: Path, output_dir: Path) -> str:
    return path.relative_to(output_dir).as_posix()


def _media_variant_paths(row, output_dir: Path) -> dict:
    mediafile_path = Path(row["absolute_media_path"])
    mediafile_name = mediafile_path.name

    preview_abs_pth = output_dir / "previews" / mediafile_name
    if row["media_type"] == "video":
        preview_abs_pth = preview_abs_pth.with_suffix(".mp4")
    else:
        preview_abs_pth = preview_abs_pth.with_suffix(".webp")

    thumbnail_abs_pth = (output_dir / "thumbnails" / mediafile_name).with_suffix(".webp")
    static_thumbnail_abs_pth = (output_dir / "static_thumbnails" / mediafile_name).with_suffix(".webp")
    return {
        "preview_path": preview_abs_pth,
        "thumbnail_path": thumbnail_abs_pth,
        "static_thumbnail_path": static_thumbnail_abs_pth,
    }


def _optional_path_from_row(row, column_name: str, fallback: Path) -> Path:
    value = row.get(column_name)
    if value is None or pd.isna(value) or (isinstance(value, str) and value.strip() == ""):
        return fallback
    return Path(value)


def make_gif_from_video_file(video_path: Path, thumbnail_path: Path, width: int = 400, num_frames: int = 30) -> bool:
    """Create an animated thumbnail from a video file."""
    try:
        cap = cv2.VideoCapture(str(video_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            logger.warning("Cannot create animated thumbnail from video without frames: %s", video_path)
            return False

        frames = []
        for i in range(num_frames):
            frame_idx = int(i * frame_count / num_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            scale = float(width) / frame.shape[1]
            frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if not frames:
            logger.warning("Cannot create animated thumbnail from unreadable video: %s", video_path)
            return False

        thumbnail_path.parent.mkdir(exist_ok=True, parents=True)
        frame_one = Image.fromarray(frames[0])
        remaining_frames = [Image.fromarray(frame) for frame in frames[1:]]
        save_kwargs = {
            "append_images": remaining_frames,
            "save_all": True,
            "duration": 100,
            "loop": 0,
        }
        if thumbnail_path.suffix.lower() == ".webp":
            save_kwargs.update({"format": "WEBP", "quality": 85, "method": 5})
        frame_one.save(thumbnail_path, **save_kwargs)
        return True
    except Exception:
        logger.warning(
            "Cannot create animated thumbnail from video '%s'. Exception: %s",
            video_path,
            traceback.format_exc(),
        )
        return False


def make_previews(
    metadata,
    output_dir,
    preview_width=1200,
    thumbnail_width=400,
    force: bool = False,
    progress_callback=None,
):
    """Create preview, animated thumbnail and static thumbnail files for each media file."""
    output_dir = Path(output_dir)
    logger.info("Preview stage: creating media variants for %s media rows.", len(metadata))
    generated_by_media_path = {}
    for position, (_, row) in enumerate(tqdm(metadata.iterrows(), total=len(metadata), desc="Creating previews")):
        mediafile_path = Path(row["absolute_media_path"])
        media_key = str(mediafile_path)
        if media_key not in generated_by_media_path:
            variant_paths = _media_variant_paths(row, output_dir)
            preview_abs_pth = variant_paths["preview_path"]
            thumbnail_abs_pth = variant_paths["thumbnail_path"]
            static_thumbnail_abs_pth = variant_paths["static_thumbnail_path"]
            static_source_path = _optional_path_from_row(row, "full_image_path", mediafile_path)

            if row["media_type"] == "image":
                if force or not preview_abs_pth.exists():
                    make_thumbnail_from_file(mediafile_path, preview_abs_pth, width=preview_width)
                if force or not thumbnail_abs_pth.exists():
                    make_thumbnail_from_file(mediafile_path, thumbnail_abs_pth, width=thumbnail_width)
            elif row["media_type"] == "video":
                if force or not preview_abs_pth.exists():
                    convert_to_mp4(mediafile_path, preview_abs_pth, force=force)
                if force or not thumbnail_abs_pth.exists():
                    make_gif_from_video_file(mediafile_path, thumbnail_abs_pth, width=thumbnail_width)

            if force or not static_thumbnail_abs_pth.exists():
                make_thumbnail_from_file(static_source_path, static_thumbnail_abs_pth, width=thumbnail_width)

            generated_by_media_path[media_key] = {
                column_name: _variant_rel_path(path, output_dir)
                for column_name, path in variant_paths.items()
                if path.exists()
            }

        for column_name, rel_path in generated_by_media_path[media_key].items():
            metadata.loc[row.name, column_name] = rel_path
        if progress_callback is not None:
            progress_callback(position + 1, len(metadata))

    return metadata


class TempLogContext:
    def __init__(self, logger_names: list, levels: list):

        self.logger_names = logger_names
        self.levels = levels
        self.loggers = [logging.getLogger(logger_name) for logger_name in logger_names]

    def __enter__(self):
        self.old_levels = [logger.level for logger in self.loggers]
        for logger, level in zip(self.loggers, self.levels):
            logger.setLevel(level)

    def __exit__(self, exc_type, exc_value, traceback):
        for logger, level in zip(self.loggers, self.old_levels):
            logger.setLevel(level)


def make_thumbnail_from_file(image_path: Path, thumbnail_path: Path, width: int = 800) -> bool:
    """Create a smaller thumbnail image from the input image.

    Returns:
        True if the processing succeeded, False otherwise.
    """
    try:
        with log_tools.TempLogContext(
            ["skimage.io", "PIL", "tifffile"], [logging.WARNING, logging.WARNING, logging.WARNING]
        ):
            image = skimage.io.imread(image_path)

        if image is None:
            raise ValueError("Image could not be read.")

        # Rescale
        scale = float(width) / image.shape[1]
        new_size = (int(image.shape[1] * scale), int(image.shape[0] * scale))
        image_rescaled = cv2.resize(image, new_size)

        # Convert to PIL Image for saving (better format support)
        if image_rescaled.dtype != np.uint8:
            image_rescaled = (image_rescaled * 255).astype(np.uint8)
        if image_rescaled.ndim == 2:  # grayscale
            pil_image = Image.fromarray(image_rescaled, mode="L")
        else:
            pil_image = Image.fromarray(image_rescaled)

        thumbnail_path.parent.mkdir(exist_ok=True, parents=True)

        # Choose quality
        suffix = thumbnail_path.suffix.lower()
        if suffix in (".jpg", ".jpeg"):
            quality = 85
            save_kwargs = {"quality": quality, "optimize": True}
        elif suffix == ".webp":
            save_kwargs = {"quality": 85, "method": 5}
        else:
            save_kwargs = {}

        pil_image.save(thumbnail_path, **save_kwargs)
        return True

    except Exception:
        logger.warning(f"Cannot create thumbnail from file '{image_path}'. Exception: {traceback.format_exc()}")
        return False


# def make_thumbnail_from_file(image_path: Path, thumbnail_path: Path, width: int = 800) -> bool:
#     """Create small thumbnail image from input image.
#
#     Returns:
#         True if the processing is ok.
#
#     """
#     try:
#         with log_tools.TempLogContext(
#             ["skimage.io", "PIL", "tifffile"], [logging.WARNING, logging.WARNING, logging.WARNING]
#         ):
#             image = skimage.io.imread(image_path)
#         scale = float(width) / image.shape[1]
#         scale = [scale, scale, 1]
#         image_rescaled = cv2.resize(image, (0, 0), fx=scale[0], fy=scale[1])
#         # image_rescaled = skimage.transform.rescale(image, scale=scale, anti_aliasing=True)
#         # image_rescaled = (image_rescaled * 255).astype(np.uint8)
#         # logger.info(f"{image_rescaled.shape=}, {image_rescaled.dtype=}")
#         thumbnail_path.parent.mkdir(exist_ok=True, parents=True)
#         if thumbnail_path.suffix.lower() in (".jpg", ".jpeg"):
#             quality = 85
#         else:
#             quality = None
#         skimage.io.imsave(thumbnail_path, image_rescaled, quality=quality)
#         return True
#     except Exception:
#         logger.warning(f"Cannot create thumbnail from file '{image_path}'. Exception: {traceback.format_exc()}")
#         return False


def convert_to_mp4(input_video_path: Union[str, Path], output_video_path: Union[str, Path], force: bool = False):
    """Convert video to MP4 format using H.264 video codec and AAC audio codec."""
    import os.path
    import subprocess

    input_video_path = str(input_video_path)
    output_video_path = str(output_video_path)

    # Check if input file exists
    if not os.path.exists(input_video_path):
        raise FileNotFoundError(f"The input file '{input_video_path}' does not exist.")
    if os.path.exists(output_video_path):
        logger.warning(f"The output file '{output_video_path}' already exists. Force overwrite={force}.")
    Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)

    # ffmpeg command to convert video to MP4 (H.264 + AAC)
    command = [
        "ffmpeg",
        # "-y",  # Overwrite output file if it exists
        "-i",
        str(input_video_path),  # Input video file
        "-c:v",
        "libx264",  # Set the video codec to H.264
        "-c:a",
        "aac",  # Set the audio codec to AAC
        "-b:a",
        "192k",  # Audio bitrate (you can adjust this)
        "-strict",
        "experimental",  # For using AAC
        str(output_video_path),  # Output video file
    ]
    if force:
        # Overwrite output file if it exists
        command.insert(1, "-y")

    try:
        # Run the ffmpeg command
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # check=True
        )
        if result.returncode != 0:
            logger.error(f"Error during conversion: {result.stderr}\nCommand: {' '.join(command)}")
            raise subprocess.CalledProcessError(result.returncode, command, output=result.stdout, stderr=result.stderr)
        # logger.debug(f"Conversion successful! Output saved at '{output_video_path}'")
    except subprocess.CalledProcessError as e:
        logger.error(f"Error during conversion of {str(input_video_path)} to {str(output_video_path)}: {e}")
        logger.debug(traceback.format_exc())
