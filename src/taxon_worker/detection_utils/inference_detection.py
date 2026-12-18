import logging
import os
import traceback
from pathlib import Path
from threading import RLock
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torchvision.transforms as T
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

from wildlife_model_cache import download_sam3_checkpoint_if_missing, log_model_operation

from .errors import DetectorUnavailableError
from .model_cache import (
    MEGADETECTOR_CONFIDENCE,
    MEGADETECTOR_IMAGE_SIZE,
    MEGADETECTOR_MODEL,
    TORCH_HUB_CACHE_DIR,
    get_megadetector_checkpoint,
)

try:
    from ..infrastructure_utils import mem
except ImportError:
    from infrastructure_utils import mem

# import infrastructure_utils from local directory

# DEVICE = torch.device(0 if torch.cuda.is_available() else "cpu")
DEVICE = mem.get_torch_cuda_device_if_available(0)

logger = logging.getLogger("app")
logger.info(f"Using device: {DEVICE}")

logger.info("Initializing MegaDetector model and loading pre-trained checkpoint.")

MEDIA_DIR = Path("/shared_data/media")
DETECTION_MODEL = None
DETECTION_MODEL_LOCK = RLock()
DETECTION_MODEL_WARMED_UP = False
ORIENTATION_MODEL = None
ORIENTATION_MODEL_SOURCE = "hf-hub:strakajk/Lynx-Orientation-ResNet10t-176"

SAM3 = None
SAM3_PREDICTOR: Any | None = None

CLS_TO_ORIENTATION = {0: "back", 1: "front", 2: "left", 3: "right"}
KEEP_DETECTION_MODEL_LOADED = os.getenv("TAXON_KEEP_DETECTION_MODEL_LOADED", "").lower() in ("1", "true", "yes")
WARM_UP_DETECTION_MODEL_ON_START = os.getenv("TAXON_WARM_UP_DETECTION_MODEL_ON_START", "true").lower() in (
    "1",
    "true",
    "yes",
)
SAM3_FALLBACK_CONF = float(os.getenv("TAXON_SAM3_FALLBACK_CONF", "0.5"))
SAM3_ENABLED = os.getenv("TAXON_SAM3_ENABLED", "true").lower() in ("1", "true", "yes")


def pad_image(image: np.ndarray, bbox: Union[list, np.ndarray], border: float = 0.25) -> np.ndarray:
    """Crop the image, pad to square and add a border."""
    # get bbox and image
    x0, y0, x1, y1 = np.round(bbox).astype(int)
    w, h = x1 - x0, y1 - y0
    cropped_image = image[y0:y1, x0:x1]

    # add padding
    dif = np.abs(w - h)
    pad_value_0 = np.floor(dif / 2).astype(int)
    pad_value_1 = dif - pad_value_0
    pad_w = 0
    pad_h = 0

    if w > h:
        y0 -= pad_value_0
        y1 += pad_value_1
        pad_h += pad_value_0
    else:
        x0 -= pad_value_0
        x1 += pad_value_1
        pad_w += pad_value_0

    border = np.round((np.max([w, h]) * (border / 2)) / 2).astype(int)
    pad_w += border
    pad_h += border

    padded_image = np.pad(cropped_image, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="constant")
    return padded_image


def get_detection_model(force_reload: bool = False):
    """Load the detection model if not loaded before."""
    global DETECTION_MODEL
    logger.debug("Before detection model.")
    logger.debug(f"{mem.get_vram(DEVICE)}     {mem.get_ram()}")
    if DETECTION_MODEL is None:
        model_file = get_megadetector_checkpoint()
        logger.debug(f"Loading model from file: {model_file}. {model_file.exists()=}")

        with log_model_operation("MegaDetector model load", model_file.name):
            if MEGADETECTOR_MODEL == "cedar":
                from . import cedar_checkpoint

                checkpoint = torch.load(
                    model_file, map_location=DEVICE, weights_only=False, pickle_module=cedar_checkpoint
                )
                DETECTION_MODEL = cedar_checkpoint.CedarDetector(checkpoint, DEVICE)
            else:
                TORCH_HUB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                torch.hub.set_dir(str(TORCH_HUB_CACHE_DIR))
                torch.hub._validate_not_a_forked_repo = lambda a, b, c: True
                DETECTION_MODEL = torch.hub.load(
                    "ultralytics/yolov5:915bbf2",
                    "custom",
                    str(model_file.expanduser()),
                    force_reload=force_reload,
                    trust_repo=True,
                    device=DEVICE,
                )
        DETECTION_MODEL.conf = MEGADETECTOR_CONFIDENCE
        warm_up_detection_model(DETECTION_MODEL)

    logger.debug("After detection model.")
    logger.debug(f"{mem.get_vram(DEVICE)}     {mem.get_ram()}")
    return DETECTION_MODEL


def warm_up_detection_model(model):
    """Run one tiny inference so CUDA kernels are initialized before the first real image."""
    global DETECTION_MODEL_WARMED_UP

    if DETECTION_MODEL_WARMED_UP:
        return

    logger.debug("Warming up detection model.")
    try:
        dummy_image = np.zeros((MEGADETECTOR_IMAGE_SIZE, MEGADETECTOR_IMAGE_SIZE, 3), dtype=np.uint8)
        with torch.inference_mode():
            model(dummy_image, size=MEGADETECTOR_IMAGE_SIZE)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        DETECTION_MODEL_WARMED_UP = True
        logger.debug("Detection model warm-up finished.")
    except Exception:
        logger.warning(f"Detection model warm-up failed: {traceback.format_exc()}")


def get_orientation_model(model_name="resnet10t", model_checkpoint="", *, device=DEVICE):
    """Load the orientation classification model."""
    # create model
    with log_model_operation("timm model load", model_name):
        model = timm.create_model(model_name, num_classes=4, pretrained=True)

    # load model checkpoint
    if model_checkpoint:
        model_ckpt = torch.load(model_checkpoint)["model"]
        model.load_state_dict(model_ckpt)

    model = model.to(device).eval()
    return model


def del_detection_model():
    """Release the detection model."""
    global DETECTION_MODEL, DETECTION_MODEL_WARMED_UP
    DETECTION_MODEL = None
    DETECTION_MODEL_WARMED_UP = False
    torch.cuda.empty_cache()


def _load_sam3_model(*, strict=False, on_download=None) -> Any | None:
    """Load SAM3 once and move the cached CPU model to the inference device."""
    global SAM3
    global SAM3_PREDICTOR

    if not SAM3_ENABLED:
        if strict:
            raise DetectorUnavailableError("SAM3 is disabled for this worker. Select MegaDetector for CPU detection.")
        return None

    if SAM3_PREDICTOR is not None:
        return SAM3_PREDICTOR

    try:
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
    except ImportError as exc:
        logger.warning("SAM3 package unavailable: %s", exc)
        if strict:
            raise DetectorUnavailableError(
                "SAM3 package is unavailable. Rebuild the taxon worker with SAM3 installed."
            ) from exc
        return None

    logger.debug(f"Before SAM3 model: {mem.get_vram(DEVICE)}     {mem.get_ram()}")
    if SAM3 is None:
        try:
            checkpoint_path = download_sam3_checkpoint_if_missing(on_download=on_download)
        except Exception as exc:
            logger.warning("SAM3 weights unavailable: %s", exc)
            if strict:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (401, 403):
                    raise DetectorUnavailableError(
                        "SAM3 weights are unavailable: Hugging Face denied access. "
                        "Request access to facebook/sam3 at https://huggingface.co/facebook/sam3 "
                        "and configure HF_TOKEN for the approved account in the taxon worker."
                    ) from exc
                raise DetectorUnavailableError(
                    "SAM3 weights could not be downloaded. Check the taxon worker's network access "
                    "and Hugging Face configuration."
                ) from exc
            return None

        try:
            logger.info("Initializing SAM3 model and loading pre-trained checkpoint.")
            SAM3 = build_sam3_image_model(
                checkpoint_path=str(checkpoint_path),
                load_from_HF=False,
                device="cpu",
            )
        except Exception as exc:
            logger.warning("Failed to load SAM3 model: %s", exc)
            SAM3 = None
            torch.cuda.empty_cache()
            if strict:
                raise DetectorUnavailableError(
                    "SAM3 model could not be loaded. Check its checkpoint and the taxon worker's package versions."
                ) from exc
            return None
    else:
        logger.info("Reusing cached SAM3 model from CPU memory.")

    mem.wait_for_gpu_memory(0.5)
    SAM3.to(device=DEVICE)
    SAM3_PREDICTOR = Sam3Processor(SAM3, device=str(DEVICE))
    logger.debug(f"After SAM3 model: {mem.get_vram(DEVICE)}     {mem.get_ram()}")
    return SAM3_PREDICTOR


def del_sam3_model():
    """Release SAM3 GPU memory while retaining weights in CPU memory."""
    global SAM3_PREDICTOR

    SAM3_PREDICTOR = None
    if SAM3 is not None:
        SAM3.to(device="cpu")
    torch.cuda.empty_cache()


def detect_animals_with_megadetector(
    image_rgb: np.ndarray, *, confidence: float = MEGADETECTOR_CONFIDENCE
) -> Optional[List[Dict[str, Any]]]:
    """Detect animals/person/vehicle with MegaDetector. Returns detection_results dicts or None."""
    global DETECTION_MODEL

    with DETECTION_MODEL_LOCK:
        model = DETECTION_MODEL if DETECTION_MODEL is not None else get_detection_model()
        previous_confidence = model.conf
        try:
            model.conf = confidence
            results = model(image_rgb, size=MEGADETECTOR_IMAGE_SIZE)
        finally:
            model.conf = previous_confidence
    id2label = results.names

    batch_idx = 0
    results = results.xyxy[batch_idx].cpu().numpy()

    if len(results) == 0:
        return None

    return [
        {
            "bbox": list(int(_) for _ in results[i][:4].tolist()),
            "confidence": float(results[i][4]),
            "class": id2label[results[i][5]],
            "size": image_rgb.shape[:2],
        }
        for i in range(len(results))
    ]


def detect_animals_with_sam3(
    image_rgb: np.ndarray, *, strict=False, on_download=None
) -> Optional[List[Dict[str, Any]]]:
    """Detect animals with SAM3 text prompt. Returns MegaDetector-compatible detection dicts."""
    predictor = _load_sam3_model(strict=strict, on_download=on_download)
    if predictor is None:
        if strict:
            raise DetectorUnavailableError("SAM3 is unavailable. Check its package, checkpoint and GPU configuration.")
        return None

    height, width = image_rgb.shape[:2]
    image = Image.fromarray(image_rgb)

    try:
        with torch.autocast(dtype=torch.bfloat16, device_type=DEVICE.type):
            inference_state = predictor.set_image(image)
            output = predictor.set_text_prompt(state=inference_state, prompt="animal")
            boxes, scores = output["boxes"], output["scores"]

            if len(scores) == 0:
                logger.debug("SAM3 text prompt returned no detections.")
                return None

            boxes = boxes.detach().cpu().numpy()
            scores = scores.float().detach().cpu().numpy()

            results_list: List[Dict[str, Any]] = []
            for i in range(len(scores)):
                bbox = boxes[i]
                x0 = max(0, min(int(bbox[0]), width - 1))
                y0 = max(0, min(int(bbox[1]), height - 1))
                x1 = max(0, min(int(bbox[2]), width))
                y1 = max(0, min(int(bbox[3]), height))
                if x1 <= x0 or y1 <= y0:
                    continue
                results_list.append(
                    {
                        "bbox": [x0, y0, x1, y1],
                        "confidence": float(scores[i]),
                        "class": "animal",
                        "size": image_rgb.shape[:2],
                    }
                )

            if not results_list:
                return None

            results_list.sort(key=lambda det: det["confidence"], reverse=True)
            return results_list
    except Exception:
        if strict:
            raise
        logger.warning(f"SAM3 detection failed: {traceback.format_exc()}")
        return None


def warm_up_detection_model_on_start():
    """Warm up MegaDetector on worker start and release it again unless configured otherwise."""
    global DETECTION_MODEL

    if not WARM_UP_DETECTION_MODEL_ON_START:
        return

    DETECTION_MODEL = get_detection_model()
    if not KEEP_DETECTION_MODEL_LOADED:
        del_detection_model()


warm_up_detection_model_on_start()


def detect_animals_in_one_image(image_rgb: np.ndarray, *, on_sam3_download=None) -> Optional[List[Dict[str, Any]]]:
    """Detect an animal in a given image.

    Expected classes are: {0: 'animal', 1: 'person', 2: 'vehicle'}
    Falls back to SAM3 text-prompt detection when MegaDetector is empty or low-confidence.
    """
    megadetector_results = detect_animals_with_megadetector(image_rgb)

    # SAM3 fallback when MegaDetector finds nothing or only low-confidence boxes
    max_conf = max(float(det["confidence"]) for det in megadetector_results) if megadetector_results else None
    if SAM3_ENABLED and (max_conf is None or max_conf < SAM3_FALLBACK_CONF):
        logger.info(
            "MegaDetector empty or low-confidence (max_conf=%s, threshold=%s); trying SAM3 fallback.",
            max_conf,
            SAM3_FALLBACK_CONF,
        )
        sam3_results = detect_animals_with_sam3(image_rgb, on_download=on_sam3_download)
        if sam3_results:
            logger.info("SAM3 fallback returned %s detection(s).", len(sam3_results))
            return sam3_results
        logger.debug("SAM3 fallback unavailable or empty; keeping MegaDetector results.")

    return megadetector_results


def detect_animals_in_images(
    images_rgb: np.ndarray,
    batch_size: int = 1,
    pbar: Optional[tqdm] = None,
) -> List[Optional[List[Dict[str, Any]]]]:
    """Detect animals in a list of images."""
    global DETECTION_MODEL

    if DETECTION_MODEL is None:
        DETECTION_MODEL = get_detection_model()

    all_detections = []

    # split images into batches
    for i in range(0, len(images_rgb), batch_size):
        batch = list(images_rgb[i : i + batch_size])
        # logger.debug(f"{len(batch)=}, {len(images_rgb)=}")
        # logger.debug(f"{batch.shape=}")

        # here is the problem, because
        with DETECTION_MODEL_LOCK:
            results = DETECTION_MODEL(batch, size=MEGADETECTOR_IMAGE_SIZE)
        id2label = results.names
        if pbar is not None:
            pbar.update(float(len(batch)) / len(images_rgb))

        # results.xyxy is list of tensors, each tensor contains detections for one image in batch.
        for idx, single_result in enumerate(results.xyxy):
            # frame_id is the index of the frame in the original list of images
            frame_id = i + idx

            detections_np = single_result.cpu().numpy()

            if len(detections_np) == 0:
                # Pokud jsme nic nedetekovali, uložíme None
                all_detections.append(None)
                continue

            current_image_detections = []
            for det in detections_np:
                # det je ve formátu [x1, y1, x2, y2, confidence, class_id]
                bbox = list(map(int, det[:4].tolist()))
                conf = float(det[4])
                class_name = id2label[int(det[5])]

                detection_dict = {
                    "bbox": bbox,
                    "confidence": conf,
                    "class": class_name,
                    "size": batch[idx].shape[:2],  # (height, width)
                    "frame": frame_id,  # přidáváme pořadí snímku
                }
                current_image_detections.append(detection_dict)

            all_detections.append(current_image_detections)

    return all_detections


def human_annonymization(rgb_image: np.ndarray, bboxes: List[List[int]]) -> np.ndarray:
    """Annonymize humans in the image."""
    # get bbox and image
    for bbox in bboxes:
        x0, y0, x1, y1 = bbox
        w, h = x1 - x0, y1 - y0
        cropped_image = rgb_image[y0:y1, x0:x1]

        # add padding
        dif = np.abs(w - h)
        pad_value_0 = np.floor(dif / 2).astype(int)
        pad_value_1 = dif - pad_value_0
        pad_w = 0
        pad_h = 0

        if w > h:
            y0 -= pad_value_0
            y1 += pad_value_1
            pad_h += pad_value_0
        else:
            x0 -= pad_value_0
            x1 += pad_value_1
            pad_w += pad_value_0

        border = np.round((np.max([w, h]) * (0.25 / 2)) / 2).astype(int)
        pad_w += border
        pad_h += border

        padded_image = np.pad(cropped_image, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="constant")
        rgb_image[y0:y1, x0:x1] = padded_image
    return rgb_image


def detect_animal_orientation(image_rgb: np.array, image_size: int = 176):
    """Detect animal orientation in cropped images."""
    global ORIENTATION_MODEL

    if ORIENTATION_MODEL is None:
        ORIENTATION_MODEL = get_orientation_model(ORIENTATION_MODEL_SOURCE)

    transforms = T.Compose(
        [
            T.Resize(size=(image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    image_rgb = Image.fromarray(image_rgb).convert("RGB")
    image = transforms(image_rgb)
    image = image.unsqueeze(0)
    image = image.to(DEVICE)

    prediction = ORIENTATION_MODEL(image)
    cls_idx = torch.argmax(prediction)
    cls_idx = cls_idx.item()
    prediction = F.softmax(prediction, 1)
    score = prediction[0][cls_idx].item()

    return CLS_TO_ORIENTATION[cls_idx], score


def detect_animal_on_metadata(
    metadata: pd.DataFrame, border=0.0, progress_callback=None, *, save_detection_images=True, on_sam3_download=None
) -> pd.DataFrame:
    """Do the detection and segmentation on images in metadata.

    Returns:
        pd.DataFrame: metadata with added detection results.
    """
    assert "full_image_path" in metadata
    logger.info("Detection stage: starting for %s media files.", len(metadata))
    for position, (row_idx, row) in enumerate(tqdm(metadata.iterrows(), total=len(metadata), desc="Animal detection")):
        if progress_callback is not None:
            progress_callback(position, len(metadata))
        image_abs_path = row["full_image_path"]
        try:
            if row["media_type"] == "video" and row["full_image_path"] == row["absolute_media_path"]:
                # there are no detected animals in video
                continue

            image = cv2.imread(str(image_abs_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # logger.debug(f"{image.shape=}")
            results = detect_animals_in_one_image(image_rgb=image, on_sam3_download=on_sam3_download)

            # "bbox": list(int(_) for _ in results[i][:4].tolist()),

            if results is None:
                # there are no detected animals in image
                logger.debug(f"No detection in image: {image_abs_path}")
                row["detection_results"] = []
                metadata.loc[row_idx] = row
                continue

            row["detection_results"] = results
            for ii, result in enumerate(results):
                padded_image = pad_image(image, result["bbox"], border=border)
                if save_detection_images:
                    image_path = Path(image_abs_path)
                    base_path = image_path.parent.parent / "detection_images"
                    base_path.mkdir(exist_ok=True, parents=True)
                    crop = Image.fromarray(padded_image).convert("RGB")
                    crop.save(base_path / f"{image_path.stem}.{ii}{image_path.suffix}")
                    if ii == 0:
                        crop.save(base_path / image_path.name)

                # predict the orientation
                try:
                    orientation, score = detect_animal_orientation(image_rgb=padded_image)
                    row["detection_results"][ii]["orientation"] = orientation
                    row["detection_results"][ii]["orientation_score"] = score
                except Exception:
                    row["detection_results"][ii]["orientation"] = "unknown"
                    row["detection_results"][ii]["orientation_score"] = -1.0

            metadata.loc[row_idx] = row
        except Exception:
            logger.warning(f"Cannot process image '{image_abs_path}'. Exception: {traceback.format_exc()}")
    if progress_callback is not None:
        progress_callback(len(metadata), len(metadata))
    if not KEEP_DETECTION_MODEL_LOADED:
        del_detection_model()
    del_sam3_model()
    logger.info("Detection stage: finished for %s media files.", len(metadata))
    return metadata
