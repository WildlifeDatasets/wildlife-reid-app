"""Classify existing detector boxes with Google's SpeciesNet crop model."""

import logging
import os

from PIL import Image, ImageOps

from wildlife_model_cache import WEIGHTS_DIR, log_model_operation

logger = logging.getLogger("app")
MODEL = "kaggle:google/speciesnet/pyTorch/v4.0.3a/1"
MIN_CONFIDENCE = 0.65
BATCH_SIZE = 8
DETECTOR_TAXA = {"animal": "Animalia", "person": "Homo sapiens", "vehicle": "Vehicle"}
# Negative IDs are reserved for categories outside the classifier's vocabulary.
EXTRA_IDS = {"Nothing": -1, "Animalia": -2, "Not classified": -3}


def prepare_speciesnet():
    """Warm the same versioned KaggleHub cache used for inference, without loading the network."""
    os.environ.setdefault("KAGGLEHUB_CACHE", str(WEIGHTS_DIR / "kagglehub"))
    from speciesnet.utils import ModelInfo

    with log_model_operation("SpeciesNet model lookup", MODEL):
        info = ModelInfo(MODEL)
        for path in (info.classifier, info.classifier_labels):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing SpeciesNet resource: {path.name}")
        return str(info.classifier.parent)


def _load_classifier():
    model_dir = prepare_speciesnet()
    from speciesnet import SpeciesNetClassifier

    return SpeciesNetClassifier(model_dir)


def taxon_name(label):
    """Use the most specific scientific rank in a SpeciesNet taxonomy record."""
    _, group, order, family, genus, species, common = label.split(";")
    if common == "no cv result":
        return "Not classified"
    if genus and species:
        return f"{genus.capitalize()} {species}"
    rank = genus or family or order or group
    if rank:
        return rank.capitalize()
    return {"blank": "Nothing", "vehicle": "Vehicle", "animal": "Animalia"}.get(common, "Not classified")


def _prediction(result, detection, label_ids, taxon_ids):
    label = result["classes"][0]
    score = float(result["scores"][0])
    if not 0 <= score <= 1:
        raise ValueError("Invalid SpeciesNet confidence")
    raw = taxon_name(label)
    name, confidence, class_id = raw, score, label_ids[label]
    if score < MIN_CONFIDENCE or raw in {"Nothing", "Not classified"}:
        name = DETECTOR_TAXA.get(detection["class"], "Not classified")
        confidence = float(detection["confidence"])
        class_id = taxon_ids[name]
    return {
        "predicted_class_id": class_id,
        "predicted_category": name,
        "predicted_prob": confidence,
        "predicted_class_id_raw": label_ids[label],
        "predicted_category_raw": raw,
        "predicted_prob_raw": score,
    }


def _preprocess(classifier, path, detections):
    from speciesnet.utils import BBox

    # Match the EXIF-corrected pixels used by OpenCV during detection.
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    boxes = []
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        boxes.append(BBox(x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height))
    return classifier.preprocess(image, boxes)


def run_taxon_classification_inference(metadata, progress_callback=None):
    """Attach independent crop results and retain the first result for the legacy media CSV and ZIP."""
    logger.info("Classifying detections in %d media files with %s", len(metadata), MODEL)
    if metadata["detection_results"].isna().any():
        raise ValueError("Detection did not produce results for all prepared media.")
    classifier = None
    empty = {
        "predicted_class_id": EXTRA_IDS["Nothing"],
        "predicted_category": "Nothing",
        "predicted_prob": None,
        "predicted_class_id_raw": EXTRA_IDS["Nothing"],
        "predicted_category_raw": "Nothing",
        "predicted_prob_raw": None,
    }
    summaries = []
    for start in range(0, len(metadata), BATCH_SIZE):
        batch = metadata.iloc[start : start + BATCH_SIZE]
        rows = [(row.full_image_path, row.detection_results) for row in batch.itertuples() if row.detection_results]
        if rows:
            if classifier is None:
                classifier = _load_classifier()
                label_ids = {label: idx for idx, label in classifier.labels.items()}
                taxon_ids = {**EXTRA_IDS, **{taxon_name(label): idx for label, idx in label_ids.items()}}
            # SpeciesNet keys results by filepath. Use unique keys even for repeated input paths.
            keys = [str(i) for i in range(len(rows))]
            crops = [_preprocess(classifier, path, detections) for path, detections in rows]
            results = classifier.batch_predict(keys, crops, num_classes=1)
            for (_, detections), result in zip(rows, results, strict=True):
                for detection, prediction in zip(detections, result["classifications_list"], strict=True):
                    detection["classification"] = _prediction(prediction, detection, label_ids, taxon_ids)
        summaries.extend(
            detections[0]["classification"] if detections else empty for detections in batch.detection_results
        )
        if progress_callback:
            progress_callback(start + len(batch), len(metadata))
    for key in empty:
        metadata[key] = [summary[key] for summary in summaries]
