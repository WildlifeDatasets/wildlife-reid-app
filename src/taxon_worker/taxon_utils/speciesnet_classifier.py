"""Classify existing detector boxes with Google's SpeciesNet crop model."""

import logging
import os
from collections import defaultdict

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


def read_labels(labels_path):
    """Read the classifier vocabulary in the same index order SpeciesNet uses."""
    with open(labels_path, encoding="utf-8") as fp:
        return {idx: line.strip() for idx, line in enumerate(fp)}


def speciesnet_taxon_paths():
    """Return every rank path in the SpeciesNet vocabulary without loading the network."""
    os.environ.setdefault("KAGGLEHUB_CACHE", str(WEIGHTS_DIR / "kagglehub"))
    prepare_speciesnet()
    from speciesnet.utils import ModelInfo

    return list(_Taxonomy(read_labels(ModelInfo(MODEL).classifier_labels)).paths.values())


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


class _Taxonomy:
    """Index the model vocabulary once for all crops in an inference job."""

    def __init__(self, labels):
        self.label_ids = {label: idx for idx, label in labels.items()}
        self.taxon_ids = dict(EXTRA_IDS)
        self.ranks = {}
        self.paths = {
            "Animalia": [["kingdom", "Animalia"]],
            "Vehicle": [["category", "Technology"], ["category", "Vehicle"]],
            "Nothing": [["special", "Nothing"]],
            "Not classified": [["special", "Not classified"]],
        }
        for idx, label in labels.items():
            name = taxon_name(label)
            self.taxon_ids[name] = idx
            if name in {"Vehicle", "Nothing", "Not classified", "Animalia"}:
                continue
            _, group, order, family, genus, species, _ = label.split(";")
            path = self.paths["Animalia"]
            for code, value in (
                ("class", group.capitalize()),
                ("order", order.capitalize()),
                ("family", family.capitalize()),
                ("genus", genus.capitalize()),
                ("species", name if genus and species else ""),
            ):
                if value:
                    path = path + [[code, value]]
                    self.paths[value] = path
            if name == "Homo sapiens":
                continue
            self.ranks[label] = (genus.capitalize(), family.capitalize(), order.capitalize())

        # Many ancestors have no standalone output class. Give them distinct negative
        # IDs, stable for this vocabulary regardless of input order or batch contents.
        ancestors = {name for ranks in self.ranks.values() for name in ranks if name}
        for offset, name in enumerate(sorted(ancestors - self.taxon_ids.keys()), start=1):
            self.taxon_ids[name] = min(EXTRA_IDS.values()) - offset

    def roll_up(self, result):
        """Sum absolute probability at each rank, most specific first."""
        totals = (defaultdict(float), defaultdict(float), defaultdict(float))
        for label, score in zip(result["classes"], result["scores"], strict=True):
            if not 0 <= score <= 1:
                raise ValueError("Invalid SpeciesNet confidence")
            if label not in self.ranks:
                continue
            # A family prediction contributes to its family and order, never to a genus.
            for level, name in zip(totals, self.ranks[label], strict=True):
                if name:
                    level[name] += score

        for level in totals:
            if level:
                name = max(level, key=level.get)
                if level[name] >= MIN_CONFIDENCE:
                    # Softmax rounding can put the sum slightly above one.
                    return name, min(1.0, level[name])
        return None

    def prediction(self, result, detection=None):
        """Keep the original top class alongside the accepted or aggregated taxon."""
        label = result["classes"][0]
        score = float(result["scores"][0])
        if not 0 <= score <= 1:
            raise ValueError("Invalid SpeciesNet confidence")
        raw = taxon_name(label)
        name, confidence, class_id = raw, score, self.label_ids[label]
        if score < MIN_CONFIDENCE or raw in {"Nothing", "Not classified"}:
            kind = detection["class"] if detection is not None else None
            aggregate = self.roll_up(result) if kind in {None, "animal"} and label in self.ranks else None
            if aggregate is not None:
                name, confidence = aggregate
            else:
                name = DETECTOR_TAXA.get(kind, "Not classified")
                confidence = float(detection["confidence"]) if detection is not None else None
            class_id = self.taxon_ids[name]
        return {
            "predicted_class_id": class_id,
            "predicted_category": name,
            "predicted_prob": confidence,
            "predicted_class_id_raw": self.label_ids[label],
            "predicted_category_raw": raw,
            "predicted_prob_raw": score,
            "taxon_paths": [self.paths[item] for item in dict.fromkeys((raw, name)) if item in self.paths],
        }


def _preprocess(classifier, path, detections, *, existing_boxes=False):
    from speciesnet.utils import BBox

    # Stored observation boxes and UI previews use the raw raster orientation.
    # New detector results use the EXIF-corrected orientation and pixel coordinates.
    with Image.open(path) as source:
        image = (source if existing_boxes else ImageOps.exif_transpose(source)).convert("RGB")
    width, height = image.size
    boxes = []
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        if existing_boxes:
            boxes.append(BBox(x1, y1, x2 - x1, y2 - y1))
        else:
            boxes.append(BBox(x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height))
    return classifier.preprocess(image, boxes)


def run_taxon_classification_inference(metadata, progress_callback=None, *, existing_boxes=False):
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
                taxonomy = _Taxonomy(classifier.labels)
            # SpeciesNet keys results by filepath. Use unique keys even for repeated input paths.
            keys = [str(i) for i in range(len(rows))]
            crops = [
                _preprocess(classifier, path, detections, existing_boxes=existing_boxes) for path, detections in rows
            ]
            # A top-k cutoff would discard support from less likely related species.
            results = classifier.batch_predict(keys, crops, num_classes=None)
            for (_, detections), result in zip(rows, results, strict=True):
                for detection, prediction in zip(detections, result["classifications_list"], strict=True):
                    detection["classification"] = taxonomy.prediction(prediction, None if existing_boxes else detection)
        summaries.extend(
            detections[0]["classification"] if detections else empty for detections in batch.detection_results
        )
        if progress_callback:
            progress_callback(start + len(batch), len(metadata))
    for key in empty:
        metadata[key] = [summary[key] for summary in summaries]
