"""Offline checks for SpeciesNet predictions, caching and the worker's media contract."""

import ast
import json
import os
from io import StringIO
from unittest.mock import Mock, call, patch

import pandas as pd
import pytest
from PIL import Image
from taxon_utils import speciesnet_classifier as sn

LYNX = "id;mammalia;carnivora;felidae;lynx;lynx;eurasian lynx"
BOBCAT = "id;mammalia;carnivora;felidae;lynx;rufus;bobcat"
GENUS = "id;mammalia;carnivora;felidae;lynx;;lynx species"
CAT = "id;mammalia;carnivora;felidae;felis;catus;domestic cat"
FAMILY = "id;mammalia;carnivora;felidae;;;cats"
DEER = "id;mammalia;artiodactyla;cervidae;cervus;elaphus;red deer"
WOLF = "id;mammalia;carnivora;canidae;canis;lupus;grey wolf"
HUMAN = "id;mammalia;primates;hominidae;homo;sapiens;human"
VEHICLE = "id;;;;;;vehicle"
BLANK = "id;;;;;;blank"


def detection(kind="animal"):
    """Create a pixel-space detector result with a known confidence."""
    return {"class": kind, "confidence": 0.81, "bbox": [20, 5, 80, 45], "size": (50, 100)}


def prediction(label, score):
    """Build the top class and score returned for one crop."""
    return {"classes": [label], "scores": [score]}


@pytest.mark.parametrize(
    "label, expected",
    [
        (LYNX, "Lynx lynx"),
        ("id;mammalia;carnivora;felidae;lynx;;lynx species", "Lynx"),
        ("id;mammalia;carnivora;felidae;;;cats", "Felidae"),
        ("id;aves;;;;;bird", "Aves"),
        ("id;;;;;;animal", "Animalia"),
        (HUMAN, "Homo sapiens"),
        (VEHICLE, "Vehicle"),
        (BLANK, "Nothing"),
    ],
)
def test_taxon_name(label, expected):
    """Map scientific ranks and special classes to application taxon names."""
    assert sn.taxon_name(label) == expected


@pytest.mark.parametrize(
    "scores, expected, confidence",
    [
        ({LYNX: 0.68, BOBCAT: 0.32}, "Lynx lynx", 0.68),
        ({LYNX: 0.40, BOBCAT: 0.25, CAT: 0.20, WOLF: 0.15}, "Lynx", 0.65),
        ({LYNX: 0.38, GENUS: 0.30, CAT: 0.20, BLANK: 0.12}, "Lynx", 0.68),
        ({LYNX: 0.40, CAT: 0.25, FAMILY: 0.20, WOLF: 0.15}, "Felidae", 0.85),
        ({LYNX: 0.39, WOLF: 0.31, DEER: 0.30}, "Carnivora", 0.70),
        ({DEER: 0.34, LYNX: 0.33, BOBCAT: 0.33}, "Lynx", 0.66),
        ({LYNX: 0.35, DEER: 0.30, WOLF: 0.25, HUMAN: 0.10}, "Animalia", 0.81),
        ({LYNX: 0.40, BOBCAT: 0.24, VEHICLE: 0.20, BLANK: 0.16}, "Animalia", 0.81),
    ],
)
def test_most_specific_supported_taxon(scores, expected, confidence):
    """Use absolute support at each rank and preserve the original top prediction."""
    taxonomy = sn._Taxonomy(dict(enumerate(scores)))
    result = {"classes": list(scores), "scores": list(scores.values())}
    value = taxonomy.prediction(result, detection())
    assert value["predicted_category"] == expected
    assert value["predicted_prob"] == pytest.approx(confidence)
    assert value["predicted_category_raw"] == sn.taxon_name(result["classes"][0])
    assert value["predicted_prob_raw"] == result["scores"][0]
    assert value["predicted_class_id_raw"] == 0
    assert value["predicted_class_id"] == taxonomy.taxon_ids[expected]


def test_ancestor_ids_reuse_direct_labels_and_are_stable_for_missing_classes():
    """Give an inferred ancestor its own ID even if the classifier lacks a direct label."""
    labels = [LYNX, BOBCAT, CAT, GENUS]
    forward = sn._Taxonomy(dict(enumerate(labels)))
    reverse = sn._Taxonomy(dict(enumerate(reversed(labels))))
    assert forward.taxon_ids["Lynx"] == 3
    for name in ("Felidae", "Carnivora"):
        assert forward.taxon_ids[name] == reverse.taxon_ids[name] < min(sn.EXTRA_IDS.values())
    assert forward.taxon_ids["Felidae"] != forward.taxon_ids["Carnivora"]


def test_aggregated_prediction_includes_both_taxon_paths():
    """Keep the original species separate from the accepted genus."""
    taxonomy = sn._Taxonomy(dict(enumerate([LYNX, BOBCAT])))
    result = taxonomy.prediction({"classes": [LYNX, BOBCAT], "scores": [0.4, 0.3]}, detection())
    genus = [
        ["kingdom", "Animalia"],
        ["class", "Mammalia"],
        ["order", "Carnivora"],
        ["family", "Felidae"],
        ["genus", "Lynx"],
    ]
    assert result["taxon_paths"] == [genus + [["species", "Lynx lynx"]], genus]


@pytest.mark.parametrize("kind, expected", [("person", "Homo sapiens"), ("vehicle", "Vehicle")])
def test_uncertain_non_animal_boxes_keep_detector_fallback(kind, expected):
    """Do not aggregate wildlife scores for a non-animal detection."""
    taxonomy = sn._Taxonomy(dict(enumerate([LYNX, BOBCAT, HUMAN, VEHICLE])))
    value = taxonomy.prediction({"classes": [LYNX, BOBCAT], "scores": [0.55, 0.45]}, detection(kind))
    assert value["predicted_category"] == expected
    assert value["predicted_prob"] == 0.81


def test_per_box_results_survive_csv_and_json_and_keep_media_order(tmp_path, monkeypatch):
    """Repeated paths, video frames and empty results must not shift later predictions."""
    path = tmp_path / "frame.png"
    Image.new("L", (100, 50)).save(path)
    metadata = pd.DataFrame(
        {
            "full_image_path": [path, None, path, path],
            "media_type": ["image", "image", "video", "image"],
            "detection_results": [
                [detection(), detection()],
                [],
                [detection("person"), detection("vehicle")],
                [detection()],
            ],
        },
        index=[1, 4, 8, 11],
    )
    classifier = Mock(labels=dict(enumerate([LYNX, WOLF, HUMAN, VEHICLE, BLANK, BOBCAT, GENUS])))
    classifier.batch_predict.side_effect = [
        [
            {
                "classifications_list": [
                    {"classes": [LYNX, BOBCAT, WOLF], "scores": [0.48, 0.32, 0.20]},
                    prediction(WOLF, 0.22),
                ]
            },
            {"classifications_list": [prediction(BLANK, 0.99), prediction(LYNX, 0.12)]},
        ],
        [{"classifications_list": [prediction(WOLF, 0.9)]}],
    ]
    monkeypatch.setattr(sn, "BATCH_SIZE", 3)
    progress = Mock()
    with patch.object(sn, "_load_classifier", return_value=classifier) as load:
        sn.run_taxon_classification_inference(metadata, progress)
    load.assert_called_once()
    assert progress.call_args_list == [call(3, 4), call(4, 4)]
    assert classifier.batch_predict.call_args_list[0].kwargs["num_classes"] is None
    assert classifier.batch_predict.call_args_list[0].args[0] == ["0", "1"]
    image, boxes = classifier.preprocess.call_args_list[0].args
    assert image.mode == "RGB"
    assert (boxes[0].xmin, boxes[0].ymin, boxes[0].width, boxes[0].height) == (0.2, 0.1, 0.6, 0.8)
    assert metadata.predicted_category.tolist() == ["Lynx", "Nothing", "Homo sapiens", "Canis lupus"]
    assert metadata.predicted_category_raw.tolist() == ["Lynx lynx", "Nothing", "Nothing", "Canis lupus"]
    assert metadata.predicted_class_id.tolist() == [6, -1, 2, 1]
    csv_rows = pd.read_csv(StringIO(metadata.to_csv()))
    json_rows = json.loads(metadata.drop(columns="full_image_path").to_json(orient="records"))
    assert json_rows[1]["detection_results"] == []
    assert json_rows[1]["predicted_prob_raw"] is None
    assert json_rows[2]["detection_results"][1]["classification"]["predicted_category"] == "Vehicle"
    for detections in (ast.literal_eval(csv_rows.iloc[0].detection_results), json_rows[0]["detection_results"]):
        first = detections[0]["classification"]
        assert first["predicted_category"] == "Lynx"
        assert first["taxon_paths"][0][-1] == ["species", "Lynx lynx"]
        assert first["taxon_paths"][1][-1] == ["genus", "Lynx"]
        assert first["predicted_prob"] == pytest.approx(0.80)
        assert first["predicted_category_raw"] == "Lynx lynx"
        assert first["predicted_prob_raw"] == 0.48
        second = detections[1]["classification"]
        assert second["predicted_category"] == "Animalia"
        assert second["predicted_prob"] == 0.81
        assert second["predicted_category_raw"] == "Canis lupus"
        assert second["predicted_prob_raw"] == 0.22


def test_no_detections_skip_model_and_image_loading():
    """Leave the placeholder empty without downloading a model."""
    metadata = pd.DataFrame({"full_image_path": ["missing"], "detection_results": [[]]})
    with patch.object(sn, "_load_classifier") as load:
        sn.run_taxon_classification_inference(metadata)
    load.assert_not_called()
    assert metadata.detection_results.tolist() == [[]]


def test_existing_box_prediction_does_not_invent_detector_confidence():
    """Keep raw confidence and rank aggregation when detector evidence is unavailable."""
    taxonomy = sn._Taxonomy(dict(enumerate([LYNX, BOBCAT, DEER, WOLF, BLANK])))
    aggregate = taxonomy.prediction({"classes": [LYNX, BOBCAT], "scores": [0.4, 0.3]})
    assert aggregate["predicted_category"] == "Lynx"
    assert aggregate["predicted_prob"] == pytest.approx(0.7)
    uncertain = taxonomy.prediction({"classes": [DEER, WOLF, LYNX], "scores": [0.4, 0.3, 0.3]})
    assert uncertain["predicted_category"] == "Not classified"
    assert uncertain["predicted_prob"] is None
    assert uncertain["predicted_category_raw"] == "Cervus elaphus"
    assert uncertain["predicted_prob_raw"] == 0.4


@pytest.fixture
def reclassification_worker(tmp_path, monkeypatch):
    """Load the Celery worker using local in-memory transports and media."""
    monkeypatch.setenv("TAXON_WARM_UP_DETECTION_MODEL_ON_START", "false")
    monkeypatch.setenv("RABBITMQ_URL", "memory://")
    monkeypatch.setenv("REDIS_URL", "cache+memory://")
    monkeypatch.setenv("SHARED_DATA_PATH", str(tmp_path))
    import worker

    monkeypatch.setattr(worker, "MEDIA_DIR_PATH", tmp_path)
    return worker


def test_reclassify_observations_classifies_only_existing_normalized_boxes(tmp_path, reclassification_worker):
    """Return one independent crop prediction per observation and preserve stored orientation."""
    path = tmp_path / "frame.jpg"
    image = Image.new("RGB", (100, 50))
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)
    classifier = Mock(labels=dict(enumerate([LYNX, DEER, WOLF])))
    classifier.batch_predict.return_value = [
        {"classifications_list": [prediction(LYNX, 0.9), prediction(DEER, 0.3)]},
        {"classifications_list": [prediction(WOLF, 0.8)]},
    ]
    files = [
        {
            "image_path": path.name,
            "observations": [
                {"observation_id": 21, "bbox": [0.2, 0.1, 0.8, 0.9]},
                {"observation_id": 5, "bbox": [0.1, 0.2, 0.3, 0.4]},
            ],
        },
        {"image_path": path.name, "observations": [{"observation_id": 14, "bbox": [0, 0, 1, 1]}]},
    ]
    with patch.object(sn, "_load_classifier", return_value=classifier), patch.object(
        reclassification_worker.inference_detection, "detect_animal_on_metadata"
    ) as detect:
        results = reclassification_worker.reclassify_observations.run(files=files)
    detect.assert_not_called()
    prepared, boxes = classifier.preprocess.call_args_list[0].args
    assert prepared.size == (100, 50)  # Keep the preview's stored pixel orientation.
    assert (boxes[0].xmin, boxes[0].ymin, boxes[0].width, boxes[0].height) == pytest.approx((0.2, 0.1, 0.6, 0.8))
    assert [row["observation_id"] for row in results] == [21, 5, 14]
    assert [row["classification"]["predicted_category_raw"] for row in results] == [
        "Lynx lynx",
        "Cervus elaphus",
        "Canis lupus",
    ]
    assert results[1]["classification"]["predicted_prob"] is None
    assert json.loads(json.dumps(results)) == results


@pytest.mark.parametrize(
    "bbox", [None, [0, 0, 1], [0, 0, 1, float("nan")], [0, 0, True, 1], [0, 0, 2, 1], [1, 0, 1, 1]]
)
def test_reclassify_rejects_invalid_boxes(tmp_path, reclassification_worker, bbox):
    """Reject missing, invalid, or zero-area boxes before loading the classifier."""
    (tmp_path / "frame.jpg").touch()
    files = [{"image_path": "frame.jpg", "observations": [{"observation_id": 1, "bbox": bbox}]}]
    with patch.object(sn, "_load_classifier") as load, pytest.raises(ValueError, match="Invalid normalized bbox"):
        reclassification_worker.reclassify_observations.run(files=files)
    load.assert_not_called()


def test_reclassify_rejects_missing_or_escaping_paths_and_duplicate_ids(tmp_path, reclassification_worker):
    """Reject unsafe image paths and ambiguous observation IDs before inference."""
    (tmp_path / "frame.jpg").touch()
    observation = {"observation_id": 1, "bbox": [0, 0, 1, 1]}
    for path in ("../outside.jpg", str(tmp_path / "frame.jpg"), "missing.jpg"):
        with pytest.raises(ValueError, match="invalid prepared image path"):
            reclassification_worker.reclassify_observations.run(
                files=[{"image_path": path, "observations": [observation]}]
            )
    with pytest.raises(ValueError, match="Observation IDs must be positive and unique"):
        reclassification_worker.reclassify_observations.run(
            files=[{"image_path": "frame.jpg", "observations": [observation, observation]}]
        )


def test_warmup_and_inference_use_same_shared_model(tmp_path, monkeypatch):
    """Reject incomplete caches and load the prepared model locally."""
    monkeypatch.delenv("KAGGLEHUB_CACHE", raising=False)
    monkeypatch.setattr(sn, "WEIGHTS_DIR", tmp_path)
    with patch("speciesnet.utils.ModelInfo") as info, patch("speciesnet.SpeciesNetClassifier") as classifier:
        info.return_value.classifier = tmp_path / "model.pt"
        info.return_value.classifier_labels = tmp_path / "labels.txt"
        info.return_value.classifier.write_bytes(b"checkpoint")
        with pytest.raises(FileNotFoundError):
            sn.prepare_speciesnet()
        info.return_value.classifier_labels.write_text(LYNX)
        sn._load_classifier()
        info.assert_called_with(sn.MODEL)
        classifier.assert_called_once_with(str(tmp_path))
        assert os.environ["KAGGLEHUB_CACHE"] == str(tmp_path / "kagglehub")


def test_failed_detection_is_not_an_empty_detection():
    """Keep detector failures distinct from successful empty results."""
    metadata = pd.DataFrame({"full_image_path": ["missing"], "detection_results": [None]})
    with pytest.raises(ValueError, match="Detection did not produce"):
        sn.run_taxon_classification_inference(metadata)


def test_spreadsheet_taxon_overrides_only_matching_rows(tmp_path, monkeypatch):
    """Preserve explicit spreadsheet taxa without assigning a model score."""
    monkeypatch.setenv("TAXON_WARM_UP_DETECTION_MODEL_ON_START", "false")
    monkeypatch.setenv("RABBITMQ_URL", "memory://")
    monkeypatch.setenv("REDIS_URL", "cache+memory://")
    monkeypatch.setenv("SHARED_DATA_PATH", str(tmp_path))
    import worker

    path = tmp_path / "post_update.csv"
    pd.DataFrame(
        {
            "original_path": ["one"],
            "predicted_category": ["Lynx lynx"],
            "absolute_media_path": ["/obsolete/one.webp"],
            "image_path": ["obsolete.webp"],
        }
    ).to_csv(path)
    metadata = pd.DataFrame(
        {
            "original_path": ["one", "two"],
            "predicted_category": ["Animalia", "Canis lupus"],
            "predicted_prob": [0.8, 0.9],
            "absolute_media_path": ["/prepared/one.webp", "/prepared/two.webp"],
            "image_path": ["one.webp", "two.webp"],
        }
    )
    updated = worker.post_update_with_spreadsheet(metadata, path)
    assert updated.taxon_from_spreadsheet.tolist() == [True, False]
    assert updated.predicted_category.tolist() == ["Lynx lynx", "Canis lupus"]
    assert pd.isna(updated.predicted_prob.iloc[0])
    assert updated.predicted_prob.iloc[1] == 0.9
    assert updated.absolute_media_path.tolist() == metadata.absolute_media_path.tolist()
    assert updated.image_path.tolist() == metadata.image_path.tolist()


def test_taxon_paths_cover_whole_vocabulary(tmp_path):
    """Read the labels file in order and expose a rank path for every name and ancestor."""
    labels = tmp_path / "labels.txt"
    labels.write_text("\n".join([LYNX, FAMILY, VEHICLE, BLANK]) + "\n", encoding="utf-8")
    paths = sn._Taxonomy(sn.read_labels(labels)).paths

    assert paths["Lynx lynx"] == [
        ["kingdom", "Animalia"],
        ["class", "Mammalia"],
        ["order", "Carnivora"],
        ["family", "Felidae"],
        ["genus", "Lynx"],
        ["species", "Lynx lynx"],
    ]
    assert paths["Carnivora"] == paths["Lynx lynx"][:3]
    assert paths["Vehicle"][-1] == ["category", "Vehicle"]
    assert paths["Nothing"] == [["special", "Nothing"]]
