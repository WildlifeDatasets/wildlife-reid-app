"""Test cache selection without loading a GPU or downloading model weights."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from utils.observation_embeddings import EmbeddingRunStopped, compute_manifest, fingerprint


class ObservationEncoderTests(unittest.TestCase):
    def setUp(self):
        """Prepare two observations and a deterministic encoder test double."""
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        image = root / "image.jpg"
        image.write_bytes(b"image-content")
        self.specification = {"source_sha256": hashlib.sha256(image.read_bytes()).hexdigest()}
        self.manifest = {
            "model_source": "test",
            "weights_path": "",
            "cached": {},
            "observations": [
                {
                    "observation_id": index,
                    "image_path": str(image),
                    "input_specification": self.specification,
                    "input_fingerprint": fingerprint(self.specification),
                }
                for index in (1, 2)
            ],
        }
        self.path = root / "input.json"

    def run_manifest(self):
        """Write the manifest and execute the production cache selection loop."""
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")
        return compute_manifest(self.path)

    def test_shared_run_uses_wildfusion_encoder_only_for_missing_observations(self):
        """Use the existing global and ALIKED extractor with independent crop paths."""
        config = {"weights_sha256": "", "segmentation": "sam3", "revision": "test"}
        self.manifest["feature_config"] = config
        self.manifest["cached_profile"] = "shared-profile"
        for row in self.manifest["observations"]:
            row["input_specification"] = {**self.specification, "bbox_cxcywh": [0.5, 0.5, 0.3, 0.3]}
            row["input_fingerprint"] = fingerprint(row["input_specification"])
            row["feature_image"] = str(self.path.with_name(f"crop-{row['observation_id']}.png"))
        cached, missing = self.manifest["observations"]
        self.manifest["cached"] = {"shared-profile": [f"1:{cached['input_fingerprint']}"]}
        local = {"keypoints": [[1, 2]], "descriptors": [[0.2, 0.5]], "image_size": [10, 10]}
        inference = Mock()
        inference.get_segmentation_model.return_value = "sam3"

        def encode(metadata, model, weights, *, checkpoint):
            self.assertEqual(metadata["observation_id"].tolist(), [2])
            self.assertEqual(metadata["bbox_w"].tolist(), [0.3])
            metadata["image_path"] = metadata["feature_image"]
            return [([0.1, 0.9], local)]

        inference.encode_images.side_effect = encode
        with patch.dict(sys.modules, {"utils.inference_identification": inference}):
            result = self.run_manifest()
        response = json.loads(Path(result["output_path"]).read_text(encoding="utf-8"))
        self.assertEqual(response["profile"]["feature_config"], config)
        self.assertEqual(response["embeddings"][0]["local_features"], local)
        self.assertEqual(response["embeddings"][0]["feature_image"], missing["feature_image"])

    def test_changed_source_is_rejected_before_encoding(self):
        """Keep features tied to the bytes submitted for the observation."""
        self.manifest["feature_config"] = {"weights_sha256": "", "segmentation": "sam3", "revision": "test"}
        Path(self.manifest["observations"][0]["image_path"]).write_bytes(b"replacement")
        inference = Mock()
        with patch.dict(sys.modules, {"utils.inference_identification": inference}):
            with self.assertRaisesRegex(ValueError, "Source media changed"):
                self.run_manifest()
        inference.encode_images.assert_not_called()

    def test_streams_feature_batches_in_observation_order(self):
        """Stream feature batches in the same order as their target observations."""
        self.manifest["feature_config"] = {"weights_sha256": "", "segmentation": "sam3"}
        self.manifest["output_format"] = "jsonl"
        for row in self.manifest["observations"]:
            row["input_specification"] = {
                "source_files": ["source.jpg", ""],
                "bbox_cxcywh": [0.5, 0.5, 0.3, 0.3],
            }
            row["input_fingerprint"] = f"input-{row['observation_id']}"
            row["feature_image"] = str(self.path.with_name(f"crop-{row['observation_id']}.png"))
        inference = Mock()
        inference.get_segmentation_model.return_value = "sam3"

        def encode(metadata, model, weights, *, checkpoint):
            self.assertEqual(len(metadata), 1)
            return [([0.1, 0.9], {})]

        inference.encode_images.side_effect = encode
        with (
            patch.dict(sys.modules, {"utils.inference_identification": inference}),
            patch("utils.observation_embeddings.FEATURE_BATCH_SIZE", 1),
        ):
            result = self.run_manifest()
        output = Path(result["output_path"])
        self.assertEqual(output.name, "output.jsonl")
        header, first, second = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(header["profile"]["dimension"], 2)
        self.assertEqual([first["observation_id"], second["observation_id"]], [1, 2])
        self.assertEqual(inference.encode_images.call_count, 2)

    def test_stopping_during_segmentation_removes_generated_crop_and_skips_output(self):
        """A run stopped during segmentation removes its crop, writes no output and releases the models."""
        self.manifest["feature_config"] = {"weights_sha256": "", "segmentation": "sam3"}
        for row in self.manifest["observations"]:
            row["input_specification"]["bbox_cxcywh"] = [0.5, 0.5, 0.3, 0.3]
            row["input_fingerprint"] = fingerprint(row["input_specification"])
            row["feature_image"] = str(self.path.with_name(f"crop-{row['observation_id']}.png"))
        crop = Path(self.manifest["observations"][0]["feature_image"])
        inference = Mock()
        inference.get_segmentation_model.return_value = "sam3"

        def encode(metadata, model, weights, *, checkpoint):
            checkpoint("Segmenting observations", 0, len(metadata))
            crop.touch()
            self.path.with_name("cancelled").touch()
            checkpoint("Computing global embeddings", 0, len(metadata))

        inference.encode_images.side_effect = encode
        with patch.dict(sys.modules, {"utils.inference_identification": inference}):
            with self.assertRaises(EmbeddingRunStopped):
                self.run_manifest()
        self.assertFalse(crop.exists())
        self.assertFalse(self.path.with_name("output.json").exists())
        inference.del_models.assert_called_once()


if __name__ == "__main__":
    unittest.main()
