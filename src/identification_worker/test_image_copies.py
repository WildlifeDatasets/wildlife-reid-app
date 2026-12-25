"""detect_image_copies on synthetic photos: every kind of copy is found, burst frames are not copies."""

import ast
import json
import logging
import shutil
import traceback
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from progress import ProgressReporter

from utils import image_copies
from utils.feature_snapshot import load_analysis_inputs


def load_task():
    """detect_image_copies from worker.py without Celery, torch or the models."""
    tree = ast.parse(Path(__file__).with_name("worker.py").read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "detect_image_copies"
    )
    function.decorator_list = []
    namespace = {
        "Path": Path,
        "traceback": traceback,
        "logger": logging.getLogger("test"),
        "json": json,
        "np": np,
        "pd": pd,
        "cv2": cv2,
        "ThreadPoolExecutor": ThreadPoolExecutor,
        "load_analysis_inputs": load_analysis_inputs,
        "image_copies": image_copies,
        "ProgressReporter": ProgressReporter,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "worker.py", "exec"), namespace)
    return namespace["detect_image_copies"]


def scene(seed: int, size=(480, 640)) -> np.ndarray:
    """Textured RGB photo with many distinct shapes (SIFT needs structure)."""
    rng = np.random.default_rng(seed)
    h, w = size
    base = cv2.resize(rng.random((h // 16, w // 16, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    image = np.ascontiguousarray((base * 180 + 30).clip(0, 255).astype(np.uint8))
    for _ in range(80):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(image, (x, y), int(rng.integers(4, 30)), color, -1)
        else:
            cv2.rectangle(image, (x, y), (x + int(rng.integers(4, 50)), y + int(rng.integers(4, 50))), color, -1)
    return cv2.GaussianBlur(image, (0, 0), 1.0)


def save(path: Path, pixels: np.ndarray, taken: str | None = None, **kwargs) -> Path:
    """Save pixels as an image file, with an EXIF capture time when given."""
    image = Image.fromarray(pixels)
    if taken:
        exif = Image.Exif()
        exif.get_ifd(0x8769)[36867] = taken  # DateTimeOriginal
        kwargs["exif"] = exif
    image.save(path, **({"quality": 95} if path.suffix == ".jpg" else {}) | kwargs)
    return path


def with_object(background: np.ndarray, x: int, y: int) -> np.ndarray:
    """Background with a large patterned object at (x, y): a moving animal in burst frames."""
    image = background.copy()
    image[y : y + 140, x : x + 140] = scene(99, (140, 140))
    return image


class ImageCopiesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Generate the photos, write the snapshot and run the task once."""
        cls.tmp = TemporaryDirectory()
        d = Path(cls.tmp.name)
        original = save(d / "original.jpg", scene(1))
        decoded = np.asarray(Image.open(original).convert("RGB"))
        banner = decoded.copy()
        banner[:28] = 0
        cv2.putText(banner, "2024-05-01 22:00 CAM1", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        still = scene(4)
        noisy = (still.astype(np.int16) + np.random.default_rng(5).normal(0, 1.5, still.shape)).clip(0, 255)
        burst = scene(3)
        broken = d / "broken.jpg"
        broken.write_bytes(b"not an image")

        # mediafile id -> (file, identity, animal shown: copies and burst frames share near-identical vectors)
        cls.files = {
            1: (original, 1, 0),
            2: (Path(shutil.copy(original, d / "byte_copy.jpg")), 1, 0),
            3: (save(d / "pixel_copy.png", decoded), 1, 0),
            4: (
                save(d / "rescaled.jpg", cv2.resize(decoded, (384, 288), interpolation=cv2.INTER_AREA), quality=85),
                1,
                0,
            ),
            5: (save(d / "crop.jpg", decoded[100:400, 150:520]), 2, 0),  # labelled with another identity
            6: (save(d / "rotated.jpg", np.ascontiguousarray(np.rot90(decoded))), 1, 0),
            7: (save(d / "flipped.jpg", np.ascontiguousarray(decoded[:, ::-1])), 1, 0),
            8: (save(d / "brighter.jpg", (decoded.astype(np.float32) * 1.15 + 8).clip(0, 255).astype(np.uint8)), 1, 0),
            9: (save(d / "banner.jpg", banner), 1, 0),
            10: (save(d / "other.jpg", scene(2)), 3, 1),
            11: (save(d / "burst_a.jpg", with_object(burst, 60, 80)), 4, 2),
            12: (save(d / "burst_b.jpg", with_object(burst, 380, 260)), 4, 2),
            13: (save(d / "still_a.jpg", still, taken="2024:05:01 22:00:01"), 5, 3),
            14: (save(d / "still_b.jpg", noisy.astype(np.uint8), taken="2024:05:01 22:00:03"), 5, 3),
            15: (broken, 6, 4),
        }

        # the snapshot written by the API: one row per observation
        rng = np.random.default_rng(0)
        animals = rng.normal(size=(5, 32))
        rows = [
            {
                "observation_id": 100 + i,
                "mediafile_id": i,
                "original_path": str(path),
                "class_id": identity,
                "label": f"id{identity}",
                "sequence_number": -1,
                "review_version": "v",
                "embedding": [(animals[animal] + rng.normal(scale=0.05, size=32)).tolist(), None],
            }
            for i, (path, identity, animal) in cls.files.items()
        ]
        cls.snapshot = d / "references.jsonl"
        cls.snapshot.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        cls.task = Mock()  # the bound Celery task: receives the progress updates
        cls.result = load_task()(cls.task, organization_id=7, input_metadata_file=str(cls.snapshot))

    @classmethod
    def tearDownClass(cls):
        """Remove the generated photos."""
        cls.tmp.cleanup()

    def changes_of(self, mediafile_id: int) -> set:
        """Return the changes of all copy pairs that include the media file."""
        return {
            c
            for p in self.result["copy_pairs"]
            if mediafile_id in (p["mediafile_id_a"], p["mediafile_id_b"])
            for c in p["changes"]
        }

    def test_unlabelled_images_without_embeddings(self):
        """Whole-file candidates still work without detections or an embedding model."""
        path = self.snapshot.with_name("unlabelled.jsonl")
        rows = [json.loads(line) for line in self.snapshot.read_text().splitlines()][:4]
        for row in rows:
            row.update(profile_id=None, observation_id=None, class_id=None, label=None, embedding=[None, None])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = load_task()(Mock(), organization_id=7, input_metadata_file=str(path))
        self.assertEqual(result["status"], "DONE", result.get("error"))
        group = result["copy_groups"][0]
        self.assertEqual(group["mediafile_ids"], [1, 2, 3, 4])
        self.assertEqual(group["members"][0]["observation_ids"], [])
        self.assertEqual(len(group["members"][0]["file_sha256"]), 64)

    def test_mixed_profiles_and_missing_vectors(self):
        """Use embedding candidates for a crop even alongside a different model and a blank row."""
        path = self.snapshot.with_name("mixed.jsonl")
        rows = [json.loads(line) for line in self.snapshot.read_text().splitlines()][:5]
        for row in rows:
            row["profile_id"] = 1
        rows[1].update(profile_id=None, observation_id=None, class_id=None, label=None, embedding=[None, None])
        rows[2].update(profile_id=2, embedding=[[1, 0], None])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = load_task()(Mock(), organization_id=7, input_metadata_file=str(path))
        self.assertEqual(result["status"], "DONE", result.get("error"))
        self.assertTrue(any("cropped" in pair["changes"] for pair in result["copy_pairs"]))
        json.dumps(result, allow_nan=False)

    def test_task_finishes(self):
        """The task finishes with a JSON-serializable result."""
        self.assertEqual(self.result["status"], "DONE", self.result.get("error"))
        json.dumps(self.result)

    def test_all_copies_of_the_photo_form_one_group(self):
        """The copies of the photo form one group, the still frames another, and nothing else is grouped."""
        self.assertEqual([g["mediafile_ids"] for g in self.result["copy_groups"]], [list(range(1, 10)), [13, 14]])

    def test_each_kind_of_copy_is_recognised(self):
        """Each generated copy is found with its kind of change."""
        expected = {
            2: "byte_exact",
            3: "pixel_exact",
            4: "rescaled",
            5: "cropped",
            6: "rotated",
            7: "flipped",
            8: "edited",
            9: "edited",
        }
        for mediafile_id, change in expected.items():
            with self.subTest(file=self.files[mediafile_id][0].name):
                self.assertIn(change, self.changes_of(mediafile_id))

    def test_crop_points_to_its_source(self):
        """The crop names the photo it was cut from as its source."""
        crops = [p for p in self.result["copy_pairs"] if 5 in (p["mediafile_id_a"], p["mediafile_id_b"])]
        self.assertTrue(any("cropped" in p["changes"] and p["source_mediafile_id"] != 5 for p in crops))

    def test_group_keeps_the_full_photo_and_reports_the_identity_conflict(self):
        """The full photo is kept and the differently labelled crop is an identity conflict."""
        group = self.result["copy_groups"][0]
        self.assertEqual(group["finding_id"], "copy_group[full]:" + "|".join(f"mf:{i}" for i in range(1, 10)))
        self.assertEqual(group["keep_mediafile_id"], 1)
        self.assertTrue(group["identity_conflict"])
        self.assertFalse(self.result["copy_groups"][1]["identity_conflict"])
        self.assertEqual({m["mediafile_id"]: m["class_ids"] for m in group["members"]}[5], [2])

    def test_burst_frames_with_a_moving_animal_are_not_copies(self):
        """Burst frames where the animal moved are not in any pair."""
        involved = {i for p in self.result["copy_pairs"] for i in (p["mediafile_id_a"], p["mediafile_id_b"])}
        self.assertFalse({10, 11, 12} & involved)

    def test_still_frames_with_their_own_capture_times_are_proposed_as_near_identical(self):
        """Still frames with their own capture times are proposed like copies, marked near-identical."""
        pair = next(p for p in self.result["copy_pairs"] if (p["mediafile_id_a"], p["mediafile_id_b"]) == (13, 14))
        self.assertEqual(pair["kind"], "near_identical")
        self.assertEqual(
            (pair["evidence"]["taken_a"], pair["evidence"]["taken_b"]), ("2024:05:01 22:00:01", "2024:05:01 22:00:03")
        )
        group = next(g for g in self.result["copy_groups"] if g["mediafile_ids"] == [13, 14])
        self.assertEqual(group["kinds"], ["near_identical"])
        self.assertNotIn("near_identical_pairs", self.result)

    def test_unreadable_file_is_counted_in_the_message(self):
        """An unreadable file is left out of the pairs and counted in the message."""
        involved = {i for p in self.result["copy_pairs"] for i in (p["mediafile_id_a"], p["mediafile_id_b"])}
        self.assertNotIn(15, involved)
        self.assertIn("1 media file could not be read", self.result["message"])
        self.assertNotIn("skipped", self.result)

    def test_progress_goes_through_the_stages(self):
        """Progress is published for each stage and rises to the end of the comparison."""
        updates = [c.kwargs["meta"] for c in self.task.update_state.call_args_list]
        self.assertEqual(
            list(dict.fromkeys(u["stage"] for u in updates)), ["load_metadata", "fingerprint", "compare", "save_output"]
        )
        percents = [u["percent"] for u in updates]
        self.assertEqual(percents, sorted(percents))
        self.assertIn("Comparing", next(u["message"] for u in reversed(updates) if u["stage"] == "compare"))

    def test_pairs_are_exported(self):
        """Every pair is written to the CSV with its group."""
        table = pd.read_csv(self.snapshot.with_name("references_copies.csv"))
        self.assertEqual(len(table), len(self.result["copy_pairs"]))
        self.assertTrue(table["group"].str.startswith("copy_group[full]").all())
        self.assertEqual((table["kind"] == "near_identical").sum(), 1)

    def test_phash_variants_match_rotated_and_mirrored_images(self):
        """Perceptual-hash variants match rotated and mirrored images."""
        photo = scene(7)
        hashes = image_copies.phash_variants(photo)
        self.assertEqual(image_copies.phash_variants(np.ascontiguousarray(np.rot90(photo)))[0], hashes[1])
        self.assertEqual(image_copies.phash_variants(np.ascontiguousarray(photo[:, ::-1]))[0], hashes[4])


if __name__ == "__main__":
    unittest.main()
