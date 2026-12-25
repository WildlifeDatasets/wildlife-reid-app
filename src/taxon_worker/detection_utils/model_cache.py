"""Persistent MegaDetector weights and Torch Hub cache for the taxon worker."""

import os
import shutil

from wildlife_model_cache import (
    SHARED_DATA_DIR,
    WEIGHTS_DIR,
    cache_checkpoint,
    download_checkpoint_if_missing,
    has_checkpoint,
)

TORCH_HUB_CACHE_DIR = SHARED_DATA_DIR / "cache" / "torch" / "hub"
MEGADETECTOR_MODELS = {
    "redwood": ("https://github.com/agentmorris/MegaDetector/releases/download/v1000.0/md_v1000.0.0-redwood.pt", 1280),
    "cedar": ("https://github.com/agentmorris/MegaDetector/releases/download/v1000.0/md_v1000.0.0-cedar.pt", 640),
    "v5a": ("https://github.com/ecologize/CameraTraps/releases/download/v5.0/md_v5a.0.0.pt", 640),
}
MEGADETECTOR_MODEL = os.getenv("TAXON_MEGADETECTOR_MODEL", "cedar").strip().lower()
MEGADETECTOR_CONFIDENCE = 0.30
if MEGADETECTOR_MODEL not in MEGADETECTOR_MODELS:
    raise ValueError(f"Unknown TAXON_MEGADETECTOR_MODEL {MEGADETECTOR_MODEL!r}. Choose redwood, cedar, or v5a.")

MEGADETECTOR_URL, MEGADETECTOR_IMAGE_SIZE = MEGADETECTOR_MODELS[MEGADETECTOR_MODEL]
MEGADETECTOR_CHECKPOINT_PATH = WEIGHTS_DIR / "megadetector" / MEGADETECTOR_URL.rsplit("/", 1)[-1]


def get_megadetector_checkpoint():
    """Reuse a previously cached MegaDetector checkpoint when initializing the new cache."""
    legacy_path = SHARED_DATA_DIR / "models" / "megadetector" / MEGADETECTOR_CHECKPOINT_PATH.name
    if has_checkpoint(legacy_path):
        return cache_checkpoint(
            MEGADETECTOR_CHECKPOINT_PATH, lambda path: shutil.copyfile(legacy_path, path), operation="Checkpoint copy"
        )
    return download_checkpoint_if_missing(MEGADETECTOR_URL, MEGADETECTOR_CHECKPOINT_PATH)
