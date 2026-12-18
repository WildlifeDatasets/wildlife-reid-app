"""Load and run the Cedar YOLOv9 checkpoint alongside the YOLOv5 detectors."""

import pickle
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch

from .model_cache import MEGADETECTOR_CONFIDENCE


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        """Resolve YOLOv9 checkpoint classes from their vendored module names."""
        if module.startswith(("models.", "utils.")):
            module = f"yolov9.{module}"
        return super().find_class(module, name)


class CedarDetector:
    def __init__(self, checkpoint, device):
        model = checkpoint["model"].float().fuse().eval()
        model.model[-1].export = True
        self.model = model
        self.device = device
        self.stride = int(model.stride.max())
        self.names = model.names
        self.conf = MEGADETECTOR_CONFIDENCE

    @torch.inference_mode()
    def __call__(self, images, *, size):
        """Run grouped image inference and scale predicted boxes to the source dimensions."""
        from yolov9.utils.augmentations import letterbox
        from yolov9.utils.general import non_max_suppression, scale_boxes

        if isinstance(images, np.ndarray):
            images = [images]
        groups = defaultdict(list)
        detections = [None] * len(images)
        for index, image in enumerate(images):
            pixels, ratio, pad = letterbox(image, (size, size), stride=self.stride)
            groups[pixels.shape].append((index, pixels, ratio, pad))
        for entries in groups.values():
            batch = np.stack([pixels for _, pixels, _, _ in entries])
            tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()
            predictions = self.model(tensor.to(self.device, dtype=torch.float32).div_(255))
            for entry, boxes in zip(entries, non_max_suppression(predictions, self.conf, 0.6), strict=True):
                index, pixels, ratio, pad = entry
                scale_boxes(pixels.shape[:2], boxes[:, :4], images[index].shape[:2], ratio_pad=(ratio, pad))
                detections[index] = boxes
        return SimpleNamespace(names=self.names, xyxy=detections)
