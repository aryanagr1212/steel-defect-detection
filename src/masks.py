"""Decode FiftyOne masks and turn them into YOLO boxes.

Severstal masks in the Voxel51 Hugging Face mirror are zlib-compressed NumPy
arrays. Pixel value 0 is background. Values 1–4 are Severstal ClassIds.
"""

from __future__ import annotations

import base64
import io
import zlib

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - exercised only when opencv is missing
    cv2 = None


def decode_fiftyone_mask(mask_field: dict) -> np.ndarray:
    raw = base64.b64decode(mask_field["$binary"]["base64"])
    try:
        payload = zlib.decompress(raw)
    except zlib.error:
        payload = raw
    array = np.load(io.BytesIO(payload), allow_pickle=False)
    if array.ndim != 2:
        raise ValueError(f"expected a 2D mask, got shape {array.shape}")
    return array


def component_boxes(mask: np.ndarray, min_area: int = 30) -> list[tuple[int, int, int, int, int, int]]:
    """Connected components as ``(class_id, x, y, w, h, area)`` in pixels."""
    if cv2 is None:
        raise RuntimeError("opencv is required to extract boxes from masks")
    boxes: list[tuple[int, int, int, int, int, int]] = []
    for class_id in (1, 2, 3, 4):
        binary = (mask == class_id).astype(np.uint8)
        if int(binary.sum()) < min_area:
            continue
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for index in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[index])
            if area < min_area or w < 2 or h < 2:
                continue
            boxes.append((class_id, x, y, w, h, area))
    return boxes


def component_boxes_to_yolo(
    boxes: list[tuple[int, int, int, int, int, int]],
    width: int,
    height: int,
) -> list[tuple[int, float, float, float, float]]:
    """Map Severstal ClassId boxes to YOLO ``(index, cx, cy, w, h)``."""
    if width <= 0 or height <= 0:
        raise ValueError("crop size must be positive")
    lines: list[tuple[int, float, float, float, float]] = []
    for class_id, x, y, w, h, _area in boxes:
        cx = (x + w / 2.0) / width
        cy = (y + h / 2.0) / height
        lines.append((class_id - 1, cx, cy, w / width, h / height))
    return lines
