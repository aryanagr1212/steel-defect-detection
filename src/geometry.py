"""Box conversions, tiling origins, and non-maximum suppression."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4


@dataclass
class Detection:
    class_index: int
    class_name: str
    confidence: float | None
    x1: float
    y1: float
    x2: float
    y2: float
    origin: str = "model"

    def as_edit_box(self, width: int, height: int) -> dict:
        x, y, w, h = xyxy_to_norm(self.x1, self.y1, self.x2, self.y2, width, height)
        return {
            "id": uuid4().hex[:8],
            "class_index": self.class_index,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "confidence": self.confidence,
            "origin": self.origin,
        }


def tile_origins(length: int, tile: int, stride: int) -> list[int]:
    """Start positions that cover ``length`` with windows of ``tile``.

    The last window is aligned to the far edge so a wide strip is fully covered.
    """
    if tile <= 0:
        raise ValueError("tile must be positive")
    if length <= tile:
        return [0]
    step = stride if stride > 0 else tile
    origins: list[int] = []
    pos = 0
    while pos + tile < length:
        origins.append(pos)
        pos += step
    last = length - tile
    if not origins or origins[-1] != last:
        origins.append(last)
    return origins


def clip_xyxy(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    left = min(max(left, 0.0), float(width))
    right = min(max(right, 0.0), float(width))
    top = min(max(top, 0.0), float(height))
    bottom = min(max(bottom, 0.0), float(height))
    return left, top, right, bottom


def xyxy_to_norm(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    if width <= 0 or height <= 0:
        raise ValueError("image size must be positive")
    left, top, right, bottom = clip_xyxy(x1, y1, x2, y2, width, height)
    box_w = max(right - left, 0.0) / width
    box_h = max(bottom - top, 0.0) / height
    cx = ((left + right) / 2.0) / width
    cy = ((top + bottom) / 2.0) / height
    return cx, cy, box_w, box_h


def norm_to_xyxy(
    cx: float,
    cy: float,
    w: float,
    h: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    x1 = (cx - w / 2.0) * width
    y1 = (cy - h / 2.0) * height
    x2 = (cx + w / 2.0) * width
    y2 = (cy + h / 2.0) * height
    return clip_xyxy(x1, y1, x2, y2, width, height)


def yolo_line(class_index: int, cx: float, cy: float, w: float, h: float) -> str:
    return f"{int(class_index)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def iou(a: Detection, b: Detection) -> float:
    left = max(a.x1, b.x1)
    top = max(a.y1, b.y1)
    right = min(a.x2, b.x2)
    bottom = min(a.y2, b.y2)
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def nms(detections: list[Detection], iou_thresh: float = 0.5) -> list[Detection]:
    """Greedy per-class NMS. Higher confidence is kept."""
    grouped: dict[int, list[Detection]] = {}
    for det in detections:
        grouped.setdefault(det.class_index, []).append(det)
    kept: list[Detection] = []
    for group in grouped.values():
        ordered = sorted(group, key=lambda det: det.confidence or 0.0, reverse=True)
        chosen: list[Detection] = []
        for det in ordered:
            if all(iou(det, other) < iou_thresh for other in chosen):
                chosen.append(det)
        kept.extend(chosen)
    kept.sort(key=lambda det: det.confidence or 0.0, reverse=True)
    return kept
