"""YOLO inference for a full frame or for tiles of a wide Severstal strip.

This file only runs the model. The confidence threshold and class filter that
decide a finding live in src/gate.py. Do not treat these raw boxes as a
pass or fail.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.classes import DEFAULT_CLASS_NAMES
from src.geometry import Detection, nms, tile_origins
from src.paths import METRICS_PATH, TILE_CONFIG_PATH, WEIGHTS_PATH

CONF_FLOOR = 0.05


class ModelNotReady(RuntimeError):
    """Raised when inference is requested before weights exist."""


def model_not_ready_message() -> str:
    return (
        "Model not trained yet. No weights were found at weights/best.pt. "
        "Predictions stay empty until you train. You can still draw boxes by hand "
        "and export a report.\n\n"
        "Roboflow (use your own key; do not commit it):\n"
        "  export ROBOFLOW_API_KEY=your_key\n"
        "  export ROBOFLOW_WORKSPACE=your_workspace\n"
        "  export ROBOFLOW_PROJECT=your_project\n"
        "  python train.py\n\n"
        "No account, public Severstal subset:\n"
        "  python train.py --public-subset --epochs 10"
    )


@dataclass
class InferenceResult:
    detections: list[Detection]
    elapsed_ms: float
    tiled: bool
    width: int
    height: int

    def edit_boxes(self) -> list[dict]:
        return [det.as_edit_box(self.width, self.height) for det in self.detections]


class Detector:
    def __init__(
        self,
        weights: Path = WEIGHTS_PATH,
        tile_config: Path = TILE_CONFIG_PATH,
        metrics: Path = METRICS_PATH,
    ) -> None:
        self.weights = weights
        self.tile_config_path = tile_config
        self.metrics_path = metrics
        self.available = weights.is_file() and weights.stat().st_size > 0
        self.tile = _read_json(tile_config)
        self.metrics = _read_json(metrics)
        self._model = None
        self._names: list[str] = list(DEFAULT_CLASS_NAMES)
        self._device = "cpu"
        self.load_error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def imgsz(self) -> int:
        if self.tile and self.tile.get("imgsz"):
            return int(self.tile["imgsz"])
        if self.metrics and self.metrics.get("imgsz"):
            return int(self.metrics["imgsz"])
        return 640

    def class_names(self) -> list[str]:
        if not self.available:
            return list(DEFAULT_CLASS_NAMES)
        if self.load_error:
            raise RuntimeError(self.load_error)
        if self._model is None:
            self._load()
        return list(self._names)

    def predict(self, rgb: np.ndarray, conf: float = CONF_FLOOR) -> InferenceResult:
        if not self.available:
            raise ModelNotReady(model_not_ready_message())
        self.class_names()
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("expected an RGB image array")
        height, width = rgb.shape[:2]
        started = time.perf_counter()
        if self._uses_tiles():
            detections = self._predict_tiled(rgb, conf)
            tiled = True
        else:
            detections = self._predict_image(Image.fromarray(rgb), conf, 0, 0)
            tiled = False
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return InferenceResult(
            detections=detections,
            elapsed_ms=elapsed_ms,
            tiled=tiled,
            width=width,
            height=height,
        )

    def _uses_tiles(self) -> bool:
        return bool(self.tile and self.tile.get("tile_width") and self.tile.get("tile_height"))

    def _load(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            self.load_error = "ultralytics is not installed. Run: pip install -r requirements.txt"
            raise RuntimeError(self.load_error) from exc
        try:
            model = YOLO(str(self.weights))
        except Exception as exc:
            self.load_error = f"Could not load weights: {exc}"
            raise RuntimeError(self.load_error) from exc
        names = model.names
        if isinstance(names, dict):
            self._names = [str(names[index]) for index in sorted(names)]
        else:
            self._names = [str(name) for name in names]
        self._device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                self._device = "0"
        except Exception:
            self._device = "cpu"
        self._model = model

    def _predict_image(
        self,
        image: Image.Image,
        conf: float,
        offset_x: int,
        offset_y: int,
    ) -> list[Detection]:
        results = self._model.predict(
            image,
            conf=conf,
            iou=0.5,
            imgsz=self.imgsz,
            device=self._device,
            verbose=False,
            max_det=30,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        detections: list[Detection] = []
        for index in range(len(boxes)):
            class_index = int(boxes.cls[index])
            if 0 <= class_index < len(self._names):
                class_name = self._names[class_index]
            else:
                class_name = str(class_index)
            x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[index].tolist())
            detections.append(
                Detection(
                    class_index=class_index,
                    class_name=class_name,
                    confidence=float(boxes.conf[index]),
                    x1=x1 + offset_x,
                    y1=y1 + offset_y,
                    x2=x2 + offset_x,
                    y2=y2 + offset_y,
                )
            )
        return detections

    def _predict_tiled(self, rgb: np.ndarray, conf: float) -> list[Detection]:
        tile_w = int(self.tile["tile_width"])
        tile_h = int(self.tile["tile_height"])
        stride = int(self.tile.get("stride") or tile_w)
        height, width = rgb.shape[:2]
        found: list[Detection] = []
        for y0 in tile_origins(height, tile_h, stride):
            for x0 in tile_origins(width, tile_w, stride):
                crop = rgb[y0 : min(y0 + tile_h, height), x0 : min(x0 + tile_w, width)]
                if crop.size == 0:
                    continue
                found.extend(self._predict_image(Image.fromarray(crop), conf, x0, y0))
        return nms(found, iou_thresh=0.5)


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
