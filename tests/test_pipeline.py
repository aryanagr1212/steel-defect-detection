"""Unit tests for box math, class ids, annotation files, and the report."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.annotations import save_annotation
from src.classes import display_name, severstal_class_id
from src.gate import apply_gate
from src.geometry import Detection, nms, norm_to_xyxy, tile_origins, xyxy_to_norm, yolo_line
from src.inference import model_not_ready_message
from src.report import make_inspection, to_csv, to_html


class GeometryTests(unittest.TestCase):
    def test_tile_origins_cover_a_severstal_strip(self) -> None:
        origins = tile_origins(1600, 416, 208)
        self.assertEqual(origins[0], 0)
        self.assertEqual(origins[-1] + 416, 1600)
        for left, right in zip(origins, origins[1:]):
            self.assertGreater(right, left)
            self.assertGreater(left + 416, right)

    def test_norm_roundtrip(self) -> None:
        cx, cy, w, h = xyxy_to_norm(0, 0, 160, 64, 1600, 256)
        self.assertAlmostEqual(cx, 0.05)
        self.assertAlmostEqual(cy, 0.125)
        self.assertAlmostEqual(w, 0.1)
        self.assertAlmostEqual(h, 0.25)
        x1, y1, x2, y2 = norm_to_xyxy(cx, cy, w, h, 1600, 256)
        self.assertAlmostEqual(x1, 0)
        self.assertAlmostEqual(y1, 0)
        self.assertAlmostEqual(x2, 160)
        self.assertAlmostEqual(y2, 64)

    def test_yolo_line(self) -> None:
        self.assertEqual(yolo_line(2, 0.5, 0.25, 0.2, 0.1), "2 0.500000 0.250000 0.200000 0.100000")

    def test_nms_keeps_higher_confidence_and_other_classes(self) -> None:
        low = Detection(0, "class-1", 0.4, 0, 0, 10, 10)
        high = Detection(0, "class-1", 0.9, 1, 1, 11, 11)
        other = Detection(1, "class-2", 0.3, 0, 0, 10, 10)
        kept = nms([low, high, other], iou_thresh=0.5)
        self.assertEqual([det.confidence for det in kept if det.class_index == 0], [0.9])
        self.assertEqual(len(kept), 2)


class ClassNameTests(unittest.TestCase):
    def test_roboflow_names_are_severstal_ids(self) -> None:
        self.assertEqual(severstal_class_id("class-1"), 1)
        self.assertEqual(severstal_class_id("class_2"), 2)
        self.assertEqual(severstal_class_id("Class 3"), 3)
        self.assertEqual(display_name("class-4"), "Class 4")

    def test_literature_names_stay_available(self) -> None:
        self.assertEqual(severstal_class_id("crazing"), 1)
        self.assertEqual(severstal_class_id("pitted_surface"), 3)
        self.assertEqual(display_name("pitted_surface"), "pitted surface")


class GateTests(unittest.TestCase):
    def test_threshold_and_class_filter(self) -> None:
        boxes = [
            {"class_index": 3, "confidence": 0.41},
            {"class_index": 3, "confidence": 0.18},
            {"class_index": 0, "confidence": 0.9},
            {"class_index": 2, "confidence": None},
        ]
        gated = apply_gate(boxes, 0.25, {2, 3})
        self.assertEqual([box["confidence"] for box in gated.findings], [0.41, None])
        self.assertEqual([box["confidence"] for box in gated.low_confidence], [0.18])
        self.assertEqual([box["class_index"] for box in gated.hidden_by_class], [0])


class ReportTests(unittest.TestCase):
    def test_save_and_report_roundtrip(self) -> None:
        image = Image.fromarray(np.zeros((256, 1600, 3), dtype=np.uint8))
        boxes = [
            {
                "id": "a",
                "class_index": 2,
                "x": 0.5,
                "y": 0.5,
                "w": 0.2,
                "h": 0.4,
                "confidence": 0.42,
                "origin": "model",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            written = save_annotation(folder, image, boxes, ["class-1", "class-2", "class-3", "class-4"], "strip<x>.jpg")
            yolo = Path(written["yolo"]).read_text().strip()
            self.assertTrue(yolo.startswith("2 "))
            coco = json.loads(Path(written["coco"]).read_text())
            self.assertEqual(coco["annotations"][0]["category_id"], 3)
            self.assertEqual(coco["categories"][2]["severstal_class_id"], 3)

        record = make_inspection(
            inspection_id="insp-001",
            timestamp="2026-11-29T02:00:00+05:30",
            source="upload",
            image_name="strip<script>.jpg",
            width=1600,
            height=256,
            label_source="model",
            model="weights/best.pt",
            inference_ms=120.0,
            confidence_threshold=0.25,
            boxes=boxes,
            class_names=["class-1", "class-2", "class-3", "class-4"],
        )
        csv_text = to_csv([record])
        self.assertIn("inspection_id", csv_text.splitlines()[0])
        self.assertIn("class-3", csv_text)
        html = to_html([record], "session_<id>", "2026-11-29T02:00:00+05:30")
        self.assertIn("strip&lt;script&gt;.jpg", html)
        self.assertNotIn("<script>", html)
        self.assertIn("Class 3", html)
        self.assertIn("not a certified quality record", html)

    def test_model_not_ready_message(self) -> None:
        message = model_not_ready_message()
        self.assertIn("Model not trained yet", message)
        self.assertIn("your_key", message)


if __name__ == "__main__":
    unittest.main()
