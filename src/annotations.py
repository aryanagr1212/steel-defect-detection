"""Save an image with YOLO labels and a COCO JSON file."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from src.classes import severstal_class_id
from src.geometry import norm_to_xyxy, yolo_line


def save_annotation(
    folder: Path,
    image: Image.Image,
    boxes: list[dict],
    class_names: list[str],
    image_name: str,
) -> dict[str, str]:
    """Write ``image.png``, ``labels.txt``, ``classes.txt``, and COCO JSON.

    ``boxes`` use normalized center ``x, y, w, h`` and a ``class_index``.
    Boxes that clip to an empty region are omitted.
    """
    folder.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB")
    width, height = rgb.size
    image_path = folder / "image.png"
    rgb.save(image_path)

    yolo_lines: list[str] = []
    coco_annotations: list[dict] = []
    for box in boxes:
        class_index = int(box["class_index"])
        if class_index < 0 or class_index >= len(class_names):
            continue
        x1, y1, x2, y2 = norm_to_xyxy(box["x"], box["y"], box["w"], box["h"], width, height)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cx = ((x1 + x2) / 2.0) / width
        cy = ((y1 + y2) / 2.0) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        yolo_lines.append(yolo_line(class_index, cx, cy, bw, bh))
        coco_annotations.append(
            {
                "id": len(coco_annotations) + 1,
                "image_id": 1,
                "category_id": class_index + 1,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "area": round((x2 - x1) * (y2 - y1), 2),
                "iscrowd": 0,
                "score": box.get("confidence"),
            }
        )

    labels_path = folder / "labels.txt"
    labels_path.write_text(("\n".join(yolo_lines) + "\n") if yolo_lines else "")
    classes_path = folder / "classes.txt"
    classes_path.write_text("\n".join(class_names) + "\n")

    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    coco = {
        "info": {
            "description": "Steel surface defect annotations",
            "date_created": created,
            "image_file": image_name,
            "note": (
                "category_id is the YOLO class index plus 1. "
                "severstal_class_id is set only for the literature names "
                "crazing, inclusion, pitted_surface, and patches."
            ),
        },
        "images": [
            {
                "id": 1,
                "file_name": "image.png",
                "width": width,
                "height": height,
                "original_name": image_name,
            }
        ],
        "annotations": coco_annotations,
        "categories": [
            {
                "id": index + 1,
                "name": name,
                "supercategory": "steel_defect",
                "severstal_class_id": severstal_class_id(name),
            }
            for index, name in enumerate(class_names)
        ],
    }
    coco_path = folder / "annotations.coco.json"
    coco_path.write_text(json.dumps(coco, indent=2))
    return {
        "folder": str(folder),
        "image": str(image_path),
        "yolo": str(labels_path),
        "classes": str(classes_path),
        "coco": str(coco_path),
    }
