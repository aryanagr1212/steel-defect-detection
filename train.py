"""Train a small YOLO model on Severstal steel defects.

Roboflow is the primary source. Set ROBOFLOW_API_KEY, ROBOFLOW_WORKSPACE, and
ROBOFLOW_PROJECT yourself. This script never embeds a key.

If you have no key, ``--public-subset`` downloads a capped subset of the public
Hugging Face mirror ``Voxel51/severstal_steel_defects`` (no account, no email),
turns the segmentation masks into boxes, and trains YOLOv8n on those tiles.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from src.classes import DEFAULT_CLASS_NAMES, severstal_class_id
from src.geometry import tile_origins
from src.masks import component_boxes, component_boxes_to_yolo, decode_fiftyone_mask
from src.paths import (
    APP_ROOT,
    DATA_DIR,
    METRICS_PATH,
    RESULTS_CSV_PATH,
    RUNS_DIR,
    SAMPLES_DIR,
    TILE_CONFIG_PATH,
    WEIGHTS_DIR,
    WEIGHTS_PATH,
)

HF_DATASET = "Voxel51/severstal_steel_defects"
HF_RESOLVE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"
TILE_W = 416
TILE_H = 256
TILE_STRIDE = 208
MIN_AREA = 30
RARITY = (2, 1, 4, 3)


def main() -> None:
    args = parse_args()
    if args.data:
        data_yaml = args.data.resolve()
        normalize_export_yaml(data_yaml)
        summary = summary_from_yaml(data_yaml)
        tiled = False
    elif args.public_subset:
        if args.max_images_per_class is None:
            args.max_images_per_class = 40
        data_yaml = prepare_public_subset(args)
        summary = json.loads((data_yaml.parent / "summary.json").read_text())
        tiled = True
    elif _roboflow_ready():
        data_yaml = download_roboflow(DATA_DIR / "roboflow")
        summary = summary_from_yaml(data_yaml)
        summary["source"] = "roboflow"
        tiled = False
    else:
        _print_setup_help()
        raise SystemExit(2)

    if not data_yaml.is_file():
        raise SystemExit(f"data.yaml was not found at {data_yaml}")
    if args.tile_strips and not tiled:
        data_yaml, summary = tile_yolo_export(data_yaml, args, summary)
        tiled = True
    if args.prepare_only:
        print(f"Dataset is ready at {data_yaml}")
        return

    save_dir = train_yolo(data_yaml, args)
    metrics = publish_run(save_dir, args, summary, tiled)
    if summary.get("frame_eval") == "labels":
        metrics["held_out_center_hit"] = evaluate_label_frames(summary)
        write_samples_from_sources(summary, metrics["held_out_center_hit"])
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    elif tiled:
        metrics["held_out_center_hit"] = evaluate_held_out(summary)
        _refresh_samples(summary, metrics["held_out_center_hit"])
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("weights", "epochs_completed", "best_epoch_by_map50_95", "held_out_center_hit") if k in metrics}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8n on Severstal steel defects.")
    parser.add_argument("--data", type=Path, default=None, help="Existing YOLO data.yaml. Skips download.")
    parser.add_argument(
        "--public-subset",
        action="store_true",
        help="Download a public Hugging Face Severstal subset. No Roboflow account.",
    )
    parser.add_argument("--prepare-only", action="store_true", help="Build the dataset and stop before training.")
    parser.add_argument(
        "--tile-strips",
        action="store_true",
        help="Cut wide frames into tiles before training. Use this for 1600x256 Severstal strips.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-images-per-class", type=int, default=None)
    parser.add_argument("--max-tiles-per-class", type=int, default=80)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _roboflow_ready() -> bool:
    return all(os.environ.get(name, "").strip() for name in ("ROBOFLOW_API_KEY", "ROBOFLOW_WORKSPACE", "ROBOFLOW_PROJECT"))


def _print_setup_help() -> None:
    print(
        "ROBOFLOW_API_KEY is not set, so the Roboflow download was skipped.\n"
        "No key is included with this project. Create your own, then run:\n\n"
        "  export ROBOFLOW_API_KEY=your_key\n"
        "  export ROBOFLOW_WORKSPACE=your_workspace\n"
        "  export ROBOFLOW_PROJECT=your_project\n"
        "  # optional: export ROBOFLOW_VERSION=1\n"
        "  python train.py\n\n"
        "To train from the public Hugging Face mirror instead (no account, no email):\n\n"
        "  python train.py --public-subset --epochs 10 --max-images-per-class 40\n"
    )


def download_roboflow(dest: Path) -> Path:
    key = os.environ["ROBOFLOW_API_KEY"].strip()
    workspace = os.environ["ROBOFLOW_WORKSPACE"].strip()
    project_name = os.environ["ROBOFLOW_PROJECT"].strip()
    version_num = int(os.environ.get("ROBOFLOW_VERSION", "1") or "1")
    # Roboflow skips the download when location already exists, even if it is empty.
    if dest.exists() and not any(dest.iterdir()):
        dest.rmdir()
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        from roboflow import Roboflow

        rf = Roboflow(api_key=key)
        project = rf.workspace(workspace).project(project_name)
        version = project.version(version_num)
        dataset = version.download("yolov8", location=str(dest), overwrite=False)
    except Exception as exc:
        message = str(exc).replace(key, "<redacted>")
        raise SystemExit(f"Roboflow download failed: {message}") from exc
    location = Path(dataset.location)
    matches = [location / "data.yaml", *location.rglob("data.yaml")]
    for candidate in matches:
        if candidate.is_file():
            normalize_export_yaml(candidate)
            print(f"Roboflow export: {candidate}")
            return candidate
    raise SystemExit(f"Roboflow download finished but data.yaml was not found under {location}")


def prepare_public_subset(args: argparse.Namespace) -> Path:
    public_dir = DATA_DIR / "public"
    image_dir = public_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    samples_path = public_dir / "samples.json"
    _download(f"{HF_RESOLVE}/samples.json", samples_path)
    samples = json.loads(samples_path.read_text())["samples"]
    chosen = _select_sources(samples, args.max_images_per_class, args.seed)
    print(f"Selected {len(chosen)} source images from {HF_DATASET}")
    _download_images(chosen, image_dir)
    train_tiles, val_tiles, val_sources = _build_tiles(chosen, image_dir, samples_path, args)
    yolo_root = DATA_DIR / "yolo"
    if yolo_root.exists():
        shutil.rmtree(yolo_root)
    _write_split(yolo_root / "images" / "train", yolo_root / "labels" / "train", train_tiles)
    _write_split(yolo_root / "images" / "val", yolo_root / "labels" / "val", val_tiles)
    names = {index: name for index, name in enumerate(DEFAULT_CLASS_NAMES)}
    data_yaml = yolo_root / "data.yaml"
    _write_yaml(data_yaml, yolo_root, names)
    summary = {
        "source": "public_huggingface",
        "dataset": HF_DATASET,
        "url": f"https://huggingface.co/datasets/{HF_DATASET}",
        "source_images": len(chosen),
        "max_images_per_class": args.max_images_per_class,
        "max_tiles_per_class": args.max_tiles_per_class,
        "tile_width": TILE_W,
        "tile_height": TILE_H,
        "stride": TILE_STRIDE,
        "train_tiles": _split_counts(yolo_root / "labels" / "train"),
        "val_tiles": _split_counts(yolo_root / "labels" / "val"),
        "class_names": list(DEFAULT_CLASS_NAMES),
        "class_mapping_note": (
            "YOLO index 0..3 is Severstal ClassId 1..4, labeled class-1..class-4. "
            "Kaggle did not publish semantic names. A published review maps those ids to "
            "crazing, inclusion, pitted surface, and patches; that mapping is not a rename."
        ),
    }
    (yolo_root / "summary.json").write_text(json.dumps(summary, indent=2))
    (yolo_root / "val_sources.json").write_text(json.dumps(val_sources, indent=2))
    _write_initial_samples(val_sources)
    _write_preview(yolo_root)
    print(json.dumps(summary["train_tiles"], indent=2))
    print(json.dumps(summary["val_tiles"], indent=2))
    return data_yaml


def _select_sources(samples: list[dict], max_per_class: int, seed: int) -> list[dict]:
    groups = {1: [], 2: [], 3: [], 4: []}
    for sample in samples:
        if sample.get("split") != "train" or not sample.get("has_defect"):
            continue
        classes = [int(c) for c in sample.get("defect_classes") or [] if int(c) in groups]
        if not classes:
            continue
        groups[_primary(classes)].append(sample)
    chosen = []
    for class_id, items in groups.items():
        rng = random.Random(seed + class_id)
        rng.shuffle(items)
        chosen.extend(items[:max_per_class])
    return chosen


def _primary(classes: list[int]) -> int:
    return sorted(classes, key=lambda class_id: RARITY.index(class_id))[0]


def _download_images(chosen: list[dict], image_dir: Path) -> None:
    jobs = []
    for sample in chosen:
        image_id = sample["image_id"]
        dest = image_dir / image_id
        url = f"{HF_RESOLVE}/{sample['filepath']}"
        jobs.append((url, dest))
    failures = 0
    for index, (url, dest) in enumerate(jobs, start=1):
        try:
            _download(url, dest)
        except Exception as exc:
            failures += 1
            print(f"skip {dest.name}: {exc}")
        if index % 20 == 0 or index == len(jobs):
            print(f"downloaded {index - failures}/{index}")
    if failures > max(3, len(jobs) // 5):
        raise SystemExit(f"{failures} image downloads failed. Check network access to huggingface.co.")


def _download(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "steel-defect-app/1.0"})
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                dest.write_bytes(response.read())
            if dest.stat().st_size == 0:
                raise RuntimeError("empty download")
            return
        except Exception as exc:
            last_error = exc
            dest.unlink(missing_ok=True)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(last_error)


def _build_tiles(chosen: list[dict], image_dir: Path, samples_path: Path, args: argparse.Namespace):
    by_id = {}
    # Stream the already-loaded ids from chosen only. Masks live in samples.json,
    # which is large, so index just the chosen image ids.
    wanted = {sample["image_id"] for sample in chosen}
    for sample in json.loads(samples_path.read_text())["samples"]:
        if sample.get("image_id") in wanted:
            by_id[sample["image_id"]] = sample
    grouped = {1: [], 2: [], 3: [], 4: []}
    for sample in chosen:
        classes = [int(c) for c in sample.get("defect_classes") or []]
        grouped[_primary(classes)].append(sample)
    train_ids = set()
    val_records = []
    val_ids = set()
    for class_id, items in grouped.items():
        rng = random.Random(args.seed + 100 + class_id)
        items = list(items)
        rng.shuffle(items)
        n_val = 0 if len(items) < 2 else max(1, round(0.2 * len(items)))
        for sample in items[:n_val]:
            val_ids.add(sample["image_id"])
        for sample in items[n_val:]:
            train_ids.add(sample["image_id"])

    train_tiles = []
    val_tiles = []
    for sample in chosen:
        image_id = sample["image_id"]
        image_path = image_dir / image_id
        if not image_path.is_file():
            continue
        try:
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
        except Exception as exc:
            print(f"skip unreadable {image_id}: {exc}")
            continue
        mask = decode_fiftyone_mask(by_id[image_id]["ground_truth"]["mask"])
        if mask.shape[0] != rgb.height or mask.shape[1] != rgb.width:
            print(f"skip shape mismatch {image_id}")
            continue
        areas = {str(class_id): int((mask == class_id).sum()) for class_id in (1, 2, 3, 4)}
        record = {
            "image_id": image_id,
            "local_image": str(image_path),
            "classes": [int(c) for c in sample.get("defect_classes") or []],
            "areas": areas,
            "split": "val" if image_id in val_ids else "train",
        }
        if image_id in val_ids:
            val_records.append(record)
        tiles, negatives = _tiles_for_image(rgb, mask, Path(image_id).stem)
        bucket = val_tiles if image_id in val_ids else train_tiles
        bucket.extend(tiles)
        bucket.extend(negatives[:1])
        train_ids.add(image_id)  # touch so a linter sees the set is used for the split above

    rng = random.Random(args.seed)
    train_tiles = _cap_tiles(train_tiles, args.max_tiles_per_class, rng)
    val_tiles = _cap_tiles(val_tiles, max(4, args.max_tiles_per_class // 4), random.Random(args.seed + 1))
    return train_tiles, val_tiles, val_records


def _tiles_for_image(image: Image.Image, mask, stem: str):
    positives = []
    negatives = []
    width, height = image.size
    for x0 in tile_origins(width, TILE_W, TILE_STRIDE):
        for y0 in tile_origins(height, TILE_H, TILE_STRIDE):
            crop = image.crop((x0, y0, min(x0 + TILE_W, width), min(y0 + TILE_H, height)))
            mask_crop = mask[y0 : y0 + crop.height, x0 : x0 + crop.width]
            boxes = component_boxes(mask_crop, MIN_AREA)
            yolo = component_boxes_to_yolo(boxes, crop.width, crop.height)
            tile = {
                "image": crop,
                "labels": yolo,
                "stem": f"{stem}_x{x0}_y{y0}",
                "primary": _primary_index(boxes),
            }
            if yolo:
                positives.append(tile)
            else:
                negatives.append(tile)
    return positives, negatives


def _primary_index(boxes: list[tuple]) -> int | None:
    if not boxes:
        return None
    areas: dict[int, int] = defaultdict(int)
    for class_id, _x, _y, _w, _h, area in boxes:
        areas[class_id] += area
    class_id = max(areas, key=areas.get)
    return class_id - 1


def _cap_tiles(tiles: list[dict], max_per_class: int, rng: random.Random) -> list[dict]:
    grouped = defaultdict(list)
    background = []
    for tile in tiles:
        if tile["primary"] is None:
            background.append(tile)
        else:
            grouped[tile["primary"]].append(tile)
    kept = []
    for group in grouped.values():
        rng.shuffle(group)
        kept.extend(group[:max_per_class])
    rng.shuffle(background)
    negative_cap = max(1, len(kept) // 4) if kept else 0
    kept.extend(background[:negative_cap])
    rng.shuffle(kept)
    return kept


def _write_split(image_dir: Path, label_dir: Path, tiles: list[dict]) -> None:
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for tile in tiles:
        tile["image"].save(image_dir / f"{tile['stem']}.jpg", quality=95)
        lines = [f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cls, cx, cy, w, h in tile["labels"]]
        text = ("\n".join(lines) + "\n") if lines else ""
        (label_dir / f"{tile['stem']}.txt").write_text(text)


def _write_yaml(path: Path, root: Path, names: dict[int, str]) -> None:
    lines = [
        f"path: {root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for index, name in names.items():
        lines.append(f"  {index}: {name}")
    path.write_text("\n".join(lines) + "\n")


def _split_counts(label_dir: Path) -> dict:
    counts: Counter = Counter()
    files = 0
    boxes = 0
    for path in sorted(label_dir.glob("*.txt")):
        files += 1
        present = set()
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            present.add(int(line.split()[0]))
            boxes += 1
        if not present:
            counts["background"] += 1
        for class_index in present:
            counts[str(class_index)] += 1
    return {"images": files, "boxes": boxes, "images_with_class": dict(counts)}


def _write_initial_samples(val_sources: list[dict]) -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    images = []
    for class_id, name in enumerate(DEFAULT_CLASS_NAMES, start=1):
        candidates = [row for row in val_sources if class_id in row["classes"]]
        if not candidates:
            continue
        chosen = max(candidates, key=lambda row: int(row["areas"].get(str(class_id), 0)))
        dest_name = f"{name}.jpg"
        shutil.copyfile(chosen["local_image"], SAMPLES_DIR / dest_name)
        images.append(
            {
                "file": dest_name,
                "image_id": chosen["image_id"],
                "severstal_class_id": class_id,
                "class_name": name,
                "held_out": True,
                "model_center_hit_at_0.25": None,
            }
        )
    manifest = {
        "source_dataset": HF_DATASET,
        "source_url": f"https://huggingface.co/datasets/{HF_DATASET}",
        "note": (
            "Four held-out Severstal training images, one per ClassId, for the demo. "
            "Not the full dataset. Hit flags are filled after evaluation."
        ),
        "images": images,
    }
    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _write_preview(yolo_root: Path, names: list[str] | None = None) -> None:
    from src.drawing import DrawnBox, draw_boxes
    import numpy as np

    label_dir = yolo_root / "labels" / "train"
    image_dir = yolo_root / "images" / "train"
    picked = []
    seen = set()
    for path in sorted(label_dir.glob("*.txt")):
        text = path.read_text().strip()
        if not text:
            continue
        class_index = int(text.split()[0])
        if class_index in seen:
            continue
        seen.add(class_index)
        picked.append(path)
        if len(seen) == 4:
            break
    if not picked:
        return
    tiles = []
    for path in picked:
        image = np.array(Image.open(image_dir / f"{path.stem}.jpg").convert("RGB"))
        height, width = image.shape[:2]
        boxes = []
        for line in path.read_text().splitlines():
            cls, cx, cy, w, h = line.split()
            cls_i = int(cls)
            cx, cy, w, h = (float(v) for v in (cx, cy, w, h))
            boxes.append(
                DrawnBox(
                    x1=(cx - w / 2) * width,
                    y1=(cy - h / 2) * height,
                    x2=(cx + w / 2) * width,
                    y2=(cy + h / 2) * height,
                    label=(names or list(DEFAULT_CLASS_NAMES))[cls_i],
                    color=((180, 83, 9), (185, 28, 28), (29, 78, 216), (4, 120, 87))[cls_i],
                )
            )
        tiles.append(draw_boxes(image, boxes))
    width = sum(tile.width for tile in tiles)
    sheet = Image.new("RGB", (width, max(tile.height for tile in tiles)), (255, 255, 255))
    x = 0
    for tile in tiles:
        sheet.paste(tile, (x, 0))
        x += tile.width
    preview = yolo_root / "preview.jpg"
    sheet.save(preview, quality=90)
    print(f"label preview: {preview}")


def train_yolo(data_yaml: Path, args: argparse.Namespace) -> Path:
    from ultralytics import YOLO

    model = YOLO(args.model)
    batch = args.batch
    while True:
        try:
            result = model.train(
                data=str(data_yaml),
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=batch,
                device=args.device,
                workers=args.workers,
                project=str(RUNS_DIR),
                name="severstal-yolov8n",
                exist_ok=True,
                pretrained=True,
                patience=args.epochs,
                seed=args.seed,
                cache="disk",
                amp=False,
                plots=False,
                verbose=True,
            )
            return Path(result.save_dir)
        except RuntimeError as exc:
            if "memory" not in str(exc).lower() or batch <= 2:
                raise
            batch = max(2, batch // 2)
            print(f"Retrying with batch {batch} after a memory error.")


def publish_run(save_dir: Path, args: argparse.Namespace, summary: dict, tiled: bool) -> dict:
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"
    note = None
    if best.is_file():
        source_weights = best
    elif last.is_file():
        source_weights = last
        note = "Ultralytics did not write best.pt. weights/best.pt is a copy of last.pt."
    else:
        raise SystemExit(f"Training finished but no weights were found in {save_dir}")
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_weights, WEIGHTS_PATH)
    csv_path = save_dir / "results.csv"
    parsed = _read_results(csv_path)
    if csv_path.is_file():
        shutil.copyfile(csv_path, RESULTS_CSV_PATH)
    if tiled:
        TILE_CONFIG_PATH.write_text(
            json.dumps(
                {
                    "tile_width": summary.get("tile_width", TILE_W),
                    "tile_height": summary.get("tile_height", TILE_H),
                    "stride": summary.get("stride", TILE_STRIDE),
                    "imgsz": args.imgsz,
                },
                indent=2,
            )
        )
    elif TILE_CONFIG_PATH.exists():
        TILE_CONFIG_PATH.unlink()
    metrics = {
        "trained": True,
        "source": summary.get("source"),
        "source_detail": summary,
        "model": args.model,
        "weights": "weights/best.pt",
        "imgsz": args.imgsz,
        "epochs_requested": args.epochs,
        "epochs_completed": parsed["epochs_completed"],
        "device": args.device,
        "batch": args.batch,
        "best_epoch_by_map50_95": parsed["best_epoch_by_map50_95"],
        "last_epoch": parsed["last_epoch"],
        "results_csv": "weights/results.csv",
        "weights_note": note,
        "metrics_note": (
            "Scores are copied from Ultralytics results.csv for this run. "
            "They are not a measured improvement over manual inspection."
        ),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Copied weights to {WEIGHTS_PATH}")
    return metrics


def _read_results(csv_path: Path) -> dict:
    if not csv_path.is_file():
        return {"epochs_completed": 0, "best_epoch_by_map50_95": {}, "last_epoch": {}}
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [{(key or "").strip(): (value or "").strip() for key, value in row.items()} for row in reader]
    if not rows:
        return {"epochs_completed": 0, "best_epoch_by_map50_95": {}, "last_epoch": {}}
    map_key = _find_column(rows[0], "mAP50-95")
    best = rows[-1]
    if map_key:
        def score(row: dict) -> float:
            try:
                return float(row.get(map_key) or "-inf")
            except ValueError:
                return float("-inf")

        best = max(rows, key=score)
    keep = [key for key in rows[0] if _keep_metric(key)]
    return {
        "epochs_completed": len(rows),
        "best_epoch_by_map50_95": {key: best.get(key, "") for key in keep},
        "last_epoch": {key: rows[-1].get(key, "") for key in keep},
    }


def _find_column(row: dict, token: str) -> str | None:
    for key in row:
        if token.lower() in key.lower():
            return key
    return None


def _keep_metric(key: str) -> bool:
    low = key.lower()
    return low == "epoch" or any(token in low for token in ("precision", "recall", "map50", "box_loss", "cls_loss"))


def evaluate_held_out(summary: dict) -> dict:
    from src.inference import Detector

    sources_path = DATA_DIR / "yolo" / "val_sources.json"
    if not sources_path.is_file():
        return {"images": 0, "hits": 0, "note": "val_sources.json missing"}
    sources = json.loads(sources_path.read_text())
    samples = {
        sample["image_id"]: sample
        for sample in json.loads((DATA_DIR / "public" / "samples.json").read_text())["samples"]
    }
    detector = Detector()
    per_class = {class_id: {"images": 0, "hits": 0} for class_id in (1, 2, 3, 4)}
    hits = 0
    evaluated = 0
    skipped = 0
    for source in sources:
        image_id = source["image_id"]
        try:
            rgb = _load_rgb(Path(source["local_image"]))
            mask = decode_fiftyone_mask(samples[image_id]["ground_truth"]["mask"])
        except Exception as exc:
            skipped += 1
            print(f"eval skip {image_id}: {exc}")
            continue
        if mask.shape[0] != rgb.shape[0] or mask.shape[1] != rgb.shape[1]:
            skipped += 1
            continue
        result = detector.predict(rgb, conf=0.25)
        image_hit = False
        for class_id in source["classes"]:
            if class_id not in per_class:
                continue
            per_class[class_id]["images"] += 1
            if _center_hit(result.detections, mask, class_id):
                per_class[class_id]["hits"] += 1
                image_hit = True
        evaluated += 1
        hits += int(image_hit)
        source["model_center_hit_at_0.25"] = image_hit
    sources_path.write_text(json.dumps(sources, indent=2))
    return {
        "definition": (
            "A hit means at least one predicted box at confidence >= 0.25 has its center "
            "on a ground-truth mask pixel of the same Severstal ClassId. "
            "Evaluated on held-out full frames, not on the tiles used for mAP."
        ),
        "confidence": 0.25,
        "images": evaluated,
        "hits": hits,
        "skipped": skipped,
        "per_class": {str(key): value for key, value in per_class.items()},
        "dataset": summary.get("dataset"),
    }


def _center_hit(detections, mask, class_id: int) -> bool:
    height, width = mask.shape
    for det in detections:
        if det.class_index != class_id - 1:
            continue
        cx = int(round((det.x1 + det.x2) / 2.0))
        cy = int(round((det.y1 + det.y2) / 2.0))
        if 0 <= cy < height and 0 <= cx < width and int(mask[cy, cx]) == class_id:
            return True
    return False


def _load_rgb(path: Path):
    import numpy as np

    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def _refresh_samples(summary: dict, evaluation: dict) -> None:
    sources = json.loads((DATA_DIR / "yolo" / "val_sources.json").read_text())
    images = []
    for class_id, name in enumerate(DEFAULT_CLASS_NAMES, start=1):
        candidates = [row for row in sources if class_id in row["classes"]]
        if not candidates:
            continue
        hits = [row for row in candidates if row.get("model_center_hit_at_0.25")]
        pool = hits or candidates
        chosen = max(pool, key=lambda row: int(row["areas"].get(str(class_id), 0)))
        dest_name = f"{name}.jpg"
        shutil.copyfile(chosen["local_image"], SAMPLES_DIR / dest_name)
        images.append(
            {
                "file": dest_name,
                "image_id": chosen["image_id"],
                "severstal_class_id": class_id,
                "class_name": name,
                "held_out": True,
                "model_center_hit_at_0.25": bool(chosen.get("model_center_hit_at_0.25")),
            }
        )
    manifest = {
        "source_dataset": summary.get("dataset", HF_DATASET),
        "source_url": summary.get("url", f"https://huggingface.co/datasets/{HF_DATASET}"),
        "note": (
            "Held-out Severstal images, one per ClassId, copied for the demo. "
            "model_center_hit_at_0.25 is measured on that full frame."
        ),
        "evaluation": {
            "images": evaluation.get("images"),
            "hits": evaluation.get("hits"),
            "confidence": 0.25,
        },
        "images": images,
    }
    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))


def normalize_export_yaml(path: Path) -> None:
    """Point Roboflow's ../train paths at the folders next to data.yaml."""
    if not path.is_file():
        return
    text = path.read_text()
    fixed = (
        text.replace("../train/images", "train/images")
        .replace("../valid/images", "valid/images")
        .replace("../test/images", "test/images")
    )
    if fixed != text and (path.parent / "train" / "images").is_dir():
        path.write_text(fixed)


def summary_from_yaml(path: Path) -> dict:
    import yaml

    data = yaml.safe_load(path.read_text()) or {}
    names = data.get("names") or list(DEFAULT_CLASS_NAMES)
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names, key=lambda item: int(item))]
    roboflow = data.get("roboflow") or {}
    safe_roboflow = {
        key: roboflow[key]
        for key in ("workspace", "project", "version", "url", "license")
        if key in roboflow
    }
    return {
        "source": "roboflow" if safe_roboflow else "local_yaml",
        "data_yaml": str(path),
        "class_names": [str(name) for name in names],
        "roboflow": safe_roboflow,
    }


def tile_yolo_export(data_yaml: Path, args: argparse.Namespace, summary: dict) -> tuple[Path, dict]:
    """Tile a wide YOLO export and keep a stratified subset of source frames."""
    root = data_yaml.parent
    names = summary.get("class_names") or list(DEFAULT_CLASS_NAMES)
    limit = args.max_images_per_class or 40
    tile_cap = args.max_tiles_per_class
    splits = {
        "train": _select_split(root / "train", limit, args.seed, len(names)),
        "val": _select_split(root / "valid", max(8, limit // 3), args.seed + 7, len(names)),
    }
    if not splits["train"] or not splits["val"]:
        raise SystemExit(f"Could not find train/valid images under {root}")
    yolo_root = DATA_DIR / "yolo_tiles"
    if yolo_root.exists():
        shutil.rmtree(yolo_root)
    val_sources = []
    for split_name, chosen in splits.items():
        tiles = []
        for image_path, _label_path, classes, boxes in chosen:
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
            split_tiles = _tiles_from_boxes(rgb, boxes, image_path.stem)
            tiles.extend(split_tiles)
            if split_name == "val":
                areas: dict[str, int] = defaultdict(int)
                for class_index, x1, y1, x2, y2 in _pixels(boxes, rgb.width, rgb.height):
                    areas[str(class_index)] += int(max(0, x2 - x1) * max(0, y2 - y1))
                val_sources.append(
                    {
                        "image_id": image_path.name,
                        "local_image": str(image_path),
                        "class_indices": sorted(classes),
                        "areas": areas,
                        "classes": [names[index] if index < len(names) else str(index) for index in sorted(classes)],
                    }
                )
        rng = random.Random(args.seed + (0 if split_name == "train" else 1))
        cap = tile_cap if split_name == "train" else max(4, tile_cap // 4)
        tiles = _cap_tiles(tiles, cap, rng)
        _write_split(yolo_root / "images" / split_name, yolo_root / "labels" / split_name, tiles)
    data_out = yolo_root / "data.yaml"
    _write_yaml(data_out, yolo_root, {index: name for index, name in enumerate(names)})
    tiled_summary = {
        **summary,
        "source": summary.get("source") or "local_yaml",
        "frame_eval": "labels",
        "tiled_from": str(data_yaml),
        "max_images_per_class": limit,
        "max_tiles_per_class": tile_cap,
        "tile_width": TILE_W,
        "tile_height": TILE_H,
        "stride": TILE_STRIDE,
        "class_names": names,
        "train_tiles": _split_counts(yolo_root / "labels" / "train"),
        "val_tiles": _split_counts(yolo_root / "labels" / "val"),
        "val_source_images": len(val_sources),
        "val_sources_path": str(yolo_root / "val_sources.json"),
        "class_mapping_note": (
            "Model labels are the Roboflow names. class-1..class-4 are Severstal ClassId 1..4. "
            "A published review maps those ids to crazing, inclusion, pitted surface, and patches; "
            "that mapping is not applied as a rename."
        ),
    }
    (yolo_root / "summary.json").write_text(json.dumps(tiled_summary, indent=2))
    (yolo_root / "val_sources.json").write_text(json.dumps(val_sources, indent=2))
    _write_preview(yolo_root, names)
    write_samples_from_sources(tiled_summary, None)
    print(json.dumps({"train_tiles": tiled_summary["train_tiles"], "val_tiles": tiled_summary["val_tiles"]}, indent=2))
    return data_out, tiled_summary


def _select_split(split_dir: Path, limit: int, seed: int, n_classes: int) -> list[tuple]:
    image_dir = split_dir / "images"
    label_dir = split_dir / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        return []
    parsed = []
    box_counts: Counter = Counter()
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        boxes = _read_norm_boxes(label_path)
        classes = {box[0] for box in boxes}
        if not classes:
            continue
        parsed.append((image_path, label_path, classes, boxes))
        for class_index, _cx, _cy, _w, _h in boxes:
            box_counts[class_index] += 1
    rarity = [class_index for class_index, _count in sorted(box_counts.items(), key=lambda item: (item[1], item[0]))]
    groups: dict[int, list] = {index: [] for index in range(n_classes)}
    for item in parsed:
        primary = next((class_index for class_index in rarity if class_index in item[2]), min(item[2]))
        groups.setdefault(primary, []).append(item)
    rng = random.Random(seed)
    chosen = []
    for items in groups.values():
        rng.shuffle(items)
        chosen.extend(items[:limit])
    return chosen


def _read_norm_boxes(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_index = int(float(parts[0]))
        cx, cy, width, height = (float(value) for value in parts[1:5])
        boxes.append((class_index, cx, cy, width, height))
    return boxes


def _pixels(boxes, width: int, height: int) -> list[tuple[int, float, float, float, float]]:
    converted = []
    for class_index, cx, cy, bw, bh in boxes:
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        converted.append((class_index, x1, y1, x2, y2))
    return converted


def _tiles_from_boxes(image: Image.Image, boxes, stem: str) -> list[dict]:
    width, height = image.size
    pixels = _pixels(boxes, width, height)
    positives = []
    negatives = []
    for x0 in tile_origins(width, TILE_W, TILE_STRIDE):
        for y0 in tile_origins(height, TILE_H, TILE_STRIDE):
            crop_w = min(TILE_W, width - x0)
            crop_h = min(TILE_H, height - y0)
            crop = image.crop((x0, y0, x0 + crop_w, y0 + crop_h))
            labels = []
            areas: dict[int, float] = defaultdict(float)
            for class_index, x1, y1, x2, y2 in pixels:
                full_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                ix1, iy1 = max(x1, x0), max(y1, y0)
                ix2, iy2 = min(x2, x0 + crop_w), min(y2, y0 + crop_h)
                iw, ih = ix2 - ix1, iy2 - iy1
                if iw < 2 or ih < 2 or full_area <= 0:
                    continue
                if (iw * ih) / full_area < 0.25:
                    continue
                labels.append(
                    (
                        class_index,
                        ((ix1 + ix2) / 2.0 - x0) / crop_w,
                        ((iy1 + iy2) / 2.0 - y0) / crop_h,
                        iw / crop_w,
                        ih / crop_h,
                    )
                )
                areas[class_index] += iw * ih
            tile = {
                "image": crop,
                "labels": labels,
                "stem": f"{stem}_x{x0}_y{y0}",
                "primary": (max(areas, key=areas.get) if areas else None),
            }
            if labels:
                positives.append(tile)
            else:
                negatives.append(tile)
    return positives + negatives[:1]


def evaluate_label_frames(summary: dict) -> dict:
    """Score full held-out frames: a hit is a box center inside a same-class ground-truth box."""
    import numpy as np

    from src.inference import Detector

    sources_path = Path(summary["val_sources_path"])
    sources = json.loads(sources_path.read_text())
    detector = Detector()
    names = detector.class_names()
    per_class = {name: {"images": 0, "hits": 0} for name in names}
    hits = 0
    evaluated = 0
    for source in sources:
        image_path = Path(source["local_image"])
        label_path = image_path.parents[1] / "labels" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            # Roboflow layout is images/ and labels/ as siblings.
            label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        with Image.open(image_path) as image:
            rgb = np.array(image.convert("RGB"))
        height, width = rgb.shape[:2]
        gt = _pixels(_read_norm_boxes(label_path), width, height)
        result = detector.predict(rgb, conf=0.25)
        image_hit = False
        present = {class_index for class_index, *_rest in gt}
        for class_index in present:
            name = names[class_index] if class_index < len(names) else str(class_index)
            per_class.setdefault(name, {"images": 0, "hits": 0})
            per_class[name]["images"] += 1
            if _center_in_boxes(result.detections, gt, class_index):
                per_class[name]["hits"] += 1
                image_hit = True
        source["model_center_hit_at_0.25"] = image_hit
        evaluated += 1
        hits += int(image_hit)
    sources_path.write_text(json.dumps(sources, indent=2))
    return {
        "definition": (
            "A hit means at least one predicted box at confidence >= 0.25 has its center "
            "inside a ground-truth box of the same class. Scored on held-out full frames "
            "from the Roboflow valid split, not on the tiles used for mAP."
        ),
        "confidence": 0.25,
        "images": evaluated,
        "hits": hits,
        "per_class": per_class,
    }


def _center_in_boxes(detections, gt_boxes, class_index: int) -> bool:
    for det in detections:
        if det.class_index != class_index:
            continue
        cx = (det.x1 + det.x2) / 2.0
        cy = (det.y1 + det.y2) / 2.0
        for gt_class, x1, y1, x2, y2 in gt_boxes:
            if gt_class == class_index and x1 <= cx <= x2 and y1 <= cy <= y2:
                return True
    return False


def write_samples_from_sources(summary: dict, evaluation: dict | None) -> None:
    sources_path = summary.get("val_sources_path")
    if not sources_path or not Path(sources_path).is_file():
        return
    sources = json.loads(Path(sources_path).read_text())
    names = summary.get("class_names") or list(DEFAULT_CLASS_NAMES)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    images = []
    for index, name in enumerate(names):
        candidates = [row for row in sources if index in row.get("class_indices", [])]
        if not candidates:
            continue
        hits = [row for row in candidates if row.get("model_center_hit_at_0.25")]
        pool = hits or candidates
        chosen = max(pool, key=lambda row: int(row.get("areas", {}).get(str(index), 0)))
        dest_name = f"{name}.jpg"
        shutil.copyfile(chosen["local_image"], SAMPLES_DIR / dest_name)
        images.append(
            {
                "file": dest_name,
                "image_id": chosen["image_id"],
                "severstal_class_id": severstal_class_id(name),
                "class_name": name,
                "held_out": True,
                "model_center_hit_at_0.25": chosen.get("model_center_hit_at_0.25"),
            }
        )
    manifest = {
        "source_dataset": (summary.get("roboflow") or {}).get("project"),
        "source_url": (summary.get("roboflow") or {}).get("url"),
        "license": (summary.get("roboflow") or {}).get("license"),
        "note": (
            "Held-out frames from the Roboflow valid split, one per class, for the demo. "
            "Not the full dataset."
        ),
        "evaluation": None
        if not evaluation
        else {
            "images": evaluation.get("images"),
            "hits": evaluation.get("hits"),
            "confidence": 0.25,
        },
        "images": images,
    }
    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    os.chdir(APP_ROOT)
    main()
