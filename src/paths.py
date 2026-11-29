"""Paths used by the app and the training script."""

from __future__ import annotations

from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = APP_ROOT / "weights"
WEIGHTS_PATH = WEIGHTS_DIR / "best.pt"
TILE_CONFIG_PATH = WEIGHTS_DIR / "tile_config.json"
METRICS_PATH = WEIGHTS_DIR / "metrics.json"
RESULTS_CSV_PATH = WEIGHTS_DIR / "results.csv"
SAMPLES_DIR = APP_ROOT / "samples"
ANNOTATIONS_DIR = APP_ROOT / "annotations"
REPORTS_DIR = APP_ROOT / "reports"
DATA_DIR = APP_ROOT / "data"
RUNS_DIR = APP_ROOT / "runs"
