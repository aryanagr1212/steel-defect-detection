"""Draw class-colored boxes and labels on an RGB image."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    Path("/Library/Fonts/Arial.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
)


@dataclass
class DrawnBox:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    color: tuple[int, int, int]


@lru_cache(maxsize=8)
def _font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _text_fill(color: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    return (20, 20, 20) if luminance > 170 else (255, 255, 255)


def draw_boxes(rgb: np.ndarray, boxes: list[DrawnBox]) -> Image.Image:
    image = Image.fromarray(rgb).convert("RGB")
    if not boxes:
        return image
    draw = ImageDraw.Draw(image)
    font_size = max(18, min(28, image.width // 50))
    font = _font(font_size)
    stroke = max(2, image.width // 400)
    chips: list[tuple[DrawnBox, int, int, int, int]] = []
    for box in boxes:
        draw.rectangle([box.x1, box.y1, box.x2, box.y2], outline=box.color, width=stroke)
        if not box.label:
            continue
        left, top, right, bottom = draw.textbbox((0, 0), box.label, font=font)
        chips.append((box, right - left, bottom - top, left, top))
    # One left-to-right row, then another if needed. Wide strips are short on
    # screen, so labels cannot sit on the boxes without covering each other.
    cursor_x = 4
    cursor_y = 4
    row_height = 0
    pad = 4
    gap = 6
    for box, text_w, text_h, text_left, text_top in sorted(chips, key=lambda item: item[0].x1):
        chip_w = text_w + 2 * pad
        chip_h = text_h + 2 * pad
        if cursor_x + chip_w > image.width - 4 and cursor_x > 4:
            cursor_x = 4
            cursor_y += row_height + gap
            row_height = 0
        draw.rectangle(
            [cursor_x, cursor_y, cursor_x + chip_w, cursor_y + chip_h],
            fill=box.color,
        )
        draw.text(
            (cursor_x + pad - text_left, cursor_y + pad - text_top),
            box.label,
            fill=_text_fill(box.color),
            font=font,
        )
        cursor_x += chip_w + gap
        row_height = max(row_height, chip_h)
    return image
