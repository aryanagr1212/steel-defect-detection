"""Severstal class names.

The public labels are ClassId 1, 2, 3, and 4. Kaggle did not publish semantic
names. The Roboflow object-detection export used for this app names them
class-1, class-2, class-3, and class-4, so those are the model labels.

A published review maps the same ids, in order, to crazing, inclusion,
pitted surface, and patches. That mapping is documented in the UI. It is not
applied as a rename unless a checkpoint was trained with those words.
"""

from __future__ import annotations

import re

DEFAULT_CLASS_NAMES: tuple[str, ...] = (
    "class-1",
    "class-2",
    "class-3",
    "class-4",
)

# Literature names plus the numeric labels used by the Roboflow export.
SEVERSTAL_CLASS_IDS: dict[str, int] = {
    "crazing": 1,
    "inclusion": 2,
    "pitted_surface": 3,
    "pitted surface": 3,
    "patches": 4,
    "patch": 4,
}

_CLASS_ID = re.compile(r"(?:class\s+)?([1-4])")

ID_COLORS: dict[int, tuple[int, int, int]] = {
    1: (180, 83, 9),
    2: (185, 28, 28),
    3: (29, 78, 216),
    4: (4, 120, 87),
}

FALLBACK_COLORS: tuple[tuple[int, int, int], ...] = (
    (180, 83, 9),
    (185, 28, 28),
    (29, 78, 216),
    (4, 120, 87),
    (109, 40, 217),
    (14, 116, 144),
)


def _normalized_label(name: str) -> str:
    return " ".join(name.strip().lower().replace("_", " ").replace("-", " ").split())


def severstal_class_id(name: str) -> int | None:
    key = _normalized_label(name)
    if key in SEVERSTAL_CLASS_IDS:
        return SEVERSTAL_CLASS_IDS[key]
    match = _CLASS_ID.fullmatch(key)
    if match:
        return int(match.group(1))
    return None


def display_name(name: str) -> str:
    class_id = severstal_class_id(name)
    key = _normalized_label(name)
    if class_id and key in {f"class {class_id}", str(class_id)}:
        return f"Class {class_id}"
    return key


def color_for(name: str, index: int) -> tuple[int, int, int]:
    class_id = severstal_class_id(name)
    if class_id in ID_COLORS:
        return ID_COLORS[class_id]
    return FALLBACK_COLORS[index % len(FALLBACK_COLORS)]
