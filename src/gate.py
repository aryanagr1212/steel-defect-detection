"""Confidence and class gate for model boxes.

Open this file with src/inference.py. Inference returns every box at or above
a low floor. This gate decides which of those boxes are findings.

A finding must be at or above the confidence threshold and in a selected class.
Anything below the threshold stays low-confidence and is not a finding.
A box in a class that was filtered out is hidden. None of this is a pass or
fail for the steel.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GateResult:
    findings: list[dict]
    low_confidence: list[dict]
    hidden_by_class: list[dict]
    threshold: float


def apply_gate(
    boxes: list[dict],
    threshold: float,
    allowed_classes: set[int],
) -> GateResult:
    """Split raw boxes. Manual boxes have no confidence and can be findings."""
    findings: list[dict] = []
    low_confidence: list[dict] = []
    hidden_by_class: list[dict] = []
    for box in boxes:
        class_index = int(box["class_index"])
        if class_index not in allowed_classes:
            hidden_by_class.append(box)
            continue
        confidence = box.get("confidence")
        if confidence is None or float(confidence) >= threshold:
            findings.append(box)
        else:
            low_confidence.append(box)
    return GateResult(
        findings=findings,
        low_confidence=low_confidence,
        hidden_by_class=hidden_by_class,
        threshold=float(threshold),
    )
