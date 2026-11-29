"""Inspection records, CSV export, and a printable HTML report."""

from __future__ import annotations

import csv
import html
import io
from datetime import datetime

from src.classes import display_name, severstal_class_id
from src.geometry import norm_to_xyxy


def now_stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def make_inspection(
    *,
    inspection_id: str,
    timestamp: str,
    source: str,
    image_name: str,
    width: int,
    height: int,
    label_source: str,
    model: str,
    inference_ms: float | None,
    confidence_threshold: float | None,
    boxes: list[dict],
    class_names: list[str],
) -> dict:
    defects = []
    for box in boxes:
        class_index = int(box["class_index"])
        if class_index < 0 or class_index >= len(class_names):
            continue
        name = class_names[class_index]
        x1, y1, x2, y2 = norm_to_xyxy(box["x"], box["y"], box["w"], box["h"], width, height)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        defects.append(
            {
                "class_index": class_index,
                "class_name": name,
                "severstal_class_id": severstal_class_id(name),
                "confidence": box.get("confidence"),
                "origin": box.get("origin") or label_source,
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
            }
        )
    return {
        "inspection_id": inspection_id,
        "timestamp": timestamp,
        "source": source,
        "image_name": image_name,
        "width": width,
        "height": height,
        "label_source": label_source,
        "model": model,
        "inference_ms": None if inference_ms is None else round(float(inference_ms), 1),
        "confidence_threshold": confidence_threshold,
        "defects": defects,
    }


def counts_by_class(inspections: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in inspections:
        for defect in record["defects"]:
            name = defect["class_name"]
            counts[name] = counts.get(name, 0) + 1
    return counts


def mean_confidence(inspections: list[dict]) -> float | None:
    values = [
        float(defect["confidence"])
        for record in inspections
        for defect in record["defects"]
        if defect.get("confidence") is not None
    ]
    if not values:
        return None
    return sum(values) / len(values)


def summarize(inspections: list[dict]) -> dict:
    counts = counts_by_class(inspections)
    defect_total = sum(counts.values())
    return {
        "inspections": len(inspections),
        "defects": defect_total,
        "classes_seen": len(counts),
        "counts": counts,
        "mean_confidence": mean_confidence(inspections),
    }


def _flat_rows(inspections: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for record in inspections:
        shared = {
            "inspection_id": record["inspection_id"],
            "timestamp": record["timestamp"],
            "source": record["source"],
            "image_name": record["image_name"],
            "image_width": record["width"],
            "image_height": record["height"],
            "label_source": record["label_source"],
            "model": record["model"],
            "inference_ms": "" if record["inference_ms"] is None else record["inference_ms"],
            "confidence_threshold": (
                "" if record["confidence_threshold"] is None else record["confidence_threshold"]
            ),
        }
        if not record["defects"]:
            rows.append(
                {
                    **shared,
                    "class_name": "",
                    "severstal_class_id": "",
                    "confidence": "",
                    "box_origin": "",
                    "x1": "",
                    "y1": "",
                    "x2": "",
                    "y2": "",
                }
            )
            continue
        for defect in record["defects"]:
            rows.append(
                {
                    **shared,
                    "class_name": defect["class_name"],
                    "severstal_class_id": (
                        "" if defect["severstal_class_id"] is None else defect["severstal_class_id"]
                    ),
                    "confidence": "" if defect["confidence"] is None else defect["confidence"],
                    "box_origin": defect.get("origin") or "",
                    "x1": defect["x1"],
                    "y1": defect["y1"],
                    "x2": defect["x2"],
                    "y2": defect["y2"],
                }
            )
    return rows


CSV_COLUMNS = [
    "inspection_id",
    "timestamp",
    "source",
    "image_name",
    "image_width",
    "image_height",
    "label_source",
    "model",
    "inference_ms",
    "confidence_threshold",
    "class_name",
    "severstal_class_id",
    "confidence",
    "box_origin",
    "x1",
    "y1",
    "x2",
    "y2",
]


def to_csv(inspections: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for row in _flat_rows(inspections):
        writer.writerow(row)
    return buffer.getvalue()


def _fmt_conf(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.2f}"


def to_html(inspections: list[dict], session_id: str, generated_at: str) -> str:
    summary = summarize(inspections)
    mean = summary["mean_confidence"]
    mean_text = "—" if mean is None else f"{mean:.2f}"
    count_rows = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(display_name(name)),
            html.escape(str(severstal_class_id(name) or "—")),
            count,
        )
        for name, count in sorted(summary["counts"].items())
    )
    if not count_rows:
        count_rows = "<tr><td colspan='3'>No defects logged.</td></tr>"

    sections = []
    for record in inspections:
        defect_rows = []
        for defect in record["defects"]:
            defect_rows.append(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}, {}, {}, {}</td></tr>".format(
                    html.escape(display_name(defect["class_name"])),
                    html.escape(str(defect["severstal_class_id"] or "—")),
                    html.escape(_fmt_conf(defect["confidence"])),
                    html.escape(str(defect.get("origin") or "")),
                    defect["x1"],
                    defect["y1"],
                    defect["x2"],
                    defect["y2"],
                )
            )
        body = (
            "".join(defect_rows)
            if defect_rows
            else "<tr><td colspan='5'>No defects on this frame.</td></tr>"
        )
        ms = "—" if record["inference_ms"] is None else f"{record['inference_ms']} ms"
        sections.append(
            f"""
            <section>
              <h2>{html.escape(record["inspection_id"])} · {html.escape(record["image_name"])}</h2>
              <p class="meta">{html.escape(record["timestamp"])}
                 · {html.escape(record["source"])}
                 · {html.escape(record["label_source"])}
                 · {record["width"]}×{record["height"]}
                 · inference {html.escape(ms)}
                 · model {html.escape(str(record["model"]))}</p>
              <table>
                <thead><tr><th>Class</th><th>Class id</th><th>Confidence</th><th>Origin</th><th>Box (x1, y1, x2, y2)</th></tr></thead>
                <tbody>{body}</tbody>
              </table>
            </section>
            """
        )
    if not sections:
        sections.append("<p>No inspections were logged in this session.</p>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Steel inspection report {html.escape(session_id)}</title>
  <style>
    body {{ font-family: "Segoe UI", Helvetica, Arial, sans-serif; color: #1c1917; margin: 2rem auto; max-width: 920px; line-height: 1.4; }}
    h1 {{ font-size: 1.5rem; margin-bottom: 0.2rem; }}
    h2 {{ font-size: 1.05rem; margin-bottom: 0.2rem; }}
    .meta, .note {{ color: #57534e; font-size: 0.92rem; }}
    .summary {{ display: flex; gap: 1.5rem; padding: 0.6rem 0 1rem; }}
    .summary div {{ min-width: 7rem; }}
    .summary strong {{ display: block; font-size: 1.3rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 0.4rem 0 1.2rem; font-size: 0.92rem; }}
    th, td {{ border-bottom: 1px solid #e7e5e4; text-align: left; padding: 0.35rem 0.45rem; vertical-align: top; }}
    th {{ color: #44403c; font-weight: 600; }}
    @media print {{ body {{ margin: 0.4in; }} }}
  </style>
</head>
<body>
  <h1>Steel surface inspection report</h1>
  <p class="meta">Session {html.escape(session_id)} · generated {html.escape(generated_at)}</p>
  <div class="summary">
    <div><strong>{summary["inspections"]}</strong>frames</div>
    <div><strong>{summary["defects"]}</strong>findings</div>
    <div><strong>{summary["classes_seen"]}</strong>classes</div>
    <div><strong>{html.escape(mean_text)}</strong>mean confidence</div>
  </div>
  <h2>Findings by class</h2>
  <table>
    <thead><tr><th>Class</th><th>Class id</th><th>Count</th></tr></thead>
    <tbody>{count_rows}</tbody>
  </table>
  {"".join(sections)}
  <p class="note">Rows are findings that passed the confidence threshold and class filter, or boxes a person corrected and logged. A low-confidence model box is not a finding. This is not a pass or fail for the steel, and it is not a certified quality record.</p>
</body>
</html>
"""
