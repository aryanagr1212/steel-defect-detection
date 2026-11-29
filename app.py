"""Steel surface defect detection: inspect, annotate, and report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotations import save_annotation
from src.classes import DEFAULT_CLASS_NAMES, color_for, display_name, severstal_class_id
from src.drawing import DrawnBox, draw_boxes
from src.gate import apply_gate
from src.geometry import norm_to_xyxy
from src.inference import CONF_FLOOR, Detector, model_not_ready_message
from src.paths import ANNOTATIONS_DIR, APP_ROOT, REPORTS_DIR, SAMPLES_DIR
from src.report import make_inspection, now_stamp, summarize, to_csv, to_html

st.set_page_config(
    page_title="Steel Surface Defect Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_detector() -> Detector:
    return Detector()


def init_state() -> None:
    ss = st.session_state
    if "session_id" not in ss:
        stamp = now_stamp().replace(":", "").replace("-", "").replace("+", "_")
        ss.session_id = f"session_{stamp}"
        ss.inspections = []
        ss.image_rgb = None
        ss.image_name = None
        ss.image_source = None
        ss.raw_boxes = []
        ss.edit_boxes = []
        ss.inference_ms = None
        ss.tiled = False
        ss.inference_error = None
        ss.next_inspection = 1


def class_names() -> list[str]:
    detector = get_detector()
    if not detector.available:
        return list(DEFAULT_CLASS_NAMES)
    try:
        return detector.class_names()
    except Exception as exc:
        st.session_state.model_load_error = str(exc)
        return list(DEFAULT_CLASS_NAMES)


def apply_image(rgb: np.ndarray, name: str, source: str) -> None:
    ss = st.session_state
    if source == "camera":
        name = f"frame_{now_stamp().replace(':', '').replace('-', '').replace('+', '_')}.jpg"
    ss.image_rgb = rgb
    ss.image_name = name
    ss.image_source = source
    ss.inference_error = None
    ss.inference_ms = None
    ss.tiled = False
    detector = get_detector()
    if not detector.available:
        ss.raw_boxes = []
        ss.edit_boxes = []
        return
    try:
        result = detector.predict(rgb, conf=CONF_FLOOR)
    except Exception as exc:
        ss.raw_boxes = []
        ss.edit_boxes = []
        ss.inference_error = str(exc)
        return
    ss.raw_boxes = result.edit_boxes()
    ss.inference_ms = result.elapsed_ms
    ss.tiled = result.tiled
    ss.edit_boxes = [_clone(box) for box in _gate().findings]


def _allowed_classes(names: list[str]) -> set[int]:
    selected = st.session_state.get("class_filter")
    if selected is None:
        return set(range(len(names)))
    return {int(index) for index in selected}


def _gate(boxes: list[dict] | None = None):
    source = st.session_state.raw_boxes if boxes is None else boxes
    names = class_names()
    return apply_gate(
        source,
        float(st.session_state.get("conf", 0.25)),
        _allowed_classes(names),
    )


def _clone(box: dict) -> dict:
    copied = dict(box)
    copied["id"] = f"{box['id']}-e"
    return copied


def _overlays(boxes: list[dict], width: int, height: int, names: list[str]) -> list[DrawnBox]:
    overlays = []
    for box in boxes:
        class_index = int(box["class_index"])
        if class_index < 0 or class_index >= len(names):
            continue
        name = names[class_index]
        x1, y1, x2, y2 = norm_to_xyxy(box["x"], box["y"], box["w"], box["h"], width, height)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        confidence = box.get("confidence")
        class_id = severstal_class_id(name)
        short = str(class_id) if class_id else display_name(name)
        if confidence is None:
            label = short
        else:
            label = f"{short} {float(confidence):.2f}"
        overlays.append(
            DrawnBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                label=label,
                color=color_for(name, class_index),
            )
        )
    return overlays


def _log(label_source: str, boxes: list[dict]) -> None:
    ss = st.session_state
    if ss.image_rgb is None:
        return
    height, width = ss.image_rgb.shape[:2]
    detector = get_detector()
    model = "weights/best.pt" if detector.available else "none"
    inspection_id = f"insp-{ss.next_inspection:03d}"
    ss.next_inspection += 1
    record = make_inspection(
        inspection_id=inspection_id,
        timestamp=now_stamp(),
        source=ss.image_source or "upload",
        image_name=ss.image_name or "image",
        width=width,
        height=height,
        label_source=label_source,
        model=model,
        inference_ms=ss.inference_ms,
        confidence_threshold=float(ss.get("conf", 0.25)),
        boxes=boxes,
        class_names=class_names(),
    )
    ss.inspections.append(record)
    st.toast(f"Logged {inspection_id} ({len(record['defects'])} defects)")


def _review() -> None:
    st.session_state.edit_boxes = [_clone(box) for box in _gate().findings]
    st.session_state.box_select = 0
    st.session_state.page_radio = "Annotate"


def _add_box() -> None:
    names = class_names()
    box = {
        "id": now_stamp().replace(":", "")[-8:],
        "class_index": 0 if names else 0,
        "x": 0.5,
        "y": 0.5,
        "w": 0.18,
        "h": 0.35,
        "confidence": None,
        "origin": "manual",
    }
    st.session_state.edit_boxes.append(box)
    st.session_state.box_select = len(st.session_state.edit_boxes) - 1


def _delete_box() -> None:
    boxes = st.session_state.edit_boxes
    index = int(st.session_state.get("box_select", 0))
    if 0 <= index < len(boxes):
        boxes.pop(index)
    st.session_state.box_select = min(index, max(len(boxes) - 1, 0))


def _reset_boxes() -> None:
    st.session_state.edit_boxes = [_clone(box) for box in _gate().findings]
    st.session_state.box_select = 0


def render_sidebar() -> str:
    detector = get_detector()
    st.sidebar.header("Pipeline")
    page = st.sidebar.radio(
        "Stage",
        ["Inspect", "Annotate", "Report"],
        key="page_radio",
        label_visibility="collapsed",
    )
    if detector.available:
        st.sidebar.success("Model ready")
    else:
        st.sidebar.warning("Model not trained yet")
    try:
        names = class_names()
        load_error = None
    except Exception as exc:
        names = list(DEFAULT_CLASS_NAMES)
        load_error = str(exc)
    if load_error:
        st.sidebar.error(load_error)
    st.sidebar.slider(
        "Finding threshold",
        min_value=CONF_FLOOR,
        max_value=0.95,
        value=0.25,
        step=0.05,
        key="conf",
        help="Boxes under this score stay low-confidence. They are not findings and are not added to the report.",
    )
    st.sidebar.multiselect(
        "Classes counted as findings",
        options=list(range(len(names))),
        default=list(range(len(names))),
        format_func=lambda index: display_name(names[index]),
        key="class_filter",
        help="A class you remove here is hidden. It is not a finding.",
    )
    if detector.metrics and detector.metrics.get("trained"):
        best = detector.metrics.get("best_epoch_by_map50_95") or {}
        st.sidebar.caption(f"Val mAP50 {_metric(best, 'mAP50')}")
        st.sidebar.caption(f"Val mAP50-95 {_metric(best, 'mAP50-95')}")
        hit = detector.metrics.get("held_out_center_hit") or {}
        if hit.get("images"):
            st.sidebar.caption(
                "Held-out frames with a same-class hit: "
                f"{hit.get('hits', 0)}/{hit.get('images')} at confidence 0.25"
            )
        st.sidebar.caption(
            "These scores are from this training run only. They are not a measured gain over manual inspection."
        )
    st.sidebar.markdown("**Classes**")
    for index, name in enumerate(names):
        color = color_for(name, index)
        hex_color = "#{:02x}{:02x}{:02x}".format(*color)
        class_id = severstal_class_id(name)
        label = display_name(name)
        if class_id and not label.lower().startswith("class"):
            label = f"{label} · class {class_id}"
        st.sidebar.markdown(
            f"<span style='color:{hex_color}'>■</span> {label}",
            unsafe_allow_html=True,
        )
    with st.sidebar.expander("About these classes"):
        st.markdown(
            "Severstal's public labels are ClassId 1, 2, 3, and 4. "
            "Kaggle did not publish semantic names. The Roboflow export used "
            "here keeps those ids as class-1, class-2, class-3, and class-4. "
            "A published review maps them, in that order, to crazing, inclusion, "
            "pitted surface, and patches. This app does not rename the model "
            "output to those words."
        )
    st.sidebar.caption(f"Session {st.session_state.session_id}")
    return page


def _metric(row: dict, token: str) -> str:
    for key, value in row.items():
        if token in key and (token != "mAP50" or "95" not in key):
            try:
                return f"{float(value):.3f}"
            except (TypeError, ValueError):
                return str(value)
    return "n/a"


def page_inspect() -> None:
    detector = get_detector()
    if not detector.available:
        st.warning("Model not trained yet. Upload still works, and you can mark defects by hand.")
        with st.expander("How to train"):
            st.code(model_not_ready_message(), language="text")

    upload_tab, camera_tab, sample_tab = st.tabs(["Upload image", "Camera frame", "Sample images"])
    with upload_tab:
        uploaded = st.file_uploader(
            "Steel surface image",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            accept_multiple_files=False,
        )
        if uploaded is not None:
            payload = uploaded.getvalue()
            token = ("upload", uploaded.name, len(payload))
            if st.session_state.get("upload_token") != token:
                st.session_state.upload_token = token
                apply_image(np.array(Image.open(uploaded).convert("RGB")), uploaded.name, "upload")
    with camera_tab:
        st.caption(
            "Captures one webcam frame in the browser, then runs the same inference as an upload. "
            "This is not a continuous video stream."
        )
        camera = st.camera_input("Capture a frame")
        if camera is not None:
            payload = camera.getvalue()
            token = ("camera", hash(payload))
            if st.session_state.get("camera_token") != token:
                st.session_state.camera_token = token
                apply_image(np.array(Image.open(camera).convert("RGB")), camera.name, "camera")
    with sample_tab:
        _sample_gallery()

    if st.session_state.inference_error:
        st.error(st.session_state.inference_error)
    _show_predictions()


def _sample_gallery() -> None:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.is_file():
        st.info("No sample images in this copy. Upload a steel surface photo, or train with --public-subset to fetch four held-out examples.")
        return
    manifest = json.loads(manifest_path.read_text())
    items = manifest.get("images") or []
    if not items:
        st.info("The sample manifest is empty.")
        return
    columns = st.columns(len(items))
    for column, item in zip(columns, items):
        file_name = item["file"]
        path = SAMPLES_DIR / file_name
        with column:
            label = display_name(item.get("class_name") or file_name)
            st.image(str(path), caption=label, width="stretch")
            if st.button("Inspect", key=f"sample_{file_name}"):
                apply_image(np.array(Image.open(path).convert("RGB")), file_name, "sample")
                st.rerun()


def _box_table(boxes: list[dict], names: list[str]) -> list[dict]:
    rows = []
    for box in boxes:
        class_index = int(box["class_index"])
        if class_index < 0 or class_index >= len(names):
            continue
        name = names[class_index]
        confidence = box.get("confidence")
        rows.append(
            {
                "Class": display_name(name),
                "Class id": severstal_class_id(name) or "—",
                "Confidence": "—" if confidence is None else f"{float(confidence):.2f}",
            }
        )
    return rows


def _show_predictions() -> None:
    rgb = st.session_state.image_rgb
    if rgb is None:
        st.info("Load an image to run inspection.")
        return
    height, width = rgb.shape[:2]
    names = class_names()
    gated = _gate()
    findings = gated.findings
    annotated = draw_boxes(rgb, _overlays(findings, width, height, names))
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.image(annotated, width="stretch")
        mode = "tiled" if st.session_state.tiled else "full frame"
        timing = "model not loaded"
        if st.session_state.inference_ms is not None:
            timing = f"{st.session_state.inference_ms:.0f} ms · {mode}"
        elif not get_detector().available:
            timing = "no weights · boxes will be empty"
        st.caption(
            f"{st.session_state.image_name} · {width}×{height} · "
            f"{st.session_state.image_source} · {timing}"
        )
        st.caption(
            f"Findings are boxes at or above {gated.threshold:.2f} in the selected classes. "
            "The image shows only those. This is not a pass or fail."
        )
    with right:
        noun = "finding" if len(findings) == 1 else "findings"
        st.subheader(f"{len(findings)} {noun}")
        if findings:
            st.dataframe(_box_table(findings, names), hide_index=True, width="stretch")
        elif gated.low_confidence:
            st.warning(
                f"Low confidence. {len(gated.low_confidence)} box"
                f"{'' if len(gated.low_confidence) == 1 else 'es'} "
                f"under {gated.threshold:.2f}. Not counted as findings."
            )
        elif gated.hidden_by_class:
            st.info("No findings. Every model box is in a class that is filtered out.")
        else:
            st.info("No model boxes for the selected classes at this threshold.")
        if gated.low_confidence and findings:
            st.warning(
                f"Low confidence: {len(gated.low_confidence)} more box"
                f"{'' if len(gated.low_confidence) == 1 else 'es'} "
                f"under {gated.threshold:.2f}. Not counted as findings."
            )
        if gated.low_confidence:
            with st.expander("Low-confidence boxes"):
                st.dataframe(_box_table(gated.low_confidence, names), hide_index=True, width="stretch")
                st.caption("These stay out of the report unless you correct them on Annotate and log that correction.")
        if gated.hidden_by_class:
            st.caption(f"{len(gated.hidden_by_class)} hidden by the class filter.")
        st.button("Review findings in Annotate", on_click=_review, type="primary")
        if st.button("Add findings to report"):
            _log("model", findings)


def page_annotate() -> None:
    if st.session_state.image_rgb is None:
        st.info("Load an image on Inspect, or upload one here.")
    uploaded = st.file_uploader(
        "Upload to annotate",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        key="annotate_upload",
    )
    if uploaded is not None:
        payload = uploaded.getvalue()
        token = ("annotate", uploaded.name, len(payload))
        if st.session_state.get("annotate_token") != token:
            st.session_state.annotate_token = token
            apply_image(np.array(Image.open(uploaded).convert("RGB")), uploaded.name, "upload")

    rgb = st.session_state.image_rgb
    if rgb is None:
        return
    height, width = rgb.shape[:2]
    names = class_names()
    boxes = st.session_state.edit_boxes
    annotated = draw_boxes(rgb, _overlays(boxes, width, height, names))
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.image(annotated, width="stretch")
        st.caption("Sliders move and resize the selected box. Values are the YOLO center format, normalized to the image.")
    with right:
        if not boxes:
            st.caption("No boxes yet.")
        else:
            labels = []
            for index, box in enumerate(boxes):
                class_index = int(box["class_index"])
                name = display_name(names[class_index]) if 0 <= class_index < len(names) else "class"
                labels.append(f"{index + 1}. {name}")
            choice = st.selectbox("Box", list(range(len(boxes))), format_func=lambda i: labels[i], key="box_select")
            box = boxes[int(choice)]
            current = min(max(int(box["class_index"]), 0), len(names) - 1)
            box["class_index"] = st.selectbox(
                "Class",
                list(range(len(names))),
                index=current,
                format_func=lambda i: display_name(names[i]),
                key=f"cls_{box['id']}",
            )
            box["x"] = st.slider("Horizontal center", 0.0, 1.0, float(box["x"]), 0.005, key=f"x_{box['id']}")
            box["y"] = st.slider("Vertical center", 0.0, 1.0, float(box["y"]), 0.005, key=f"y_{box['id']}")
            box["w"] = st.slider("Width", 0.02, 1.0, float(min(max(box["w"], 0.02), 1.0)), 0.005, key=f"w_{box['id']}")
            box["h"] = st.slider("Height", 0.02, 1.0, float(min(max(box["h"], 0.02), 1.0)), 0.005, key=f"h_{box['id']}")
            if box.get("origin") == "model" and _box_moved(box):
                box["origin"] = "corrected"
            x1, y1, x2, y2 = norm_to_xyxy(box["x"], box["y"], box["w"], box["h"], width, height)
            if x2 > x1 and y2 > y1:
                cx = ((x1 + x2) / 2.0) / width
                cy = ((y1 + y2) / 2.0) / height
                st.code(
                    f"{int(box['class_index'])} {cx:.6f} {cy:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}",
                    language="text",
                )
            confidence = box.get("confidence")
            if confidence is None:
                st.caption("Manual box")
            else:
                st.caption(f"Model confidence {float(confidence):.2f}")
            st.button("Delete this box", on_click=_delete_box)
        st.button("Add box", on_click=_add_box, type="primary")
        st.button("Reset to current predictions", on_click=_reset_boxes)
        save_yolo = st.checkbox("YOLO labels", value=True)
        save_coco = st.checkbox("COCO JSON", value=True)
        if st.button("Save annotations and image"):
            if not save_yolo and not save_coco:
                st.warning("Choose YOLO, COCO, or both.")
            else:
                _save_current(names, save_yolo, save_coco)
        if st.button("Add corrected boxes to report"):
            _log("corrected", boxes)


def _box_moved(box: dict) -> bool:
    """True when the editor has shifted a model box enough to call it a correction."""
    return False if box.get("origin") != "model" else abs(float(box["x"]) - float(box.get("_ox", box["x"]))) > 0


def _save_current(names: list[str], save_yolo: bool, save_coco: bool) -> None:
    ss = st.session_state
    rgb = ss.image_rgb
    image = Image.fromarray(rgb)
    stem = Path(ss.image_name or "image").stem
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)[:48] or "image"
    stamp = now_stamp().replace(":", "").replace("-", "").replace("+", "")
    folder = ANNOTATIONS_DIR / f"{stamp}_{safe}"
    written = save_annotation(folder, image, ss.edit_boxes, names, ss.image_name or "image")
    if not save_yolo:
        Path(written["yolo"]).unlink(missing_ok=True)
        Path(written["classes"]).unlink(missing_ok=True)
    if not save_coco:
        Path(written["coco"]).unlink(missing_ok=True)
    kept = [Path(path).relative_to(APP_ROOT).as_posix() for key, path in written.items() if key != "folder" and Path(path).exists()]
    st.success("Saved " + ", ".join(kept))


def page_report() -> None:
    inspections = st.session_state.inspections
    summary = summarize(inspections)
    mean = summary["mean_confidence"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames", summary["inspections"])
    c2.metric("Findings", summary["defects"])
    c3.metric("Classes", summary["classes_seen"])
    c4.metric("Mean confidence", "—" if mean is None else f"{mean:.2f}")

    if summary["counts"]:
        import pandas as pd

        frame = pd.DataFrame(
            {
                "class": [display_name(name) for name in summary["counts"]],
                "defects": list(summary["counts"].values()),
            }
        ).set_index("class")
        st.bar_chart(frame, width="stretch")
    else:
        st.caption("Log a frame from Inspect or Annotate to fill the chart.")

    for record in inspections:
        title = (
            f"{record['inspection_id']} · {record['image_name']} · "
            f"{len(record['defects'])} defects · {record['label_source']}"
        )
        with st.expander(title):
            if not record["defects"]:
                st.caption(f"{record['timestamp']} · no defects logged")
            else:
                st.dataframe(
                    [
                        {
                            "Class": display_name(defect["class_name"]),
                            "Class id": defect["severstal_class_id"] or "—",
                            "Confidence": (
                                "—" if defect["confidence"] is None else f"{float(defect['confidence']):.2f}"
                            ),
                            "Box": f"{defect['x1']}, {defect['y1']}, {defect['x2']}, {defect['y2']}",
                        }
                        for defect in record["defects"]
                    ],
                    hide_index=True,
                    width="stretch",
                )

    csv_text = to_csv(inspections)
    html_text = to_html(inspections, st.session_state.session_id, now_stamp())
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download CSV",
            data=csv_text,
            file_name=f"{st.session_state.session_id}.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Download HTML report",
            data=html_text,
            file_name=f"{st.session_state.session_id}.html",
            mime="text/html",
            width="stretch",
        )
    if st.button("Save CSV and HTML into reports/"):
        folder = REPORTS_DIR / st.session_state.session_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "inspections.csv").write_text(csv_text)
        (folder / "report.html").write_text(html_text)
        st.success(f"Wrote {folder.relative_to(APP_ROOT).as_posix()}/inspections.csv and report.html")
    with st.expander("Preview HTML report"):
        st.iframe(html_text, height=640)
    st.caption("The HTML report opens in a browser and prints cleanly to PDF. Counts are whatever this session logged.")
    if st.checkbox("Allow clearing the session log"):
        if st.button("Clear logged inspections"):
            st.session_state.inspections = []
            st.rerun()


def _inject_css() -> None:
    st.markdown(
        """
        <style>
          .block-container { padding-top: 1.4rem; max-width: 1180px; }
          div[data-testid="stSidebar"] { border-right: 1px solid #e7e5e4; }
          div[data-testid="stMetric"] { background: #ffffff; border: 1px solid #e7e5e4; padding: 0.6rem 0.8rem; border-radius: 8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    init_state()
    _inject_css()
    page = render_sidebar()
    st.title("Steel Surface Defect Detection")
    st.caption("Inspect a frame, correct the boxes, and export an inspection report.")
    if page == "Inspect":
        page_inspect()
    elif page == "Annotate":
        page_annotate()
    else:
        page_report()


main()
