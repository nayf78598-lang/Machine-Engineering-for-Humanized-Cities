from __future__ import annotations

import csv
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "best.pt"
OUTPUT_ROOT = ROOT / "app_outputs"
CLASS_NAMES = ["barriers", "sidewalks", "pothole"]
APP_CSS = """
#output-gallery {
    max-width: 920px;
    margin: 0 auto;
}

#output-gallery img {
    object-fit: contain !important;
}
"""


model = YOLO(str(MODEL_PATH))


def _new_run_dir() -> Path:
    run_dir = OUTPUT_ROOT / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    (run_dir / "annotated_images").mkdir(parents=True, exist_ok=True)
    (run_dir / "uploaded_images").mkdir(parents=True, exist_ok=True)
    return run_dir


def _safe_name(path: str | Path, index: int) -> str:
    name = Path(path).name if path else f"image_{index}.jpg"
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)


def detect_images(files: list[str], conf: float, iou: float, imgsz: int) -> tuple[list[str], list[list[Any]], str, str | None]:
    if not files:
        return [], [], "Please upload one or more images.", None

    run_dir = _new_run_dir()
    rows: list[list[Any]] = []
    annotated_paths: list[str] = []

    for index, file_path in enumerate(files, start=1):
        safe_name = _safe_name(file_path, index)
        uploaded_path = run_dir / "uploaded_images" / safe_name
        shutil.copy2(file_path, uploaded_path)

        results = model.predict(
            source=str(uploaded_path),
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
        )
        result = results[0]
        plotted = result.plot()
        annotated = Image.fromarray(plotted[..., ::-1])
        annotated_path = run_dir / "annotated_images" / f"detected_{safe_name}"
        annotated.save(annotated_path)
        annotated_paths.append(str(annotated_path))

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            rows.append([safe_name, "No detection", "", "", "", "", "", ""])
            continue

        for det_id, box in enumerate(boxes, start=1):
            cls_id = int(box.cls[0].item())
            cls_name = result.names.get(cls_id, CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id))
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            rows.append([safe_name, det_id, cls_name, round(confidence, 4), x1, y1, x2, y2])

    csv_path = run_dir / "detections.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "detection_id", "class", "confidence", "x1", "y1", "x2", "y2"])
        writer.writerows(rows)

    summary = (
        f"Processed {len(files)} image(s). "
        f"Detections: {sum(1 for row in rows if row[1] != 'No detection')}. "
        f"Results folder: {run_dir}"
    )
    zip_base = OUTPUT_ROOT / run_dir.name
    zip_path = shutil.make_archive(str(zip_base), "zip", root_dir=run_dir)
    return annotated_paths, rows, summary, zip_path


with gr.Blocks(title="Saudi Road Visual Pollution Detection") as demo:
    gr.Markdown(
        """
        # Saudi Road Visual Pollution Detection
        Upload road images and run the trained YOLOv8m model to detect **barriers**, **sidewalks**, and **pothole** objects.
        """
    )
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(
                label="Upload one or more images",
                file_count="multiple",
                file_types=["image"],
                type="filepath",
            )
            conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
            iou = gr.Slider(0.10, 0.90, value=0.70, step=0.05, label="IoU threshold")
            imgsz = gr.Dropdown([640, 960, 1280], value=640, label="Inference image size")
            run_btn = gr.Button("Run Detection", variant="primary")
        with gr.Column(scale=2):
            gallery = gr.Gallery(
                label="Annotated detection outputs",
                columns=1,
                rows=1,
                height=430,
                object_fit="contain",
                fit_columns=False,
                elem_id="output-gallery",
            )
            status = gr.Textbox(label="Run summary", lines=2)
            download_zip = gr.File(label="Download detection results ZIP")
    detections = gr.Dataframe(
        headers=["image", "detection_id", "class", "confidence", "x1", "y1", "x2", "y2"],
        label="Detection table",
        wrap=True,
    )

    run_btn.click(
        fn=detect_images,
        inputs=[files, conf, iou, imgsz],
        outputs=[gallery, detections, status, download_zip],
    )


if __name__ == "__main__":
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    demo.launch(css=APP_CSS)
