# Steel surface defect detection

A Streamlit app for inspecting steel strip images with Ultralytics YOLO. It covers the three stages in the project description: real-time inference, annotation, and an inspection report.

This repository does not claim a measured gain in inspection accuracy or a measured reduction in manual quality-control effort. Those outcomes were not measured here. The validation numbers below are only the scores from the training run that produced `weights/best.pt`.

## Class names

Severstal's public labels are ClassId 1, 2, 3, and 4. The Kaggle competition did not publish semantic names.

The weights in this project, when present, were trained on the public Roboflow Universe object-detection export:

- Workspace: `defectdetections`
- Project: `severstal-steel-defect-detection-fwvje`
- Version: 1
- URL: https://universe.roboflow.com/defectdetections/severstal-steel-defect-detection-fwvje/dataset/1
- License: CC BY 4.0
- Labels in the export: `class-1`, `class-2`, `class-3`, `class-4`

The app shows those as Class 1–4. A published review maps the same ids, in order, to crazing, inclusion, pitted surface, and patches. That mapping is a note in the sidebar. The model is not renamed to those words, because this Roboflow export does not use them.

| YOLO index | Export label | Severstal ClassId | Literature name (not used as the model label) |
| --- | --- | --- | --- |
| 0 | class-1 | 1 | crazing |
| 1 | class-2 | 2 | inclusion |
| 2 | class-3 | 3 | pitted surface |
| 3 | class-4 | 4 | patches |

## Setup

Python 3.10+ is required. This copy was run with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On a CPU-only machine you can install a smaller PyTorch wheel first. Ultralytics will reuse it:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The demo run used `torch 2.15.0+cpu`, `ultralytics 8.4.220`, and `streamlit 1.67.0`.

## Train

The training script reads `ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE`, and `ROBOFLOW_PROJECT` from the environment. `ROBOFLOW_VERSION` is optional and defaults to 1. Put the key in your environment. Do not commit it, and do not paste it into a file in this project.

```bash
export ROBOFLOW_API_KEY=your_key
export ROBOFLOW_WORKSPACE=defectdetections
export ROBOFLOW_PROJECT=severstal-steel-defect-detection-fwvje
export ROBOFLOW_VERSION=1
python train.py --tile-strips --max-images-per-class 40 --max-tiles-per-class 70 --epochs 16 --imgsz 416
```

`--tile-strips` cuts the 1600×256 frames into 416×256 windows before training. Inference uses the same windows when `weights/tile_config.json` is present. `--max-images-per-class` keeps a stratified subset so a CPU run stays small. Omit both flags to train on the full downloaded export:

```bash
python train.py --epochs 16 --imgsz 640
```

Without a key, the script prints the same instructions and exits. A public Hugging Face mirror is available if you cannot use Roboflow:

```bash
python train.py --public-subset --epochs 10 --max-images-per-class 40
```

After training, the script copies `weights/best.pt`, `weights/results.csv`, and `weights/metrics.json`. Restart the app so it picks up the new weights.

## Run

```bash
streamlit run app.py
```

If `weights/best.pt` is missing, Inspect shows **Model not trained yet**. Upload, manual boxes, and the report still work.

## Pipeline

**Inspect.** Upload an image, capture one webcam frame, or open a sample strip. The app draws boxes with the class name and confidence. Camera input is a single browser frame, not a continuous video stream. Severstal frames are wide, so a tiled model runs the same window across the strip and merges overlapping boxes.

**Annotate.** Pick a box and move or resize it with the center, width, and height sliders (YOLO normalized coordinates). Change the class, add a box, or delete one. Save writes the image plus YOLO labels (`labels.txt`, `classes.txt`) and/or COCO JSON (`annotations.coco.json`) under `annotations/`.

**Report.** Each logged frame stores an id, timestamp, defect counts, confidences, and boxes. The page shows a short summary and a class chart. Download a CSV or an HTML report. The HTML file opens in a browser and prints to PDF.

## Confidence gate

`src/inference.py` returns model boxes. `src/gate.py` decides which of them are findings. A finding is at or above the sidebar threshold and in a selected class. Boxes under the threshold are shown as low-confidence and are not added to the report. Removing a class hides it. None of this is a pass or fail for the steel.

## Interview demo (about three minutes)

1. Open the app. The problem is manual steel-surface inspection, which is slow and inconsistent. The person in the demo is a quality inspector on a line. This is a demo, not a claimed user base.
2. Upload a strip, or use **Sample images** if the file dialog is slow. Both paths use the same gate. Point at the findings, not at every raw box.
3. Raise **Finding threshold** above the scores on screen. The same boxes move to the low-confidence state and drop out of the finding count. Put the threshold back.
4. Click **Review findings in Annotate**, move one box, then **Add corrected boxes to report**.
5. Open **Report** and download the CSV and the HTML file.
6. Quote only the numbers in `weights/metrics.json` and the Measured results section. Do not claim time saved, a user count, or an accuracy gain over manual inspection.

## Measured results

Figures below are copied from the training log. If `weights/metrics.json` is absent, no model was trained for this copy and the app stays in the "Model not trained yet" state.

<!-- METRICS_START -->
Trained on 28 Nov 2026, 21:31 UTC (3:01 AM Asia/Calcutta, 29 Nov 2026). Ultralytics reported 16 epochs in 0.068 hours on CPU.

Source: Roboflow Universe `defectdetections/severstal-steel-defect-detection-fwvje` version 1 (6,666 images, YOLO export). Training used a stratified subset, then 416×256 tiles:

- Train tiles: 350 images, 504 boxes
- Validation tiles: 85 images, 132 boxes
- Up to 40 source images and 70 tiles per class
- Model: YOLOv8n, image size 416, batch 8

Best epoch by mAP50-95 in `weights/results.csv` is epoch 13:

| Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- |
| 0.45939 | 0.3419 | 0.35925 | 0.16007 |

Last epoch (16) was precision 0.38008, recall 0.3737, mAP50 0.35846, mAP50-95 0.15327. `weights/best.pt` is Ultralytics' best checkpoint. These scores are on the tiled validation split, not on full frames and not a comparison with manual inspection.

On 52 held-out full frames from the Roboflow valid split, 33 had at least one predicted box at confidence 0.25 whose center fell inside a ground-truth box of the same class:

| Class | Frames with that class | Frames with a same-class hit |
| --- | --- | --- |
| Class 1 | 16 | 5 |
| Class 2 | 13 | 6 |
| Class 3 | 18 | 11 |
| Class 4 | 13 | 12 |

A frame can contain more than one class, so the class rows sum to more than 52. The four sample images in `samples/` are held-out frames where that check passed.
<!-- METRICS_END -->

## Layout

```
app.py              Streamlit UI
train.py            Roboflow download and YOLOv8n training
src/                Inference, annotation files, report export
samples/            A few held-out frames for the demo
weights/best.pt     Trained weights, when a run has finished
tests/              Unit tests that do not need the dataset
```

`data/` and `runs/` are gitignored. Do not commit the dataset or a Roboflow key.

```bash
python -m unittest tests.test_pipeline
```

## License note

Application code in this folder is for the interview demo. Ultralytics YOLO is licensed separately (AGPL-3.0). Sample images, when present, are frames from the Roboflow Universe export named above and stay under that dataset's CC BY 4.0 license.
