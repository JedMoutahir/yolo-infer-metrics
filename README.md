# YOLO Inference + Detection Metrics (mAP@0.5)

Production-style detection pipeline:
- **Inference** via Ultralytics YOLO **or** an offline **Mock detector**
- **Evaluation**: IoU matching, precision/recall/F1, **mAP@0.5** (interpolated AP)
- **Fully offline tests** using synthetic images (no downloads)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

## Run inference (Mock detector, CPU-only)
```bash
python infer.py --images_dir ./images --out_dir ./runs/mock --detector mock
```

## Run inference (YOLO, requires weights)
```bash
# Example (you provide local weights path)
python infer.py \
  --images_dir ./images \
  --out_dir ./runs/yolo \
  --detector yolo \
  --model_path /path/to/yolo11n.pt \
  --imgsz 640 --conf 0.25
```

## Evaluate predictions
Ground truth format: see data/schema.md. Example evaluation:

```bash
python eval.py --preds ./runs/mock/preds.json --gts ./ground_truth/gt.json
```

## Outputs
runs/.../preds.json : dictionary: image_name -> list of {bbox, score, cls}

runs/.../vis/ : optional visualizations (only for YOLO path to keep deps minimal)

# Notes
Tests use the Mock detector + synthetic images to stay offline and fast.

To use YOLO, install ultralytics (already in requirements) and pass a local weights file.