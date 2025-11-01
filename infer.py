import argparse, json, os, cv2
from detectors.mock import run_mock_detector
from typing import Dict, Any

def save_preds(preds, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "preds.json"), "w", encoding="utf-8") as f:
        json.dump(preds, f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--detector", type=str, choices=["mock","yolo"], default="mock")
    ap.add_argument("--model_path", type=str, default=None)  # for YOLO
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    if args.detector == "mock":
        preds = run_mock_detector(args.images_dir)
    else:
        from detectors.yolo_ultralytics import run_yolo_detector
        if not args.model_path or not os.path.exists(args.model_path):
            raise FileNotFoundError("YOLO model weights not found. Pass --model_path to a local .pt")
        preds = run_yolo_detector(args.images_dir, args.model_path, imgsz=args.imgsz, conf=args.conf)

    save_preds(preds, args.out_dir)
    print(f"Predictions saved to: {os.path.join(args.out_dir, 'preds.json')}")

if __name__ == "__main__":
    main()