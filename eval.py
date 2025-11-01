import argparse, json, numpy as np
from typing import Dict, List
from metrics.pr import precision_recall_ap

def to_class_agnostic(preds_raw: dict, gts_raw: dict):
    preds = {}
    gts = {}
    for k, lst in gts_raw.items():
        gts[k] = [np.array(box["bbox"], dtype=float) for box in lst]
    for k, lst in preds_raw.items():
        preds[k] = [(float(box["score"]), np.array(box["bbox"], dtype=float)) for box in lst]
    return preds, gts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", type=str, required=True)
    ap.add_argument("--gts", type=str, required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    with open(args.preds, "r", encoding="utf-8") as f:
        preds_raw = json.load(f)
    with open(args.gts, "r", encoding="utf-8") as f:
        gts_raw = json.load(f)

    preds, gts = to_class_agnostic(preds_raw, gts_raw)
    metrics = precision_recall_ap(preds, gts, iou_thresh=args.iou)
    print({k: round(v, 4) for k, v in metrics.items()})

if __name__ == "__main__":
    main()
