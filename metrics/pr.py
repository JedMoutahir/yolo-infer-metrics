import numpy as np
from typing import Dict, List, Tuple
from .box_ops import match_detections

def precision_recall_ap(
    preds_per_image: Dict[str, List[Tuple[float, np.ndarray]]],
    gts_per_image: Dict[str, List[np.ndarray]],
    iou_thresh: float = 0.5
):
    """
    Computes PR and AP (interpolated) at IoU threshold.
    preds_per_image: name -> [(score, bbox), ...]
    gts_per_image:   name -> [bbox, ...]
    """
    all_scores = []
    all_tp = []
    all_fp = []
    num_gt_total = 0

    for name, preds in preds_per_image.items():
        gts = gts_per_image.get(name, [])
        tp, fp, scores, n_gt = match_detections(preds, gts, iou_thresh=iou_thresh)
        all_scores.append(scores)
        all_tp.append(tp)
        all_fp.append(fp)
        num_gt_total += n_gt

    if num_gt_total == 0:
        return {"precision": 1.0, "recall": 1.0, "ap": 0.0}

    scores = np.concatenate(all_scores) if all_scores else np.array([], dtype=float)
    tp = np.concatenate(all_tp) if all_tp else np.array([], dtype=int)
    fp = np.concatenate(all_fp) if all_fp else np.array([], dtype=int)

    if len(scores) == 0:
        return {"precision": 0.0, "recall": 0.0, "ap": 0.0}

    order = np.argsort(-scores)
    tp = tp[order]; fp = fp[order]
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / (num_gt_total + 1e-12)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Interpolated AP (VOC-style)
    # Create precision envelope
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i-1] = max(mpre[i-1], mpre[i])
    # Sum over recall steps
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[i+1] - mrec[i]) * mpre[i+1]))
    return {"precision": float(precision[-1]), "recall": float(recall[-1]), "ap": ap}
