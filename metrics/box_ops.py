from typing import List, Tuple
import numpy as np

def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """
    IoU between two boxes [x1,y1,x2,y2], inclusive-exclusive corners.
    """
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = area_a + area_b - inter + 1e-12
    return float(inter / union)

def match_detections(
    preds: List[Tuple[float, np.ndarray]],  # (score, bbox)
    gts: List[np.ndarray],
    iou_thresh: float = 0.5
):
    """
    Greedy match: sort preds by score desc, match to the highest-IoU unmatched GT.
    Returns arrays: tp (0/1), fp (0/1), scores, num_gt
    """
    preds_sorted = sorted(preds, key=lambda x: -x[0])
    m = len(preds_sorted)
    n = len(gts)
    used = np.zeros(n, dtype=bool)
    tp = np.zeros(m, dtype=int)
    fp = np.zeros(m, dtype=int)
    scores = np.array([p[0] for p in preds_sorted], dtype=float)
    for i, (sc, bb) in enumerate(preds_sorted):
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gts):
            if used[j]: 
                continue
            iou = iou_xyxy(bb, gt)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thresh and best_j >= 0:
            tp[i] = 1
            used[best_j] = True
        else:
            fp[i] = 1
    return tp, fp, scores, n
