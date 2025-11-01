import numpy as np
from metrics.box_ops import iou_xyxy, match_detections
from metrics.pr import precision_recall_ap

def test_iou_and_match():
    a = np.array([0,0,10,10], float)
    b = np.array([5,5,15,15], float)
    c = np.array([20,20,30,30], float)
    assert 0.24 < iou_xyxy(a,b) < 0.26
    assert iou_xyxy(a,c) == 0.0

    preds = [(0.9, np.array([0,0,10,10], float))]
    gts = [np.array([1,1,9,9], float)]
    tp, fp, scores, n = match_detections(preds, gts, 0.5)
    assert tp.sum() == 1 and fp.sum() == 0 and n == 1

def test_pr_ap_simple():
    preds = {"im.png":[(0.9, np.array([0,0,10,10], float))]}
    gts = {"im.png":[np.array([1,1,9,9], float)]}
    m = precision_recall_ap(preds, gts, 0.5)
    assert 0.99 <= m["precision"] <= 1.0
    assert 0.99 <= m["recall"] <= 1.0
    assert 0.99 <= m["ap"] <= 1.0
