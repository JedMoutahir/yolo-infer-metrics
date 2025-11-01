import os
import cv2
import numpy as np
from typing import List, Dict, Any

def run_mock_detector(images_dir: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    A tiny, rule-based detector that looks for high-contrast rectangles/circles.
    Output schema: { image_name: [ { "bbox":[x1,y1,x2,y2], "score":float, "cls":"object" }, ... ] }
    """
    out = {}
    for fname in sorted(os.listdir(images_dir)):
        if not fname.lower().endswith((".png",".jpg",".jpeg",".bmp")):
            continue
        p = os.path.join(images_dir, fname)
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            out[fname] = []
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Simple threshold to isolate a bright blob
        _, th = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        preds = []
        for c in contours:
            x,y,w,h = cv2.boundingRect(c)
            if w*h < 50:  # ignore tiny noise
                continue
            preds.append({"bbox":[int(x),int(y),int(x+w),int(y+h)], "score":0.9, "cls":"object"})
        out[fname] = preds
    return out
