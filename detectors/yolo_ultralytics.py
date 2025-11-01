import os
from typing import List, Dict, Any, Optional

def run_yolo_detector(images_dir: str, model_path: str, imgsz: int = 640, conf: float = 0.25) -> Dict[str, List[Dict[str, Any]]]:
    """
    Ultralytics YOLO wrapper. Requires 'ultralytics' and a local model_path (.pt).
    Returns the same schema as the mock detector.
    """
    from ultralytics import YOLO
    model = YOLO(model_path)  # do not auto-download; user provides local weights
    out: Dict[str, List[Dict[str, Any]]] = {}
    import glob
    image_paths = []
    for ext in ("*.png","*.jpg","*.jpeg","*.bmp"):
        image_paths.extend(sorted(glob.glob(os.path.join(images_dir, ext))))
    if not image_paths:
        return {}
    results = model(image_paths, imgsz=imgsz, conf=conf, verbose=False)
    # Ultralytics result per image
    for p, r in zip(image_paths, results):
        fname = os.path.basename(p)
        preds = []
        if hasattr(r, "boxes") and r.boxes is not None:
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            # class names
            names = r.names if hasattr(r, "names") else {i:str(i) for i in set(clss.tolist())}
            for bb, sc, cc in zip(xyxy, confs, clss):
                x1,y1,x2,y2 = bb.tolist()
                preds.append({"bbox":[int(x1),int(y1),int(x2),int(y2)],
                              "score":float(sc),
                              "cls":str(names.get(cc, str(cc)))})
        out[fname] = preds
    return out
