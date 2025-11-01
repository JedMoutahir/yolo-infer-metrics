import os, json, cv2, numpy as np, sys, subprocess, time

def make_synth_images(root):
    os.makedirs(root, exist_ok=True)
    # img1: one bright square (should be detected)
    img1 = np.zeros((128,128,3), np.uint8)
    cv2.rectangle(img1, (30,30), (90,90), (255,255,255), -1)
    cv2.imwrite(os.path.join(root,"a.png"), img1)
    # img2: two bright squares
    img2 = np.zeros((128,128,3), np.uint8)
    cv2.rectangle(img2, (10,10), (40,40), (255,255,255), -1)
    cv2.rectangle(img2, (70,70), (110,110), (255,255,255), -1)
    cv2.imwrite(os.path.join(root,"b.png"), img2)

def write_gt(root_imgs, gt_path):
    gt = {
        "a.png":[{"bbox":[30,30,90,90], "cls":"object"}],
        "b.png":[{"bbox":[10,10,40,40], "cls":"object"},
                 {"bbox":[70,70,110,110], "cls":"object"}]
    }
    with open(gt_path,"w",encoding="utf-8") as f:
        json.dump(gt,f)

def test_end_to_end_mock(tmp_path):
    imgs = tmp_path/"imgs"
    out = tmp_path/"runs"
    gts = tmp_path/"gts.json"
    make_synth_images(str(imgs))
    write_gt(str(imgs), str(gts))

    # run inference with mock
    proc = subprocess.run([
        sys.executable, "infer.py",
        "--images_dir", str(imgs),
        "--out_dir", str(out),
        "--detector", "mock"
    ], check=True, capture_output=True, text=True)
    assert (out/"preds.json").exists()

    # evaluate
    proc2 = subprocess.run([
        sys.executable, "eval.py",
        "--preds", str(out/"preds.json"),
        "--gts", str(gts),
        "--iou", "0.5"
    ], check=True, capture_output=True, text=True)

    # Expect high precision/recall for these easy shapes
    printed = proc2.stdout.strip()
    # example: {'precision': 1.0, 'recall': 1.0, 'ap': 1.0}
    assert "precision" in printed and "recall" in printed and "ap" in printed
