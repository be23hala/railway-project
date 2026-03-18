"""
Script 5 : Pre-annotation assistee — 4 classes
-----------------------------------------------
Genere des boites candidates (OpenCV Canny + morphologie)
pour guider l'annotation manuelle dans LabelImg.
"""

import cv2, json, numpy as np
from pathlib import Path
from tqdm import tqdm

DATA_GROUPED    = "data_grouped"
CANDIDATES_DIR  = "data_processed/detection/candidates"
CANDIDATES_JSON = "data_processed/detection/candidates_boxes.json"
EXTENSIONS      = {".jpg", ".jpeg", ".png"}

CANNY_LOW   = 30
CANNY_HIGH  = 100
MIN_AREA    = 200
MAX_AREA    = 50000
MIN_ASPECT  = 0.1
MAX_ASPECT  = 10.0
MAX_BOXES   = 5

# 4 classes (Joints et Grooves exclus)
CLASS_MAPPING = {
    "squats_fissuration": 0,
    "flakings":           1,
    "spalling":           2,
    "shellings":          3,
}


def detect_candidate_boxes(img_bgr):
    h, w  = img_bgr.shape[:2]
    gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = cv2.GaussianBlur(clahe.apply(gray), (5,5), 0)
    edges    = cv2.Canny(enhanced, CANNY_LOW, CANNY_HIGH)
    kernel   = cv2.getStructuringElement(cv2.MORPH_RECT, (7,7))
    closed   = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (MIN_AREA <= area <= MAX_AREA): continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / bh if bh > 0 else 0
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT): continue
        mx, my = int(bw*0.1), int(bh*0.1)
        x  = max(0, x - mx);  y  = max(0, y - my)
        bw = min(w-x, bw+2*mx); bh = min(h-y, bh+2*my)
        boxes.append((x, y, bw, bh, area))

    boxes.sort(key=lambda b: b[4], reverse=True)
    return [(b[0], b[1], b[2], b[3]) for b in boxes[:MAX_BOXES]]


def to_yolo(box, img_w, img_h):
    x, y, bw, bh = box
    return [round((x+bw/2)/img_w,6), round((y+bh/2)/img_h,6),
            round(bw/img_w,6),       round(bh/img_h,6)]


def process_dataset(n_samples=None, visualize=False):
    Path(CANDIDATES_DIR).mkdir(parents=True, exist_ok=True)
    all_results = {}

    for class_name, class_idx in CLASS_MAPPING.items():
        src_dir = Path(DATA_GROUPED, class_name)
        if not src_dir.exists():
            print(f"[WARN] {src_dir} introuvable"); continue
        images = [p for p in src_dir.iterdir() if p.suffix.lower() in EXTENSIONS]
        if n_samples: images = images[:n_samples]
        print(f"\n[CLASS] {class_name} ({len(images)} images)")

        for img_path in tqdm(images, desc="  Detection"):
            img = cv2.imread(str(img_path))
            if img is None: continue
            h, w    = img.shape[:2]
            boxes   = detect_candidate_boxes(img)
            yolo_bs = [to_yolo(b, w, h) for b in boxes]
            if visualize and boxes:
                vis = img.copy()
                for (x, y, bw, bh) in boxes:
                    cv2.rectangle(vis, (x,y), (x+bw, y+bh), (0,255,0), 2)
                cv2.imwrite(str(Path(CANDIDATES_DIR)/f"{img_path.stem}_cand.jpg"), vis)
            all_results[str(img_path)] = {
                "class_name": class_name, "class_idx": class_idx,
                "image_size": [w, h], "n_boxes": len(boxes), "yolo_boxes": yolo_bs}

    with open(CANDIDATES_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[DONE] {len(all_results)} images -> {CANDIDATES_JSON}")
    with_boxes = sum(1 for v in all_results.values() if v["n_boxes"] > 0)
    print(f"  Images avec >=1 boite : {with_boxes}")
    return all_results


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--samples",   type=int, default=None)
    p.add_argument("--visualize", action="store_true")
    args = p.parse_args()
    process_dataset(n_samples=args.samples, visualize=args.visualize)
