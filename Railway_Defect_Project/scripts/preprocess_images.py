"""
Script 2 : Chaine de pretraitement des images (4 classes)
----------------------------------------------------------
Pipeline : Resize 224x224 -> Gaussian Blur -> CLAHE -> Normalisation
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

DATA_GROUPED   = "data_grouped"
DATA_PROCESSED = "data_processed/classification"

TARGET_SIZE    = (224, 224)
GAUSSIAN_KSIZE = (3, 3)
CLAHE_CLIP     = 2.0
CLAHE_GRID     = (8, 8)
EXTENSIONS     = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

CLASS_NAMES = ["squats_fissuration", "flakings", "spalling", "shellings"]


def preprocess_image(img_bgr):
    img   = cv2.resize(img_bgr, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    lab   = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_blur  = cv2.GaussianBlur(l, GAUSSIAN_KSIZE, sigmaX=0)
    clahe   = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    l_clahe = clahe.apply(l_blur)
    lab_merged = cv2.merge([l_clahe, a, b])
    return cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)


def process_class(class_name, verbose=True):
    src_dir = Path(DATA_GROUPED, class_name)
    dst_dir = Path(DATA_PROCESSED, class_name)
    dst_dir.mkdir(parents=True, exist_ok=True)
    images  = [p for p in src_dir.iterdir() if p.suffix.lower() in EXTENSIONS]
    if not images:
        print(f"[WARN] Aucune image dans {src_dir}")
        return 0
    count = 0
    for img_path in tqdm(images, desc=class_name, disable=not verbose):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_proc = preprocess_image(img)
        dst_path = dst_dir / (img_path.stem + ".jpg")
        cv2.imwrite(str(dst_path), img_proc, [cv2.IMWRITE_JPEG_QUALITY, 95])
        count += 1
    return count


if __name__ == "__main__":
    print("[START] Pretraitement (4 classes)...\n")
    total = 0
    for cls in CLASS_NAMES:
        n = process_class(cls)
        print(f"  {cls}: {n} images traitees")
        total += n
    print(f"\n[DONE] Total : {total} images -> {DATA_PROCESSED}")
