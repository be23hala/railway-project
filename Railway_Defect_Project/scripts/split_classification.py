"""
Script 3 : Split stratifie train/val/test (4 classes)
------------------------------------------------------
Split : 70% train / 15% val / 15% test
"""

import os
import shutil
import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

DATA_PROCESSED = "data_processed/classification"
DATASET_CLS    = "dataset_classification"
EXTENSIONS     = {".jpg", ".jpeg", ".png"}
TRAIN_RATIO    = 0.70
VAL_RATIO      = 0.15
TEST_RATIO     = 0.15
RANDOM_STATE   = 42

CLASS_NAMES = ["squats_fissuration", "flakings", "spalling", "shellings"]


def split_and_copy():
    counts = {}
    for cls in CLASS_NAMES:
        src_dir = Path(DATA_PROCESSED, cls)
        images  = [p for p in src_dir.iterdir() if p.suffix.lower() in EXTENSIONS]
        if not images:
            print(f"[WARN] Aucune image pour : {cls}")
            continue

        train_imgs, temp_imgs = train_test_split(
            images, test_size=(1 - TRAIN_RATIO), random_state=RANDOM_STATE, shuffle=True)
        val_imgs, test_imgs = train_test_split(
            temp_imgs, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
            random_state=RANDOM_STATE, shuffle=True)

        splits = {"train": train_imgs, "val": val_imgs, "test": test_imgs}
        counts[cls] = {s: len(v) for s, v in splits.items()}

        for split, imgs in splits.items():
            dst_dir = Path(DATASET_CLS, split, cls)
            dst_dir.mkdir(parents=True, exist_ok=True)
            for img in imgs:
                shutil.copy2(img, dst_dir / img.name)

        print(f"[OK] {cls:25s}: train={len(train_imgs):>4}, val={len(val_imgs):>3}, test={len(test_imgs):>3}")
    return counts


def compute_class_weights(counts):
    train_counts = {cls: counts[cls]["train"] for cls in counts}
    total = sum(train_counts.values())
    n_classes = len(train_counts)
    weights = {}
    for i, (cls, n) in enumerate(train_counts.items()):
        weights[i] = round(total / (n_classes * n), 4) if n > 0 else 1.0
    return weights


def save_metadata(counts, weights):
    meta = {
        "classes": CLASS_NAMES,
        "class_to_idx": {cls: i for i, cls in enumerate(CLASS_NAMES)},
        "counts": counts,
        "class_weights": weights,
    }
    out_path = Path(DATASET_CLS, "metadata.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] metadata.json sauvegarde : {out_path}")
    return meta


if __name__ == "__main__":
    print("[START] Split stratifie (4 classes)...\n")
    counts  = split_and_copy()
    weights = compute_class_weights(counts)

    print("\n--- Class Weights (compensation desequilibre) ---")
    for i, cls in enumerate(CLASS_NAMES):
        print(f"  [{i}] {cls:25s} : {weights.get(i, '?')}")

    save_metadata(counts, weights)
    print("[DONE] Dataset pret dans :", DATASET_CLS)
