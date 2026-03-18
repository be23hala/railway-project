"""
Script 1 : Regroupement en 4 classes (Joints et Grooves exclus)
----------------------------------------------------------------
Mapping final :
  Squats + Cracks  ->  squats_fissuration   (classe 0)
  Flakings         ->  flakings             (classe 1)
  Spalling         ->  spalling             (classe 2)
  Shellings        ->  shellings            (classe 3)

  Joints et Grooves : IGNORÉS (trop peu d'images : 8 et 11)
"""

import os
import shutil
from pathlib import Path
from collections import defaultdict

DATA_RAW     = "data_raw"
DATA_GROUPED = "data_grouped"

CLASS_MAPPING = {
    "Squats":   "squats_fissuration",
    "Cracks":   "squats_fissuration",
    "Flakings": "flakings",
    "Spalling": "spalling",
    "Shellings":"shellings",
}

IGNORED_CLASSES = {"Joints", "Grooves"}
EXTENSIONS      = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASS_NAMES     = ["squats_fissuration", "flakings", "spalling", "shellings"]


def create_grouped_dirs():
    for cls in CLASS_NAMES:
        Path(DATA_GROUPED, cls).mkdir(parents=True, exist_ok=True)
    print(f"[INFO] 4 dossiers créés dans '{DATA_GROUPED}/'")


def copy_images():
    stats = defaultdict(int)
    for src_class, dst_class in CLASS_MAPPING.items():
        src_dir = Path(DATA_RAW, src_class)
        dst_dir = Path(DATA_GROUPED, dst_class)
        if not src_dir.exists():
            print(f"[WARN] Introuvable : {src_dir}")
            continue
        images = [p for p in src_dir.iterdir() if p.suffix.lower() in EXTENSIONS]
        for img_path in images:
            new_name = f"{src_class.lower()}_{img_path.name}"
            dst_path = dst_dir / new_name
            counter = 1
            while dst_path.exists():
                dst_path = dst_dir / f"{src_class.lower()}_{img_path.stem}_{counter}{img_path.suffix}"
                counter += 1
            shutil.copy2(img_path, dst_path)
            stats[dst_class] += 1
        print(f"[OK] {src_class:10s} -> {dst_class:25s} ({len(images):>4} images)")
    for ignored in IGNORED_CLASSES:
        print(f"[SKIP] {ignored} ignore (trop peu d'images)")
    return dict(stats)


def print_summary(stats):
    print("\n" + "="*55)
    print("RESUME — 4 CLASSES FINALES")
    print("="*55)
    total = 0
    for i, cls in enumerate(CLASS_NAMES):
        n = stats.get(cls, 0)
        print(f"  [{i}] {cls:25s} : {n:>5} images")
        total += n
    print("-"*55)
    print(f"  {'TOTAL':25s} : {total:>5} images")
    print("="*55)
    counts = [stats.get(c, 1) for c in CLASS_NAMES]
    ratio = max(counts) / min(counts)
    print(f"  Ratio desequilibre max : {ratio:.1f}x")
    print(f"  Classes ignorees : {', '.join(IGNORED_CLASSES)}")


if __name__ == "__main__":
    print("[START] Regroupement en 4 classes...\n")
    create_grouped_dirs()
    stats = copy_images()
    print_summary(stats)
    print("\n[DONE] Regroupement termine.")
