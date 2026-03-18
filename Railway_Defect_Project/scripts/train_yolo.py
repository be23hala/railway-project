"""
Script 6 : Entrainement YOLOv8 — 4 classes
"""

import shutil, json, argparse
from pathlib import Path

DATASET_YAML = "dataset_detection/dataset.yaml"
MODELS_DIR   = "models/detection"
RESULTS_DIR  = "results"

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG'}


def validate_dataset():
    print("[CHECK] Validation dataset detection...")
    ok = True
    for split in ["train", "val", "test"]:
        img_dir = Path(f"dataset_detection/images/{split}")
        lbl_dir = Path(f"dataset_detection/labels/{split}")

        # Compter toutes les images (toutes extensions)
        n_imgs = len([f for f in img_dir.iterdir()
                      if f.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}]) \
                 if img_dir.exists() else 0
        n_lbls = len([f for f in lbl_dir.glob("*.txt")
                      if f.name != 'classes.txt']) \
                 if lbl_dir.exists() else 0

        status = "OK" if n_imgs > 0 else "VIDE"
        print(f"  [{status}] {split:5s}: {n_imgs:>4} images, {n_lbls:>4} labels")
        if n_imgs == 0:
            ok = False
    return ok


def train_yolo(model_size="yolov8n", epochs=100, img_size=640, batch=16, patience=20):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] pip install ultralytics"); return None

    if not validate_dataset():
        print("[STOP] Corrigez le dataset."); return None

    yaml_path = Path(DATASET_YAML).resolve()
    print(f"\n[TRAIN] YOLOv8 — 4 classes")
    print(f"  Modele : {model_size}.pt | Epochs : {epochs} | Batch : {batch}")
    print(f"  YAML   : {yaml_path}")

    model   = YOLO(f"{model_size}.pt")
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=img_size,
        batch=batch,
        patience=patience,
        project="runs/detect",
        name=f"railway_{model_size}",
        exist_ok=True,
        augment=True,
        mosaic=1.0,
        fliplr=0.5,
        degrees=5.0,
        translate=0.1,
        scale=0.3
    )

    best = Path(f"runs/detect/railway_{model_size}/weights/best.pt")
    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
    if best.exists():
        dst = Path(MODELS_DIR) / f"{model_size}_best.pt"
        shutil.copy2(best, dst)
        print(f"\n[SAVE] Meilleur modele -> {dst}")

    return model, results


def evaluate_yolo(model_path, split="test"):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] pip install ultralytics"); return
    model   = YOLO(model_path)
    metrics = model.val(
        data=str(Path(DATASET_YAML).resolve()),
        split=split, verbose=True)

    print(f"\n{'='*55}")
    print("METRIQUES DETECTION — 4 CLASSES")
    print(f"{'='*55}")
    print(f"  mAP@50     : {metrics.box.map50:.4f}")
    print(f"  mAP@50:95  : {metrics.box.map:.4f}")
    print(f"  Precision  : {metrics.box.mp:.4f}")
    print(f"  Recall     : {metrics.box.mr:.4f}")
    print(f"{'='*55}")

    Path(f"{RESULTS_DIR}/metrics").mkdir(parents=True, exist_ok=True)
    with open(f"{RESULTS_DIR}/metrics/yolo_metrics.json", "w") as f:
        json.dump({
            "mAP50":     float(metrics.box.map50),
            "mAP50_95":  float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall":    float(metrics.box.mr)
        }, f, indent=2)
    print(f"[SAVE] Metriques -> {RESULTS_DIR}/metrics/yolo_metrics.json")
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",   default="yolov8n",
                   choices=["yolov8n","yolov8s","yolov8m"])
    p.add_argument("--epochs",  type=int, default=100)
    p.add_argument("--batch",   type=int, default=16)
    p.add_argument("--imgsize", type=int, default=640)
    p.add_argument("--eval",    action="store_true")
    args = p.parse_args()

    result = train_yolo(args.model, args.epochs, args.imgsize, args.batch)
    if result and args.eval:
        evaluate_yolo(f"{MODELS_DIR}/{args.model}_best.pt")
