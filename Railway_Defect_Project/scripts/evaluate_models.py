"""
Script 7 : Evaluation complete — 4 classes
-------------------------------------------
"""

import os, json, numpy as np, matplotlib.pyplot as plt
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

RESULTS_DIR = "results"
DATASET_CLS = "dataset_classification"
METADATA    = "dataset_classification/metadata.json"
CLASS_NAMES_SHORT = ["Squats/Cracks", "Flakings", "Spalling", "Shellings"]
NUM_CLASSES = 4


def evaluate_classifier(model_path, model_name):
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from sklearn.metrics import (classification_report, confusion_matrix,
                                 ConfusionMatrixDisplay, f1_score,
                                 precision_score, recall_score)

    print(f"\n[EVAL] {model_path}")
    model    = tf.keras.models.load_model(model_path)
    datagen  = ImageDataGenerator(rescale=1./255)
    test_gen = datagen.flow_from_directory(
        f"{DATASET_CLS}/test", target_size=(224,224),
        batch_size=32, class_mode="categorical", shuffle=False)

    test_gen.reset()
    y_pred = np.argmax(model.predict(test_gen, verbose=1), axis=1)
    y_true = test_gen.classes

    acc  = np.mean(y_pred == y_true)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n{'='*60}")
    print(f"  Modele     : {model_name}")
    print(f"  Accuracy   : {acc:.4f}")
    print(f"  Precision  : {prec:.4f}")
    print(f"  Recall     : {rec:.4f}")
    print(f"  F1-score   : {f1:.4f}")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES_SHORT, digits=4))

    cm  = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES_SHORT).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13)
    plt.tight_layout()
    out = f"{RESULTS_DIR}/confusion_matrix/{model_name}_cm_final.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150); plt.close()
    print(f"[PLOT] -> {out}")

    Path(f"{RESULTS_DIR}/metrics").mkdir(parents=True, exist_ok=True)
    metrics = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
    with open(f"{RESULTS_DIR}/metrics/{model_name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def compare_models(results):
    metrics_names = ["accuracy", "precision", "recall", "f1"]
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))
    x = np.arange(len(metrics_names))
    width = 0.8 / len(results)
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (name, m) in enumerate(results.items()):
        vals = [m[k] for k in metrics_names]
        bars = ax.bar(x + i*width - (len(results)-1)*width/2, vals, width,
                      label=name, color=colors[i])
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in metrics_names], fontsize=11)
    ax.set_ylabel("Score"); ax.set_title("Comparaison modeles — 4 classes", fontsize=13)
    ax.legend(); ax.set_ylim(0, 1.1); ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    out = f"{RESULTS_DIR}/figures/comparison_models.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"[PLOT] Comparaison -> {out}")


def generate_text_report(cls_results, det_results=None):
    lines = [
        "="*65,
        "RAPPORT D'EVALUATION — 4 CLASSES",
        "squats_fissuration / flakings / spalling / shellings",
        "="*65, "",
        "1. CLASSIFICATION", "-"*40,
    ]
    for name, m in cls_results.items():
        lines += [f"  Modele : {name}",
                  f"    Accuracy  : {m['accuracy']:.4f}",
                  f"    Precision : {m['precision']:.4f}",
                  f"    Recall    : {m['recall']:.4f}",
                  f"    F1-score  : {m['f1']:.4f}", ""]
    if det_results:
        lines += ["2. DETECTION (YOLOv8)", "-"*40,
                  f"  mAP@50    : {det_results.get('mAP50','N/A')}",
                  f"  mAP@50:95 : {det_results.get('mAP50_95','N/A')}",
                  f"  Precision : {det_results.get('precision','N/A')}",
                  f"  Recall    : {det_results.get('recall','N/A')}", ""]
    lines.append("="*65)
    out = f"{RESULTS_DIR}/metrics/evaluation_report.txt"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\n[SAVE] Rapport -> {out}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--cls-models", nargs="+")
    p.add_argument("--det-model",  default=None)
    args = p.parse_args()

    cls_results = {}
    if args.cls_models:
        for mp in args.cls_models:
            name = Path(mp).stem
            cls_results[name] = evaluate_classifier(mp, name)
        if len(cls_results) > 1:
            compare_models(cls_results)

    det_results = None
    if args.det_model:
        try:
            with open(f"{RESULTS_DIR}/metrics/yolo_metrics.json") as f:
                det_results = json.load(f)
        except FileNotFoundError:
            print("[WARN] Metriques YOLO non trouvees.")

    generate_text_report(cls_results, det_results)
