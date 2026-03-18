"""
Script : Comparaison complète et visualisation détaillée
---------------------------------------------------------
Génère :
  1. Accuracy par classe (bar chart)
  2. Precision / Recall / F1 détaillés par classe et par modèle
  3. Matrices de confusion côte à côte
  4. Visualisation des erreurs (images mal classées)
  5. Rapport texte complet
"""

import os, json, numpy as np, matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import cv2

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

DATASET_CLS       = "dataset_classification"
RESULTS_DIR       = "results"
CLASS_NAMES_SHORT = ["Squats\n/Cracks", "Flakings", "Spalling", "Shellings"]
CLASS_NAMES_FULL  = ["squats_fissuration", "flakings", "spalling", "shellings"]
COLORS            = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12"]
NUM_CLASSES       = 4


# ─── Chargement modèle + prédictions ─────────────────────────────────────────

def get_predictions(model_path):
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    model    = tf.keras.models.load_model(model_path)
    datagen  = ImageDataGenerator(rescale=1./255)
    test_gen = datagen.flow_from_directory(
        f"{DATASET_CLS}/test", target_size=(224,224),
        batch_size=32, class_mode="categorical", shuffle=False)
    test_gen.reset()
    y_proba    = model.predict(test_gen, verbose=0)
    y_pred     = np.argmax(y_proba, axis=1)
    y_true     = test_gen.classes
    filepaths  = test_gen.filepaths
    return y_true, y_pred, y_proba, filepaths


# ─── 1. Accuracy par classe ───────────────────────────────────────────────────

def plot_accuracy_per_class(results: dict):
    """Bar chart : accuracy par classe pour chaque modèle."""
    fig, ax = plt.subplots(figsize=(11, 6))
    x     = np.arange(NUM_CLASSES)
    width = 0.35
    colors_model = ["#2E86AB", "#E84855"]

    for i, (model_name, data) in enumerate(results.items()):
        y_true, y_pred = data["y_true"], data["y_pred"]
        acc_per_class  = []
        for cls in range(NUM_CLASSES):
            mask = y_true == cls
            if mask.sum() == 0:
                acc_per_class.append(0)
            else:
                acc_per_class.append(np.mean(y_pred[mask] == cls))

        bars = ax.bar(x + i*width, acc_per_class, width,
                      label=model_name, color=colors_model[i],
                      alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, acc_per_class):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f"{val:.1%}", ha="center", va="bottom",
                    fontsize=10, fontweight="bold")

    ax.set_xticks(x + width/2)
    ax.set_xticklabels(CLASS_NAMES_SHORT, fontsize=12)
    ax.set_ylabel("Accuracy par classe", fontsize=12)
    ax.set_title("Accuracy par classe — Baseline vs MobileNetV2", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.4)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Seuil 50%")

    plt.tight_layout()
    out = f"{RESULTS_DIR}/figures/accuracy_per_class.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Accuracy par classe -> {out}")


# ─── 2. Precision / Recall / F1 détaillés ────────────────────────────────────

def plot_precision_recall_f1(results: dict):
    """3 sous-graphes : Precision, Recall, F1 par classe et par modèle."""
    from sklearn.metrics import precision_score, recall_score, f1_score

    metrics_data = {}
    for model_name, data in results.items():
        y_true, y_pred = data["y_true"], data["y_pred"]
        metrics_data[model_name] = {
            "precision": precision_score(y_true, y_pred, average=None,
                                         zero_division=0, labels=list(range(NUM_CLASSES))),
            "recall":    recall_score(y_true, y_pred, average=None,
                                      zero_division=0, labels=list(range(NUM_CLASSES))),
            "f1":        f1_score(y_true, y_pred, average=None,
                                  zero_division=0, labels=list(range(NUM_CLASSES))),
        }

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metric_names = ["precision", "recall", "f1"]
    metric_titles = ["Precision par classe", "Recall par classe", "F1-score par classe"]
    colors_model  = ["#2E86AB", "#E84855"]
    x = np.arange(NUM_CLASSES)
    width = 0.35

    for ax, metric, title in zip(axes, metric_names, metric_titles):
        for i, (model_name, mdata) in enumerate(metrics_data.items()):
            vals = mdata[metric]
            bars = ax.bar(x + i*width, vals, width,
                          label=model_name, color=colors_model[i],
                          alpha=0.85, edgecolor="white")
            for bar, val in zip(bars, vals):
                if val > 0.02:
                    ax.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.01,
                            f"{val:.2f}", ha="center", va="bottom",
                            fontsize=9, fontweight="bold")

        ax.set_xticks(x + width/2)
        ax.set_xticklabels(CLASS_NAMES_SHORT, fontsize=10)
        ax.set_ylim(0, 1.2)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.4)

        # Ligne de référence 0.5
        ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.4)

    plt.suptitle("Métriques détaillées par classe — Baseline vs MobileNetV2",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = f"{RESULTS_DIR}/figures/precision_recall_f1_detail.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Precision/Recall/F1 -> {out}")


# ─── 3. Matrices de confusion côte à côte ────────────────────────────────────

def plot_confusion_matrices(results: dict):
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    short = ["Squats/Cr.", "Flakings", "Spalling", "Shellings"]

    for ax, (model_name, data) in zip(axes, results.items()):
        cm   = confusion_matrix(data["y_true"], data["y_pred"],
                                labels=list(range(NUM_CLASSES)))
        disp = ConfusionMatrixDisplay(cm, display_labels=short)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Matrice de confusion\n{model_name}", fontsize=13, fontweight="bold")

        # Ajouter les pourcentages
        total_per_row = cm.sum(axis=1, keepdims=True)
        cm_pct = cm / np.maximum(total_per_row, 1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i + 0.35, f"({cm_pct[i,j]:.0%})",
                        ha="center", va="center", fontsize=8,
                        color="white" if cm_pct[i,j] > 0.5 else "gray")

    plt.suptitle("Matrices de confusion — Comparaison des modèles",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = f"{RESULTS_DIR}/confusion_matrix/confusion_matrices_comparaison.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Matrices confusion -> {out}")


# ─── 4. Visualisation des erreurs ────────────────────────────────────────────

def plot_errors(model_name: str, y_true, y_pred, y_proba, filepaths, n=12):
    """Affiche les images mal classées avec vrai label vs prédit."""
    wrong_idx = np.where(y_pred != y_true)[0]
    if len(wrong_idx) == 0:
        print(f"[INFO] {model_name} : aucune erreur !")
        return

    # Trier par confiance décroissante (erreurs les plus "sûres" du modèle)
    conf_wrong = y_proba[wrong_idx, y_pred[wrong_idx]]
    sorted_idx = wrong_idx[np.argsort(conf_wrong)[::-1]][:n]

    cols = 4
    rows = (len(sorted_idx) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 4))
    axes = np.array(axes).flatten()

    for i, idx in enumerate(sorted_idx):
        img = cv2.imread(filepaths[idx])
        if img is None:
            axes[i].axis("off")
            continue
        img = cv2.cvtColor(cv2.resize(img, (224, 224)), cv2.COLOR_BGR2RGB)
        axes[i].imshow(img)

        true_cls = CLASS_NAMES_SHORT[y_true[idx]].replace("\n", "/")
        pred_cls = CLASS_NAMES_SHORT[y_pred[idx]].replace("\n", "/")
        conf     = y_proba[idx, y_pred[idx]]

        axes[i].set_title(
            f"✅ Vrai : {true_cls}\n❌ Prédit : {pred_cls} ({conf:.0%})",
            fontsize=9, color="#C0392B", fontweight="bold"
        )
        axes[i].axis("off")

        # Bordure rouge autour de l'image
        for spine in axes[i].spines.values():
            spine.set_edgecolor("#E74C3C")
            spine.set_linewidth(3)

    for j in range(i+1, len(axes)):
        axes[j].axis("off")

    plt.suptitle(f"Erreurs de classification — {model_name}\n"
                 f"({len(wrong_idx)} erreurs sur {len(y_true)} images test)",
                 fontsize=14, fontweight="bold", color="#C0392B")
    plt.tight_layout()
    out = f"{RESULTS_DIR}/figures/{model_name}_errors_visualization.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Erreurs {model_name} -> {out}")


# ─── 5. Tableau récapitulatif global ─────────────────────────────────────────

def plot_summary_table(results: dict):
    """Tableau visuel récapitulatif des métriques globales."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis("off")

    headers = ["Modèle", "Accuracy", "Precision\n(weighted)",
               "Recall\n(weighted)", "F1-score\n(weighted)", "Meilleure classe"]
    rows_data = []

    for model_name, data in results.items():
        y_true, y_pred = data["y_true"], data["y_pred"]
        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

        f1_per_cls = f1_score(y_true, y_pred, average=None,
                              zero_division=0, labels=list(range(NUM_CLASSES)))
        best_cls   = CLASS_NAMES_SHORT[np.argmax(f1_per_cls)].replace("\n", "/")

        rows_data.append([
            model_name,
            f"{acc:.1%}", f"{prec:.1%}", f"{rec:.1%}", f"{f1:.1%}", best_cls
        ])

    table = ax.table(
        cellText=rows_data,
        colLabels=headers,
        cellLoc="center",
        loc="center",
        bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    # Style en-têtes
    for j in range(len(headers)):
        table[0, j].set_facecolor("#1A3C5E")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Style lignes alternées
    for i, row in enumerate(rows_data):
        color = "#EBF3FB" if i % 2 == 0 else "#FFFFFF"
        for j in range(len(headers)):
            table[i+1, j].set_facecolor(color)

    plt.title("Tableau récapitulatif — Métriques globales",
              fontsize=14, fontweight="bold", pad=20)
    out = f"{RESULTS_DIR}/figures/summary_table.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Tableau récap -> {out}")


# ─── 6. Rapport texte ─────────────────────────────────────────────────────────

def generate_report(results: dict):
    from sklearn.metrics import classification_report, accuracy_score

    lines = [
        "=" * 65,
        "RAPPORT COMPLET — COMPARAISON DES MODÈLES",
        "4 classes : squats_fissuration / flakings / spalling / shellings",
        "=" * 65,
    ]
    for model_name, data in results.items():
        y_true, y_pred = data["y_true"], data["y_pred"]
        acc = accuracy_score(y_true, y_pred)
        lines += [
            f"\n{'─'*40}",
            f"MODÈLE : {model_name.upper()}",
            f"{'─'*40}",
            f"Accuracy globale : {acc:.4f} ({acc:.1%})",
            "",
            classification_report(y_true, y_pred,
                                   target_names=["Squats/Cracks","Flakings","Spalling","Shellings"],
                                   digits=4, zero_division=0),
        ]

    lines += [
        "=" * 65,
        "CONCLUSION",
        "─" * 40,
    ]

    # Trouver le meilleur modèle
    best = max(results.items(),
               key=lambda x: accuracy_score(x[1]["y_true"], x[1]["y_pred"]))
    lines.append(f"Meilleur modèle : {best[0]}")
    lines.append("=" * 65)

    out = f"{RESULTS_DIR}/metrics/rapport_comparaison.txt"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[SAVE] Rapport -> {out}")
    print("\n".join(lines))


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+",
                   default=[
                       "models/classification/baseline_final.keras",
                       "models/classification/mobilenet_final.keras"
                   ],
                   help="Chemins vers les modèles Keras")
    args = p.parse_args()

    Path(f"{RESULTS_DIR}/figures").mkdir(parents=True, exist_ok=True)
    Path(f"{RESULTS_DIR}/confusion_matrix").mkdir(parents=True, exist_ok=True)
    Path(f"{RESULTS_DIR}/metrics").mkdir(parents=True, exist_ok=True)

    # Chargement des prédictions pour chaque modèle
    results = {}
    for mp in args.models:
        if not Path(mp).exists():
            print(f"[WARN] Modèle introuvable : {mp}")
            continue
        name = Path(mp).stem.replace("_final", "").replace("_best", "")
        print(f"\n[LOAD] Chargement : {name}...")
        y_true, y_pred, y_proba, filepaths = get_predictions(mp)
        results[name] = {
            "y_true": y_true, "y_pred": y_pred,
            "y_proba": y_proba, "filepaths": filepaths
        }
        print(f"  → {len(y_true)} images test chargées")

    if not results:
        print("[ERROR] Aucun modèle trouvé.")
        exit(1)

    print("\n" + "="*55)
    print("GÉNÉRATION DES VISUALISATIONS")
    print("="*55)

    # 1. Accuracy par classe
    plot_accuracy_per_class(results)

    # 2. Precision / Recall / F1 détaillés
    plot_precision_recall_f1(results)

    # 3. Matrices de confusion côte à côte
    plot_confusion_matrices(results)

    # 4. Visualisation des erreurs pour chaque modèle
    for model_name, data in results.items():
        plot_errors(model_name,
                    data["y_true"], data["y_pred"],
                    data["y_proba"], data["filepaths"], n=12)

    # 5. Tableau récapitulatif
    plot_summary_table(results)

    # 6. Rapport texte
    generate_report(results)

    print("\n" + "="*55)
    print("TOUTES LES VISUALISATIONS SONT GÉNÉRÉES")
    print("="*55)
    print(f"\nFichiers dans {RESULTS_DIR}/figures/ :")
    for f in sorted(Path(f"{RESULTS_DIR}/figures").glob("*.png")):
        print(f"  {f.name}")
