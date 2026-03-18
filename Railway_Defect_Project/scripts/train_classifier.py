"""
Script 4 : Entrainement classification — 4 classes
---------------------------------------------------
Modeles :
  baseline   : CNN simple (3 blocs Conv)
  mobilenet  : MobileNetV2 transfert learning  [RECOMMANDE]
  efficientnet: EfficientNetB0

Classes :
  0 squats_fissuration  (~1840 images)
  1 flakings            (~2800 images)
  2 spalling            (~291  images)
  3 shellings           (~180  images)

Usage :
  python train_classifier.py --model mobilenet --epochs 30
  python train_classifier.py --model baseline  --epochs 20
"""

import os, json, argparse, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATASET_DIR = "dataset_classification"
MODEL_DIR   = "models/classification"
RESULTS_DIR = "results"
METADATA    = "dataset_classification/metadata.json"
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
NUM_CLASSES = 4

CLASS_NAMES_SHORT = ["Squats/Cracks", "Flakings", "Spalling", "Shellings"]


def load_metadata():
    with open(METADATA) as f:
        return json.load(f)


def get_generators(augment=True):
    if augment:
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            zoom_range=0.2,
            brightness_range=[0.7, 1.3],
            horizontal_flip=True,
            fill_mode="nearest",
        )
    else:
        train_datagen = ImageDataGenerator(rescale=1./255)

    val_test_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        f"{DATASET_DIR}/train", target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode="categorical", shuffle=True, seed=42)
    val_gen = val_test_datagen.flow_from_directory(
        f"{DATASET_DIR}/val", target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False)
    test_gen = val_test_datagen.flow_from_directory(
        f"{DATASET_DIR}/test", target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False)
    return train_gen, val_gen, test_gen


def build_baseline_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3,3), padding="same", activation="relu", input_shape=(*IMG_SIZE, 3)),
        layers.BatchNormalization(), layers.MaxPooling2D(2,2),
        layers.Conv2D(64, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(), layers.MaxPooling2D(2,2),
        layers.Conv2D(128, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(), layers.MaxPooling2D(2,2),
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"), layers.Dropout(0.4),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="baseline_cnn")
    return model, None


def build_mobilenet():
    base = MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="mobilenet_transfer"), base


def build_efficientnet():
    base = EfficientNetB0(input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="efficientnet_transfer"), base


def get_callbacks(model_name):
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    return [
        callbacks.ModelCheckpoint(f"{MODEL_DIR}/{model_name}_best.keras",
            monitor="val_accuracy", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
            restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
            patience=4, min_lr=1e-6, verbose=1),
    ]


def plot_history(h1, h2, model_name):
    acc  = h1.history["accuracy"]   + (h2.history["accuracy"]   if h2 else [])
    vacc = h1.history["val_accuracy"]+(h2.history["val_accuracy"]if h2 else [])
    loss = h1.history["loss"]       + (h2.history["loss"]        if h2 else [])
    vloss= h1.history["val_loss"]   + (h2.history["val_loss"]    if h2 else [])
    epochs = range(1, len(acc)+1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(epochs, acc,  "b-o", label="Train",      markersize=3)
    axes[0].plot(epochs, vacc, "r-o", label="Validation", markersize=3)
    axes[0].set_title(f"{model_name} — Accuracy (4 classes)"); axes[0].legend(); axes[0].grid(True)
    axes[1].plot(epochs, loss,  "b-o", label="Train",      markersize=3)
    axes[1].plot(epochs, vloss, "r-o", label="Validation", markersize=3)
    axes[1].set_title(f"{model_name} — Loss"); axes[1].legend(); axes[1].grid(True)
    plt.tight_layout()
    out = f"{RESULTS_DIR}/figures/{model_name}_training_curves.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150); plt.close()
    print(f"[PLOT] Courbes -> {out}")


def evaluate_on_test(model, test_gen, model_name):
    from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
    test_gen.reset()
    y_pred = np.argmax(model.predict(test_gen, verbose=0), axis=1)
    y_true = test_gen.classes

    print("\n" + "="*60)
    print(f"EVALUATION TEST — {model_name.upper()} — 4 CLASSES")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES_SHORT, digits=4))

    cm  = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES_SHORT).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {model_name} (4 classes)", fontsize=13)
    plt.tight_layout()
    out = f"{RESULTS_DIR}/confusion_matrix/{model_name}_cm.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150); plt.close()
    print(f"[PLOT] Matrice confusion -> {out}")


def train(model_name="mobilenet", epochs=30, fine_tune=True):
    meta = load_metadata()
    cw   = {int(k): v for k, v in meta["class_weights"].items()}

    print(f"\n[INFO] Class weights : {cw}")
    print(f"[INFO] Classes : {meta['classes']}\n")

    train_gen, val_gen, test_gen = get_generators(augment=True)

    if   model_name == "baseline":     model, base = build_baseline_cnn();   fine_tune = False
    elif model_name == "mobilenet":    model, base = build_mobilenet()
    elif model_name == "efficientnet": model, base = build_efficientnet()
    else: raise ValueError(f"Modele inconnu : {model_name}")

    model.compile(optimizer=optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    print(f"\n[TRAIN] Phase 1 — Entrainement tete ({epochs} epochs)...")
    h1 = model.fit(train_gen, epochs=epochs, validation_data=val_gen,
                   class_weight=cw, callbacks=get_callbacks(model_name))

    h2 = None
    if fine_tune and base is not None:
        print("\n[TRAIN] Phase 2 — Fine-tuning (30 dernieres couches)...")
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(optimizer=optimizers.Adam(1e-5),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        h2 = model.fit(train_gen, epochs=15, validation_data=val_gen,
                       class_weight=cw, callbacks=get_callbacks(model_name))

    save_path = f"{MODEL_DIR}/{model_name}_final.keras"
    model.save(save_path)
    print(f"\n[SAVE] Modele sauvegarde : {save_path}")

    plot_history(h1, h2, model_name)
    evaluate_on_test(model, test_gen, model_name)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      default="mobilenet",
                        choices=["baseline", "mobilenet", "efficientnet"])
    parser.add_argument("--epochs",     type=int, default=30)
    parser.add_argument("--no-finetune",action="store_true")
    args = parser.parse_args()
    train(model_name=args.model, epochs=args.epochs, fine_tune=not args.no_finetune)
