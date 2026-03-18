# Détection des Défauts de Rails — 4 Classes

## Dataset utilisé
| ID | Classe | Images | Composition |
|----|--------|--------|-------------|
| 0 | squats_fissuration | ~1840 | Squats + Cracks |
| 1 | flakings | 2800 | Flakings |
| 2 | spalling | 291 | Spalling |
| 3 | shellings | 180 | Shellings |

**Exclus** : Joints (11) et Grooves (8) — trop peu d'images

## Ordre d'exécution

```bash
# 1. Installer les dépendances
pip install opencv-python numpy pandas matplotlib scikit-learn tensorflow ultralytics tqdm jupyter
pip install labelImg

# 2. Placer les images dans data_raw/{Cracks,Flakings,Spalling,Shellings,Squats}/

# 3. Regrouper
python scripts/regroup_classes.py

# 4. Prétraiter
python scripts/preprocess_images.py

# 5. Split
python scripts/split_classification.py

# 6. Entraîner Classification
python scripts/train_classifier.py --model baseline --epochs 20 --no-finetune
python scripts/train_classifier.py --model mobilenet --epochs 30

# 7. Pré-annotation
python scripts/generate_candidate_boxes.py --samples 150 --visualize

# 8. Annoter manuellement : labelImg

# 9. Entraîner YOLO
python scripts/train_yolo.py --model yolov8n --epochs 100 --eval

# 10. Évaluation finale
python scripts/evaluate_models.py \
  --cls-models models/classification/baseline_final.keras \
               models/classification/mobilenet_final.keras
```
