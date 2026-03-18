import shutil, random
from pathlib import Path

imgs_dir  = Path('data_processed/detection/images')
lbls_src  = Path('dataset_detection/labels/train')  # source actuelle
temp_dir  = Path('dataset_detection/labels/_temp')   # dossier temporaire

# Créer dossier temporaire
temp_dir.mkdir(parents=True, exist_ok=True)

# Déplacer tous les labels vers temp
for lbl in lbls_src.glob('*.txt'):
    if lbl.name == 'classes.txt':
        continue
    shutil.move(str(lbl), temp_dir / lbl.name)

print(f'Labels déplacés vers temp : {len(list(temp_dir.glob("*.txt")))}')

# Associer chaque label à son image
annotated = []
for lbl in temp_dir.glob('*.txt'):
    found = None
    for ext in ['.jpg', '.jpeg', '.png', '.JPEG', '.JPG', '.PNG']:
        img = imgs_dir / (lbl.stem + ext)
        if img.exists():
            found = img
            break
    if found:
        annotated.append((found, lbl))

print(f'Images annotées trouvées : {len(annotated)}')

if len(annotated) == 0:
    print('[ERREUR] Aucune image trouvée.')
    exit()

random.shuffle(annotated)
n       = len(annotated)
n_train = int(n * 0.70)
n_val   = int(n * 0.20)

splits = {
    'train': annotated[:n_train],
    'val':   annotated[n_train:n_train+n_val],
    'test':  annotated[n_train+n_val:],
}

for split, pairs in splits.items():
    Path(f'dataset_detection/images/{split}').mkdir(parents=True, exist_ok=True)
    Path(f'dataset_detection/labels/{split}').mkdir(parents=True, exist_ok=True)
    for img, lbl in pairs:
        shutil.copy2(img, f'dataset_detection/images/{split}/{img.name}')
        shutil.copy2(lbl, f'dataset_detection/labels/{split}/{lbl.name}')
    print(f'[OK] {split:5s} : {len(pairs)} images')

# Supprimer le dossier temporaire
shutil.rmtree(temp_dir)

print(f'\nTotal : {n} images réparties')
print('Dataset YOLO prêt !')
