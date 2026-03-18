import shutil, random
from pathlib import Path

classes = {
    'squats_fissuration': 50,
    'flakings':           50,
    'spalling':           50,
    'shellings':          30,
}

dst = Path('data_processed/detection/images')
dst.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.JPEG', '.JPG', '.PNG'}

for cls, n in classes.items():
    imgs = [p for p in Path('data_grouped', cls).iterdir()
            if p.suffix in EXTENSIONS or p.suffix.lower() in EXTENSIONS]
    random.shuffle(imgs)
    count = 0
    for img in imgs[:n]:
        shutil.copy2(img, dst / img.name)
        count += 1
    print(f'[OK] {cls}: {count} images copiees')

total = len(list(dst.iterdir()))
print(f'\nTotal : {total} images dans data_processed/detection/images/')
