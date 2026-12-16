"""Build the image pools used in the study.

PlantVillage (lab): official leaf-grouped train/test split (colour images), 27 classes
that also exist in PlantDoc. Train pool: up to 200 images per class; test pool: 40 per class.
PlantDoc (field): every image whose single label maps to one of the 27 classes, from the
official train and test splits; saved as whole image and as the annotated leaf crop.
Images are resized so the shorter side is 256 px.
"""
import io, json, random, zipfile, os, sys
import pyarrow.parquet as pq
import pandas as pd
from PIL import Image

ROOT = __import__('os').environ.get('L2F_ROOT', '.') + '/data'
OUT = f'{ROOT}/img'
MAP = {  # PlantDoc label -> PlantVillage class
 'Apple Scab Leaf': 'Apple___Apple_scab', 'Apple leaf': 'Apple___healthy',
 'Apple rust leaf': 'Apple___Cedar_apple_rust', 'Bell_pepper leaf': 'Pepper,_bell___healthy',
 'Bell_pepper leaf spot': 'Pepper,_bell___Bacterial_spot', 'Blueberry leaf': 'Blueberry___healthy',
 'Cherry leaf': 'Cherry_(including_sour)___healthy',
 'Corn Gray leaf spot': 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
 'Corn leaf blight': 'Corn_(maize)___Northern_Leaf_Blight', 'Corn rust leaf': 'Corn_(maize)___Common_rust_',
 'Peach leaf': 'Peach___healthy', 'Potato leaf early blight': 'Potato___Early_blight',
 'Potato leaf late blight': 'Potato___Late_blight', 'Raspberry leaf': 'Raspberry___healthy',
 'Soyabean leaf': 'Soybean___healthy', 'Squash Powdery mildew leaf': 'Squash___Powdery_mildew',
 'Strawberry leaf': 'Strawberry___healthy', 'Tomato Early blight leaf': 'Tomato___Early_blight',
 'Tomato Septoria leaf spot': 'Tomato___Septoria_leaf_spot', 'Tomato leaf': 'Tomato___healthy',
 'Tomato leaf bacterial spot': 'Tomato___Bacterial_spot', 'Tomato leaf late blight': 'Tomato___Late_blight',
 'Tomato leaf mosaic virus': 'Tomato___Tomato_mosaic_virus',
 'Tomato leaf yellow virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato mold leaf': 'Tomato___Leaf_Mold',
 'grape leaf': 'Grape___healthy', 'grape leaf black rot': 'Grape___Black_rot'}
CLASSES = sorted(set(MAP.values()))
LATE = 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot'


def shrink(im):
    im = im.convert('RGB'); w, h = im.size; s = 256 / min(w, h)
    if s < 1: im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return im


def main():
    os.makedirs(OUT, exist_ok=True); rows = []
    rng = random.Random(0)
    folder = {c: c for c in CLASSES}  # folder names in the zip equal the class names
    z = zipfile.ZipFile(f'{ROOT}/plantvillage/data.zip')
    for split, cap in [('train', 200), ('test', 40)]:
        paths = [p for p in open(f'{ROOT}/plantvillage/splits/color_{split}.txt').read().split('\n') if p]
        for c in CLASSES:
            if c == LATE: continue  # this class was added in a second pass (see below), kept for exact reproducibility
            ps = sorted(p for p in paths if p.split('/')[2] == folder[c]); rng.shuffle(ps)
            for i, p in enumerate(ps[:cap]):
                fn = f'pv_{split}_{CLASSES.index(c):02d}_{i:03d}.jpg'
                shrink(Image.open(io.BytesIO(z.read(p)))).save(f'{OUT}/{fn}', quality=95)
                rows.append(dict(file=fn, src='pv', split=split, view='whole', label=c, orig=p))
        print(split, 'done', flush=True)
    for split, files in [('train', ['train-00000-of-00002', 'train-00001-of-00002']), ('test', ['test-00000-of-00001'])]:
        for f in files:
            for r in pq.read_table(f'{ROOT}/plantdoc/data/{f}.parquet').to_pylist():
                cats = set(r['objects']['category'])
                if len(cats) != 1 or next(iter(cats)) not in MAP: continue
                cat = next(iter(cats)); im = Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')
                W, H = im.size
                # largest annotated leaf, 10% padding
                b = max(r['objects']['bbox'], key=lambda b: b[2] * b[3]); x, y, w, h = b
                px, py = 0.1 * w, 0.1 * h
                crop = im.crop((max(0, x - px), max(0, y - py), min(W, x + w + px), min(H, y + h + py)))
                base = f"pd_{split}_{files.index(f)}_{r['image_id']:05d}"
                shrink(im).save(f'{OUT}/{base}_w.jpg', quality=95)
                shrink(crop).save(f'{OUT}/{base}_c.jpg', quality=95)
                for v, fn in [('whole', f'{base}_w.jpg'), ('crop', f'{base}_c.jpg')]:
                    rows.append(dict(file=fn, src='pd', split=split, view=v, label=MAP[cat], orig=f"{f}:{r['image_id']}",
                                     box_frac=round(w * h / (W * H), 4)))
    # second pass: the corn grey-leaf-spot class (its own random generator, appended at the end)
    rng2 = random.Random(7)
    for split, cap in [('train', 200), ('test', 40)]:
        ps = sorted(p for p in open(f'{ROOT}/plantvillage/splits/color_{split}.txt').read().split('\n') if p and p.split('/')[2] == LATE)
        rng2.shuffle(ps)
        for i, p in enumerate(ps[:cap]):
            fn = f'pv_{split}_{CLASSES.index(LATE):02d}_{i:03d}.jpg'
            shrink(Image.open(io.BytesIO(z.read(p)))).save(f'{OUT}/{fn}', quality=95)
            rows.append(dict(file=fn, src='pv', split=split, view='whole', label=LATE, orig=p))
    df = pd.DataFrame(rows); df.to_csv(f'{ROOT}/meta.csv', index=False)
    print(df.groupby(['src', 'split', 'view']).size())


if __name__ == '__main__':
    main()
