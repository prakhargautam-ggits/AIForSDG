"""External in-the-wild test set from PlantWild (v1): the 27 classes shared with PlantVillage/PlantDoc.
Images that duplicate any PlantDoc image (pHash distance <= 4) or appear twice within PlantWild
with conflicting labels are removed. Writes data/meta_pw.csv and data/img/pw_*.jpg."""
import io, os, zipfile, collections, pandas as pd, imagehash
from PIL import Image
import sys; sys.path.insert(0, os.path.dirname(__file__))
from prep import shrink

ROOT = os.environ.get('L2F_ROOT', __import__('os').environ.get('L2F_ROOT', '.'))
PWMAP = {'apple scab': 'Apple___Apple_scab', 'apple leaf': 'Apple___healthy', 'apple rust': 'Apple___Cedar_apple_rust',
 'bell pepper leaf': 'Pepper,_bell___healthy', 'bell pepper leaf spot': 'Pepper,_bell___Bacterial_spot',
 'blueberry leaf': 'Blueberry___healthy', 'cherry leaf': 'Cherry_(including_sour)___healthy',
 'corn gray leaf spot': 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'corn northern leaf blight': 'Corn_(maize)___Northern_Leaf_Blight',
 'corn rust': 'Corn_(maize)___Common_rust_', 'peach leaf': 'Peach___healthy', 'potato early blight': 'Potato___Early_blight',
 'potato late blight': 'Potato___Late_blight', 'raspberry leaf': 'Raspberry___healthy', 'soybean leaf': 'Soybean___healthy',
 'squash powdery mildew': 'Squash___Powdery_mildew', 'strawberry leaf': 'Strawberry___healthy', 'tomato early blight': 'Tomato___Early_blight',
 'tomato septoria leaf spot': 'Tomato___Septoria_leaf_spot', 'tomato leaf': 'Tomato___healthy', 'tomato bacterial leaf spot': 'Tomato___Bacterial_spot',
 'tomato late blight': 'Tomato___Late_blight', 'tomato mosaic virus': 'Tomato___Tomato_mosaic_virus',
 'tomato yellow leaf curl virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'tomato leaf mold': 'Tomato___Leaf_Mold',
 'grape leaf': 'Grape___healthy', 'grape black rot': 'Grape___Black_rot'}


def main():
    z = zipfile.ZipFile(f'{ROOT}/data/plantwild/plantwild.zip')
    meta = pd.read_csv(f'{ROOT}/data/meta.csv')
    pdw = meta[(meta.src == 'pd') & (meta.view == 'whole')]
    pd_hash = [imagehash.phash(Image.open(f'{ROOT}/data/img/{f}')) for f in pdw.file]
    rows = []; n_raw = collections.Counter()
    for n in sorted(z.namelist()):
        parts = n.split('/')
        if len(parts) != 4 or not parts[3] or parts[2] not in PWMAP: continue
        try: im = shrink(Image.open(io.BytesIO(z.read(n))))
        except Exception: continue
        n_raw[parts[2]] += 1
        h = imagehash.phash(im)
        if min(h - q for q in pd_hash) <= 4: continue  # also present in PlantDoc
        fn = f'pw_{len(rows):05d}.jpg'; im.save(f'{ROOT}/data/img/{fn}', quality=95)
        rows.append(dict(file=fn, src='pw', split='test', view='whole', label=PWMAP[parts[2]], orig=n, phash=str(h)))
    df = pd.DataFrame(rows)
    nl = df.groupby('phash').label.nunique(); bad = set(nl[nl > 1].index)
    df = df[~df.phash.isin(bad)].drop_duplicates('phash').drop(columns='phash')
    df.to_csv(f'{ROOT}/data/meta_pw.csv', index=False)
    print('raw', sum(n_raw.values()), 'kept', len(df)); print(df.groupby('label').size().describe())


if __name__ == '__main__':
    main()
