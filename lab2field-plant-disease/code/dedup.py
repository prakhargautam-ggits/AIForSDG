"""Near-duplicate check between PlantDoc test and train images (pHash distance <= 4) -> data/pd_dups.csv."""
import pandas as pd, imagehash
from PIL import Image
m = pd.read_csv(__import__('os').environ.get('L2F_ROOT', '.') + '/data/meta.csv'); pd_ = m[(m.src == 'pd') & (m.view == 'whole')]
h = {r.file: imagehash.phash(Image.open(__import__('os').environ.get('L2F_ROOT', '.') + '/data/img/' + r.file)) for r in pd_.itertuples()}
tr = [f for f in h if '_train_' in f]; te = [f for f in h if '_test_' in f]
dup = [(a, b, h[a] - h[b]) for a in te for b in tr if h[a] - h[b] <= 4]
pd.DataFrame(dup, columns=['test', 'train', 'dist']).to_csv(__import__('os').environ.get('L2F_ROOT', '.') + '/data/pd_dups.csv', index=False)
print(len(dup), len({a for a, _, _ in dup}))
