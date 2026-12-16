"""Conventional baseline: end-to-end fine-tuning of ImageNet MobileNetV3-Large on the
same PlantVillage training draw used by the linear probes (100 images per class, seed s),
evaluated on PlantVillage test and on PlantDoc (whole image, leaf crop).
Usage: python ft.py <seed>
"""
import sys, json, time, numpy as np, pandas as pd, torch, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

torch.set_num_threads(2)
ROOT = __import__('os').environ.get('L2F_ROOT', '.'); seed = int(sys.argv[1]); torch.manual_seed(seed)
meta = pd.read_csv(f'{ROOT}/data/meta.csv')
CLASSES = sorted(meta.label.unique()); cid = {c: i for i, c in enumerate(CLASSES)}
y = meta.label.map(cid).values
pv_tr = np.where((meta.src == 'pv') & (meta.split == 'train'))[0]
r = np.random.default_rng(seed); tr = []
for c in range(len(CLASSES)):
    ic = pv_tr[y[pv_tr] == c]; tr += list(r.choice(ic, min(100, len(ic)), replace=False))
tr = np.array(tr)
mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
tf_tr = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                   T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.ToTensor(), T.Normalize(mean, std)])
tf_te = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])


class D(Dataset):
    def __init__(s, ix, tf): s.ix, s.tf = ix, tf
    def __len__(s): return len(s.ix)
    def __getitem__(s, i):
        j = s.ix[i]; return s.tf(Image.open(f'{ROOT}/data/img/{meta.file[j]}').convert('RGB')), y[j]


m = timm.create_model('mobilenetv3_large_100.ra_in1k', pretrained=True, num_classes=len(CLASSES))
opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)
EP = 8; dl = DataLoader(D(tr, tf_tr), batch_size=32, shuffle=True, num_workers=0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=EP * len(dl))
t0 = time.time()
for ep in range(EP):
    m.train(); tot = 0
    for x, t in dl:
        loss = torch.nn.functional.cross_entropy(m(x), t, label_smoothing=0.1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
    print(seed, ep, round(tot / len(dl), 3), round(time.time() - t0), flush=True)
m.eval(); out = {}
excl = set(json.load(open(f'{ROOT}/results/pd_keep.json')))
for k, ix in [('pv', np.where((meta.src == 'pv') & (meta.split == 'test'))[0]),
              ('pd_whole', np.where((meta.src == 'pd') & (meta.view == 'whole') & meta.orig.isin(excl))[0]),
              ('pd_crop', np.where((meta.src == 'pd') & (meta.view == 'crop') & meta.orig.isin(excl))[0])]:
    P = []
    with torch.inference_mode():
        for x, _ in DataLoader(D(ix, tf_te), batch_size=64): P.append(m(x).argmax(1).numpy())
    P = np.concatenate(P); out[k] = dict(acc=float((P == y[ix]).mean()), pred=P.tolist(), true=y[ix].tolist())
    print(seed, k, round(out[k]['acc'], 4), flush=True)
json.dump(out, open(f'{ROOT}/results/ft_mnv3_seed{seed}.json', 'w'))
