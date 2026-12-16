"""Add the fine-tuned MobileNetV3 runs (ft.py) to results.json and redo the Holm correction."""
import json, glob, numpy as np
from sklearn.metrics import f1_score
ROOT = __import__('os').environ.get('L2F_ROOT', '.'); NB = 2000
R = json.load(open(f'{ROOT}/results/results.json')); C = json.load(open(f'{ROOT}/results/e1_corr.json'))
def metrics(y, p): return dict(acc=float((y == p).mean()), f1=float(f1_score(y, p, average='macro', labels=np.unique(y))))
def boot(c, rng):
    n = len(c); bs = [c[rng.integers(0, n, n)].mean() for _ in range(NB)]; return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
rng = np.random.default_rng(7)
def pdiff(a, b):
    a, b = np.array(a), np.array(b); n = len(a); bs = np.array([(a[j] - b[j]).mean() for j in (rng.integers(0, n, n) for _ in range(10000))])
    return dict(diff=float(a.mean() - b.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                p=float(min(1, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))))
import pandas as pd, imagehash
from PIL import Image
runs = [json.load(open(f)) for f in sorted(glob.glob(f'{ROOT}/results/ft_mnv3_seed*.json'))]
# seed 0 was evaluated before conflicting-label duplicate groups were removed; restrict it to the current set
meta = pd.read_csv(f'{ROOT}/data/meta.csv'); keep = set(json.load(open(f'{ROOT}/results/pd_keep.json')))
pdm = meta[meta.src == 'pd'].copy(); pw = pdm[pdm.view == 'whole']
ph = {r.orig: str(imagehash.phash(Image.open(f'{ROOT}/data/img/{r.file}'))) for r in pw.itertuples()}
pdm['ph'] = pdm.orig.map(ph); old_keep = set(pdm[~pdm.duplicated(['ph', 'view'])].orig)
for r in runs:
    for k, v in [('pd_whole', 'whole'), ('pd_crop', 'crop')]:
        ids = list(pdm[(pdm.view == v)].orig)
        cur = [o for o in ids if o in keep]
        if len(r[k]['pred']) != len(cur):
            old = [o for o in ids if o in old_keep]; assert len(old) == len(r[k]['pred'])
            sel = [i for i, o in enumerate(old) if o in keep]
            r[k]['pred'] = [r[k]['pred'][i] for i in sel]; r[k]['true'] = [r[k]['true'][i] for i in sel]
R['ft'] = {'n_seeds': len(runs)}
for k in ['pv', 'pd_whole', 'pd_crop']:
    per = [metrics(np.array(r[k]['true']), np.array(r[k]['pred'])) for r in runs]
    corr = np.array([np.array(r[k]['true']) == np.array(r[k]['pred']) for r in runs])
    R['ft'][k] = {m: [float(np.mean([x[m] for x in per])), float(np.std([x[m] for x in per], ddof=1))] for m in per[0]}
    R['ft'][k]['acc_ci'] = boot(corr.mean(0), np.random.default_rng(5))
    if k != 'pv':
        best = max(C, key=lambda b: R['e1'][b][k]['acc'][0])
        R['paired'][f'{k}|{best}_vs_ft'] = pdiff(C[best][k], corr.mean(0))
        R['paired'][f'{k}|mobilenetv3_probe_vs_ft'] = pdiff(C['mobilenetv3'][k], corr.mean(0))
flat = []
for k, v in R['paired'].items():
    if v is None: continue
    if 'diff' in v: flat.append(v)
    else: flat += list(v.values())
order = sorted(range(len(flat)), key=lambda i: flat[i]['p']); m_ = len(flat); run = 0
for r_, i in enumerate(order):
    run = max(run, min(1.0, (m_ - r_) * flat[i]['p'])); flat[i]['p_holm'] = run
R['n_tests'] = m_
json.dump(R, open(f'{ROOT}/results/results.json', 'w'), indent=1); print('ft added', len(runs), 'tests', m_)
