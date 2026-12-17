"""External test on PlantWild (data/meta_pw.csv): PlantVillage-only probes and few-shot adaptation
with PlantDoc training images as the field source. Adds results.json['ext']."""
import json, numpy as np, pandas as pd, sys, os
sys.argv = ['x']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiments as E

ROOT = E.ROOT; R = json.load(open(f'{ROOT}/results/results.json'))
meta, y_all, CLASSES, cid = E.meta, E.y_all, E.CLASSES, E.cid
pw = pd.read_csv(f'{ROOT}/data/meta_pw.csv'); y_pw = pw.label.map(cid).values
pv_tr = E.idx(src='pv', split='train')
pd_tr = np.array([i for i in E.idx(src='pd', split='train', view='whole') if meta.orig[i] in E.pd_keep])
KS = [1, 2, 4, 8, 16]; out = {'n': int(len(pw)), 'n_per_class_min': int(pw.groupby('label').size().min())}
rng = np.random.default_rng(11)
for b in E.BACKS:
    fp = f'{ROOT}/results/feat_pw_{b}.npy'
    if not os.path.exists(fp): continue
    F = E.norm(np.load(f'{ROOT}/results/feat_{b}.npy')); P = E.norm(np.load(fp)); lam = R['lam'][b]['lab']
    res = []; corr = []
    for s in range(E.SEEDS_E1):
        r = np.random.default_rng(s); tr = []
        for c in range(len(CLASSES)):
            ic = pv_tr[y_all[pv_tr] == c]; tr += list(r.choice(ic, min(E.N_LAB, len(ic)), replace=False))
        clf = E.fit(F[tr], y_all[tr], lam); Pr = clf.predict_proba(P); p = clf.classes_[Pr.argmax(1)]
        m = E.metrics(y_pw, p); m['top3'] = float((clf.classes_[np.argsort(-Pr, 1)[:, :3]] == y_pw[:, None]).any(1).mean())
        res.append(m); corr.append(p == y_pw)
    o = {'lab': E.summarise(res, np.array(corr), rng)}
    draws = {}
    for k in KS:
        for mode in ['field', 'lab+field', 'lab+field_w']: draws[f'{mode}|{k}'] = []
        for s in range(E.SEEDS_E3):
            r = np.random.default_rng(1000 + s); fs = []
            for c in range(len(CLASSES)):
                ic = pd_tr[y_all[pd_tr] == c]
                if len(ic): fs += list(r.choice(ic, min(k, len(ic)), replace=False))
            fs = np.array(fs); lab = []
            for c in range(len(CLASSES)):
                ic = pv_tr[y_all[pv_tr] == c]; lab += list(r.choice(ic, min(E.N_LAB, len(ic)), replace=False))
            lab = np.array(lab); X = np.concatenate([lab, fs])
            draws[f'field|{k}'].append(float((E.fit(F[fs], y_all[fs], lam).predict(P) == y_pw).mean()))
            draws[f'lab+field|{k}'].append(float((E.fit(F[X], y_all[X], lam).predict(P) == y_pw).mean()))
            w = np.concatenate([np.ones(len(lab)), np.full(len(fs), E.N_LAB / k)])
            draws[f'lab+field_w|{k}'].append(float((E.fit(F[X], y_all[X], lam, w=w).predict(P) == y_pw).mean()))
    o['fewshot'] = {kk: [float(np.mean(v)), float(np.std(v, ddof=1))] for kk, v in draws.items()}
    o['draws'] = draws
    o['field_full'] = float((E.fit(F[pd_tr], y_all[pd_tr], lam).predict(P) == y_pw).mean())
    out[b] = o
    print(b, 'lab', round(o['lab']['acc'][0], 3), 'k1 F/w', round(o['fewshot']['field|1'][0], 3), round(o['fewshot']['lab+field_w|1'][0], 3),
          'k16 F/LF/w', [round(o['fewshot'][f'{m}|16'][0], 3) for m in ['field', 'lab+field', 'lab+field_w']], 'full', round(o['field_full'], 3), flush=True)
R['ext'] = out
json.dump(R, open(f'{ROOT}/results/results.json', 'w'), indent=1)
