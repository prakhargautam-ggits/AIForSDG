"""Extra analyses added after review (cached features only; adds keys to results.json):
- zs_ens: zero-shot CLIP/BioCLIP with an ensemble of prompt templates
- perclass: per-class recall on whole PlantDoc images for DINOv2 ViT-B/14, (a) PlantVillage-only probe
  (mean over the five E1 draws) and (b) probe trained on the complete PlantDoc training split
- sd_ranges: range of across-draw SDs in the few-shot experiments
"""
import json, numpy as np, pandas as pd, torch, open_clip, sys
sys.argv = ['x']
sys.path.insert(0, __import__('os').environ.get('L2F_ROOT', '.') + '/code')
import experiments as E  # reuses data loading, splits and helpers (does not run main)

ROOT = E.ROOT; R = json.load(open(f'{ROOT}/results/results.json'))
meta, y_all, CLASSES = E.meta, E.y_all, E.CLASSES
pd_keep = E.pd_keep
pd_all = {v: np.array([i for i in E.idx(src='pd', view=v) if meta.orig[i] in pd_keep]) for v in ['whole', 'crop']}
pv_tr = E.idx(src='pv', split='train'); pv_te = E.idx(src='pv', split='test')
pd_tr = np.array([i for i in E.idx(src='pd', split='train', view='whole') if meta.orig[i] in pd_keep])
pd_te = np.array([i for i in E.idx(src='pd', split='test', view='whole') if meta.base[i] not in E.near and meta.orig[i] in pd_keep])

# ---- zero-shot prompt ensemble ----
def crop(c): return c.split('___')[0].replace('_(including_sour)', '').replace('(maize)', '').replace(',_bell', ' bell').replace('_', ' ').strip().replace('Pepper bell', 'bell pepper').lower()
def dis(c):
    d = c.split('___')[1].replace('_', ' ').strip()
    return None if d == 'healthy' else d.replace('Cercospora leaf spot Gray leaf spot', 'Cercospora gray leaf spot')
T_D = ['a photo of a {c} leaf with {d}.', 'a close-up photo of a {c} leaf infected with {d}.', '{d} on a {c} plant.',
       'a {c} leaf showing symptoms of {d}.', 'a photo of {d}, a disease of {c}.']
T_H = ['a photo of a healthy {c} leaf.', 'a close-up photo of a healthy {c} leaf.', 'a healthy {c} plant.',
       'a {c} leaf with no disease.', 'a photo of a green, healthy {c} leaf.']
out = {'templates_disease': T_D, 'templates_healthy': T_H}
for name, arch, tag in [('clip_b16', 'ViT-B-16', 'openai'), ('bioclip', 'hf-hub:imageomics/bioclip', None)]:
    m = open_clip.create_model_and_transforms(arch, pretrained=tag)[0] if tag else open_clip.create_model_and_transforms(arch)[0]
    tok = open_clip.get_tokenizer(arch); emb = []
    with torch.inference_mode():
        for c in CLASSES:
            ps = [t.format(c=crop(c)) for t in T_H] if dis(c) is None else [t.format(c=crop(c), d=dis(c)) for t in T_D]
            e = m.encode_text(tok(ps)).float().numpy(); e /= np.linalg.norm(e, axis=1, keepdims=True)
            v = e.mean(0); emb.append(v / np.linalg.norm(v))
    T = np.array(emb); F = E.norm(np.load(f'{ROOT}/results/feat_{name}.npy'))
    out[name] = {}
    for k, te in [('pd_whole', pd_all['whole']), ('pd_crop', pd_all['crop']), ('pv', pv_te)]:
        out[name][k] = E.metrics(y_all[te], (F[te] @ T.T).argmax(1))
R['zs_ens'] = out

# ---- per-class recall, DINOv2 ViT-B/14, whole images ----
F = E.norm(np.load(f'{ROOT}/results/feat_dinov2_b.npy')); lam = R['lam']['dinov2_b']['lab']
te = pd_te; rec_lab = np.zeros(len(CLASSES));
for s in range(E.SEEDS_E1):
    r = np.random.default_rng(s); tr = []
    for c in range(len(CLASSES)):
        ic = pv_tr[y_all[pv_tr] == c]; tr += list(r.choice(ic, min(E.N_LAB, len(ic)), replace=False))
    p = E.fit(F[tr], y_all[tr], lam).predict(F[te])
    for c in range(len(CLASSES)): rec_lab[c] += (p[y_all[te] == c] == c).mean() / E.SEEDS_E1
pf = E.fit(F[pd_tr], y_all[pd_tr], lam).predict(F[pd_te])
rec_field = np.array([(pf[y_all[pd_te] == c] == c).mean() if (y_all[pd_te] == c).any() else np.nan for c in range(len(CLASSES))])
n_te = [int((y_all[pd_te] == c).sum()) for c in range(len(CLASSES))]; n_all = [int((y_all[te] == c).sum()) for c in range(len(CLASSES))]
R['perclass'] = {'classes': CLASSES, 'recall_lab_test': rec_lab.tolist(), 'n_all': n_all,
                 'recall_fieldfull_test': [None if np.isnan(x) else float(x) for x in rec_field], 'n_test': n_te}

# ---- SD ranges in few-shot ----
sds = {v: [R['e3'][b][f'{v}|{m}|{k}']['acc'][1] for b in R['e3'] for m in ['field', 'lab+field', 'lab+field_w'] for k in [1, 2, 4, 8, 16]] for v in ['whole', 'crop']}
R['sd_ranges'] = {v: [float(min(x)), float(max(x))] for v, x in sds.items()}
json.dump(R, open(f'{ROOT}/results/results.json', 'w'), indent=1)
print(json.dumps({k: R['zs_ens'][k] for k in ['clip_b16', 'bioclip']}), R['sd_ranges'])
print([(c[:28], round(a, 2), None if b is None else round(b, 2), n) for c, a, b, n in zip(CLASSES, rec_lab, R['perclass']['recall_fieldfull_test'], n_te)])
