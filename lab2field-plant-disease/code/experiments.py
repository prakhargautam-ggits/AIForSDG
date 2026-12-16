"""All linear-probe experiments. Reads results/feat_*.npy, writes results/results.json.
E1 lab-only training -> PlantVillage test, PlantDoc (whole image, leaf crop)
E2 zero-shot (CLIP, BioCLIP text prompts) on PlantDoc
E3 few-shot field adaptation on the official PlantDoc test split
"""
import json, glob, os, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import warnings; warnings.filterwarnings('ignore')

ROOT = __import__('os').environ.get('L2F_ROOT', '.')
meta = pd.read_csv(f'{ROOT}/data/meta.csv')
CLASSES = sorted(meta.label.unique()); cid = {c: i for i, c in enumerate(CLASSES)}
y_all = meta.label.map(cid).values
BACKS = ['mobilenetv3', 'efficientnet_b0', 'resnet50', 'dinov2_s', 'dinov2_b', 'clip_b16', 'bioclip']
N_LAB, SEEDS_E1, SEEDS_E3, KS = 100, 5, 10, [1, 2, 4, 8, 16]
NB = 2000
NB_PAIRED = 10000

# PlantDoc de-duplication (perceptual hash): drop exact duplicates; for E3 drop test images
# that have a near-duplicate (pHash distance <= 4) in the PlantDoc train split.
import imagehash
from PIL import Image
pdw = meta[(meta.src == 'pd') & (meta.view == 'whole')]
ph = {r.orig: str(imagehash.phash(Image.open(f'{ROOT}/data/img/{r.file}'))) for r in pdw.itertuples()}
meta['phash'] = meta.orig.map(ph)
_pdm = meta[meta.src == 'pd']
_nlab = _pdm.groupby('phash').label.nunique()
conflict = set(_nlab[_nlab > 1].index)
first = ~_pdm.duplicated(['phash', 'view'])
pd_keep = set(_pdm[first & ~_pdm.phash.isin(conflict)].orig)
N_CONFLICT_GROUPS = len(conflict)
dups = pd.read_csv(f'{ROOT}/data/pd_dups.csv')
near = set(dups.test.str.replace('_w.jpg', '', regex=False))
json.dump(sorted(pd_keep), open(f'{ROOT}/results/pd_keep.json', 'w'))
meta['base'] = meta.file.str.replace(r'_[wc]\.jpg$', '', regex=True)


def idx(**kw):
    m = np.ones(len(meta), bool)
    for k, v in kw.items(): m &= (meta[k] == v).values
    return np.where(m)[0]


def norm(F): return F / np.linalg.norm(F, axis=1, keepdims=True)


LAMS = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]


def fit(X, y, lam, w=None):
    # mean-loss parameterisation: the penalty strength does not depend on how much
    # (weighted) data a training set contains, so different training sets are comparable
    sw = len(y) if w is None else float(np.sum(w))
    clf = LogisticRegression(C=1.0 / (lam * sw), max_iter=3000)
    clf.fit(X, y, sample_weight=w); return clf


def select_lam(X, y):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(3, shuffle=True, random_state=0); sc = []
    for lam in LAMS:
        a = [(fit(X[tr], y[tr], lam).predict(X[va]) == y[va]).mean() for tr, va in skf.split(X, y)]
        sc.append(np.mean(a))
    best = max(range(len(LAMS)), key=lambda i: (round(sc[i], 4), i))
    return LAMS[best], [float(x) for x in sc]


def metrics(y, p): return dict(acc=float((y == p).mean()), f1=float(f1_score(y, p, average='macro', labels=np.unique(y))))


def boot_ci(correct, rng):
    n = len(correct); bs = [correct[rng.integers(0, n, n)].mean() for _ in range(NB)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summarise(per_seed, correct_mat, rng):
    out = {}
    for k in per_seed[0]:
        v = np.array([s[k] for s in per_seed]); out[k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
    out['acc_ci'] = boot_ci(correct_mat.mean(0), rng)
    return out


def main():
    R = {'classes': CLASSES, 'e1': {}, 'e2': {}, 'e3': {}, 'info': {}, 'paired': {}, 'pred': {}}
    pv_tr, pv_te = idx(src='pv', split='train'), idx(src='pv', split='test')
    pd_all = {v: np.array([i for i in idx(src='pd', view=v) if meta.orig[i] in pd_keep]) for v in ['whole', 'crop']}
    pd_te = {v: np.array([i for i in idx(src='pd', split='test', view=v) if meta.base[i] not in near and meta.orig[i] in pd_keep]) for v in ['whole', 'crop']}
    pd_tr = {v: np.array([i for i in idx(src='pd', split='train', view=v) if meta.orig[i] in pd_keep]) for v in ['whole', 'crop']}
    R['n'] = dict(conflict_groups=N_CONFLICT_GROUPS, pv_train_pool=len(pv_tr), pv_test=len(pv_te), pd_all=len(pd_all['whole']),
                  pd_test=len(pd_te['whole']), pd_train=len(pd_tr['whole']),
                  pd_test_classes=int(len(np.unique(y_all[pd_te['whole']]))))
    for b in BACKS:
        fp = f'{ROOT}/results/feat_{b}.npy'
        if not os.path.exists(fp): continue
        F = norm(np.load(fp)); R['info'][b] = json.load(open(f'{ROOT}/results/info_{b}.json'))
        rng = np.random.default_rng(123)
        lam_lab, cv_lab = select_lam(F[pv_tr], y_all[pv_tr]); R.setdefault('lam', {})[b] = {'lab': lam_lab, 'cv_lab': cv_lab}
        # ---------- E1: lab-only training ----------
        res = {k: [] for k in ['pv', 'pd_whole', 'pd_crop']}; corr = {k: [] for k in res}
        for s in range(SEEDS_E1):
            r = np.random.default_rng(s); tr = []
            for c in range(len(CLASSES)):
                ic = pv_tr[y_all[pv_tr] == c]; tr += list(r.choice(ic, min(N_LAB, len(ic)), replace=False))
            tr = np.array(tr); clf = fit(F[tr], y_all[tr], lam_lab)
            for k, te in [('pv', pv_te), ('pd_whole', pd_all['whole']), ('pd_crop', pd_all['crop'])]:
                P = clf.predict_proba(F[te]); p = clf.classes_[P.argmax(1)]
                mm = metrics(y_all[te], p); top3 = clf.classes_[np.argsort(-P, 1)[:, :3]]
                mm['top3'] = float((top3 == y_all[te][:, None]).any(1).mean())
                res[k].append(mm); corr[k].append(p == y_all[te])
                if s == 0: R['pred'].setdefault(b, {})[k] = p.tolist()
        R['e1'][b] = {k: summarise(res[k], np.array(corr[k]), rng) for k in res}
        R['e1'][b]['_corr'] = {k: np.array(corr[k]).mean(0).tolist() for k in res}
        # ---------- E3: few-shot field adaptation (official PlantDoc test) ----------
        e3 = {}
        for view in ['whole', 'crop']:
            te, trp = pd_te[view], pd_tr[view]
            lam_f = lam_lab  # chosen on PlantVillage only: realistic when few field labels exist
            for k in KS:
                rs = {'field': [], 'lab+field': [], 'lab+field_w': []}
                for s in range(SEEDS_E3):
                    r = np.random.default_rng(1000 + s); fs = []
                    for c in range(len(CLASSES)):
                        ic = trp[y_all[trp] == c]
                        if len(ic): fs += list(r.choice(ic, min(k, len(ic)), replace=False))
                    fs = np.array(fs); lab = []
                    for c in range(len(CLASSES)):
                        ic = pv_tr[y_all[pv_tr] == c]; lab += list(r.choice(ic, min(N_LAB, len(ic)), replace=False))
                    lab = np.array(lab)
                    rs['field'].append(metrics(y_all[te], fit(F[fs], y_all[fs], lam_f).predict(F[te])))
                    X = np.concatenate([lab, fs])
                    rs['lab+field'].append(metrics(y_all[te], fit(F[X], y_all[X], lam_f).predict(F[te])))
                    w = np.concatenate([np.ones(len(lab)), np.full(len(fs), N_LAB / k)])
                    rs['lab+field_w'].append(metrics(y_all[te], fit(F[X], y_all[X], lam_f, w=w).predict(F[te])))
                for m in rs:
                    a = np.array([x['acc'] for x in rs[m]]); f = np.array([x['f1'] for x in rs[m]])
                    R.setdefault('e3_draws', {}).setdefault(b, {})[f'{view}|{m}|{k}'] = a.tolist()
                    e3[f'{view}|{m}|{k}'] = dict(acc=[float(a.mean()), float(a.std(ddof=1))], f1=[float(f.mean()), float(f.std(ddof=1))])
            # lab-only (k=0) and full PlantDoc train on the same test set
            p0 = []
            for s in range(SEEDS_E1):
                r = np.random.default_rng(s); lab = []
                for c in range(len(CLASSES)):
                    ic = pv_tr[y_all[pv_tr] == c]; lab += list(r.choice(ic, min(N_LAB, len(ic)), replace=False))
                p0.append(metrics(y_all[te], fit(F[lab], y_all[lab], lam_f).predict(F[te])))
            e3[f'{view}|lab|0'] = dict(acc=[float(np.mean([x['acc'] for x in p0])), float(np.std([x['acc'] for x in p0], ddof=1))],
                                       f1=[float(np.mean([x['f1'] for x in p0])), float(np.std([x['f1'] for x in p0], ddof=1))])
            pf = fit(F[trp], y_all[trp], lam_f).predict(F[te]); e3[f'{view}|field_full|{len(trp)}'] = metrics(y_all[te], pf)
        R['e3'][b] = e3
        # ---------- E4: train on background-removed (segmented) PlantVillage ----------
        fs_ = f'{ROOT}/results/feat_seg_{b}.npy'
        if os.path.exists(fs_):
            ms = pd.read_csv(f'{ROOT}/data/meta_seg.csv'); S = norm(np.load(fs_)); ys = ms.label.map(cid).values
            str_ = np.where(ms.split == 'train')[0]; ste = np.where(ms.split == 'test')[0]
            lam_seg, _ = select_lam(S[str_], ys[str_]); R['lam'][b]['seg'] = lam_seg
            res4 = {k: [] for k in ['pv_seg', 'pv', 'pd_whole', 'pd_crop']}; corr4 = {k: [] for k in res4}
            for s in range(SEEDS_E1):
                r = np.random.default_rng(s); tr = []
                for c in range(len(CLASSES)):
                    ic = str_[ys[str_] == c]; tr += list(r.choice(ic, min(N_LAB, len(ic)), replace=False))
                clf = fit(S[tr], ys[tr], lam_seg)
                for k, XX, yy in [('pv_seg', S[ste], ys[ste]), ('pv', F[pv_te], y_all[pv_te]),
                                  ('pd_whole', F[pd_all['whole']], y_all[pd_all['whole']]), ('pd_crop', F[pd_all['crop']], y_all[pd_all['crop']])]:
                    p = clf.predict(XX); res4[k].append(metrics(yy, p)); corr4[k].append(p == yy)
            R.setdefault('e4', {})[b] = {k: summarise(res4[k], np.array(corr4[k]), rng) for k in res4}
            for v in ['pd_whole', 'pd_crop']:
                R['paired'][f'seg_vs_color|{v}|{b}'] = None
                R['e4'][b]['_corr_' + v] = np.array(corr4[v]).mean(0).tolist()
        print(b, 'PV', round(R['e1'][b]['pv']['acc'][0], 3), 'PDw', round(R['e1'][b]['pd_whole']['acc'][0], 3),
              'PDc', round(R['e1'][b]['pd_crop']['acc'][0], 3), 'k8 lab+field crop', round(e3['crop|lab+field|8']['acc'][0], 3), flush=True)
    # ---------- E2: zero-shot ----------
    R['e2'] = zeroshot(pd_all)
    # ---------- paired bootstrap of key differences (image-level correctness averaged over seeds) ----------
    rng = np.random.default_rng(7)
    def pdiff(a, b):
        a, b = np.array(a), np.array(b); n = len(a); d = a.mean() - b.mean()
        bs = [(a[j] - b[j]).mean() for j in (rng.integers(0, n, n) for _ in range(NB_PAIRED))]
        return dict(diff=float(d), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    p=float(min(1, 2 * min(np.mean(np.array(bs) <= 0), np.mean(np.array(bs) >= 0)))))
    got = [b for b in BACKS if b in R['e1']]
    for v in ['pd_whole', 'pd_crop']:
        best = max(got, key=lambda b: R['e1'][b][v]['acc'][0])
        R['paired'][f'{v}|best={best}'] = {b: pdiff(R['e1'][best]['_corr'][v], R['e1'][b]['_corr'][v]) for b in got if b != best}
    for b in got:
        R['paired'][f'crop_vs_whole|{b}'] = pdiff(R['e1'][b]['_corr']['pd_crop'], R['e1'][b]['_corr']['pd_whole'])
    for b in R.get('e4', {}):
        for v in ['pd_whole', 'pd_crop']:
            R['paired'][f'seg_vs_color|{v}|{b}'] = pdiff(R['e4'][b].pop('_corr_' + v), R['e1'][b]['_corr'][v])
    R['e1_corr'] = {b: R['e1'][b].pop('_corr') for b in got}
    json.dump(R['e1_corr'], open(f'{ROOT}/results/e1_corr.json', 'w'))
    # fine-tuned baseline is added afterwards by addft.py
    R.pop('e1_corr', None)
    # Holm correction over every paired test reported
    flat = []
    for k, v in R['paired'].items():
        if v is None: continue
        if 'diff' in v: flat.append((v, v['p']))
        else: flat += [(vv, vv['p']) for vv in v.values()]
    order = sorted(range(len(flat)), key=lambda i: flat[i][1]); m_ = len(flat); run = 0
    for r_, i in enumerate(order):
        run = max(run, min(1.0, (m_ - r_) * flat[i][1])); flat[i][0]['p_holm'] = run
    R['n_tests'] = m_
    json.dump(R, open(f'{ROOT}/results/results.json', 'w'), indent=1)


def zeroshot(pd_all):
    import torch, open_clip
    out = {}
    crop = lambda c: c.split('___')[0].replace('_(including_sour)', '').replace('(maize)', '').replace(',_bell', ' bell').replace('_', ' ').strip().replace('Pepper bell', 'bell pepper')
    def dis(c):
        d = c.split('___')[1].replace('_', ' ').strip()
        return None if d == 'healthy' else d.replace('Cercospora leaf spot Gray leaf spot', 'Cercospora gray leaf spot').replace('Spider mites Two-spotted spider mite', 'spider mites')
    art = lambda w: 'an' if w[0] in 'aeiou' else 'a'
    prompts = [f'a photo of a healthy {crop(c).lower()} leaf.' if dis(c) is None else
               f'a photo of {art(crop(c).lower())} {crop(c).lower()} leaf with {dis(c)}.' for c in CLASSES]
    for name, arch, tag in [('clip_b16', 'ViT-B-16', 'openai'), ('bioclip', 'hf-hub:imageomics/bioclip', None)]:
        fp = f'{ROOT}/results/feat_{name}.npy'
        if not os.path.exists(fp): continue
        m = open_clip.create_model_and_transforms(arch, pretrained=tag)[0] if tag else open_clip.create_model_and_transforms(arch)[0]
        tok = open_clip.get_tokenizer(arch)
        with torch.inference_mode(): T = m.encode_text(tok(prompts)).float().numpy()
        T = norm(T); F = norm(np.load(fp))
        out[name] = {}
        for v in ['whole', 'crop']:
            te = pd_all[v]; p = (F[te] @ T.T).argmax(1); out[name][f'pd_{v}'] = metrics(y_all[te], p)
        te = idx(src='pv', split='test'); out[name]['pv'] = metrics(y_all[te], (F[te] @ T.T).argmax(1))
    out['prompts'] = prompts
    return out


if __name__ == '__main__':
    main()
