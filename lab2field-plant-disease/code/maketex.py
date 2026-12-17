"""Write paper/numbers.tex (macros) and paper/tables.tex from results/results.json."""
import json, re
import numpy as np
from scipy.stats import spearmanr
ROOT = __import__('os').environ.get('L2F_ROOT', '.')
R = json.load(open(f'{ROOT}/results/results.json'))
NAMES = {'mobilenetv3': 'MobileNetV3-L', 'efficientnet_b0': 'EfficientNet-B0', 'resnet50': 'ResNet-50',
         'dinov2_s': 'DINOv2 ViT-S/14', 'dinov2_b': 'DINOv2 ViT-B/14', 'clip_b16': 'CLIP ViT-B/16', 'bioclip': 'BioCLIP ViT-B/16'}
GROUP = {'mobilenetv3': 'Supervised CNN', 'efficientnet_b0': 'Supervised CNN', 'resnet50': 'Supervised CNN',
         'dinov2_s': 'Self-supervised', 'dinov2_b': 'Self-supervised', 'clip_b16': 'Language-supervised', 'bioclip': 'Language-supervised'}
tag = {'mobilenetv3': 'Mnv', 'efficientnet_b0': 'Eff', 'resnet50': 'Res', 'dinov2_s': 'DinoS', 'dinov2_b': 'DinoB', 'clip_b16': 'Clip', 'bioclip': 'Bio'}
B = [b for b in NAMES if b in R['e1']]
p = lambda x: f'{100 * x:.1f}'
sgn = lambda x: f"{100 * x:+.1f}".replace('-', '$-$')
KL = "ABCDEFGHIJKLMNOPQ"
mac = {}
def M(k, v): mac[k] = v

n = R['n']
M('NpdAll', f"{n['pd_all']:,}"); M('NpdTest', str(n['pd_test'])); M('NpdTrain', f"{n['pd_train']:,}")
M('NpvPool', f"{n['pv_train_pool']:,}"); M('NpvTest', f"{n['pv_test']:,}"); M('NConflict', str(n.get('conflict_groups', 0)))
for b in B:
    t = tag[b]; e = R['e1'][b]
    for k, kk in [('pv', 'Pv'), ('pd_whole', 'Whole'), ('pd_crop', 'Crop')]:
        M(f'{t}{kk}', p(e[k]['acc'][0])); M(f'{t}{kk}Fone', p(e[k]['f1'][0])); M(f'{t}{kk}Top', p(e[k]['top3'][0]))
        M(f'{t}{kk}Lo', p(e[k]['acc_ci'][0])); M(f'{t}{kk}Hi', p(e[k]['acc_ci'][1]))
    M(f'{t}Lat', f"{R['info'][b]['latency_ms']:.0f}"); M(f'{t}Par', f"{R['info'][b]['params_M']:.1f}")
    e3 = R['e3'][b]
    for v, vv in [('whole', 'W'), ('crop', 'C')]:
        for mode, mm in [('field', 'F'), ('lab+field', 'LF'), ('lab+field_w', 'LFw')]:
            for k in [1, 2, 4, 8, 16]:
                M(f'{t}{vv}{mm}{KL[k]}', p(e3[f'{v}|{mode}|{k}']['acc'][0]))
        M(f'{t}{vv}Lab', p(e3[f'{v}|lab|0']['acc'][0]))
        ks = [1, 2, 4, 8, 16]; fo = [e3[f'{v}|field|{k}']['acc'][0] for k in ks]; l0 = e3[f'{v}|lab|0']['acc'][0]
        keq = '$<$1' if l0 < fo[0] else '$>$16'
        for i in range(4):
            if fo[i] <= l0 <= fo[i + 1]: keq = f"{2 ** (np.log2(ks[i]) + (l0 - fo[i]) / (fo[i + 1] - fo[i])):.1f}"
        M(f'{t}{vv}Keq', keq)
        full = [x for x in e3 if x.startswith(f'{v}|field_full')][0]; M(f'{t}{vv}Full', p(e3[full]['acc']))
        if 'e3_draws' in R:
            D = R['e3_draws'][b]
            for k in [1, 16]:
                d = np.array(D[f'{v}|lab+field_w|{k}']) - np.array(D[f'{v}|field|{k}'])
                M(f'{t}{vv}Dw{KL[k]}', sgn(d.mean())); M(f'{t}{vv}Dw{KL[k]}Pos', str(int((d > 0).sum())))
    if 'e4' in R and b in R['e4']:
        for k, kk in [('pv_seg', 'SegSeg'), ('pv', 'SegPv'), ('pd_whole', 'SegWhole'), ('pd_crop', 'SegCrop')]:
            M(f'{t}{kk}', p(R['e4'][b][k]['acc'][0]))
for b in ['clip_b16', 'bioclip']:
    if b in R['e2']:
        for k, kk in [('pd_whole', 'Whole'), ('pd_crop', 'Crop'), ('pv', 'Pv')]:
            M(f'Zs{tag[b]}{kk}', p(R['e2'][b][k]['acc']))
M('ZsPrompt', R['e2']['prompts'][R['classes'].index('Tomato___Septoria_leaf_spot')] if 'prompts' in R['e2'] else '')
if 'ft' in R:
    for k, kk in [('pv', 'Pv'), ('pd_whole', 'Whole'), ('pd_crop', 'Crop')]:
        M(f'Ft{kk}', p(R['ft'][k]['acc'][0])); M(f'Ft{kk}Sd', p(R['ft'][k]['acc'][1])); M(f'Ft{kk}Fone', p(R['ft'][k]['f1'][0]))
        M(f'Ft{kk}Lo', p(R['ft'][k]['acc_ci'][0])); M(f'Ft{kk}Hi', p(R['ft'][k]['acc_ci'][1]))
P = R['paired']
for b in B:
    t = tag[b]
    d = P[f'crop_vs_whole|{b}']; M(f'{t}DCrop', sgn(d['diff'])); M(f'{t}DCropAbs', f"{abs(100 * d['diff']):.1f}"); M(f'{t}DCropP', f"{d['p_holm']:.3f}")
    for v, vv in [('pd_crop', 'C'), ('pd_whole', 'W')]:
        k = f'seg_vs_color|{v}|{b}'
        if k in P:
            d = P[k]; M(f'{t}DSeg{vv}', sgn(d['diff'])); M(f'{t}DSeg{vv}Abs', f"{abs(100 * d['diff']):.1f}"); M(f'{t}DSeg{vv}P', f"{d['p_holm']:.3f}")
for v, vv in [('pd_whole', 'W'), ('pd_crop', 'C')]:
    k = [x for x in P if x.startswith(v + '|best=')][0]; best = k.split('=')[1]
    sec = min(P[k], key=lambda b: P[k][b]['diff'])
    M(f'Best{vv}', NAMES[best]); M(f'Second{vv}', NAMES[sec])
    M(f'Gap{vv}', f"{round(100 * R['e1'][best][v]['acc'][0], 1) - round(100 * R['e1'][sec][v]['acc'][0], 1):.1f}")
    M(f'Gap{vv}P', f"{P[k][sec]['p_holm']:.3f}")
    for name, key in [('GapFt', f'{v}|{best}_vs_ft'), ('ProbeFt', f'{v}|mobilenetv3_probe_vs_ft')]:
        if key in P:
            d = P[key]; M(f'{name}{vv}', sgn(d['diff']) if name == 'ProbeFt' else f"{round(100 * R['e1'][best][v]['acc'][0], 1) - round(100 * R['ft'][v]['acc'][0], 1):.1f}")
            M(f'{name}{vv}Lo', f"{100 * d['ci'][0]:.1f}".replace('-', '$-$')); M(f'{name}{vv}Hi', f"{100 * d['ci'][1]:.1f}".replace('-', '$-$'))
            M(f'{name}{vv}P', f"{d.get('p_holm', d['p']):.3f}")
if 'bioclip' in B:
    e3 = R['e3']['bioclip']; full = [x for x in e3 if x.startswith('crop|field_full')][0]
    M('BioGapFull', f"{round(100 * e3[full]['acc'], 1) - round(100 * e3['crop|lab+field_w|16']['acc'][0], 1):.1f}")
for v, vv in [('pd_whole', 'W'), ('pd_crop', 'C')]:
    r = spearmanr([R['e1'][b]['pv']['acc'][0] for b in B], [R['e1'][b][v]['acc'][0] for b in B])
    M(f'RankRho{vv}', f"{r[0]:.2f}"); M(f'RankRho{vv}P', f"{r[1]:.3f}")
M('NTests', str(R.get('n_tests', 0)))
M('MaxSd', f"{max(100 * R['e1'][b][k]['acc'][1] for b in B for k in ['pv', 'pd_whole', 'pd_crop']):.1f}")
pvs = [R['e1'][b]['pv']['acc'][0] for b in B]; M('PvMin', p(min(pvs))); M('PvMax', p(max(pvs)))
fw = [R['e1'][b]['pd_whole']['acc'][0] for b in B]; M('FieldSpread', f"{round(100 * max(fw), 1) - round(100 * min(fw), 1):.1f}")
with open(f'{ROOT}/paper/numbers.tex', 'w') as f:
    for k, v in mac.items(): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')

# ---------------- Table I ----------------
rows = []; last = None
for b in B:
    e = R['e1'][b]; g = GROUP[b]
    if g != last: rows.append(f'\\multicolumn{{9}}{{l}}{{\\emph{{{g}}}}}\\\\'); last = g
    seg = p(R['e4'][b]['pd_crop']['acc'][0]) if 'e4' in R and b in R['e4'] else '--'
    rows.append(f"{NAMES[b]} & {R['info'][b]['params_M']:.1f} & {R['info'][b]['latency_ms']:.0f} & {p(e['pv']['acc'][0])} & "
                f"{p(e['pd_whole']['acc'][0])} ({p(e['pd_whole']['acc_ci'][0])}--{p(e['pd_whole']['acc_ci'][1])}) & "
                f"{p(e['pd_crop']['acc'][0])} ({p(e['pd_crop']['acc_ci'][0])}--{p(e['pd_crop']['acc_ci'][1])}) & "
                f"{p(e['pd_whole']['f1'][0])} & {p(e['pd_whole']['top3'][0])} & {seg}\\\\")
if 'ft' in R:
    f_ = R['ft']
    rows.append('\\multicolumn{9}{l}{\\emph{End-to-end fine-tuning (reference)}}\\\\')
    rows.append(f"MobileNetV3-L (FT) & 4.2 & {R['info']['mobilenetv3']['latency_ms']:.0f} & {p(f_['pv']['acc'][0])} & "
                f"{p(f_['pd_whole']['acc'][0])} ({p(f_['pd_whole']['acc_ci'][0])}--{p(f_['pd_whole']['acc_ci'][1])}) & "
                f"{p(f_['pd_crop']['acc'][0])} ({p(f_['pd_crop']['acc_ci'][0])}--{p(f_['pd_crop']['acc_ci'][1])}) & "
                f"{p(f_['pd_whole']['f1'][0])} & -- & --\\\\")
t1 = r"""\begin{table*}[t]
\centering
\caption{Training on PlantVillage only. Accuracy (\%) on the PlantVillage test images and on all \NpdAll{} de-duplicated PlantDoc field images, mean over five training draws (three for the fine-tuned model) with 95\% bootstrap confidence intervals; the standard deviation across draws is at most \MaxSd{} points. Params: encoder parameters (millions); Lat.: single-image CPU latency (ms, two threads, indicative); F1 and Top-3: macro-F1 and top-3 accuracy on whole field images; Seg.: leaf-crop accuracy when the classifier is trained on background-removed PlantVillage images.}
\label{tab:main}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrccrrr}
\toprule
Encoder & Params & Lat. & PlantVillage & PlantDoc whole image & PlantDoc leaf crop & F1 & Top-3 & Seg. \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
# ---------------- Table II ----------------
rows = []
MODES = ['field', 'lab+field', 'lab+field_w']
bold = lambda s_: f'\\textbf{{{s_}}}'
for b in B:
    e = R['e3'][b]; t = tag[b]; cells = []
    for k in [1, 4, 16]:
        vals = {m: e[f'crop|{m}|{k}']['acc'] for m in MODES}; top = max(vals[m][0] for m in MODES)
        for m in MODES:
            v = p(vals[m][0]); v = bold(v) if abs(vals[m][0] - top) < 1e-9 else v
            cells.append(f'{v}$\\pm${100 * vals[m][1]:.1f}')
    wf, ww = e['whole|field|16']['acc'], e['whole|lab+field_w|16']['acc']
    wc = [(bold(p(x[0])) if x[0] == max(wf[0], ww[0]) else p(x[0])) + f'$\\pm${100 * x[1]:.1f}' for x in (wf, ww)]
    rows.append(f"{NAMES[b]} & {p(e['crop|lab|0']['acc'][0])} & " + ' & '.join(cells)
                + f" & {mac[t + 'CFull']} & {mac[t + 'CKeq']} & " + ' & '.join(wc) + f" & {mac[t + 'WFull']} & {mac[t + 'WKeq']}\\\\")
t2 = r"""\begin{table*}[t]
\centering
\caption{Few-shot field adaptation on the official PlantDoc test split (\NpdTest{} images; left: leaf crops, right: whole images). Accuracy (\%), mean $\pm$ SD over ten draws (best training set in bold). All classifiers use the penalty chosen on PlantVillage, so no field labels are used for model selection. Lab: 100 PlantVillage images per class ($k=0$, mean of five draws); F: $k$ PlantDoc training images per class; L+F: their union; L+F (w): the union with each field image weighted by $100/k$. All: complete PlantDoc training split (\NpdTrain{} images, about 83 per class). $k_{\mathrm{eq}}$: number of field images per class at which field-only training matches PlantVillage-only training (log-linear interpolation).}
\label{tab:fewshot}
\setlength{\tabcolsep}{1.5pt}
\scriptsize
\begin{tabular}{lrrrrrrrrrrrrrrrr}
\toprule
& \multicolumn{12}{c}{Leaf crops} & \multicolumn{4}{c}{Whole images}\\
& Lab & \multicolumn{3}{c}{$k=1$} & \multicolumn{3}{c}{$k=4$} & \multicolumn{3}{c}{$k=16$} & All & & \multicolumn{2}{c}{$k=16$} & All & \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){14-15}
Encoder & $k=0$ & F & L+F & L+F (w) & F & L+F & L+F (w) & F & L+F & L+F (w) & & $k_{\mathrm{eq}}$ & F & L+F (w) & & $k_{\mathrm{eq}}$\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(f'{ROOT}/paper/tables.tex', 'w').write(t1 + '\n' + t2)
print(len(mac), 'macros')

# error analysis: predictions of seed 0 lab-only probes on whole field images
import pandas as _pd
_m = _pd.read_csv(f'{ROOT}/data/meta.csv'); _keep = set(json.load(open(f'{ROOT}/results/pd_keep.json')))
_y = [R['classes'].index(l) for l in _m[(_m.src == 'pd') & (_m.view == 'whole') & _m.orig.isin(_keep)].label]
_c = R['classes'].index('Tomato___Late_blight')
_cnt = {b: int((np.array(R['pred'][b]['pd_whole']) == _c).sum()) for b in B}
extra = {'SinkTrue': str(int((np.array(_y) == _c).sum())), 'SinkMin': f"{min(_cnt.values()):,}", 'SinkMax': f"{max(_cnt.values()):,}",
         'SinkMinName': NAMES[min(_cnt, key=_cnt.get)], 'SinkMaxName': NAMES[max(_cnt, key=_cnt.get)]}
with open(f'{ROOT}/paper/numbers.tex', 'a') as f:
    for k, v in extra.items(): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print(extra)

# post-review additions
extra2 = {}
if 'zs_ens' in R:
    for b, t in [('clip_b16', 'Clip'), ('bioclip', 'Bio')]:
        for k, kk in [('pd_whole', 'Whole'), ('pd_crop', 'Crop'), ('pv', 'Pv')]:
            extra2[f'ZsEns{t}{kk}'] = p(R['zs_ens'][b][k]['acc'])
if 'sd_ranges' in R:
    a = R['sd_ranges']['whole'] + R['sd_ranges']['crop']
    extra2['FsSdMin'] = f"{100 * min(a):.1f}"; extra2['FsSdMax'] = f"{100 * max(a):.1f}"
if 'perclass' in R:
    pc = R['perclass']; rl = np.array(pc['recall_lab_test']); rf = np.array([np.nan if x is None else x for x in pc['recall_fieldfull_test']])
    low = [i for i in range(len(rl)) if rl[i] < 0.10]
    extra2['PcLowN'] = str(len(low)); extra2['PcHighN'] = str(int((rl >= 0.70).sum()))
    pretty = lambda c: c.replace('Cherry_(including_sour)___healthy', 'healthy cherry').replace('Corn_(maize)___Common_rust_', 'corn common rust').replace('Tomato___Bacterial_spot', 'tomato bacterial spot').replace('Tomato___Tomato_mosaic_virus', 'tomato mosaic virus')
    extra2['PcLowList'] = ', '.join(pretty(pc['classes'][i]) for i in low)
    extra2['PcLowFieldMin'] = f"{100 * np.nanmin(rf[low]):.0f}"; extra2['PcLowFieldMax'] = f"{100 * np.nanmax(rf[low]):.0f}"
    hi_f = [pretty(pc['classes'][i]) for i in low if rf[i] >= 0.99]
    extra2['PcLowFieldFullN'] = str(len(hi_f))
with open(f'{ROOT}/paper/numbers.tex', 'a') as f:
    for k, v in extra2.items(): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print(extra2)

# external PlantWild test (results['ext'])
if 'ext' in R:
    X = R['ext']; ex = {'NPw': f"{X['n']:,}", 'NPwMin': str(X['n_per_class_min'])}
    rows3 = []; sds = []; d1s = []; d16s = []; keqs = {}
    for b in B:
        o = X[b]; f = o['fewshot']; t = tag[b]
        fo = [f[f'field|{k}'][0] for k in [1, 2, 4, 8, 16]]; l0 = o['lab']['acc'][0]; keq = '$<$1'
        for i in range(4):
            if fo[i] <= l0 <= fo[i + 1]: keq = f"{2 ** (np.log2([1, 2, 4, 8, 16][i]) + (l0 - fo[i]) / (fo[i + 1] - fo[i])):.1f}"
        keqs[b] = keq
        d1 = np.array(o['draws']['lab+field_w|1']) - np.array(o['draws']['field|1']); d16 = np.array(o['draws']['lab+field_w|16']) - np.array(o['draws']['field|16'])
        d1s.append(d1.mean()); d16s.append(d16.mean())
        sds += [v[1] for v in f.values()]
        ex[f'Pw{t}Lab'] = p(l0); ex[f'Pw{t}Top'] = p(o['lab']['top3'][0]); ex[f'Pw{t}Full'] = p(o['field_full'])
        ex[f'Pw{t}Lo'] = p(o['lab']['acc_ci'][0]); ex[f'Pw{t}Hi'] = p(o['lab']['acc_ci'][1])
        c = lambda m, k: f[f'{m}|{k}'][0]
        cells = []
        for k in [1, 16]:
            a, w = c('field', k), c('lab+field_w', k)
            cells += [bold(p(a)) if a >= w else p(a), bold(p(w)) if w >= a else p(w)]
        rows3.append(f"{NAMES[b]} & {p(l0)} & {p(o['lab']['top3'][0])} & " + ' & '.join(cells) + f" & {p(o['field_full'])} & {keq}\\\\")
    ex['PwDwBMin'] = f"{100 * min(d1s):.1f}"; ex['PwDwBMax'] = f"{100 * max(d1s):.1f}"
    ex['PwDwQMin'] = f"{100 * min(d16s):.1f}"; ex['PwDwQMax'] = f"{100 * max(d16s):.1f}"
    ex['PwSdMax'] = f"{100 * max(sds):.1f}"
    with open(f'{ROOT}/paper/numbers.tex', 'a') as fh:
        for k, v in ex.items(): fh.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
    t3 = r"""\begin{table}[t]
\centering
\caption{External test on \NPw{} PlantWild images of the 27 classes (at least \NPwMin{} per class, PlantDoc duplicates removed). Accuracy (\%), means of five (Lab) or ten draws; SD across draws at most \PwSdMax{} points. Field images come from the PlantDoc training split. F: field only; w: PlantVillage + field, class-balanced weights; All PD: complete PlantDoc training split.}
\label{tab:pw}
\setlength{\tabcolsep}{2.2pt}
\scriptsize
\begin{tabular}{lrrrrrrrr}
\toprule
& \multicolumn{2}{c}{Lab ($k=0$)} & \multicolumn{2}{c}{$k=1$} & \multicolumn{2}{c}{$k=16$} & All & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Encoder & Top-1 & Top-3 & F & w & F & w & PD & $k_{\mathrm{eq}}$\\
\midrule
""" + '\n'.join(rows3) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(f'{ROOT}/paper/table_pw.tex', 'w').write(t3)
    print(ex)
