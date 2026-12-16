"""Figures and LaTeX number macros from results/results.json (single source of truth)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = __import__('os').environ.get('L2F_ROOT', '.')
R = json.load(open(f'{ROOT}/results/results.json'))
NAMES = {'mobilenetv3': 'MobileNetV3-L', 'efficientnet_b0': 'EfficientNet-B0', 'resnet50': 'ResNet-50',
         'dinov2_s': 'DINOv2 ViT-S/14', 'dinov2_b': 'DINOv2 ViT-B/14', 'clip_b16': 'CLIP ViT-B/16', 'bioclip': 'BioCLIP ViT-B/16'}
B = [b for b in NAMES if b in R['e1']]
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
COL = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3']

# Fig: few-shot curves, field-only vs weighted union, four encoders (single column)
from matplotlib.lines import Line2D
show = [x for x in ['mobilenetv3', 'clip_b16', 'dinov2_b', 'bioclip'] if x in B]
CC = ['#1f5fbf', '#8c6d31', '#7b2d9e', '#e08a00']
KS = [1, 2, 4, 8, 16]
fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.3), sharex=True)
for ax, view in zip(axes, ['whole', 'crop']):
    for i, b in enumerate(show):
        e = R['e3'][b]; c = CC[i]
        for mode, ls, mk in [('field', ':', 'o'), ('lab+field_w', '-', 's')]:
            m = [100 * e[f'{view}|{mode}|{k}']['acc'][0] for k in KS]; s_ = [100 * e[f'{view}|{mode}|{k}']['acc'][1] for k in KS]
            ax.errorbar(KS, m, yerr=s_, color=c, ls=ls, marker=mk, ms=2.5, lw=0.9, capsize=1.2)
        ax.axhline(100 * e[f'{view}|lab|0']['acc'][0], color=c, lw=0.6, alpha=0.6, ls='-.')
    ax.set_xscale('log', base=2); ax.set_xticks(KS); ax.set_xticklabels(KS)
    ax.set_ylabel('accuracy (%)'); ax.set_title('PlantDoc test, whole image' if view == 'whole' else 'PlantDoc test, leaf crop', fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)
axes[1].set_xlabel('labelled field images per class (k)')
h1 = [Line2D([], [], color=CC[i], lw=2) for i in range(len(show))]
h2 = [Line2D([], [], color='k', ls=':', marker='o', ms=3), Line2D([], [], color='k', ls='-', marker='s', ms=3), Line2D([], [], color='k', ls='-.', lw=0.8)]
fig.legend(h1 + h2, [NAMES[b] for b in show] + ['field only', 'PV + field (weighted)', 'PV only (k = 0)'],
           loc='lower center', ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.13))
fig.tight_layout(); fig.savefig(f'{ROOT}/paper/fig_fewshot.pdf', bbox_inches='tight'); fig.savefig(f'{ROOT}/paper/fig_fewshot.png', dpi=200, bbox_inches='tight')

# Fig 2: lab accuracy vs field accuracy (crop) with latency as marker size
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for i, b in enumerate(B):
    x = 100 * R['e1'][b]['pv']['acc'][0]; y = 100 * R['e1'][b]['pd_crop']['acc'][0]; lat = R['info'][b]['latency_ms']
    ax.scatter(x, y, s=8 + 1.2 * lat, color=COL[i], alpha=0.8, edgecolor='k', lw=0.4)
    off = {'mobilenetv3': (-4, -9), 'efficientnet_b0': (-10, 5), 'resnet50': (-30, -9), 'dinov2_s': (-52, 2), 'dinov2_b': (-50, 4), 'clip_b16': (5, 2), 'bioclip': (-20, -12)}[b]
    ax.annotate(NAMES[b], (x, y), fontsize=5.5, xytext=off, textcoords='offset points')
ax.set_xlabel('PlantVillage test accuracy (%)'); ax.set_xlim(93.5, 97.8); ax.set_ylim(18, 52); ax.set_ylabel('PlantDoc leaf-crop accuracy (%)')
ax.grid(alpha=0.25, lw=0.4); fig.tight_layout(); fig.savefig(f'{ROOT}/paper/fig_scatter.pdf'); fig.savefig(f'{ROOT}/paper/fig_scatter.png', dpi=200)


# Fig: per-class recall, DINOv2 ViT-B/14, whole PlantDoc images
if 'perclass' in R:
    pc = R['perclass']
    lab = np.array(pc['recall_lab_test']) * 100; fld = np.array([np.nan if x is None else 100 * x for x in pc['recall_fieldfull_test']])
    def pretty(c):
        a, d = c.split('___'); a = a.replace('_(including_sour)', '').replace('_(maize)', '').replace(',_bell', '').replace('_', ' ')
        d = d.replace('Cercospora_leaf_spot Gray_leaf_spot', 'gray leaf spot').replace('Tomato_Yellow_Leaf_Curl_Virus', 'yellow leaf curl').replace('Tomato_mosaic_virus', 'mosaic virus').replace('_', ' ').strip().lower()
        return f'{a}: {d}'
    order = np.argsort(lab)
    fig, ax = plt.subplots(figsize=(3.45, 2.95))
    yy = np.arange(len(order))
    for j, i in enumerate(order):
        ax.plot([lab[i], fld[i]], [j, j], color='0.75', lw=0.8, zorder=1)
    ax.scatter(lab[order], yy, s=12, color='#7b2d9e', label='PlantVillage only', zorder=2)
    nn = np.array(pc['n_test'], float); ph = fld / 100; z = 1.96
    cen = (ph + z * z / (2 * nn)) / (1 + z * z / nn); half = z * np.sqrt(ph * (1 - ph) / nn + z * z / (4 * nn * nn)) / (1 + z * z / nn)
    lo, hi = 100 * (cen - half), 100 * (cen + half)
    ax.errorbar(fld[order], yy, xerr=[fld[order] - lo[order], hi[order] - fld[order]], fmt='none', ecolor='#e08a00', alpha=0.45, lw=0.7, capsize=1, zorder=1)
    ax.scatter(fld[order], yy, s=12, color='#e08a00', marker='s', label='all PlantDoc training images', zorder=2)
    ax.set_yticks(yy); ax.set_yticklabels([pretty(pc['classes'][i]) + f" ({pc['n_test'][i]})" for i in order], fontsize=4.7)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel('recall on whole field images (%)'); ax.set_xlim(-3, 103); ax.grid(axis='x', alpha=0.25, lw=0.4)
    ax.legend(fontsize=6, loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(f'{ROOT}/paper/fig_perclass.pdf'); fig.savefig(f'{ROOT}/paper/fig_perclass.png', dpi=200)
