"""Extract frozen image embeddings for every image in meta.csv with one backbone.
Usage: python features.py <backbone>
Saves results/feat_<backbone>.npy (rows aligned with meta.csv), L2-normalised later.
"""
import sys, os, time, json, numpy as np, pandas as pd, torch
from PIL import Image

torch.set_num_threads(2)
ROOT = __import__('os').environ.get('L2F_ROOT', '.')
TIMM = {
    'resnet50': 'resnet50.a1_in1k',
    'mobilenetv3': 'mobilenetv3_large_100.ra_in1k',
    'efficientnet_b0': 'efficientnet_b0.ra_in1k',
    'dinov2_s': 'vit_small_patch14_dinov2.lvd142m',
    'dinov2_b': 'vit_base_patch14_dinov2.lvd142m',
}
OCLIP = {
    'clip_b16': ('ViT-B-16', 'openai'),
    'bioclip': ('hf-hub:imageomics/bioclip', None),
}


def load(name):
    if name in TIMM:
        import timm
        kw = dict(img_size=224) if 'dinov2' in name else {}
        m = timm.create_model(TIMM[name], pretrained=True, num_classes=0, **kw).eval()
        cfg = timm.data.resolve_data_config({}, model=m)
        cfg['input_size'] = (3, 224, 224); cfg['crop_pct'] = 0.875
        tf = timm.data.create_transform(**cfg)
        return m, tf, (lambda x: m(x))
    import open_clip
    arch, tag = OCLIP[name]
    if tag:
        m, _, tf = open_clip.create_model_and_transforms(arch, pretrained=tag)
    else:
        m, _, tf = open_clip.create_model_and_transforms(arch)
    m.eval()
    return m, tf, (lambda x: m.encode_image(x))


def main(name, mfile='meta.csv', tag=''):
    meta = pd.read_csv(f'{ROOT}/data/{mfile}')
    m, tf, enc = load(name)
    nparam = sum(p.numel() for p in m.parameters()) if name in TIMM else sum(p.numel() for p in m.visual.parameters())
    feats = []; bs = 32; t0 = time.time()
    lo = int(os.environ.get('LO', 0)); hi = int(os.environ.get('HI', len(meta))); hi = min(hi, len(meta))
    with torch.inference_mode():
        for i in range(lo, hi, bs):
            x = torch.stack([tf(Image.open(f'{ROOT}/data/img/{f}').convert('RGB')) for f in meta.file[i:min(i + bs, hi)]])
            feats.append(enc(x).float().numpy())
            if i % 1600 == 0: print(name, i, round(time.time() - t0), flush=True)
        # single-image CPU latency (batch 1, 2 threads), median of 30 after 5 warm-up runs
        x1 = x[:1]; ts = []
        for k in range(35):
            t = time.perf_counter(); enc(x1); ts.append(time.perf_counter() - t)
    F = np.concatenate(feats)
    if 'LO' in os.environ:
        np.save(f'{ROOT}/results/part{tag}_{name}_{lo:06d}.npy', F); print('part', lo, hi, round(time.time() - t0), flush=True)
        if hi < len(meta): return
        import glob
        F = np.concatenate([np.load(p) for p in sorted(glob.glob(f'{ROOT}/results/part{tag}_{name}_*.npy'))])
        assert len(F) == len(meta), (len(F), len(meta))
    np.save(f'{ROOT}/results/feat{tag}_{name}.npy', F)
    info = dict(backbone=name, dim=int(F.shape[1]), params_M=round(nparam / 1e6, 2),
                latency_ms=round(1000 * float(np.median(ts[5:])), 1), total_s=round(time.time() - t0))
    json.dump(info, open(f'{ROOT}/results/info{tag}_{name}.json', 'w'))
    print(info, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], *sys.argv[2:])
