# 予備解析: 空間周波数を落とした / 高周波だけ残した写真で、CLIP の読み出しはどこまで評定を予測するか
import sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from huggingface_hub import snapshot_download
from sklearn.model_selection import LeaveOneGroupOut
from transformers import CLIPVisionModelWithProjection
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load, ridge

IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
MASKS = ROOT / "data" / "soap_masks" / "final"
DEG = 0.025 * 4          # 256 画素の 1 画素 = 0.1°
data, names, groups, Z, y = load()
n = len(names)
sharp = np.stack([np.asarray(Image.open(IMAGES / nm).convert("RGB").resize((256, 256), Image.LANCZOS)) for nm in names]).astype(np.float32) / 255
m256 = np.stack([np.asarray(Image.open(MASKS / (Path(nm).stem + ".png")).resize((256, 256), Image.BILINEAR)) > 127 for nm in names])

repo = snapshot_download("bennyguo/zero123-xl-diffusers", local_files_only=True)
clip = CLIPVisionModelWithProjection.from_pretrained(repo, subfolder="image_encoder", variant="fp16", dtype=torch.float32).cuda().eval()
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)

@torch.no_grad()
def embed(x):
    out = []
    for k in range(0, len(x), 32):
        t = torch.from_numpy(np.ascontiguousarray(np.clip(x[k:k + 32], 0, 1).transpose(0, 3, 1, 2))).cuda()
        c = F.interpolate(t, size=224, mode="bicubic", antialias=True)
        out.append(clip((c - MEAN) / STD).image_embeds.float().cpu().numpy())
    return np.concatenate(out)

def blur(x, s):
    return np.stack([np.stack([ndimage.gaussian_filter(im[..., c], s, mode="reflect") for c in range(3)], -1) for im in x])

E0 = embed(sharp)
W = {}
for tr, te in LeaveOneGroupOut().split(E0, y, groups):
    W[groups[te[0]]] = ridge().fit(E0[tr], y[tr])

def score(E):
    transfer = np.array([W[groups[i]].predict(E[i:i + 1])[0] for i in range(n)])
    cv = np.zeros(n)
    for tr, te in LeaveOneGroupOut().split(E, y, groups):
        cv[te] = ridge().fit(E[tr], y[tr]).predict(E[te])
    return np.corrcoef(transfer, y)[0, 1], transfer.mean() - np.mean([W[groups[i]].predict(E0[i:i+1])[0] for i in range(n)]), np.corrcoef(cv, y)[0, 1]

def half(s):   # ガウスぼかしの振幅が半分になる周波数 [cycles/deg]
    return np.sqrt(2 * np.log(2)) / (2 * np.pi * s * DEG)

# 周辺視の「位置の乱れ」（crowding のおおまかな近似）: 偏心度に比例した大きさで、なめらかな乱れの場で画素をずらす
from scipy.ndimage import map_coordinates
rs = np.random.default_rng(1)
yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)

def warp(x, fx, fy, k, smooth=3.0):
    ecc = np.hypot(xx + 0.5 - fx, yy + 0.5 - fy)            # 画素（0.1°）単位
    out = np.empty_like(x)
    for i in range(len(x)):
        d = [ndimage.gaussian_filter(rs.standard_normal((256, 256)), smooth) for _ in range(2)]
        d = [v / v.std() for v in d]
        dy, dx = d[0] * k * ecc, d[1] * k * ecc
        for c in range(3):
            out[i][..., c] = map_coordinates(x[i][..., c], [yy + dy, xx + dx], order=1, mode="reflect")
    return out

print(f"{'condition':52s} {'transfer r':>10s} {'shift':>7s} {'retrained r':>11s}")
for fx, lab in ((128, "fixation at centre (object at ~7 deg)"), (0, "fixation at left edge (object at ~13 deg)")):
    for k in (0.1, 0.25, 0.5):
        r = score(embed(warp(sharp, fx, 128, k)))
        print(f"{f'{lab}, disarray {k:.2f} x ecc':52s} {r[0]:10.3f} {r[1]:+7.2f} {r[2]:11.3f}")
    for k in (0.25,):
        r = score(embed(warp(sharp, fx, 128, k, smooth=1.0)))
        print(f"{f'{lab}, disarray {k:.2f} x ecc, fine-grained':52s} {r[0]:10.3f} {r[1]:+7.2f} {r[2]:11.3f}")
