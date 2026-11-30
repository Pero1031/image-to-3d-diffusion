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

print(f"CLIP input 224 px over ~25.6 deg: Nyquist {112 / 25.6:.1f} cycles/deg")
print(f"{'condition':38s} {'transfer r':>10s} {'shift':>7s} {'retrained r':>11s}")
r = score(E0); print(f"{'original':38s} {r[0]:10.3f} {r[1]:+7.2f} {r[2]:11.3f}")
for s in (2, 4, 8, 16, 32, 64):
    r = score(embed(blur(sharp, s)))
    print(f"{f'low-pass sigma {s*DEG:.1f} deg (half at {half(s):.2f} c/deg)':38s} {r[0]:10.3f} {r[1]:+7.2f} {r[2]:11.3f}")
gmean = sharp.mean((1, 2), keepdims=True)
for s in (2, 4, 8, 16):
    r = score(embed(sharp - blur(sharp, s) + gmean))
    print(f"{f'high-pass sigma {s*DEG:.1f} deg (above ~{half(s):.2f} c/deg)':38s} {r[0]:10.3f} {r[1]:+7.2f} {r[2]:11.3f}")
# 物体の平均色と輪郭だけ（物体の中を平均色で塗る。背景はそのまま）
flat = sharp.copy()
for i in range(n):
    flat[i][m256[i]] = sharp[i][m256[i]].mean(0)
r = score(embed(flat)); print(f"{'object filled with its mean colour':38s} {r[0]:10.3f} {r[1]:+7.2f} {r[2]:11.3f}")
# 物体の中だけ低周波（背景と輪郭の外はくっきり）
for s in (8, 32):
    b = blur(sharp, s); x = sharp.copy()
    for i in range(n):
        x[i][m256[i]] = b[i][m256[i]]
    r = score(embed(x)); print(f"{f'inside object low-pass {s*DEG:.1f} deg':38s} {r[0]:10.3f} {r[1]:+7.2f} {r[2]:11.3f}")
# 画像の中心（注視点）からの物体の偏心度
yy, xx = np.mgrid[0:256, 0:256] + 0.5
ecc = np.hypot(xx - 128, yy - 128) * DEG
e = np.concatenate([ecc[m] for m in m256])
mx = np.array([ecc[m].max() for m in m256])
print(f"object pixels' eccentricity from the image centre: median {np.median(e):.1f} deg, 90th pct {np.percentile(e, 90):.1f}; farthest point per photo median {np.median(mx):.1f} deg")
