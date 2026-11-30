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

gray = np.repeat((sharp @ np.array([0.299, 0.587, 0.114], np.float32))[..., None], 3, -1)
print(f"{'condition':38s} {'transfer r':>10s} {'shift':>7s} {'retrained r':>11s}")
r = score(embed(gray)); print(f"{'grayscale':38s} {r[0]:10.3f} {r[1]:+7.2f} {r[2]:11.3f}")
for s in (2, 4, 8, 32):
    r = score(embed(blur(gray, s))); print(f"{f'grayscale low-pass sigma {s*DEG:.1f} deg':38s} {r[0]:10.3f} {r[1]:+7.2f} {r[2]:11.3f}")
gm = gray.mean((1, 2), keepdims=True)
for s in (2, 8):
    r = score(embed(gray - blur(gray, s) + gm)); print(f"{f'grayscale high-pass sigma {s*DEG:.1f} deg':38s} {r[0]:10.3f} {r[1]:+7.2f} {r[2]:11.3f}")
# 評定の信頼性: 5 人を 2 人と 3 人に分ける全通りの平均の相関（Spearman-Brown で 5 人分へ）、P003 を除く
people = sorted({"P001", "P002", "P003", "P004", "P005", "P006"})
keep = [k for k, p in enumerate(people) if p != "P003"]
import itertools
rs = []
for a in itertools.combinations(keep, 2):
    b = [k for k in keep if k not in a]
    rs.append(np.corrcoef(np.nanmean(Z[list(a)], 0), np.nanmean(Z[b], 0))[0, 1])
rh = np.mean(rs)
print(f"split 2 vs 3 observers r = {rh:.3f}; ceiling for a 5-observer mean ~ sqrt(rel) with rel = {5*rh/((2.5-1)*rh+2.5) if False else (2*rh/(1+rh)):.3f} (Spearman-Brown on the 2.5-observer halves, approx.)")
yy5 = np.nanmean(Z[keep], 0); y6 = y
print(f"model readout vs 6-observer mean (used above) r = {np.corrcoef([W[groups[i]].predict(E0[i:i+1])[0] for i in range(n)], y6)[0,1]:.3f}")
