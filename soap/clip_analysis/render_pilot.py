# 予備解析: Blender の段階 1 の刺激（3 形状 x 2 照明 x 8 回転 x 6 濁り = 288 枚、400x300）で、
# 低域だけ / 高域だけにしても CLIP から濁りが読めるか、照明に左右されないか
import sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr
from huggingface_hub import snapshot_download
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import CLIPVisionModelWithProjection
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap"); sys.path.insert(0, "D:/project/image-to-3d-diffusion/image_to_3d")
from ratings import load, ridge
from common import load_object

ST = Path("D:/kohinata/Blender/stage1")
items = []
for shape in ("stim01", "stim02", "stim03"):
    for light, sub in (("studio", ""), ("rustig_koppie", "png_k051")):
        for rot in range(0, 360, 45):
            for c in (16, 32, 64, 128, 256, 512):
                d = ST / f"{shape}_{light}" / sub
                p = d / f"{shape}_rot{rot:03d}_coef{c:03d}_lowres.png"
                if not p.exists():
                    p = next(d.glob(f"{shape}_rot{rot:03d}_coef{c:03d}*.png"))
                items.append((shape, light, rot, c, p))
print(len(items), "images;", items[0][4].name, items[-1][4].name)
imgs = np.stack([np.asarray(load_object(p, 512, bg=1.0).resize((256, 256), Image.LANCZOS)) for *_, p in items]).astype(np.float32) / 255
shape = np.array([it[0] for it in items]); cell = np.array([f"{it[0]}_{it[1]}_{it[2]}" for it in items])
logc = np.log2([it[3] for it in items])

repo = snapshot_download("bennyguo/zero123-xl-diffusers", local_files_only=True)
clip = CLIPVisionModelWithProjection.from_pretrained(repo, subfolder="image_encoder", variant="fp16", dtype=torch.float32).cuda().eval()
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)
@torch.no_grad()
def embed(x):
    out = []
    for k in range(0, len(x), 32):
        t = torch.from_numpy(np.ascontiguousarray(np.clip(x[k:k + 32], 0, 1).transpose(0, 3, 1, 2))).cuda()
        out.append(clip((F.interpolate(t, size=224, mode="bicubic", antialias=True) - MEAN) / STD).image_embeds.float().cpu().numpy())
    return np.concatenate(out)
def blur(x, s):
    return np.stack([np.stack([ndimage.gaussian_filter(im[..., c], s, mode="nearest") for c in range(3)], -1) for im in x])

data, names, groups, Z, y = load()
soap = ridge().fit(data["zero123_clip_nobg"].astype(np.float64), y)     # 石けん 122 枚（背景なし）で学習

def evaluate(E, lab):
    R = soap.predict(E)
    rho = np.array([spearmanr(logc[cell == c], R[cell == c])[0] for c in np.unique(cell)])
    # 分散を 濁り / 条件（形・照明・回転）に分ける（交互作用なしの 2 元配置の主効果）
    gm = R.mean(); ss = ((R - gm) ** 2).sum()
    ss_d = sum(((R[logc == v].mean() - gm) ** 2) * (logc == v).sum() for v in np.unique(logc))
    ss_c = sum(((R[cell == c].mean() - gm) ** 2) * (cell == c).sum() for c in np.unique(cell))
    # 形を 1 つずつ外して、埋め込みから log2 濁りを学習し直す（ほかの形・全照明で学習）
    pred = np.zeros(len(R))
    for s in np.unique(shape):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13))).fit(E[shape != s], logc[shape != s])
        pred[shape == s] = m.predict(E[shape == s])
    within = np.mean([spearmanr(logc[cell == c], pred[cell == c])[0] for c in np.unique(cell)])
    print(f"{lab:34s} soap readout: rho within cell {rho.mean():+.2f} (neg in {np.mean(rho < 0):.0%}), "
          f"var share density {ss_d/ss:.2f} / condition {ss_c/ss:.2f} | retrained, new shape: r {np.corrcoef(pred, logc)[0,1]:.2f}, rho within cell {within:+.2f}")

evaluate(embed(imgs), "original")
for s in (3, 6, 12, 24):
    evaluate(embed(blur(imgs, s)), f"low-pass sigma {s} px (of 256)")
gm = imgs.mean((1, 2), keepdims=True)
for s in (3, 12):
    evaluate(embed(imgs - blur(imgs, s) + gm), f"high-pass sigma {s} px (of 256)")
obj = (np.abs(imgs - 1).sum(-1) > 0.02)
print(f"object width / frame: {np.median([np.ptp(np.where(o.any(0))[0]) / 256 for o in obj]):.2f}")
