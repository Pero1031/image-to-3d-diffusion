# 予備解析: 中間の層の情報は低い周波数から来ているか。
# 石けん（背景あり）をぼかして CLIP に通し、層ごとの読み出し（石けんを 1 つずつ外す交差検証）を比べる。
#   ぼかし σ は 256 画素の画像で。1 画素 = 0.1°。振幅が半分になる周波数 = 0.187 / σ[°] c/deg
#   (i) ぼかした画像で学習し直す: その周波数より下に情報があるか
#   (ii) 元の画像で学習した読み出しをぼかした画像に当てる: 同じ特徴がそのまま使われているか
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
from ratings import load, ridge, cv_predict

IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
dev = "cuda"
data, names, groups, Z, y = load()
soap = np.stack([np.asarray(Image.open(IMAGES / nm).convert("RGB").resize((256, 256), Image.LANCZOS)) for nm in names]).astype(np.float32) / 255
repo = snapshot_download("bennyguo/zero123-xl-diffusers", local_files_only=True)
clip = CLIPVisionModelWithProjection.from_pretrained(repo, subfolder="image_encoder", variant="fp16", dtype=torch.float32).to(dev).eval()
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def feats(x, B=16):
    m, c = [], []
    for s in range(0, len(x), B):
        t = torch.from_numpy(np.ascontiguousarray(x[s:s + B].transpose(0, 3, 1, 2))).to(dev)
        hs = clip(pixel_values=(F.interpolate(t, size=224, mode="bicubic", antialias=True) - MEAN) / STD, output_hidden_states=True).hidden_states
        m.append(torch.stack([h[:, 1:].mean(1) for h in hs], 1).cpu()); c.append(torch.stack([h[:, 0] for h in hs], 1).cpu())
    return torch.cat(m).double().numpy(), torch.cat(c).double().numpy()


def blur(x, s):
    return np.stack([np.stack([ndimage.gaussian_filter(im[..., k], s, mode="reflect") for k in range(3)], -1) for im in x]).astype(np.float32)


def transfer(Xtr, Xte):
    p = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(Xtr, y, groups):
        p[te] = ridge().fit(Xtr[tr], y[tr]).predict(Xte[te])
    return np.corrcoef(p, y)[0, 1]


M0, C0 = feats(soap)
layers = [1, 2, 4, 6, 8, 10, 12, 16, 20, 24]
print("layer:                       " + " ".join(f"{l:6d}" for l in layers))
print("original, patch mean         " + " ".join(f"{np.corrcoef(cv_predict(M0[:, l], y, groups), y)[0, 1]:+.2f}  " for l in layers))
for s in (2, 4, 8, 16):
    M, C = feats(blur(soap, s))
    fc = 0.187 / (s * 0.1)
    print(f"sigma {s:2d} px (~{fc:.2f} c/deg)")
    print("  retrained, patch mean      " + " ".join(f"{np.corrcoef(cv_predict(M[:, l], y, groups), y)[0, 1]:+.2f}  " for l in layers))
    print("  retrained, CLS             " + " ".join(f"{np.corrcoef(cv_predict(C[:, l], y, groups), y)[0, 1]:+.2f}  " for l in layers))
    print("  trained on original, mean  " + " ".join(f"{transfer(M0[:, l], M[:, l]):+.2f}  " for l in layers))
