# なぜ CLIP の根拠は縁に集まるか（1）: 遮蔽した画像の埋め込みを保存する
#   soap/occlusion_maps.py と同じ遮蔽（256 画素で半径 16 の円を σ 8 のぼかしに置き換える、物体のセルごと）。
#   読み出しは埋め込みに線形なので、埋め込みを保存すればどんな読み出しの遮蔽地図も後から作れる。
#   CLIP（zero123-xl の画像エンコーダ）に加え、言葉を使わずに学習した DINO（ViT-B/16、CLS）も同じ画像で通す。
import sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from huggingface_hub import snapshot_download
from transformers import CLIPVisionModelWithProjection, ViTModel
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load

HERE = Path(__file__).parent
IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
MASKS = ROOT / "data" / "soap_masks" / "final"
S256, G, CELL, RADIUS, FEATHER, BLUR = 256, 16, 16, 16, 4, 8.0
dev = "cuda"
data, names, groups, Z, y = load()
n = len(names)


def down(a, g):
    k = a.shape[0] // g
    return a.reshape(g, k, g, k).mean((1, 3))


masks = [np.asarray(Image.open(MASKS / (Path(nm).stem + ".png"))) > 0 for nm in names]
cellfrac = np.array([down(m.astype(np.float64), G) for m in masks])
objcell = cellfrac >= 0.5
m256 = np.array([down(m.astype(np.float64), S256) >= 0.5 for m in masks])
sharp = np.stack([np.asarray(Image.open(IMAGES / nm).convert("RGB").resize((S256, S256), Image.LANCZOS)) for nm in names])
sharp = sharp.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
blur = np.stack([[ndimage.gaussian_filter(ch, BLUR, mode="reflect") for ch in im] for im in sharp]).astype(np.float32)
yy_, xx_ = np.mgrid[0:S256, 0:S256] + 0.5
centers = (np.arange(G) + 0.5) * CELL


def disk(cx, cy):
    d = np.hypot(xx_ - cx, yy_ - cy)
    return np.clip((RADIUS + FEATHER - d) / (2 * FEATHER), 0, 1).astype(np.float32)


# DINO: TripoSR の画像の読み取り部（DINO ViT-B/16 から作られたもの。言葉は使わない）。以前の特徴と同じく
# 512 x 512 で入れ、トークン（CLS + 32 x 32）の平均を埋め込みにする。256 画素の画像を 512 に拡大して入れる。
sys.path.insert(0, str(ROOT / "image_to_3d"))
from translucency_readout import Encoders  # noqa: E402
enc = Encoders()
clip = enc.clip
CM = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
CS = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def embed(x, B=16):
    ec, ed = [], []
    for k in range(0, len(x), B):
        t0 = torch.from_numpy(np.ascontiguousarray(x[k:k + B])).to(dev)
        t = F.interpolate(t0, size=224, mode="bicubic", antialias=True)
        ec.append(clip((t - CM) / CS).image_embeds.float().cpu().numpy())
        t5 = F.interpolate(t0, size=512, mode="bicubic").clamp(0, 1)
        tok = enc.tsr.image_tokenizer(t5[:, None])                    # (b, 1, C, トークン)
        ed.append(tok[:, 0].mean(-1).float().cpu().numpy())
    return np.concatenate(ec), np.concatenate(ed)


E0c, E0d = embed(sharp)
Ebc, Ebd = embed(blur)
cell_img, cell_rc, outline, dEc, dEd = [], [], [], [], []
for i in range(n):
    cells = np.argwhere(objcell[i])
    alphas = np.stack([disk(centers[c], centers[r]) for r, c in cells])
    comp = sharp[i][None] * (1 - alphas[:, None]) + blur[i][None] * alphas[:, None]
    ec, ed = embed(comp)
    dEc.append((ec - E0c[i]).astype(np.float16)); dEd.append((ed - E0d[i]).astype(np.float16))
    for (r, c), a in zip(cells, alphas):
        inside = m256[i][a > 0.5]
        outline.append(bool(inside.any() and (~inside).any()))
        cell_img.append(i); cell_rc.append((r, c))
    if i % 20 == 0 or i == n - 1:
        print(f"{i + 1}/{n}", flush=True)
np.savez_compressed(HERE / "edge_why_embeds.npz", E0c=E0c, E0d=E0d, Ebc=Ebc, Ebd=Ebd, dEc=np.concatenate(dEc), dEd=np.concatenate(dEd),
                    cell_img=np.array(cell_img), cell_rc=np.array(cell_rc), outline=np.array(outline), names=np.array(names))
print("saved; cells", len(cell_img), "outline share", np.mean(outline))
