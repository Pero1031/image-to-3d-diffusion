# 予備解析: Motoyoshi (2010) の実験 2 の操作を今のレンダリング刺激にかけ、CLIP の半透明の読み出しがどう動くかを見る
#
# Motoyoshi の操作: 不透明な物体の画像で、ハイライトはそのままに、陰影（反射以外の成分）を低い帯域（16 周期/画像以下）と
#   高い帯域に分け、それぞれのコントラストに 1.0, 0.6, 0.3, 0.0, −0.3, −0.6 を掛ける（6 x 6 = 36 枚）。
#   人では、どちらの帯域でもコントラストを下げるほど半透明の評定が上がり、高い帯域の方がやや強く効く、と報告されている。
#   この結果は「人の正解」ではなく比較の材料として扱う（ほかの研究で再現されていない点がある）。
# ここでの画像: 本番の stim01、σt512（不透明の端）x 照明 5 条件。
#   陰影 N = I − G（G = Glossy パスの寄与。gloss_pilot.py と同じく σt16 の描画から取る）
#   低い帯域 L = 物体の中で正規化したガウスのぼかし（CLIP に入れる正方形の枠で 16 周期/画像が半値になる σ）、高い帯域 H = N − L
#   I' = m + aL·(L − m) + aH·H + h·G      m = 物体内の N の平均（色ごと）。平均の明るさは変わらない
#   h = 1（ハイライトあり）と h = 0（ハイライトなし）。ハイライトがなくても同じように動くかを見るため
#   Motoyoshi のフィルタは余弦の傾きで、こちらはガウス。帯域の切り方は近似
#   今の物体は滑らかで、細かい凹凸のある像（仏像、ライオン像）ではない。高い帯域の陰影はもともと少ない（下で量を出す）
# 読み出し（大きいほど半透明）: soap（石けんの評定で学習）、phys（段階 1 の stim02・03 で −log2 σt を学習）
# 指標: 動いた量 = (R − R[操作なし、同じ h]) / (σt16 と σt512 の読み出しの差の 5 照明の平均、h = 1 の実レンダリング)
#
# 実行前の予測（Claude、2026-12-01）
#   1. soap は低い帯域のコントラストを下げると半透明の側へ動く（aL 1 → 0 で +0.3 以上）
#   2. soap は高い帯域ではほとんど動かない（aH 1 → 0 で ±0.1 以内）。人の報告（高い帯域がやや強い）とは逆
#   3. ハイライトなし（h = 0）でも 1 と 2 は同じ向き
import sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
from huggingface_hub import snapshot_download
from transformers import CLIPVisionModelWithProjection
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap"); sys.path.insert(0, "D:/project/image-to-3d-diffusion/image_to_3d")
from ratings import load, ridge
from common import load_object

HERE = Path(__file__).parent
BL = Path("D:/kohinata/Blender")
ST, FIN, REF = BL / "stage1", BL / "stimuli_final", BL / "decompose_test" / "gloss_ref"
dev = "cuda"
COEFS = (16, 32, 64, 128, 256, 512)
LIGHTS = (("studio", 0), ("studio", 180), ("rustig_koppie", 315), ("rustig_koppie", 225), ("rustig_koppie", 135))
KEXP = {"studio": 1.0, "rustig_koppie": 0.51}
FAC = (1.0, 0.6, 0.3, 0.0, -0.3, -0.6)
SHIFTS = ((0, 0), (6, 0), (-6, 0), (0, 6), (0, -6))
CUT = 16.0                                   # 周期/画像（CLIP に入れる正方形の枠あたり）


def srgb(lin, k):
    c = np.clip(lin * k, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def frame_side(alpha):
    ys, xs = np.where(alpha > 0)
    return int(max(ys.max() + 1 - ys.min(), xs.max() + 1 - xs.min()) / 0.85)


def to_input(rgb, alpha, bg):
    ys, xs = np.where(alpha > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(max(y1 - y0, x1 - x0) / 0.85)
    canvas = np.zeros((side, side, 4), np.float32)
    oy, ox = (side - (y1 - y0)) // 2, (side - (x1 - x0)) // 2
    canvas[oy:oy + y1 - y0, ox:ox + x1 - x0] = np.dstack([rgb, alpha])[y0:y1, x0:x1]
    out = canvas[..., :3] * canvas[..., 3:] + bg * (1 - canvas[..., 3:])
    im = Image.fromarray((out * 255).round().astype(np.uint8)).resize((512, 512), Image.LANCZOS).resize((256, 256), Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255


def nblur(x, w, s):
    den = np.maximum(ndi.gaussian_filter(w, s), 1e-6)
    return ndi.gaussian_filter(x * w[..., None], (s, s, 0)) / den[..., None]


Y = lambda a: a @ np.array([0.2126, 0.7152, 0.0722], np.float32)

meta, imgs, alphas = [], [], []                  # meta: (照明, h, aL, aH)
print("contrast of the shading component of the sigma_t 512 images, inside the object (SD of luminance / mean):")
for li, (light, rot) in enumerate(LIGHTS):
    z = np.load(REF / f"stim01_{light}_rot{rot:03d}_coef016_4096_passes.npz")
    alpha = z["alpha"]; w = (alpha > 0).astype(np.float32); mb = alpha >= 0.999
    G = (z["gloss_dir"] + z["gloss_ind"]) * z["gloss_col"] * w[..., None]
    I = np.load(FIN / f"stim01_{light}" / f"stim01_rot{rot:03d}_coef512_linear.npy").astype(np.float32)[..., :3]
    N = (I - G) * w[..., None]                  # 負のまま持つ（0 で切ると、操作なしの画像が元の画像に戻らない）
    sigma = np.sqrt(np.log(2) / (2 * np.pi ** 2)) / (CUT / frame_side(alpha))      # 半値が CUT 周期/枠 になる σ（画素）
    Lw = nblur(N, w, sigma) * w[..., None]
    H = N - Lw
    m = N[mb].mean(0)
    print(f"  {light} {rot:3d}: sigma {sigma:.1f} px | low band {Y(Lw - m)[mb].std() / Y(m):.3f} | high band {Y(H)[mb].std() / Y(m):.3f}"
          f" | highlights (G) mean / shading mean {Y(G)[mb].mean() / Y(m):.3f}")
    for h in (1.0, 0.0):
        for aL in FAC:
            for aH in FAC:
                x = np.clip((m + aL * (Lw - m) + aH * H) * w[..., None] + h * G, 0, None)
                meta.append((li, h, aL, aH)); imgs.append(srgb(x, KEXP[light])); alphas.append(alpha)
meta = np.array(meta, np.float32)
Lm, Hh, AL, AH = meta[:, 0].astype(int), meta[:, 1], meta[:, 2], meta[:, 3]
print(len(meta), "images")

# 例の図: 太陽光 225°、ハイライトあり。行 = 低い帯域の倍率、列 = 高い帯域の倍率（Motoyoshi の図 5 と同じ並べ方）
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 3, figsize=(8.2, 8.4))
for r, aL in enumerate((-0.3, 0.3, 1.0)):
    for q, aH in enumerate((1.0, 0.3, -0.3)):
        j = np.where((Lm == 3) & (Hh == 1) & np.isclose(AL, aL) & np.isclose(AH, aH))[0][0]
        ax[r, q].imshow(to_input(imgs[j], alphas[j], 1.0)); ax[r, q].set_xticks([]); ax[r, q].set_yticks([])
        if r == 0:
            ax[r, q].set_title(f"high band x {aH:g}", color="black", fontsize=12)
        if q == 0:
            ax[r, q].set_ylabel(f"low band x {aL:g}", color="black", fontsize=12)
fig.tight_layout(); fig.savefig(HERE / "figures" / "shading_band_examples.png", dpi=110); plt.close(fig)

s1 = []
for shape in ("stim02", "stim03"):
    for light, sub in (("studio", ""), ("rustig_koppie", "png_k051")):
        for rot in range(0, 360, 45):
            for c in COEFS:
                d = ST / f"{shape}_{light}" / sub
                p = d / f"{shape}_rot{rot:03d}_coef{c:03d}_lowres.png"
                if not p.exists():
                    p = next(d.glob(f"{shape}_rot{rot:03d}_coef{c:03d}*.png"))
                s1.append((c, p))
s1_logc = np.log2([s[0] for s in s1])

repo = snapshot_download("bennyguo/zero123-xl-diffusers", local_files_only=True)
clip = CLIPVisionModelWithProjection.from_pretrained(repo, subfolder="image_encoder", variant="fp16", dtype=torch.float32).to(dev).eval()
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def embed(x):
    out = []
    for k in range(0, len(x), 32):
        t = torch.from_numpy(np.ascontiguousarray(x[k:k + 32].transpose(0, 3, 1, 2))).to(dev)
        out.append(clip((F.interpolate(t, size=224, mode="bicubic", antialias=True) - MEAN) / STD).image_embeds.double().cpu().numpy())
    return np.concatenate(out)


def pngs(paths, bg):
    return np.stack([np.asarray(load_object(p, 512, bg=bg).resize((256, 256), Image.LANCZOS)) for p in paths]).astype(np.float32) / 255


E = {}
for bgname, bg in (("white", 1.0), ("gray", 0.5)):
    test = np.stack([to_input(x, a, bg) for x, a in zip(imgs, alphas)])
    real = pngs([FIN / f"stim01_{l}" / f"stim01_rot{r:03d}_coef{c:03d}.png" for l, r in LIGHTS for c in (16, 512)], bg)
    E[bgname] = {"test": np.stack([embed(np.roll(test, sh, axis=(1, 2))) for sh in SHIFTS]),
                 "real": np.stack([embed(np.roll(real, sh, axis=(1, 2))) for sh in SHIFTS]), "s1": embed(pngs([p for _, p in s1], bg))}
del clip; torch.cuda.empty_cache()

data, names, groups, Z, y = load()
soap_m = ridge().fit(data["zero123_clip_nobg"].astype(np.float64), y)
save = {"L": Lm, "h": Hh, "aL": AL, "aH": AH}
fmt = lambda v: " ".join(f"{x:+.2f}" for x in v)

for bgname in ("white", "gray"):
    Et, Er = E[bgname]["test"], E[bgname]["real"]
    phys_m = ridge().fit(E[bgname]["s1"], -s1_logc)
    print(f"\n===== background {bgname} =====")
    for k, model in (("soap", soap_m), ("phys", phys_m)):
        R = np.stack([model.predict(e) for e in Et]); Rr = np.stack([model.predict(e) for e in Er])
        den = (Rr[:, 0::2] - Rr[:, 1::2]).mean(1)                       # ずらしごとの、σt16 − σt512 の 5 照明の平均
        save[f"{bgname}_{k}"] = R
        base1 = (Hh == 1) & np.isclose(AL, 1) & np.isclose(AH, 1)
        chk = np.abs(R[0][base1][np.argsort(Lm[base1])] - Rr[0, 1::2]).max()
        print(f"\n[{k}] range R16 - R512 (mean of 5 lightings) {den[0]:+.3f} | check: unmanipulated image vs production sigma_t 512 PNG, max |diff| {chk:.4f}")
        for h in (1.0, 0.0):
            D = np.zeros((len(SHIFTS), 5, 6, 6))
            for l in range(5):
                b = np.where((Lm == l) & (Hh == h) & np.isclose(AL, 1) & np.isclose(AH, 1))[0][0]
                for i, aL in enumerate(FAC):
                    for j, aH in enumerate(FAC):
                        q = np.where((Lm == l) & (Hh == h) & np.isclose(AL, aL) & np.isclose(AH, aH))[0][0]
                        D[:, l, i, j] = (R[:, q] - R[:, b]) / den
            M = D.mean(1)                                               # (ずらし, aL, aH)
            print(f"  highlights {'kept' if h else 'removed'}: moved, mean of 5 lightings. rows = low-band factor, columns = high-band factor {FAC}")
            for i, aL in enumerate(FAC):
                print(f"     low {aL:+.1f} | " + fmt(M[0, i]))
            print(f"     low band alone (high x 1), factors {FAC}: {fmt(M[0, :, 0])}   range over shifts at factor 0: {M[:, 3, 0].min():+.2f} to {M[:, 3, 0].max():+.2f}")
            print(f"     high band alone (low x 1), factors {FAC}: {fmt(M[0, 0, :])}   range over shifts at factor 0: {M[:, 0, 3].min():+.2f} to {M[:, 0, 3].max():+.2f}")
            print(f"     lightings (of 5) moving up at factor 0: low band {int((D[0, :, 3, 0] > 0).sum())}, high band {int((D[0, :, 0, 3] > 0).sum())}")
        if k == "soap":
            b0 = [np.where((Lm == l) & (Hh == 0) & np.isclose(AL, 1) & np.isclose(AH, 1))[0][0] for l in range(5)]
            b1 = [np.where((Lm == l) & (Hh == 1) & np.isclose(AL, 1) & np.isclose(AH, 1))[0][0] for l in range(5)]
            print(f"  removing the highlights alone moves the readout by {((R[0][b0] - R[0][b1]) / den[0]).mean():+.2f}")
np.savez(HERE / "shading_band_pilot.npz", **save)
