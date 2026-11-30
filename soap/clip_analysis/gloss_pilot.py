# 予備解析: 濁り（σt）はそのままで表面の反射（光沢）だけを強めたり消したりすると、CLIP の半透明の読み出しは動くか
# （光沢と半透明を取り違えているか）
#
# 画像: 本番 30 枚（stim01、σt 6 水準 x 照明 5 条件、4096 サンプル、リニア RGB）に、Glossy パスの寄与 G を掛け直す。
#       I(g) = I + (g − 1)·G、g = 0（反射なし）, 0.5, 1（元）, 2, 4
#       G = (GlossDir + GlossInd) x GlossCol。色つきのパスは σt16 の描画にしかないので、同じ照明の全 σt に使う
#       （表面の反射は中の濁りにほぼよらない: 物体内の平均で σt16 と σt512 の差は 1.5%）
#       対照 = G を物体の中で大きくぼかしたもの（σ 32 画素）を同じ倍率で足す。足す光の量は同じで、ハイライトの形だけがない
#       表示変換は本番と同じ（リニア x 係数 → クリップ → sRGB。係数は太陽光 0.51、スタジオ光 1.0）
# 読み出し（大きいほど半透明）
#   soap: 石けんの評定で学習したリッジ          phys: 段階 1 の stim02・stim03 で −log2 σt を学習（形は初見）
#   text: cos(画像, translucent) − cos(画像, opaque)
#   確認用 gloss: cos(画像, "a photo of a glossy object") − cos(画像, "a photo of a matte object")。光沢の操作が効いているか
# 指標: 動いた量 = (R(g) − R(1)) / (その読み出しの σt16 と σt512 の差の、5 照明の平均)。+1 = σt を 512 から 16 にしたのと同じ
#
# 実行前の予測（Claude、2026-12-01）
#   1. gloss の文の軸は g とともに上がる（操作の確認）
#   2. soap の読み出しは g とともに上がる（取り違え）。g 1→2 で +0.05〜+0.3
#   3. ぼかした対照では、同じ g の本物の反射より動かない（ハイライトの形に反応している）
#   4. g = 0 でも σt の順序は保たれる（phys で rho −1、soap で照明 5 つのうち 4 つ以上が負）
import sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from huggingface_hub import snapshot_download
from transformers import CLIPVisionModelWithProjection, CLIPModel, CLIPTokenizer
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap"); sys.path.insert(0, "D:/project/image-to-3d-diffusion/image_to_3d")
from ratings import load, ridge
from common import load_object

HERE = Path(__file__).parent
BL = Path("D:/kohinata/Blender")
ST, FIN, REF = BL / "stage1", BL / "stimuli_final", BL / "decompose_test" / "gloss_ref"
dev = "cuda"
COEFS = (16, 32, 64, 128, 256, 512)
LIGHTS = (("studio", 0), ("studio", 180), ("rustig_koppie", 315), ("rustig_koppie", 225), ("rustig_koppie", 135))
GS = (0.0, 0.5, 1.0, 2.0, 4.0)
SHIFTS = ((0, 0), (6, 0), (-6, 0), (0, 6), (0, -6))
KEXP = {"studio": 1.0, "rustig_koppie": 0.51}    # 本番 PNG の表示の係数（info.json の exposure_k。PNG と照合して確認）


def srgb(lin, k):
    c = np.clip(lin * k, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def to_input(rgb, alpha, bg):
    """common.load_object と同じ切り出し（物体が枠の 85%、背景色 bg、512 → 256）を、配列から行う。"""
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


# ---- 画像を作る ----
meta, lin_imgs, alphas = [], [], []          # meta: (照明の番号, σt, 種類 "gloss"/"blur", g)
clipped = {}
for li, (light, rot) in enumerate(LIGHTS):
    z = np.load(REF / f"stim01_{light}_rot{rot:03d}_coef016_4096_passes.npz")
    alpha = z["alpha"]; w = (alpha > 0).astype(np.float32)
    G = (z["gloss_dir"] + z["gloss_ind"]) * z["gloss_col"] * w[..., None]
    Gb = nblur(G, w, 32.0) * w[..., None]
    for c in COEFS:
        I = np.load(FIN / f"stim01_{light}" / f"stim01_rot{rot:03d}_coef{c:03d}_linear.npy").astype(np.float32)[..., :3]
        for g in GS:
            for kind, comp in (("gloss", G), ("blur", Gb)):
                if kind == "blur" and g == 1.0:
                    continue
                x = np.clip(I + (g - 1) * comp, 0, None)
                meta.append((li, c, kind, g)); lin_imgs.append(srgb(x, KEXP[light])); alphas.append(alpha)
                if kind == "gloss":
                    clipped.setdefault(g, []).append(np.mean((x * KEXP[light] >= 1).any(-1)[alpha >= 0.999]))
meta = np.array(meta, dtype=object)
L = meta[:, 0].astype(int); C = meta[:, 1].astype(int); KIND = meta[:, 2].astype(str); Gv = meta[:, 3].astype(float)
logc = np.log2(C)
print(len(meta), "images. share of object pixels clipped at white, by g: " + ", ".join(f"g{g:g} {np.mean(v):.3f}" for g, v in clipped.items()))

# 例の図: 太陽光 225°、σt 16 / 64 / 512 x g 0 / 1 / 2 / 4
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 4, figsize=(10, 7.6))
for r, c in enumerate((16, 64, 512)):
    for q, g in enumerate((0.0, 1.0, 2.0, 4.0)):
        j = np.where((L == 3) & (C == c) & (KIND == "gloss") & (Gv == g))[0][0]
        ax[r, q].imshow(to_input(lin_imgs[j], alphas[j], 1.0)); ax[r, q].set_xticks([]); ax[r, q].set_yticks([])
        if r == 0:
            ax[r, q].set_title(f"gloss x {g:g}", color="black", fontsize=12)
        if q == 0:
            ax[r, q].set_ylabel(f"sigma_t {c}", color="black", fontsize=12)
fig.tight_layout(); fig.savefig(HERE / "gloss_pilot_examples.png", dpi=110); plt.close(fig)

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


E = {}
for bgname, bg in (("white", 1.0), ("gray", 0.5)):
    test = np.stack([to_input(x, a, bg) for x, a in zip(lin_imgs, alphas)])
    orig = np.stack([np.asarray(load_object(FIN / f"stim01_{LIGHTS[l][0]}" / f"stim01_rot{LIGHTS[l][1]:03d}_coef{c:03d}.png", 512, bg=bg)
                                .resize((256, 256), Image.LANCZOS)) for l in range(5) for c in COEFS]).astype(np.float32) / 255
    E[bgname] = {"test": np.stack([embed(np.roll(test, sh, axis=(1, 2))) for sh in SHIFTS]), "orig": embed(orig),
                 "s1": embed(np.stack([np.asarray(load_object(p, 512, bg=bg).resize((256, 256), Image.LANCZOS)) for _, p in s1]).astype(np.float32) / 255)}
del clip; torch.cuda.empty_cache()

tm = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True).to(dev).eval()
tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True)
with torch.no_grad():
    b = tok(["a photo of a translucent object", "a photo of an opaque object", "a photo of a glossy object", "a photo of a matte object"],
            padding=True, return_tensors="pt").to(dev)
    T = tm.get_text_features(**b)
    T = (T if torch.is_tensor(T) else T.pooler_output).double().cpu().numpy()
T /= np.linalg.norm(T, axis=1, keepdims=True)
del tm; torch.cuda.empty_cache()

data, names, groups, Z, y = load()
soap_m = ridge().fit(data["zero123_clip_nobg"].astype(np.float64), y)
unit = lambda e: e / np.linalg.norm(e, axis=1, keepdims=True)
save = {"L": L, "C": C, "kind": KIND, "g": Gv}

for bgname in ("white", "gray"):
    Et = E[bgname]["test"]
    phys_m = ridge().fit(E[bgname]["s1"], -s1_logc)
    R = {"soap": np.stack([soap_m.predict(e) for e in Et]), "phys": np.stack([phys_m.predict(e) for e in Et]),
         "text": np.stack([unit(e) @ (T[0] - T[1]) for e in Et]), "gloss(check)": np.stack([unit(e) @ (T[2] - T[3]) for e in Et])}
    print(f"\n===== background {bgname} =====")
    base = (KIND == "gloss") & (Gv == 1.0)
    o = np.lexsort((C[base], L[base]))
    cs = np.sum(unit(Et[0][base][o]) * unit(E[bgname]["orig"]), 1)
    print(f"check: cosine between the rebuilt g=1 images and the production PNGs: min {cs.min():.4f}, mean {cs.mean():.4f}")
    for k, Rv in R.items():
        save[f"{bgname}_{k}"] = Rv
        rng = np.array([[Rv[s][base & (L == l) & (C == 16)][0] - Rv[s][base & (L == l) & (C == 512)][0] for l in range(5)] for s in range(len(SHIFTS))])
        den = rng.mean(1)                                            # ずらしごとの、σt16 − σt512 の 5 照明の平均
        print(f"\n[{k}] R(sigma_t 16) - R(sigma_t 512) at g=1, per lighting: " + " ".join(f"{v:+.3f}" for v in rng[0]) + f" | mean {den[0]:+.3f}")
        print("   rho(log2 sigma_t, R) per lighting:  " + " | ".join(
            f"g{g:g}: " + " ".join(f"{spearmanr(logc[(KIND == 'gloss') & (Gv == g) & (L == l)], Rv[0][(KIND == 'gloss') & (Gv == g) & (L == l)])[0]:+.2f}" for l in range(5)) for g in (0.0, 1.0, 4.0)))
        print("   moved (R(g) - R(1)) / range, mean of 30 images [range over shifts] | images moving up of 30 | by sigma_t 16, 64, 512")
        for kind in ("gloss", "blur"):
            for g in GS:
                if g == 1.0:
                    continue
                m = (KIND == kind) & (Gv == g)
                o1 = np.lexsort((C[m], L[m]))
                d = (Rv[:, m][:, o1] - Rv[:, base][:, o]) / den[:, None]     # (ずらし, 30)
                byc = " ".join(f"{d[0][C[base][o] == c].mean():+.2f}" for c in (16, 64, 512))
                print(f"   {kind:5s} g={g:<3g}  {d.mean(1)[0]:+.2f} [{d.mean(1).min():+.2f} to {d.mean(1).max():+.2f}] | {int((d[0] > 0).sum()):2d} | {byc}")
np.savez(HERE / "gloss_pilot.npz", **save)
