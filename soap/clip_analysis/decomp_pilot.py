# 予備解析: 半透明（σt16）と不透明（σt512）の差 Δ を成分に分けて足す / 引く合成画像 20 枚
# （D:/kohinata/Blender/decompose_test/pilot_stimuli、stim01・太陽光 225°）で、CLIP の読み出しはどの成分で動くか
#
# 画像: 十分性 = 不透明 + α·S、必要性 = 半透明 − S、対照 = S を左右反転して足す。
#       S は物体内の平均を引いてあるので、物体の平均輝度は元の画像と同じ（平均の明るさでは説明できない）
# 読み出し（大きいほど半透明）
#   soap: 石けんの評定で学習したリッジ（背景なしの特徴、122 枚すべて）
#   text: ゼロショット cos(画像, "a photo of a translucent object") − cos(画像, "... an opaque object")
#   phys: 段階 1 の 288 枚で −log2 σt を学習（stim01 の 225° は学習から外す）
# 指標
#   動いた割合 = (R − R[不透明]) / (R[半透明] − R[不透明])。十分性では 0 → 1 が「全部動いた」、
#               必要性では 1 → 0 が「全部消えた」
#   等価 σt   = 実レンダリング 6 枚（σt16〜512、225°）の R を log2 σt に直線で当てはめて逆に解く
#   ゆれ       = 画像を 6 画素（256 画素中）上下左右にずらした 5 通りの最小〜最大
#
# 実行前の予測（Claude、2026-12-01）
#   1. 粗い帯域だけ足すと半分以上動く（石けんでは 0.5 c/deg より下で足りたため）。細〜中の帯域では 0.3 未満
#   2. 半透明から粗い帯域を引くと半分以上消える。細〜中を引いても 0.3 未満しか消えない
#   3. 左右反転した細〜中・低次散乱を足しても、反転しない場合より動かない
#   4. 実レンダリング 6 枚の順序は text と phys で保たれる。soap は人工刺激で目盛りが縮むので、崩れてもおかしくない
import csv, sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from huggingface_hub import snapshot_download
from transformers import CLIPVisionModelWithProjection, CLIPModel, CLIPTokenizer
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap"); sys.path.insert(0, "D:/project/image-to-3d-diffusion/image_to_3d")
from ratings import load, ridge
from common import load_object

HERE = Path(__file__).parent
PIL_ = Path("D:/kohinata/Blender/decompose_test/pilot_stimuli")
ST, FIN = Path("D:/kohinata/Blender/stage1"), Path("D:/kohinata/Blender/stimuli_final")
dev = "cuda"
COEFS = (16, 32, 64, 128, 256, 512)
SHIFTS = ((0, 0), (6, 0), (-6, 0), (0, 6), (0, -6))

with open(PIL_ / "pilot_conditions.csv", encoding="utf-8-sig") as f:
    cond = list(csv.DictReader(f))
pil = [(r["image_id"], PIL_ / r["file_png"]) for r in cond]
real = [(f"final_s{c:03d}", FIN / "stim01_rustig_koppie" / f"stim01_rot225_coef{c:03d}.png") for c in COEFS]
s1 = []
for shape in ("stim01", "stim02", "stim03"):
    for light, sub in (("studio", ""), ("rustig_koppie", "png_k051")):
        for rot in range(0, 360, 45):
            for c in COEFS:
                d = ST / f"{shape}_{light}" / sub
                p = d / f"{shape}_rot{rot:03d}_coef{c:03d}_lowres.png"
                if not p.exists():
                    p = next(d.glob(f"{shape}_rot{rot:03d}_coef{c:03d}*.png"))
                s1.append((shape, light, rot, c, p))
keep = np.array([not (s[0] == "stim01" and s[1] == "rustig_koppie" and s[2] == 225) for s in s1])
s1_logc = np.log2([s[3] for s in s1])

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


def images(paths, bg):
    return np.stack([np.asarray(load_object(p, 512, bg=bg).resize((256, 256), Image.LANCZOS)) for p in paths]).astype(np.float32) / 255


E = {}
for bgname, bg in (("white", 1.0), ("gray", 0.5)):
    test = images([p for _, p in pil + real], bg)                      # 物体は枠の 85% なので、6 画素ずらしても切れない
    E[bgname] = {"test": np.stack([embed(np.roll(test, sh, axis=(1, 2))) for sh in SHIFTS]),
                 "s1": embed(images([s[4] for s in s1], bg))}
del clip; torch.cuda.empty_cache()

tm = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True).to(dev).eval()
tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True)
with torch.no_grad():
    b = tok(["a photo of a translucent object", "a photo of an opaque object"], padding=True, return_tensors="pt").to(dev)
    T = tm.get_text_features(**b)
    T = (T if torch.is_tensor(T) else T.pooler_output).double().cpu().numpy()
T /= np.linalg.norm(T, axis=1, keepdims=True)
del tm; torch.cuda.empty_cache()

data, names, groups, Z, y = load()
soap_m = ridge().fit(data["zero123_clip_nobg"].astype(np.float64), y)

ids = [i for i, _ in pil + real]
ix = {k: n for n, k in enumerate(ids)}
n_p = len(pil)
logc_real = np.log2(COEFS)
label = {r["image_id"]: f'{r["group"]:14s} {r["component"]}' + (f' α{r["alpha"]}' if r["alpha"] else "") for r in cond}
save = {"ids": np.array(ids)}

for bgname in ("white", "gray"):
    Et = E[bgname]["test"]                                             # (ずらし, 画像, 768)
    phys_m = ridge().fit(E[bgname]["s1"][keep], -s1_logc[keep])
    R = {"soap": np.stack([soap_m.predict(e) for e in Et]),
         "text": np.stack([(e / np.linalg.norm(e, axis=1, keepdims=True)) @ (T[0] - T[1]) for e in Et]),
         "phys": np.stack([phys_m.predict(e) for e in Et])}
    print(f"\n===== background {bgname} =====")
    # 確認: 作り直した基準の 2 枚は本番の PNG と同じ埋め込みか
    e0 = Et[0] / np.linalg.norm(Et[0], axis=1, keepdims=True)
    print(f"check: cos(base_s512, final_s512) {e0[ix['base_s512']] @ e0[ix['final_s512']]:.4f}, "
          f"cos(target_s016, final_s016) {e0[ix['target_s016']] @ e0[ix['final_s016']]:.4f}, "
          f"cos(base_s512, target_s016) {e0[ix['base_s512']] @ e0[ix['target_s016']]:.4f}")
    fr = {}
    for k, Rv in R.items():
        r_real = Rv[:, n_p:]                                           # 実レンダリング 6 枚
        a, b_ = np.polyfit(logc_real, r_real[0], 1)
        print(f"\n[{k}] real renders sigma_t {COEFS}: " + " ".join(f"{v:+.3f}" for v in r_real[0])
              + f" | rho with log2 sigma_t {spearmanr(logc_real, r_real[0])[0]:+.2f}"
              + f" | shift range of (R16 - R512): {np.min(r_real[:, 0] - r_real[:, -1]):+.3f} to {np.max(r_real[:, 0] - r_real[:, -1]):+.3f}")
        lo, hi = Rv[:, [ix["base_s512"]]], Rv[:, [ix["target_s016"]]]
        f_ = (Rv - lo) / (hi - lo)                                     # ずらしごとに、その基準 2 枚で割る
        fr[k] = f_
        eq = 2 ** np.clip((Rv[0] - b_) / a, 2, 11)
        print("   image                                              moved fraction (range over shifts)   equivalent sigma_t")
        for i in ids[:n_p]:
            j = ix[i]
            print(f"   {i:18s} {label[i]:34s} {f_[0, j]:+.2f} ({f_[:, j].min():+.2f} to {f_[:, j].max():+.2f})   {eq[j]:6.0f}")
        save[f"{bgname}_{k}"] = Rv; save[f"{bgname}_{k}_frac"] = f_
    # 埋め込み全体で最も近い実レンダリング（読み出しを使わない）
    print("\nnearest real render in the whole embedding (cosine): "
          + ", ".join(f"{i}→{COEFS[int(np.argmax(e0[n_p:] @ e0[ix[i]]))]}" for i in ids[5:n_p]))
np.savez(HERE / "decomp_pilot.npz", **save)
