# 予備解析: 照明の向きだけを変えると、CLIP の半透明の読み出しは変わるか（人では逆光の方が半透明に見えやすい）
#
# 刺激
#   段階 1: 3 形状 x 2 照明 x 8 回転 x σt 6 水準（400x300）。太陽光（Rustig Koppie）の回転 rot と、
#           カメラから見た太陽の方位 a: a = (324 - rot) mod 360、カメラとの角度 = min(a, 360 - a)
#           （0° = 順光、180° = 逆光。本番の表 315→9°、225→99°、135→171°、180→144°、45→81° と一致）
#   本番:   stim01 x σt 6 x 照明 5（800x600）。予定のマッチング実験と同じ: テスト = 太陽の順光・横・逆光、
#           調整側 = スタジオ光 0°
# 読み出し（大きいほど半透明）
#   soap: 石けんの評定で学習したリッジ（背景なしの特徴、122 枚すべて）。人の評定のモデル
#   text: ゼロショット cos(画像, "a photo of a translucent object") - cos(画像, "... an opaque object")
#   phys: 段階 1 で -log2 σt を学習（その回転を除いて学習: 回転を 1 つずつ外す）。物理の最適に近い線形の読み出し
# マッチング: 同じ形のスタジオ光 0° の 6 枚で、読み出しを log2 σt に直線で当てはめ、それを逆に解いて
#   「スタジオ光 0° なら何 σt に相当するか」を出す。ずれ = その log2 σt - 本当の log2 σt（負 = より半透明に見える）
import sys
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
ST, FIN = Path("D:/kohinata/Blender/stage1"), Path("D:/kohinata/Blender/stimuli_final")
dev = "cuda"
COEFS = (16, 32, 64, 128, 256, 512)

items = []
for shape in ("stim01", "stim02", "stim03"):
    for light, sub in (("studio", ""), ("rustig_koppie", "png_k051")):
        for rot in range(0, 360, 45):
            for c in COEFS:
                d = ST / f"{shape}_{light}" / sub
                p = d / f"{shape}_rot{rot:03d}_coef{c:03d}_lowres.png"
                if not p.exists():
                    p = next(d.glob(f"{shape}_rot{rot:03d}_coef{c:03d}*.png"))
                items.append(("s1", shape, light, rot, c, p))
for light, rot in (("studio", 0), ("studio", 180), ("rustig_koppie", 315), ("rustig_koppie", 225), ("rustig_koppie", 135)):
    for c in COEFS:
        items.append(("fin", "stim01", light, rot, c, FIN / f"stim01_{light}" / f"stim01_rot{rot:03d}_coef{c:03d}.png"))
src = np.array([it[0] for it in items]); shape = np.array([it[1] for it in items]); light = np.array([it[2] for it in items])
rot = np.array([it[3] for it in items]); coef = np.array([it[4] for it in items]); logc = np.log2(coef)
az = (324 - rot) % 360
sun = np.where(light == "rustig_koppie", np.minimum(az, 360 - az), np.nan)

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
    imgs = np.stack([np.asarray(load_object(it[5], 512, bg=bg).resize((256, 256), Image.LANCZOS)) for it in items]).astype(np.float32) / 255
    E[bgname] = embed(imgs)
    if bgname == "white":
        np.save(HERE / "backlight_imgs_white.npy", (imgs * 255).astype(np.uint8))
del clip; torch.cuda.empty_cache()

tm = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True).to(dev).eval()
tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True)
with torch.no_grad():
    b = tok(["a photo of a translucent object", "a photo of an opaque object"], padding=True, return_tensors="pt").to(dev)
    T = tm.get_text_features(**b).double().cpu().numpy()
T /= np.linalg.norm(T, axis=1, keepdims=True)
del tm; torch.cuda.empty_cache()

data, names, groups, Z, y = load()
soap_m = ridge().fit(data["zero123_clip_nobg"].astype(np.float64), y)


def readouts(Eb):
    En = Eb / np.linalg.norm(Eb, axis=1, keepdims=True)
    out = {"soap": soap_m.predict(Eb), "text": En @ T[0] - En @ T[1]}
    s1 = src == "s1"
    ph = np.full(len(items), np.nan)
    for r in np.unique(rot[s1]):                       # 段階 1: その回転を除いて学習
        tr = s1 & (rot != r)
        m = ridge().fit(Eb[tr], -logc[tr])
        ph[s1 & (rot == r)] = m.predict(Eb[s1 & (rot == r)])
    m = ridge().fit(Eb[s1 & ~((shape == "stim01") & np.isin(rot, (0, 315, 225, 135)))], -logc[s1 & ~((shape == "stim01") & np.isin(rot, (0, 315, 225, 135)))])
    ph[~s1] = m.predict(Eb[~s1])                       # 本番: stim01 の同じ回転は学習から外す
    out["phys"] = ph
    return out


def match(Rv, ref, test):
    """ref の 6 枚で R = a log2σt + b を当てはめ、test の R から log2σt を逆に解く。"""
    a, b = np.polyfit(logc[ref], Rv[ref], 1)
    return (Rv[test] - b) / a, a, spearmanr(logc[ref], Rv[ref])[0]


for bgname in ("white", "gray"):
    R = readouts(E[bgname])
    print(f"\n===== background {bgname} =====")
    print("Stage 1 (sun light, 3 shapes): bias in log2 sigma_t vs studio 0 deg of the same shape (negative = looks more translucent)")
    print("  readout | ref slope per log2 / rho (stim01, 02, 03) | sun angle from camera: " + "  ".join(f"{a:4.0f}" for a in sorted(set(sun[(src == 's1') & (light == 'rustig_koppie')]))))
    for k, Rv in R.items():
        bias = {}
        info = []
        for sh in ("stim01", "stim02", "stim03"):
            ref = (src == "s1") & (shape == sh) & (light == "studio") & (rot == 0)
            for r in range(0, 360, 45):
                te = (src == "s1") & (shape == sh) & (light == "rustig_koppie") & (rot == r)
                m_, a, rho = match(Rv, ref, te)
                bias.setdefault(sun[te][0], []).append(np.clip(m_, 2, 11) - logc[te])
            info.append(f"{a:+.3f}/{rho:+.2f}")
        angs = sorted(bias)
        mb = [np.mean(bias[a]) for a in angs]
        # 太陽の角度とずれの関係（3 形状 x 8 回転 x 6 σt の全体で）
        allb = np.concatenate([np.concatenate(bias[a]) for a in angs]); alla = np.concatenate([[a] * len(np.concatenate(bias[a])) for a in angs])
        print(f"  {k:5s}   | {', '.join(info)} | " + "  ".join(f"{v:+4.1f}" for v in mb) + f"   rho(angle, bias) {spearmanr(alla, allb)[0]:+.2f}")
    # 形・σt ごとの、逆光（171°）と順光（9°）の差
    print("  back (171 deg) minus front (9 deg), per shape and sigma_t (log2 units of the matched sigma_t):")
    for k, Rv in R.items():
        rows = []
        for sh in ("stim01", "stim02", "stim03"):
            ref = (src == "s1") & (shape == sh) & (light == "studio") & (rot == 0)
            f_ = (src == "s1") & (shape == sh) & (light == "rustig_koppie") & (rot == 315)
            b_ = (src == "s1") & (shape == sh) & (light == "rustig_koppie") & (rot == 135)
            mf, _, _ = match(Rv, ref, f_); mb_, _, _ = match(Rv, ref, b_)
            rows.append(np.clip(mb_, 2, 11) - np.clip(mf, 2, 11))
        rows = np.array(rows)
        print(f"    {k:5s}: " + " | ".join(f"{sh}: " + " ".join(f"{v:+.1f}" for v in rr) for sh, rr in zip(("stim01", "stim02", "stim03"), rows))
              + f" | negative in {np.mean(rows < 0):.0%}")

    print("Final 30 (the planned matching experiment): model's 6-choice match on the studio 0 deg images (sigma_t)")
    ref = (src == "fin") & (light == "studio") & (rot == 0)
    for k, Rv in R.items():
        print(f"  {k:5s} reference rho {spearmanr(logc[ref], Rv[ref])[0]:+.2f}")
        for lab, r in (("front 315", 315), ("side 225", 225), ("back 135", 135), ("studio 180", 180)):
            te = (src == "fin") & (rot == r) & ((light == "rustig_koppie") if r != 180 else (light == "studio"))
            ch = [COEFS[int(np.argmin(np.abs(Rv[ref] - v)))] for v in Rv[te]]
            m_, _, _ = match(Rv, ref, te)
            print(f"     {lab:10s} true " + " ".join(f"{c:4d}" for c in coef[te]) + " -> chosen " + " ".join(f"{c:4d}" for c in ch)
                  + f" | mean bias (continuous) {np.mean(np.clip(m_, 2, 11) - logc[te]):+.2f}")
    # 埋め込み全体で最も近い参照（読み出しを使わない）
    En = E[bgname] / np.linalg.norm(E[bgname], axis=1, keepdims=True)
    print("  nearest studio 0 deg image in the whole embedding (cosine):")
    for lab, r in (("front 315", 315), ("side 225", 225), ("back 135", 135)):
        te = (src == "fin") & (rot == r) & (light == "rustig_koppie")
        ch = [COEFS[int(np.argmax(En[ref] @ e))] for e in En[te]]
        print(f"     {lab:10s} true " + " ".join(f"{c:4d}" for c in coef[te]) + " -> chosen " + " ".join(f"{c:4d}" for c in ch))
    np.savez(HERE / f"backlight_{bgname}.npz", **R, src=src, shape=shape, light=light, rot=rot, coef=coef, sun=sun)
