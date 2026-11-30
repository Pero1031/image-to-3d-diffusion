# 埋め込み全体で最も近いスタジオ光 0° の画像を選ぶマッチング（読み出しの学習なし）を、段階 1 の 3 形状 x 8 方向で
import sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from huggingface_hub import snapshot_download
from transformers import CLIPVisionModelWithProjection
sys.path.insert(0, "D:/project/image-to-3d-diffusion/image_to_3d")
from common import load_object
HERE = Path(__file__).parent
d = np.load(HERE / "backlight_white.npz")
src, shape, light, rot, coef, sun = d["src"], d["shape"], d["light"], d["rot"], d["coef"], d["sun"]
logc = np.log2(coef)
ST, FIN = Path("D:/kohinata/Blender/stage1"), Path("D:/kohinata/Blender/stimuli_final")
def path(i):
    if src[i] == "fin":
        return FIN / f"stim01_{light[i]}" / f"stim01_rot{rot[i]:03d}_coef{coef[i]:03d}.png"
    dd = ST / f"{shape[i]}_{light[i]}" / ("png_k051" if light[i] == "rustig_koppie" else "")
    p = dd / f"{shape[i]}_rot{rot[i]:03d}_coef{coef[i]:03d}_lowres.png"
    return p if p.exists() else next(dd.glob(f"{shape[i]}_rot{rot[i]:03d}_coef{coef[i]:03d}*.png"))
dev = "cuda"
clip = CLIPVisionModelWithProjection.from_pretrained(snapshot_download("bennyguo/zero123-xl-diffusers", local_files_only=True), subfolder="image_encoder", variant="fp16", dtype=torch.float32).to(dev).eval()
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
@torch.no_grad()
def embed(x):
    out = []
    for k in range(0, len(x), 32):
        t = torch.from_numpy(np.ascontiguousarray(x[k:k + 32].transpose(0, 3, 1, 2))).to(dev)
        out.append(clip((F.interpolate(t, size=224, mode="bicubic", antialias=True) - MEAN) / STD).image_embeds.double().cpu().numpy())
    return np.concatenate(out)
COEFS = np.array([16, 32, 64, 128, 256, 512])
res = {}
for bgname, bg in (("white", 1.0), ("gray", 0.5)):
    imgs = np.stack([np.asarray(load_object(path(i), 512, bg=bg).resize((256, 256), Image.LANCZOS)) for i in range(len(src))]).astype(np.float32) / 255
    E = embed(imgs); E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.save(HERE / f"backlight_E_{bgname}.npy", E)
    print(f"===== background {bgname}: stage 1, nearest studio 0 deg image of the same shape; bias = log2(chosen / true)")
    angs = sorted(set(sun[(src == "s1") & (light == "rustig_koppie")]))
    B = np.zeros((3, 8, 6))
    for si, sh in enumerate(("stim01", "stim02", "stim03")):
        ref = np.where((src == "s1") & (shape == sh) & (light == "studio") & (rot == 0))[0]
        ref = ref[np.argsort(coef[ref])]
        for ai, a in enumerate(angs):
            te = np.where((src == "s1") & (shape == sh) & (light == "rustig_koppie") & (sun == a))[0]
            te = te[np.argsort(coef[te])]
            ch = COEFS[np.argmax(E[te] @ E[ref].T, 1)]
            B[si, ai] = np.log2(ch / coef[te])
    print("  sun angle:        " + " ".join(f"{a:5.0f}" for a in angs))
    print("  mean bias:        " + " ".join(f"{v:+5.2f}" for v in B.mean((0, 2))))
    for ci, c in enumerate(COEFS):
        print(f"   sigma_t {c:3d}:     " + " ".join(f"{v:+5.2f}" for v in B[:, :, ci].mean(0)))
    for si, sh in enumerate(("stim01", "stim02", "stim03")):
        print(f"   {sh} (mean over sigma_t): " + " ".join(f"{v:+5.2f}" for v in B[si].mean(1)))
    # ずれと太陽の角度の順位相関（形ごとに 8 方向の平均で）
    from scipy.stats import spearmanr
    print("  rho(sun angle, mean bias) per shape: " + ", ".join(f"{spearmanr(angs, B[si].mean(1))[0]:+.2f}" for si in range(3)))
    # 順序が保たれているか: 各方向・各形で、選んだ σt と本当の σt の順位相関
    rr = [[spearmanr(COEFS, (2 ** B[si, ai]) * COEFS)[0] for ai in range(8)] for si in range(3)]
    print("  rank order kept (rho chosen vs true), mean over shapes per angle: " + " ".join(f"{v:+.2f}" for v in np.nanmean(rr, 0)))
    res[bgname] = B
np.save(HERE / "backlight_nn_bias.npy", np.stack([res["white"], res["gray"]]))
