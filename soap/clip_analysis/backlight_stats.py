# 対照: 物体の平均輝度とコントラストだけで同じマッチングをすると、逆光でどうずれるか
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "D:/project/image-to-3d-diffusion/image_to_3d")
from common import load_object, luminance
HERE = Path(__file__).parent
d = np.load(HERE / "backlight_white.npz")
src, shape, light, rot, coef = d["src"], d["shape"], d["light"], d["rot"], d["coef"]
logc = np.log2(coef)
ST, FIN = Path("D:/kohinata/Blender/stage1"), Path("D:/kohinata/Blender/stimuli_final")
def path(i):
    if src[i] == "fin":
        return FIN / f"stim01_{light[i]}" / f"stim01_rot{rot[i]:03d}_coef{coef[i]:03d}.png"
    dd = ST / f"{shape[i]}_{light[i]}" / ("png_k051" if light[i] == "rustig_koppie" else "")
    p = dd / f"{shape[i]}_rot{rot[i]:03d}_coef{coef[i]:03d}_lowres.png"
    return p if p.exists() else next(dd.glob(f"{shape[i]}_rot{rot[i]:03d}_coef{coef[i]:03d}*.png"))
mlum, cont = np.zeros(len(src)), np.zeros(len(src))
for i in range(len(src)):
    im, m = load_object(path(i), 256, bg=1.0, with_mask=True)
    L = luminance(np.asarray(im))[m]
    mlum[i], cont[i] = L.mean(), L.std() / L.mean()
COEFS = (16, 32, 64, 128, 256, 512)
ref = (src == "fin") & (light == "studio") & (rot == 0)
for nm, v in (("mean luminance", mlum), ("RMS contrast", cont)):
    a, b = np.polyfit(logc[ref], v[ref], 1)
    print(f"{nm}: reference rho {spearmanr(logc[ref], v[ref])[0]:+.2f}; studio 0 values " + " ".join(f"{x:.3f}" for x in v[ref]))
    for lab, r, lt in (("front 315", 315, "rustig_koppie"), ("side 225", 225, "rustig_koppie"), ("back 135", 135, "rustig_koppie"), ("studio 180", 180, "studio")):
        te = (src == "fin") & (rot == r) & (light == lt)
        ch = [COEFS[int(np.argmin(np.abs(v[ref] - x)))] for x in v[te]]
        print(f"   {lab:10s} values " + " ".join(f"{x:.3f}" for x in v[te]) + " -> chosen " + " ".join(f"{c:4d}" for c in ch)
              + f" | mean bias {np.mean(np.clip((v[te] - b) / a, 2, 11) - logc[te]):+.2f}")
# CLIP の読み出しと、明るさ・コントラストの関係（本番 30 枚と段階 1 の太陽光）
for k in ("soap", "phys"):
    for lab, sel in (("final 30", src == "fin"), ("stage 1 sun", (src == "s1") & (light == "rustig_koppie"))):
        print(f"{k} readout vs mean luminance / contrast, {lab}: r = {np.corrcoef(d[k][sel], mlum[sel])[0,1]:+.2f} / {np.corrcoef(d[k][sel], cont[sel])[0,1]:+.2f}; vs -log2 sigma_t {np.corrcoef(d[k][sel], -logc[sel])[0,1]:+.2f}")
np.save(HERE / "backlight_stats.npy", np.stack([mlum, cont]))
