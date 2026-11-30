# 仮説 2 を先に: 石けんの写真ごとの輪郭のくっきりさ・段差と、評定・CLIP の読み出しの関係
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load
IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
MASKS = ROOT / "data" / "soap_masks" / "final"
data, names, groups, Z, y = load(); n = len(names)
R0 = np.load(ROOT / "data" / "soap_occlusion.npz")["R0"]
def lin(rgb):
    c = rgb / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
P = {k: np.zeros(n) for k in ("edge_sharp", "edge_contrast", "rim_bright", "obj_lum", "obj_contrast", "obj_sat")}
for i, nm in enumerate(names):
    rgb = np.asarray(Image.open(IMAGES / nm).convert("RGB"), np.float64)
    m = np.asarray(Image.open(MASKS / (Path(nm).stem + ".png"))) > 0
    L = lin(rgb) @ np.array([0.2126, 0.7152, 0.0722])
    din = ndimage.distance_transform_edt(m); dout = ndimage.distance_transform_edt(~m)
    lin_in = L[(din > 4) & (din <= 16)].mean(); lin_out = L[(dout > 4) & (dout <= 16)].mean()
    Ls = ndimage.gaussian_filter(L, 1.0)
    g = np.hypot(ndimage.sobel(Ls, 0), ndimage.sobel(Ls, 1)) / 8
    bnd = ((din > 0) & (din <= 2)) | ((dout > 0) & (dout <= 2))
    P["edge_contrast"][i] = abs(lin_in - lin_out)
    P["edge_sharp"][i] = g[bnd].mean() / max(abs(lin_in - lin_out), 1e-3)
    P["rim_bright"][i] = lin_in / L[din > 64].mean() if (din > 64).any() else np.nan   # 縁のすぐ内側 / 内部の明るさ
    mx, mn = rgb.max(-1), rgb.min(-1)
    P["obj_lum"][i] = L[m].mean(); P["obj_contrast"][i] = L[m].std() / L[m].mean(); P["obj_sat"][i] = ((mx - mn) / np.maximum(mx, 1))[m].mean()
r = lambda a, b: np.corrcoef(a[~np.isnan(a)], b[~np.isnan(a)])[0, 1]
for k, v in P.items():
    print(f"{k:14s} r with rating {r(v, y):+.2f}, with CLIP readout {r(v, R0):+.2f}")
X = np.column_stack([P["edge_sharp"], P["edge_contrast"], np.ones(n)])
res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
print(f"partial r(readout, rating | edge sharpness, edge contrast) = {np.corrcoef(res(R0), res(y))[0,1]:+.3f} (raw {np.corrcoef(R0, y)[0,1]:+.3f})")
np.savez(Path(__file__).parent / "edge_props.npz", **P)
