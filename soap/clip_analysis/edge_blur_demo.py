# 縁をぼかした石けんの写真の例（人の実験の条件を目で確かめるため）
#   1024 画素の写真（実験では約 26°、1 画素 = 0.025°）。σ は度で指定して画素に直す。
#   条件: 元 / 輪郭の帯（シルエットをまたいで内外 0.8°）/ 内側の縁の帯（輪郭から内側 1.6°、シルエットは残す）/
#         内側（縁から離れた所、内側の縁の帯と同じ面積）/ 上側の縁だけ（輪郭の帯の上半分）/ 全体
#   内側をぼかすときは物体の画素だけで平均する（背景がにじまない）。輪郭の帯と全体は普通のぼかし。
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load

HERE = Path(__file__).parent
IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
MASKS = ROOT / "data" / "soap_masks" / "final"
DEG = 1 / 0.025          # 画素 / 度
F = 0.4 * DEG            # 範囲の縁をなだらかにする幅
data, names, groups, Z, y = load()


def smooth(t):
    return np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))


def regions(m):
    d_in = ndimage.distance_transform_edt(m)
    d_out = ndimage.distance_transform_edt(~m)
    s = np.where(m, d_in, -d_out)                      # 符号つきの輪郭からの距離（内側が正）
    sil = smooth((0.8 * DEG + F / 2 - np.abs(s)) / F)  # 輪郭の帯（内外 0.8°）
    inner = m * smooth((1.6 * DEG + F / 2 - s) / F)    # 内側の縁の帯（内側 1.6°）
    area = inner.sum()
    ts = np.sort(s[m])[::-1]                            # 内側の深い所から、同じ面積になるまで
    t = ts[min(int(area), len(ts) - 1)]
    interior = m * smooth((s - t) / F + 0.5)
    ys, xs = np.where(m)
    yc = (ys.min() + ys.max()) / 2
    yy = np.arange(m.shape[0])[:, None] * np.ones((1, m.shape[1]))
    upper = sil * smooth((yc - yy) / (2 * F) + 0.5)    # 輪郭の帯のうち、物体の上半分
    return {"sil": sil, "inner": inner, "interior": interior, "upper": upper}, (yc, ys.min(), xs.min(), xs.max())


def gblur(img, sd):
    return np.stack([ndimage.gaussian_filter(img[..., c], sd, mode="reflect") for c in range(3)], -1)


def objblur(img, m, sd):
    """物体の画素だけで平均したぼかし（背景がにじまない）。物体の外は元のまま。"""
    w = ndimage.gaussian_filter(m.astype(float), sd, mode="reflect")
    b = gblur(img * m[..., None], sd) / np.maximum(w, 1e-6)[..., None]
    return np.where(m[..., None], b, img)


def make(img, m, sd):
    R, info = regions(m)
    gb, ob = gblur(img, sd), objblur(img, m, sd)
    out = {"orig": img,
           "sil": img * (1 - R["sil"][..., None]) + gb * R["sil"][..., None],
           "inner": img * (1 - R["inner"][..., None]) + ob * R["inner"][..., None],
           "interior": img * (1 - R["interior"][..., None]) + ob * R["interior"][..., None],
           "upper": img * (1 - R["upper"][..., None]) + gb * R["upper"][..., None],
           "whole": gb}
    return out, R, info


order = np.argsort(y)
picks = [order[-1], order[len(order) // 2], order[0]]      # 最も半透明 / 中ほど / 最も不透明（評定の平均）
COLS = [("orig", "元の写真"), ("sil", "輪郭の帯\n（シルエットごと）"), ("inner", "内側の縁の帯\n（シルエットは残す）"),
        ("interior", "内側（縁から離れた所、\n同じ面積）"), ("upper", "上側の縁だけ"), ("whole", "全体")]
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10})
SD = 0.4 * DEG
fig, ax = plt.subplots(4, 6, figsize=(18, 12.4))
for ri, i in enumerate(picks):
    img = np.asarray(Image.open(IMAGES / names[i]).convert("RGB"), np.float32) / 255
    m = np.asarray(Image.open(MASKS / (Path(names[i]).stem + ".png"))) > 0
    assert m.shape == img.shape[:2], (m.shape, img.shape)
    out, R, info = make(img, m, SD)
    for ci, (k, lab) in enumerate(COLS):
        a = ax[ri, ci]; a.imshow(np.clip(out[k], 0, 1)); a.set_xticks([]); a.set_yticks([])
        if ri == 0:
            a.set_title(lab, fontsize=11)
        if ci == 0:
            a.set_ylabel(f"{['最も半透明', '中ほど', '最も不透明'][ri]}\n（評定 {y[i]:+.2f}）", fontsize=11)
    if ri == 0:
        R0 = R; m0 = m
for ci, (k, lab) in enumerate(COLS):
    a = ax[3, ci]; a.set_xticks([]); a.set_yticks([])
    w = {"orig": np.zeros_like(R0["sil"]), "whole": np.ones_like(R0["sil"])}.get(k, R0.get(k))
    a.imshow(0.25 * m0 + 0.75 * w, cmap="Greys", vmin=0, vmax=1)
    if ci == 0:
        a.set_ylabel("ぼかした範囲\n（黒、1 行目の石けん）", fontsize=11)
fig.suptitle(f"σ = 0.4°（{SD:.0f} 画素、振幅が半分になる周波数 約 0.47 c/deg）。縮小表示なので、実験の大きさよりぼけが弱く見える", fontsize=12)
fig.tight_layout(); fig.savefig(HERE / "edge_blur_overview.png", dpi=80); plt.close(fig)

# 拡大: 中ほどの石けんの上側の縁を等倍で（実験と同じ画素の大きさ）。ぼかしの強さを変える
i = picks[1]
img = np.asarray(Image.open(IMAGES / names[i]).convert("RGB"), np.float32) / 255
m = np.asarray(Image.open(MASKS / (Path(names[i]).stem + ".png"))) > 0
_, (yc, ytop, x0, x1) = regions(m)
cy, cx = int(ytop), int((x0 + x1) / 2)
crop = lambda a: a[max(cy - 160, 0):max(cy - 160, 0) + 400, max(cx - 300, 0):max(cx - 300, 0) + 600]
tiles = [("元の写真", img)]
for sdeg in (0.2, 0.4, 0.8):
    o, _, _ = make(img, m, sdeg * DEG)
    tiles.append((f"輪郭の帯 σ {sdeg}°", o["sil"]))
o, _, _ = make(img, m, 0.4 * DEG)
tiles += [("内側の縁の帯 σ 0.4°（シルエットは残す）", o["inner"]), ("内側（同じ面積）σ 0.4°", o["interior"])]
H, W = 400, 600
sheet = np.ones((2 * (H + 40), 3 * W + 40, 3), np.float32)
from PIL import ImageDraw, ImageFont
canvas = Image.fromarray((sheet * 255).astype(np.uint8))
dr = ImageDraw.Draw(canvas)
font = ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", 22)
for k, (lab, a) in enumerate(tiles):
    r, c = divmod(k, 3)
    tile = Image.fromarray((np.clip(crop(a), 0, 1) * 255).astype(np.uint8))
    canvas.paste(tile, (c * (W + 20), r * (H + 40) + 36))
    dr.text((c * (W + 20) + 4, r * (H + 40) + 4), lab, fill=(20, 20, 20), font=font)
canvas.save(HERE / "edge_blur_closeup.png")
print("picks:", [(names[j], round(float(y[j]), 2)) for j in picks])
print("saved", HERE / "edge_blur_overview.png", HERE / "edge_blur_closeup.png")
