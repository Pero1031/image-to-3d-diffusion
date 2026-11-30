# 平均色で塗る遮蔽の地図（3）: 例の写真に地図と注視を重ねた図と、3 つのまとめ
#   赤 = そこを消すと読み出しが下がる（そこが「半透明」の側へ押していた）、青 = その逆。
#   地図は写真ごとに、物体の中の最大の絶対値で割って同じ色の幅にする（写真どうしの大きさは比べない）。
#   T = O x sign(d) は 1 枚の写真の中では O の符号を変えただけなので、地図としては O だけを描く。
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load

HERE = Path(__file__).parent
IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
FIXATIONS = Path("D:/project/vision-experiments/Tobii_pro/data/master_fixations.csv")
data, names, groups, Z, y = load()
n = len(names)
occ = np.load(ROOT / "data" / "soap_occlusion.npz")
objcell = occ["cellfrac"] >= 0.5
mp = np.load(HERE / "fill_maps.npz")
res = np.load(HERE / "fill_results.npy", allow_pickle=True).item()
dg = np.load(HERE / "fill_diag.npy", allow_pickle=True).item()
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10, "axes.edgecolor": "black", "xtick.color": "black",
                     "ytick.color": "black", "axes.labelcolor": "black"})

fx = {}
for r in csv.DictReader(open(FIXATIONS, encoding="utf-8-sig")):
    if r["x_img_px"] and r["image_name"] in names and float(r["onset_sec"]) >= 0.1 and r["participant_id"] != "P003":
        fx.setdefault(r["image_name"], []).append((float(r["x_img_px"]), float(r["y_img_px"])))

order = np.argsort(y)
picks = [order[-1], order[-8], order[7], order[0]]
COLS = [("photo", "写真と注視（5 人）"), ("CLIP_blur_O", "CLIP、ぼかす"), ("CLIP_fill_O", "CLIP、平均色で塗る"),
        ("DINO_blur_O", "DINO、ぼかす"), ("DINO_fill_O", "DINO、平均色で塗る")]
fig = plt.figure(figsize=(14, 16.5))
gs0 = fig.add_gridspec(2, 1, height_ratios=[4, 1.35], hspace=0.1)
top = gs0[0].subgridspec(len(picks), 5, wspace=0.04, hspace=0.06)
for ri, i in enumerate(picks):
    img = np.asarray(Image.open(IMAGES / names[i]).convert("RGB").resize((512, 512), Image.LANCZOS))
    for cj, (k, lab) in enumerate(COLS):
        a = fig.add_subplot(top[ri, cj]); a.set_xticks([]); a.set_yticks([])
        a.imshow(img, alpha=1.0 if k == "photo" else 0.45)
        if k == "photo":
            f = np.array(fx.get(names[i], [])) / 2
            if len(f):
                a.scatter(f[:, 0], f[:, 1], s=9, facecolor="yellow", edgecolor="black", linewidth=0.5)
        else:
            m = mp[k][i].copy()
            m[~objcell[i]] = np.nan
            lim = np.nanmax(np.abs(m))
            a.imshow(np.ma.masked_invalid(m), cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(0, 512, 512, 0),
                     interpolation="nearest", alpha=0.85)
        if ri == 0:
            a.set_title(lab, fontsize=11)
        if cj == 0:
            a.set_ylabel(f"評定 {y[i]:+.2f}\n（{'半透明' if y[i] > 0 else '不透明'}の側）", fontsize=10)

bot = gs0[1].subgridspec(1, 3, wspace=0.75, width_ratios=[1, 1, 1.25])
ROWS = [("CLIP", "blur"), ("CLIP", "fill"), ("DINO", "blur"), ("DINO", "fill")]
RLAB = [f"{m}、{'ぼかす' if o == 'blur' else '平均色'}" for m, o in ROWS]
yy = np.arange(len(ROWS))[::-1]

# (a) 読み出しが動く量のうち、輪郭のセルの割合
ax = fig.add_subplot(bot[0, 0])
for (mdl, oc), yv in zip(ROWS, yy):
    d = dg[(mdl, oc)]
    ax.errorbar(d["share"], yv, xerr=[[d["share"] - d["share_ci"][0]], [d["share_ci"][1] - d["share"]]],
                fmt="o", color="black", ms=6, capsize=3)
ax.axvline(dg["area"], color="black", lw=1, ls="--")
ax.text(dg["area"] + 0.012, yy[0] + 0.35, "輪郭のセルの\n面積の割合", fontsize=9, va="center")
ax.set_yticks(yy); ax.set_yticklabels(RLAB)
ax.set_xlim(0, 0.8); ax.set_ylim(-0.6, len(ROWS) - 0.1)
ax.set_xlabel("動く量 |O| のうち輪郭のセルの割合")
ax.set_title("a. 敏感な場所は遮蔽のしかたで変わる", fontsize=10.5, loc="left")
ax.grid(color="#b0b0b0", lw=0.8); ax.set_axisbelow(True)

# (b) 1 セル消したとき、その写真の「平均からのずれ」が何 % 縮むか（輪郭 / 本体）
ax = fig.add_subplot(bot[0, 1])
for lab, mk, off, fc in (("outline", "o", 0.13, "black"), ("interior", "s", -0.13, "white")):
    for (mdl, oc), yv in zip(ROWS, yy):
        v, c = dg[(mdl, oc)][lab]
        ax.errorbar(100 * v, yv + off, xerr=[[100 * (v - c[0])], [100 * (c[1] - v)]], fmt=mk, ms=6, capsize=3,
                    color="black", markerfacecolor=fc, label=("輪郭のセル" if lab == "outline" else "本体のセル") if yv == yy[0] else None)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels(RLAB)
ax.set_ylim(-0.6, len(ROWS) - 0.1)
ax.set_xlabel("1 セル消すと平均からのずれが縮む割合（%）")
ax.set_title("b. 石けんどうしの差を生む場所", fontsize=10.5, loc="left")
ax.grid(color="#b0b0b0", lw=0.8); ax.set_axisbelow(True)
ax.legend(loc="upper left", frameon=True, edgecolor="black", fontsize=9)

# (c) 人は地図の高い所を見るか
ax = fig.add_subplot(bot[0, 2])
keys = list(res["nss"]["all"].keys())
lab = {"luminance": "輝度", "|O| blur (CLIP)": "|O| CLIP、ぼかす", "T blur (CLIP)": "T CLIP、ぼかす",
       "|O| fill (CLIP)": "|O| CLIP、平均色", "O fill (CLIP)": "O CLIP、平均色", "T fill (CLIP)": "T CLIP、平均色",
       "T fill (DINO)": "T DINO、平均色"}
yk = np.arange(len(keys))[::-1]
for k, yv in zip(keys, yk):
    v, c = res["nss"]["all"][k]
    ax.errorbar(v, yv, xerr=[[v - c[0]], [c[1] - v]], fmt="o", color="black", ms=6, capsize=3)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(yk); ax.set_yticklabels([lab[k] for k in keys])
ax.set_xlabel("注視点での値 − 典型の見方での期待値（SD）")
ax.set_title("c. 人は地図の高い所を見るか", fontsize=10.5, loc="left")
ax.grid(color="#b0b0b0", lw=0.8); ax.set_axisbelow(True)

fig.text(0.01, 0.062, "\n".join([
    "石けん 122 枚、セル 13,566。遮蔽 = 半径 1.6° の円を、ぼかす（σ 0.8°）か、その物体の平均色で塗る。O = 元の読み出し − 遮蔽後の読み出し。",
    "地図の赤 = 消すと読み出しが下がる所、青 = 上がる所。写真ごとに、物体の中の最大の絶対値で色の幅をそろえた。",
    "T = O × （その写真の読み出しが平均より上なら +1、下なら −1）。b は、写真ごとの 1 セルあたりの平均の O を、読み出しの平均からのずれに回帰した傾き。",
    "c は参加者 5 人の注視 3,930 回、物体の中だけ。95% 区間はどれも石けんの再標本化。"]),
    fontsize=9, color="black", va="top")
fig.savefig(HERE / "fill_maps.png", dpi=90, bbox_inches="tight"); plt.close(fig)
print("saved", HERE / "fill_maps.png")
