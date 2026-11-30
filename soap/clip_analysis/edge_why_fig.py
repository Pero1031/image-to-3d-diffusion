# 図: 遮蔽地図のうち輪郭のセルに集まる割合を、読み出しごとに（CLIP と DINO）
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, INK, BG = "#2a78d6", "#8a8984", "#0b0b0b", "#fcfcfb"
clip = [("半透明（評定で学習）", 0.57, "accent"), ("物体の大きさ", 0.58, "p"), ("赤み", 0.51, "p"), ("背景の明るさ", 0.50, "p"), ("彩度", 0.49, "p"),
        ("物体のコントラスト", 0.46, "p"), ("物体の明るさ", 0.45, "p"),
        ("文: sharp photo − blurry photo", 0.67, "t"), ("文: clear glass − clay", 0.48, "t"), ("文: glossy − matte", 0.48, "t"), ("文: translucent − opaque", 0.41, "t")]
dino = [("半透明（評定で学習）", 0.45, "accent"), ("物体の大きさ", 0.47, "p"), ("背景の明るさ", 0.47, "p"), ("物体の明るさ", 0.45, "p"),
        ("物体のコントラスト", 0.44, "p"), ("赤み", 0.38, "p"), ("彩度", 0.34, "p")]
rand = {"CLIP": (0.40, 0.43, 0.54), "DINO": (0.36, 0.44, 0.55)}
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]}); fig.patch.set_facecolor(BG)
for a, (nm, items) in zip(ax, (("CLIP", clip), ("DINO", dino))):
    lo, md, hi = rand[nm]
    a.axvspan(lo, hi, color=GREY, alpha=0.15, lw=0)
    a.axvline(md, color=GREY, lw=1, ls=":")
    a.axvline(0.32, color=INK, lw=1, ls="--")
    for k, (lab, v, kind) in enumerate(items):
        yv = len(items) - 1 - k
        c = BLUE if kind == "accent" else GREY
        a.plot([0.30, v], [yv, yv], color="#e6e5e0", lw=1, zorder=0)
        a.plot(v, yv, "o", color=c, ms=9 if kind == "accent" else 7, mfc=c if kind != "t" else BG, mew=2)
        a.text(v + 0.008, yv, f"{v:.2f}", va="center", fontsize=9, color=INK)
    a.set_yticks(range(len(items))); a.set_yticklabels([it[0] for it in items][::-1])
    a.set_xlim(0.30, 0.72); a.set_xlabel("遮蔽地図のうち輪郭のセルに集まる割合（写真ごとの中央値）")
    a.text(0.322, len(items) - 0.35, "輪郭のセルの面積 0.32", fontsize=8.5, color=INK)
    a.text(lo + 0.003, -0.85, f"灰色の帯 = 乱数を学習した読み出し 40 個（{lo:.2f}〜{hi:.2f}）", fontsize=8.5, color="#52514e")
    a.set_ylim(-1.1, len(items) - 0.2); a.set_facecolor(BG)
ax[0].set_title("CLIP: 半透明の読み出しは乱数の読み出しより輪郭に寄る（0.57）", loc="left", fontsize=11)
ax[1].set_title("DINO: 半透明の読み出しは乱数と同じ（0.45）", loc="left", fontsize=11)
fig.text(0.01, 0.01, "白抜き = 何も学習しない文の軸（CLIP のみ）。DINO は TripoSR の画像読み取り部（512 画素）。どちらも石けん 122 枚、σ 0.8° の円をぼかした遮蔽。", fontsize=8.5, color="#52514e")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(Path(__file__).parent / "edge_why.png", dpi=130, facecolor=BG); print("ok")
