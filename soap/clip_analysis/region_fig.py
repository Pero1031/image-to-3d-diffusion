# region_test.py の結果の図: 上段に操作の例、下段に「平均のずれ（感度）」と「順位が保たれるか（情報）」
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).parent
res = np.load(HERE / "region_test_res.npy", allow_pickle=True).item()
ex = np.load(HERE / "region_test_example.npy")
CONDS = [("orig", "元の写真"), ("edge_blur", "輪郭の帯をぼかす"), ("body_blur", "本体をぼかす"),
         ("body_blur3", "本体を強くぼかす"), ("band_flat", "内側の縁を平均色に"), ("body_flat", "本体を平均色に"),
         ("obj_flat", "物体全体を平均色に"), ("whole_blur", "写真全体をぼかす")]
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10, "axes.edgecolor": "black", "xtick.color": "black",
                     "ytick.color": "black", "axes.labelcolor": "black"})
fig = plt.figure(figsize=(14, 8.2))
gs0 = fig.add_gridspec(2, 1, height_ratios=[1, 2.6], hspace=0.12)
top = gs0[0].subgridspec(1, 8, wspace=0.08)
bot = gs0[1].subgridspec(1, 2, wspace=0.62)
for k, (key, lab) in enumerate(CONDS):
    a = fig.add_subplot(top[0, k]); a.imshow(ex[k].transpose(1, 2, 0)); a.set_xticks([]); a.set_yticks([])
    a.set_title(f"{k + 1}. {lab}", fontsize=9)

# 左: 平均のずれ と 評定との相関（元の写真で学習した読み出しをそのまま当てる）。CLIP
ax = fig.add_subplot(bot[0, 0])
for k, (key, lab) in enumerate(CONDS):
    v = res[("CLIP", key)]
    ax.scatter(v["shift"], v["r"], s=40, color="black", zorder=3)
    dx, ha = (0.03, "left")
    if key == "obj_flat":
        dx, ha = (0.03, "left")
    ax.annotate(f"{k + 1}", (v["shift"], v["r"]), xytext=(6, 4), textcoords="offset points", fontsize=10, color="black")
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("読み出しの平均のずれ（評定の SD 単位、負 = 不透明の側）")
ax.set_ylabel("評定との相関 r（元の写真で学習した読み出しをそのまま当てる）")
ax.set_title("CLIP: 動く量と、順位が保たれるかは別", fontsize=11)
ax.set_xlim(-0.95, 0.55); ax.set_ylim(0.35, 0.96)
ax.grid(color="#b0b0b0", lw=0.8); ax.set_axisbelow(True)

# 右: 学習し直した r（その操作の後にも情報が残るか）。CLIP と DINO
ax = fig.add_subplot(bot[0, 1])
yy = np.arange(len(CONDS))[::-1]
for model, mk, off in (("CLIP", "o", 0.12), ("DINO", "s", -0.12)):
    ax.scatter([res[(model, k)]["refit"] for k, _ in CONDS], yy + off, marker=mk, s=40,
               facecolor="black" if model == "CLIP" else "white", edgecolor="black", zorder=3, label=model)
ax.set_yticks(yy); ax.set_yticklabels([f"{k + 1}. {lab}" for k, (_, lab) in enumerate(CONDS)])
ax.set_xlabel("評定との相関 r（操作した写真で学習し直す、石けんを外した交差検証）")
ax.set_title("どちらか一方の領域が残れば、情報はほぼ足りる", fontsize=11)
ax.set_xlim(0.6, 0.95)
ax.grid(color="#b0b0b0", lw=0.8); ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=True, edgecolor="black")
fig.text(0.01, 0.005, "石けん 122 枚。輪郭の帯 = シルエットの内外 1.2°、内側の縁 = 輪郭から内側 1.2°（物体の約 25%）、本体 = それより内側。"
         "背景には触れていない。DINO は TripoSR の画像読み取り部。", fontsize=9, color="black")
fig.savefig(HERE / "region_test.png", dpi=100, bbox_inches="tight"); plt.close(fig)
print("saved", HERE / "region_test.png")
