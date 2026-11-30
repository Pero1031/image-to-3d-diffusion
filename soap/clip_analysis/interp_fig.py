# 予備解析の図: (a) 層ごとの読み出し、(b) ヘッドごとの寄与、(c) 濁り / 照明に同調するユニットの数
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})
HERE = Path(__file__).parent
r = np.load(HERE / "interp_results.npz"); A, sh = r["A"], r["sh"]
d = np.load(HERE / "interp_feats.npz")
B1, B2, B3, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#8a8984"
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.15, 1, 1]})
fig.patch.set_facecolor("#fcfcfb")
L = np.arange(25)
a = ax[0]
a.plot(L, A[:, 1], color=B1, lw=2, marker="o", ms=4, label="石けん: パッチの平均 → 評定")
a.plot(L[1:], A[1:, 0], color=B2, lw=2, marker="o", ms=4, label="石けん: CLS → 評定")
a.plot(L, A[:, 4], color=B3, lw=2, marker="o", ms=4, label="人工刺激: 別の照明へ移した濁りの読み出し")
a.axhline(0.686, color=MUTED, lw=1.2, ls="--"); a.text(24, 0.70, "手作りの画像統計 14 個（石けん）", ha="right", va="bottom", color="#52514e", fontsize=9)
a.set_xlabel("層（0 = 入力の直後）"); a.set_ylabel("交差検証の r"); a.set_ylim(0.15, 1.0); a.set_xlim(-0.5, 24.5)
a.legend(frameon=False, loc="lower right", fontsize=9); a.set_title("(a) 半透明の情報は中間の層でほぼそろう", loc="left", fontsize=11)
a.grid(axis="y", color="#e6e5e0", lw=0.8)
b = ax[1]
sub = np.clip(sh[12:], 0, None)
im = b.imshow(sub, cmap="Blues", vmin=0, vmax=0.2, aspect="auto", origin="lower", extent=(-0.5, 15.5, 11.5, 23.5))
for l, h in [(23, 11), (23, 4), (20, 12), (19, 4), (22, 10)]:
    b.text(h, l, f"{sh[l, h]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if sh[l, h] > 0.1 else INK)
b.set_xlabel("ヘッド"); b.set_ylabel("層"); b.set_xticks(range(0, 16, 3)); b.set_yticks(range(12, 24, 2))
cb = fig.colorbar(im, ax=b, fraction=0.046, pad=0.03); cb.set_label("読み出しの分散のうちの割合", fontsize=9); cb.outline.set_visible(False)
b.set_title("(b) 読み出しは最後の層の数個のヘッドを通る", loc="left", fontsize=11)
for s in b.spines.values(): s.set_visible(False)
c = ax[2]
shape, light, coef = d["r_shape"], d["r_light"], d["r_coef"]
logc = np.log2(coef.astype(float)); cell = np.array([f"{x}_{y}_{z}" for x, y, z in zip(shape, light, d["r_rot"])])
nd, nl = [], []
for l in range(24):
    X = d["rend_mlp_mean"][:, l].astype(float); gm = X.mean(0); ss = ((X - gm) ** 2).sum(0) + 1e-12
    shr = lambda f: sum(((X[f == v].mean(0) - gm) ** 2) * (f == v).sum() for v in np.unique(f)) / ss
    sd, sl = shr(logc), shr(light)
    rh = []
    for cc in np.unique(cell):
        i = cell == cc; Xc = X[i] - X[i].mean(0); lc = logc[i] - logc[i].mean()
        rh.append((Xc * lc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0) * (lc ** 2).sum()) + 1e-12))
    rh = np.array(rh); cons = np.maximum((rh > 0).mean(0), (rh < 0).mean(0)); act = X.std(0) > 1e-3
    nd.append((act & (sd >= .5) & (sl < .1) & (cons >= .9)).sum()); nl.append((act & (sl >= .5) & (sd < .1)).sum())
c.plot(range(24), nl, color=B2, lw=2, marker="o", ms=4); c.plot(range(24), nd, color=B1, lw=2, marker="o", ms=4)
c.text(2.5, 1000, "照明に同調", color=INK, fontsize=9, va="center"); c.text(10.5, 200, "濁りに同調（照明によらない）", color=INK, fontsize=9)
c.set_yscale("log"); c.set_xlabel("層"); c.set_ylabel("ユニットの数（4096 個のうち）"); c.set_xlim(-0.5, 23.5)
c.set_title("(c) 照明のユニットが減り、濁りのユニットが残る", loc="left", fontsize=11); c.grid(axis="y", color="#e6e5e0", lw=0.8)
for x in ax: x.set_facecolor("#fcfcfb")
fig.tight_layout(); fig.savefig(HERE / "interp_pilot.png", dpi=130, facecolor=fig.get_facecolor())
print("ok")
