# 図: (a) 本番 30 枚で CLIP が選ぶ σt（順光・横・逆光）、(b) 段階 1 の 8 方向でのずれ、(c) 逆光での明るさ・コントラストとの比較
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({"font.family": "Meiryo", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "xtick.color": "#52514e", "ytick.color": "#52514e"})
HERE = Path(__file__).parent
d = np.load(HERE / "backlight_white.npz")
src, shape, light, rot, coef, sun = d["src"], d["shape"], d["light"], d["rot"], d["coef"], d["sun"]
COEFS = np.array([16, 32, 64, 128, 256, 512])
C1, C2, C3, INK, MUTED, BG = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#8a8984", "#fcfcfb"
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); fig.patch.set_facecolor(BG)
E = np.load(HERE / "backlight_E_white.npy")
ref = np.where((src == "fin") & (light == "studio") & (rot == 0))[0]; ref = ref[np.argsort(coef[ref])]
def nn(sel):
    te = np.where(sel)[0]; te = te[np.argsort(coef[te])]
    return coef[te], COEFS[np.argmax(E[te] @ E[ref].T, 1)]
a = ax[0]
a.plot([16, 512], [16, 512], color=MUTED, lw=1, ls="--", label="正しい σt")
off = {315: 0.94, 225: 1.0, 135: 1.06}
for r, lab, c in ((315, "順光（9°）", C1), (225, "横（99°）", C3), (135, "逆光（171°）", C2)):
    t, ch = nn((src == "fin") & (light == "rustig_koppie") & (rot == r))
    a.plot(t * off[r], ch, color=c, lw=2, marker="o", ms=6, label=lab)
a.set_xscale("log", base=2); a.set_yscale("log", base=2); a.set_xticks(COEFS); a.set_xticklabels(COEFS); a.set_yticks(COEFS); a.set_yticklabels(COEFS)
a.set_xlabel("テスト（太陽光）の本当の σt"); a.set_ylabel("CLIP が選んだスタジオ光 0° の σt")
a.legend(frameon=False, loc="upper left", fontsize=9); a.set_title("(a) 本番 30 枚: 逆光は半透明の側の参照を選ぶ", loc="left", fontsize=11)
a.text(0.98, 0.03, "↓ 下ほど半透明に見えている", transform=a.transAxes, ha="right", fontsize=8.5, color="#52514e")
b = ax[1]
B = np.load(HERE / "backlight_nn_bias.npy")        # (bg, shape, angle, sigma)
angs = sorted(set(sun[(src == "s1") & (light == "rustig_koppie")]))
mid = B[:, :, :, 2:5].mean((0, 3))                  # σt 64-256、2 つの背景の平均
for si, (sh, c) in enumerate((("形 1", C1), ("形 2", C3), ("形 3", C2))):
    b.plot(angs, mid[si], color=c, lw=2, marker="o", ms=5)
    b.text(174, mid[si][-1], sh, color=INK, fontsize=9, va="center")
b.axhline(0, color=MUTED, lw=1)
b.set_xlabel("太陽とカメラの角度（0° = 順光、180° = 逆光）"); b.set_ylabel("ずれ（log2 σt、負 = 半透明に見える）"); b.set_xticks([0, 45, 90, 135, 180]); b.set_xlim(0, 190)
b.set_title("(b) 段階 1: 逆光に近いほど半透明の側へ（形 2 を除く）", loc="left", fontsize=11); b.grid(axis="y", color="#e6e5e0", lw=0.8)
c_ = ax[2]
st = np.load(HERE / "backlight_stats.npy")
def statmatch(v, sel):
    te = np.where(sel)[0]; te = te[np.argsort(coef[te])]
    return COEFS[np.argmin(np.abs(v[te][:, None] - v[ref][None]), 1)]
sel = (src == "fin") & (light == "rustig_koppie") & (rot == 135)
t, ch = nn(sel)
c_.plot([16, 512], [16, 512], color=MUTED, lw=1, ls="--", label="正しい σt")
c_.plot(t * 0.94, ch, color=C2, lw=2, marker="o", ms=6, label="CLIP（埋め込み全体）")
c_.plot(t, statmatch(st[0], sel), color=C1, lw=2, marker="s", ms=5, label="物体の平均輝度だけ")
c_.plot(t * 1.06, statmatch(st[1], sel), color=C3, lw=2, marker="^", ms=6, label="物体のコントラストだけ")
c_.set_xscale("log", base=2); c_.set_yscale("log", base=2); c_.set_xticks(COEFS); c_.set_xticklabels(COEFS); c_.set_yticks(COEFS); c_.set_yticklabels(COEFS)
c_.set_xlabel("逆光のテストの本当の σt"); c_.set_ylabel("選んだスタジオ光 0° の σt")
c_.legend(frameon=False, loc="upper left", fontsize=9); c_.set_title("(c) 逆光: 明るさやコントラストでは説明できない", loc="left", fontsize=11)
for x in ax: x.set_facecolor(BG)
fig.tight_layout(); fig.savefig(HERE / "backlight.png", dpi=130, facecolor=BG); print("ok")
