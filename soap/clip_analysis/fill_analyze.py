# 順位を生む場所の地図（2）: 平均色で塗る遮蔽から地図を作り、ぼかしの遮蔽と比べ、人の注視と比べる
#
# 地図（16 x 16 のセル、物体のセルだけ）
#   O  = R(元) - R(遮蔽)。正 = そこを消すと読み出しが下がる（そこが「半透明」の側へ押していた）
#   T  = O x sign(d)、d = その写真の読み出し - 122 枚の平均。正 = そこを消すと読み出しが平均に近づく
#        = その石けんらしさ（ほかとの違い）を生んでいた場所。全部の石けんが同じ向きに動く分は、
#        半透明の側と不透明の側の写真で符号が逆になるので、写真をまたいで平均すると打ち消し合う。
#   領域ごとの「順位への寄与」: sum_i sum_{セル in 領域} O_i d_i / sum_i sum_{全セル} O_i d_i
#        （その領域を消したときに、読み出しの散らばりがどれだけ縮むかの 1 次近似）
# 注視との比較は soap/gaze_readout.py と同じ: 参加者 5 人（P003 を除く）、提示 0.1 秒より前に始まった注視を捨てる、
#   物体のセルの注視だけ。(i) 注視点での地図の値（物体の中で標準化）- 典型の見方での期待値。
#   (ii) log 典型 + 輝度 に地図を足したときの、注視 1 回あたりの情報量の上積み（石けんごとに評価側へ回す）。
#
# 実行前に決めたこと（平均色の遮蔽の結果を見る前に書いた）
#   予測 1  平均色の遮蔽では、順位への寄与は本体（輪郭以外のセル）に多い: 輪郭のセルの寄与の割合は、
#           ぼかしの遮蔽での割合より小さい。
#   予測 2  T は輝度と正に相関する（明るい所が順位の情報を持つ）。そのため T の (i) は正に出うる。
#   判断    T を log 典型 + 輝度 に足した上積みの 95% 区間が 0 を含まなければ、人は「順位を生む場所」を
#           輝度と典型の見方を超えて見ている、とする。含めば、輝度を超える証拠はない。
import csv
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import LeaveOneGroupOut
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load, ridge

HERE = Path(__file__).parent
FIXATIONS = Path("D:/project/vision-experiments/Tobii_pro/data/master_fixations.csv")
MASKS = ROOT / "data" / "soap_masks" / "final"
SIZE, BASE, SIGMA, G = 1024, 128, 30.0, 16
MIN_ONSET, EXCLUDE, N_BOOT = 0.1, {"P003"}, 2000
rng = np.random.default_rng(0)
data, names, groups, Z, y = load()
n = len(names)
occ = np.load(ROOT / "data" / "soap_occlusion.npz")
assert list(occ["names"]) == names
objcell = occ["cellfrac"] >= 0.5
fe = np.load(HERE / "fill_embeds.npz"); be = np.load(HERE / "edge_why_embeds.npz")
assert (fe["cell_img"] == be["cell_img"]).all() and (fe["cell_rc"] == be["cell_rc"]).all()
ci, rc, outline = fe["cell_img"], fe["cell_rc"], fe["outline"]
ids = sorted(set(groups))
index = {g: np.where(groups == g)[0] for g in ids}


def rr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def fit_logo(E, t):
    W, P = np.zeros((n, E.shape[1])), np.zeros(n)
    for tr, te in LeaveOneGroupOut().split(E, t, groups):
        m = ridge().fit(E[tr], t[tr])
        W[te] = m[1].coef_ / m[0].scale_
        P[te] = m.predict(E[te])
    return W, P


def boot_soaps(fn):
    out = [fn(np.concatenate([index[g] for g in rng.choice(ids, len(ids))])) for _ in range(N_BOOT)]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def to_grid(v):
    g = np.full((n, G, G), np.nan)
    g[ci, rc[:, 0], rc[:, 1]] = v
    return g


# ---------------------------------------------------------------- 地図と、領域ごとの順位への寄与
grids, info = {}, {}
for model, key in (("CLIP", "c"), ("DINO", "d")):
    E0 = fe[f"E0{key}"].astype(np.float64)
    W, P = fit_logo(E0, y)
    dev = P - P.mean()
    print(f"\n===== {model} =====  readout held-out r = {rr(P, y):.3f}")
    for occl, src in (("blur", be), ("fill", fe)):
        O = -np.einsum("kd,kd->k", src[f"dE{key}"].astype(np.float64), W[ci])
        T = O * np.sign(dev[ci])
        grids[(model, occl, "O")], grids[(model, occl, "T")] = to_grid(O), to_grid(T)
        share_abs = np.median([np.abs(O[(ci == i) & outline]).sum() / np.abs(O[ci == i]).sum() for i in range(n)])
        contrib = O * dev[ci]
        rank_share = contrib[outline].sum() / contrib.sum()
        so = np.array([O[(ci == i) & outline].sum() for i in range(n)]); si = np.array([O[(ci == i) & ~outline].sum() for i in range(n)])
        mT_o = np.mean([T[(ci == i) & outline].mean() for i in range(n)]); mT_i = np.mean([T[(ci == i) & ~outline].mean() for i in range(n)])
        common_o = np.mean([O[(ci == i) & outline].mean() for i in range(n)]); common_i = np.mean([O[(ci == i) & ~outline].mean() for i in range(n)])
        info[(model, occl)] = dict(share_abs=share_abs, rank_share=rank_share, r_out=rr(so, dev), r_in=rr(si, dev),
                                   mT_o=mT_o, mT_i=mT_i, common_o=common_o, common_i=common_i, total=contrib.sum() / (dev ** 2).sum())
        print(f"  {occl}: |O| outline share {share_abs:.2f} (area {outline.mean():.2f}); share of the rank contribution on outline "
              f"{rank_share:.2f}; summed O vs readout deviation: outline r {rr(so, dev):+.2f}, interior r {rr(si, dev):+.2f}")
        print(f"        mean O per cell (common shift): outline {common_o:+.4f}, interior {common_i:+.4f}; "
              f"mean T per cell: outline {mT_o:+.4f}, interior {mT_i:+.4f}; "
              f"sum O*d / sum d^2 = {contrib.sum() / (dev ** 2).sum():.2f}")
    # 2 つの遮蔽の地図どうしの近さ（写真ごとの物体の中の相関の平均）
    for k in ("O", "T"):
        a, b = grids[(model, "blur", k)], grids[(model, "fill", k)]
        print(f"  within-photo r between blur and fill maps ({k}): "
              f"{np.mean([rr(a[i][objcell[i]], b[i][objcell[i]]) for i in range(n)]):+.2f}")
lum = occ["lum16"]
for model in ("CLIP", "DINO"):
    for occl in ("blur", "fill"):
        t = grids[(model, occl, "T")]
        print(f"  {model} {occl} T: mean within-photo r with luminance "
              f"{np.mean([rr(t[i][objcell[i]], lum[i][objcell[i]]) for i in range(n)]):+.2f}")
np.savez(HERE / "fill_maps.npz", **{"_".join(k): v for k, v in grids.items()})

# ---------------------------------------------------------------- 注視（soap/gaze_readout.py と同じ手順）
people_all = list(occ["people"]); main = [p for p in people_all if p not in EXCLUDE]


def down(a, g):
    k = a.shape[0] // g
    return a.reshape(g, k, g, k).mean((1, 3))


def density(xy):
    h = np.histogram2d(xy[:, 1], xy[:, 0], bins=BASE, range=[[0, SIZE], [0, SIZE]])[0] if len(xy) else np.zeros((BASE, BASE))
    return down(ndimage.gaussian_filter(h, SIGMA / (SIZE / BASE)), G)


def zmap(v, obj):
    out = np.zeros_like(v, dtype=np.float64)
    out[obj] = (v[obj] - v[obj].mean()) / v[obj].std()
    return out


rows = list(csv.DictReader(open(FIXATIONS, encoding="utf-8-sig")))
raw = {(p, nm): [] for p in people_all for nm in names}
for r in rows:
    if r["x_img_px"] and r["image_name"] in names and float(r["onset_sec"]) >= MIN_ONSET:
        x, yy = float(r["x_img_px"]), float(r["y_img_px"])
        if 0 <= x < SIZE and 0 <= yy < SIZE:
            raw[(r["participant_id"], r["image_name"])].append((float(r["onset_sec"]), x, yy))
fix = {}
for (p, nm), v in raw.items():
    v = sorted(v)
    fix[(p, names.index(nm))] = np.array([(x, yy, k) for k, (_, x, yy) in enumerate(v)]).reshape(-1, 3)


def cells_of(f, i):
    c = np.clip((f[:, :2] * G / SIZE).astype(int), 0, G - 1)
    hit = objcell[i][c[:, 1], c[:, 0]]
    return c[hit, 1], c[hit, 0], f[hit, 2]


masks = [np.asarray(Image.open(MASKS / (Path(nm).stem + ".png"))) > 0 for nm in names]
boxes = []
for m in masks:
    ys, xs = np.where(m)
    boxes.append((xs.min(), xs.max() + 1, ys.min(), ys.max() + 1))
uv = [np.concatenate([np.column_stack([(fix[(p, i)][:, 0] - b[0]) / (b[1] - b[0]), (fix[(p, i)][:, 1] - b[2]) / (b[3] - b[2])])
                      for p in main]) for i, b in enumerate(boxes)]


def to_image(u, b):
    xy = np.column_stack([b[0] + u[:, 0] * (b[1] - b[0]), b[2] + u[:, 1] * (b[3] - b[2])])
    return xy[(xy[:, 0] >= 0) & (xy[:, 0] < SIZE) & (xy[:, 1] >= 0) & (xy[:, 1] < SIZE)]


def logp(d, obj):
    p = d[obj] / d[obj].sum()
    return np.log(p + 0.1 / obj.sum())


typ = [density(to_image(np.concatenate([uv[j] for j in range(n) if groups[j] != groups[i]]), boxes[i])) for i in range(n)]
p_typ = [typ[i][objcell[i]] / typ[i][objcell[i]].sum() for i in range(n)]
log_typ = [logp(typ[i], objcell[i]) for i in range(n)]
PERIODS = {"all": lambda k: k >= 0, "early (1st-2nd)": lambda k: k < 2, "late (3rd on)": lambda k: k >= 2}

maps = {"luminance": lum, "|O| blur (CLIP)": np.abs(np.nan_to_num(grids[("CLIP", "blur", "O")])),
        "T blur (CLIP)": np.nan_to_num(grids[("CLIP", "blur", "T")]),
        "|O| fill (CLIP)": np.abs(np.nan_to_num(grids[("CLIP", "fill", "O")])),
        "O fill (CLIP)": np.nan_to_num(grids[("CLIP", "fill", "O")]),
        "T fill (CLIP)": np.nan_to_num(grids[("CLIP", "fill", "T")]),
        "T fill (DINO)": np.nan_to_num(grids[("DINO", "fill", "T")])}
zm = {k: np.array([zmap(v[i], objcell[i]) for i in range(n)]) for k, v in maps.items()}
print("\n(i) map value at fixations minus that expected from the typical layout (SD within the object), 95% CI over soaps")
nss = {}
for per, sel in PERIODS.items():
    nss[per] = {}
    for k in zm:
        d = np.full(n, np.nan)
        for i in range(n):
            r_, c_ = [], []
            for p in main:
                a, b, kk = cells_of(fix[(p, i)], i)
                r_.append(a[sel(kk)]); c_.append(b[sel(kk)])
            r_, c_ = np.concatenate(r_), np.concatenate(c_)
            if len(r_):
                d[i] = zm[k][i][r_, c_].mean() - (p_typ[i] * zm[k][i][objcell[i]]).sum()
        nss[per][k] = (float(np.nanmean(d)), boot_soaps(lambda s: np.nanmean(d[s])), d)
    print(f"  {per}")
    for k, (v, c, _) in nss[per].items():
        print(f"    {k:18s} {v:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]")


def negll(beta, units):
    ll, g = 0.0, np.zeros_like(beta)
    for X, c in units:
        s = X @ beta
        lp = s - logsumexp(s)
        ll += c @ lp
        g += c @ X - c.sum() * (np.exp(lp) @ X)
    return -ll, -g


def unit_list(keys, period):
    out = []
    for i in range(n):
        X = np.column_stack([log_typ[i]] + [zm[k][i][objcell[i]] for k in keys])
        cnt = np.zeros((G, G))
        for p in main:
            a, b, kk = cells_of(fix[(p, i)], i)
            s = PERIODS[period](kk)
            np.add.at(cnt, (a[s], b[s]), 1)
        out.append((X, cnt[objcell[i]]))
    return out


def cv_gain(keys, period):
    units = unit_list(keys, period)
    gain, cnt = np.zeros(n), np.zeros(n)
    for g in ids:
        tr = [units[j] for j in range(n) if groups[j] != g]
        beta = minimize(negll, np.zeros(1 + len(keys)), args=(tr,), jac=True, method="L-BFGS-B").x
        for i in index[g]:
            X, c = units[i]
            s = X @ beta
            gain[i] = c @ (s - logsumexp(s)) + c.sum() * np.log(len(c))
            cnt[i] = c.sum()
    return gain, cnt


print("\n(ii) information gain per fixation over log typical + luminance, held-out soaps [bits], 95% CI over soaps")
gain_res = {}
for per in PERIODS:
    base, cnt = cv_gain(["luminance"], per)
    bits = lambda g, s=slice(None): float(g[s].sum() / cnt[s].sum() / np.log(2))
    print(f"  {per} ({int(cnt.sum())} fixations): typical + luminance {bits(base):.4f} bits over uniform")
    gain_res[per] = {}
    for k in maps:
        if k == "luminance":
            continue
        g, _ = cv_gain(["luminance", k], per)
        c = boot_soaps(lambda s: bits(g - base, s))
        gain_res[per][k] = (bits(g - base), c)
        print(f"    + {k:18s} {bits(g - base):+.4f} [{c[0]:+.4f}, {c[1]:+.4f}]")
np.save(HERE / "fill_results.npy", {"info": info, "nss": {p: {k: v[:2] for k, v in d.items()} for p, d in nss.items()},
                                     "gain": gain_res}, allow_pickle=True)
