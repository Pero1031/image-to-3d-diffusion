# 平均色の遮蔽の地図の診断: 共通のずれと、写真どうしの差（順位）への効き方を分ける
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load, ridge
HERE = Path(__file__).parent
data, names, groups, Z, y = load(); n = len(names)
fe = np.load(HERE / "fill_embeds.npz"); be = np.load(HERE / "edge_why_embeds.npz")
ci, outline = fe["cell_img"], fe["outline"]
ids = sorted(set(groups)); index = {g: np.where(groups == g)[0] for g in ids}
rng = np.random.default_rng(1)
def fit_logo(E, t):
    W, P = np.zeros((n, E.shape[1])), np.zeros(n)
    for tr, te in LeaveOneGroupOut().split(E, t, groups):
        m = ridge().fit(E[tr], t[tr]); W[te] = m[1].coef_ / m[0].scale_; P[te] = m.predict(E[te])
    return W, P
ncell = np.bincount(ci, minlength=n)
print("y sd", y.std(), " r(object cells, y)", np.corrcoef(ncell, y)[0, 1])
for model, key in (("CLIP", "c"), ("DINO", "d")):
    W, P = fit_logo(fe[f"E0{key}"].astype(np.float64), y); dev = P - P.mean()
    print(f"\n== {model}  readout sd {P.std():.3f}")
    for occl, src in (("blur", be), ("fill", fe)):
        O = -np.einsum("kd,kd->k", src[f"dE{key}"].astype(np.float64), W[ci])
        mo = np.array([O[(ci == i) & outline].mean() for i in range(n)])
        mi = np.array([O[(ci == i) & ~outline].mean() for i in range(n)])
        sdw = np.array([O[ci == i].std() for i in range(n)])
        # 1 セルあたりの平均の O を d に回帰: 傾き > 0 = そこを消すと写真どうしの差が縮む
        def slope(a, idx): return np.polyfit(dev[idx], a[idx], 1)[0]
        def boot(a):
            b = [slope(a, np.concatenate([index[g] for g in rng.choice(ids, len(ids))])) for _ in range(2000)]
            return np.percentile(b, [2.5, 97.5])
        print(f" {occl}: mean O/cell outline {mo.mean():+.4f} (sd across photos {mo.std():.4f}), interior {mi.mean():+.4f} (sd {mi.std():.4f}); "
              f"within-photo sd of O {sdw.mean():.4f}")
        for lab, a in (("outline", mo), ("interior", mi)):
            lo, hi = boot(a)
            print(f"    slope of mean O/cell on d, {lab}: {slope(a, np.arange(n)):+.4f} [{lo:+.4f}, {hi:+.4f}]   r {np.corrcoef(a, dev)[0,1]:+.2f}")

# 図のための数値を保存: 写真ごとの |O| の輪郭の割合（石けんの再標本化で区間）と、領域ごとの 1 セルあたりの順位への効き
occ = np.load(ROOT / "data" / "soap_occlusion.npz"); objcell = occ["cellfrac"] >= 0.5; lum = occ["lum16"]
mp = np.load(HERE / "fill_maps.npz")
out = {}
for model, key in (("CLIP", "c"), ("DINO", "d")):
    W, P = fit_logo(fe[f"E0{key}"].astype(np.float64), y); dev = P - P.mean()
    for occl, src in (("blur", be), ("fill", fe)):
        O = -np.einsum("kd,kd->k", src[f"dE{key}"].astype(np.float64), W[ci])
        sh = np.array([np.abs(O[(ci == i) & outline]).sum() / np.abs(O[ci == i]).sum() for i in range(n)])
        bs = [np.median(sh[np.concatenate([index[g] for g in rng.choice(ids, len(ids))])]) for _ in range(2000)]
        d = dict(share=float(np.median(sh)), share_ci=np.percentile(bs, [2.5, 97.5]))
        for lab, msk in (("outline", outline), ("interior", ~outline)):
            a = np.array([O[(ci == i) & msk].mean() for i in range(n)])
            b = [np.polyfit(dev[ix], a[ix], 1)[0] for ix in (np.concatenate([index[g] for g in rng.choice(ids, len(ids))]) for _ in range(2000))]
            d[lab] = (float(np.polyfit(dev, a, 1)[0]), np.percentile(b, [2.5, 97.5]))
        g = mp[f"{model}_{occl}_O"]
        d["r_lum_abs"] = float(np.mean([np.corrcoef(np.abs(g[i][objcell[i]]), lum[i][objcell[i]])[0, 1] for i in range(n)]))
        out[(model, occl)] = d
        print(model, occl, f"|O| outline share {d['share']:.2f} {np.round(d['share_ci'], 2)}; r(|O|, luminance) {d['r_lum_abs']:+.2f}")
out["area"] = float(outline.mean())
np.save(HERE / "fill_diag.npy", out, allow_pickle=True)
