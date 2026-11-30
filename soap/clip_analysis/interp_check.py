# 追加の確認: 手作りの画像統計での読み出し（基準）と、(C) の無作為ユニットの分布
import sys; sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
import numpy as np
from ratings import load, cv_predict
from pathlib import Path
data, names, groups, Z, y = load()
print("stat names:", list(data["stat_names"]))
for k in ("stats14", "color"):
    X = data[k].astype(float); X = X.reshape(len(y), -1)
    print(f"{k} ({X.shape[1]} features): held-out r = {np.corrcoef(cv_predict(X, y, groups), y)[0,1]:+.3f}")
X = np.hstack([data["stats14"].reshape(len(y), -1), data["color"].reshape(len(y), -1)]).astype(float)
print(f"stats14 + color: r = {np.corrcoef(cv_predict(X, y, groups), y)[0,1]:+.3f}")
d = np.load(Path(__file__).parent / "interp_feats.npz")
logc = np.log2(d["r_coef"].astype(float)); light = d["r_light"]; shape = d["r_shape"]
cell = np.array([f"{a}_{b}_{c}" for a, b, c in zip(shape, light, d["r_rot"])])
rng = np.random.default_rng(1)
for key, l in (("mlp_mean", 14), ("mlp_mean", 18), ("mlp_cls", 10), ("mlp_cls", 18)):
    Xr = d["rend_" + key][:, l].astype(float); Xs = d["soap_" + key][:, l].astype(float)
    rh = []
    for c in np.unique(cell):
        i = cell == c; Xc = Xr[i] - Xr[i].mean(0); lc = logc[i] - logc[i].mean()
        rh.append((Xc * lc[:, None]).sum(0) / (np.sqrt((Xc**2).sum(0) * (lc**2).sum()) + 1e-12))
    rh = np.array(rh); mrho = rh.mean(0); cons = np.maximum((rh > 0).mean(0), (rh < 0).mean(0))
    gm = Xr.mean(0); ss = ((Xr - gm)**2).sum(0) + 1e-12
    sh = lambda f: sum(((Xr[f == v].mean(0) - gm)**2) * (f == v).sum() for v in np.unique(f)) / ss
    sd, sl = sh(logc), sh(light)
    act = Xr.std(0) > 1e-3
    dens = act & (sd >= .5) & (sl < .1) & (cons >= .9)
    zs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-9)
    r_d = np.corrcoef((zs[:, dens] * -np.sign(mrho[dens])).mean(1), y)[0, 1]
    k = dens.sum()
    rnd = np.array([np.corrcoef((zs[:, s] * -np.sign(mrho[s])).mean(1), y)[0, 1] for s in (rng.choice(np.where(act)[0], k, replace=False) for _ in range(2000))])
    # 無作為の代わりに、照明に関係なく濁りの分散割合が小さい（< .1）ユニットだけから同数
    weak = act & (sd < .1)
    rw = np.array([np.corrcoef((zs[:, s] * -np.sign(mrho[s])).mean(1), y)[0, 1] for s in (rng.choice(np.where(weak)[0], k, replace=False) for _ in range(2000))])
    print(f"{key} L{l}: density units ({k}) r = {r_d:+.2f}; random {k} active units: median {np.median(rnd):+.2f}, 95th pct {np.percentile(rnd, 95):+.2f}, p = {np.mean(rnd >= r_d):.4f}; "
          f"weakly density-tuned units: median {np.median(rw):+.2f}, 95th {np.percentile(rw, 95):+.2f}")
