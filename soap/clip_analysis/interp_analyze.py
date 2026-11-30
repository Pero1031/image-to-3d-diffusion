# 予備解析の集計: (A) 層ごとの読み出し、(B) 読み出しの分解（層・ヘッド・パッチ）、(C) 濁りに同調するユニット
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ridge, cv_predict

HERE = Path(__file__).parent
d = np.load(HERE / "interp_feats.npz")
y, groups, R = d["y"], d["groups"], d["R"]
L = 24
shape, light, coef = d["r_shape"], d["r_light"], d["r_coef"]
logc = np.log2(coef.astype(float))
cell = np.array([f"{a}_{b}_{c}" for a, b, c in zip(shape, light, d["r_rot"])])
rng = np.random.default_rng(0)


def rr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


# ------------------------------------------------------------------ (A) 層ごとの読み出し
print("(A) layer-wise linear readout")
print(" layer | soap rating r (CLS / patch mean) | render log-density, new shape r (CLS / mean) | cross-lighting r (mean) | render-trained -> soap rating r (CLS / mean)")
A = {}
for l in range(L + 1):
    row = []
    for key in ("res_cls", "res_mean"):
        Xs = d["soap_" + key][:, l].astype(np.float64)
        row.append(rr(cv_predict(Xs, y, groups), y))
    for key in ("res_cls", "res_mean"):
        Xr = d["rend_" + key][:, l].astype(np.float64)
        row.append(rr(cv_predict(Xr, logc, shape), logc))
    Xr = d["rend_res_mean"][:, l].astype(np.float64)
    pr = np.zeros(len(logc))
    for lt in np.unique(light):
        m = ridge().fit(Xr[light != lt], logc[light != lt]); pr[light == lt] = m.predict(Xr[light == lt])
    row.append(rr(pr, logc))
    for key in ("res_cls", "res_mean"):
        m = ridge().fit(d["rend_" + key][:, l].astype(np.float64), logc)
        row.append(rr(m.predict(d["soap_" + key][:, l].astype(np.float64)), y))
    A[l] = row
    print(f"  {l:2d}   | {row[0]:+.2f} / {row[1]:+.2f}                  | {row[2]:+.2f} / {row[3]:+.2f}                           | {row[4]:+.2f}                  | {row[5]:+.2f} / {row[6]:+.2f}")

# ------------------------------------------------------------------ (B) 読み出しの分解
print("\n(B) direct contributions to the soap readout (share = cov(component, readout) / var(readout); shares sum to 1)")
ht = d["soap_dec_head_tok"]                      # (n, L, H, 257)
attn = ht.sum((2, 3)) + d["soap_dec_attn_bias"]   # (n, L)
mlp = d["soap_dec_mlp"]
vR = np.var(R)
share = lambda c: float(np.cov(c, R, bias=True)[0, 1] / vR)
print(f"  embedding (CLS position + class token): {share(d['soap_dec_embed']):+.3f}")
for l in range(L):
    sa, sm = share(attn[:, l]), share(mlp[:, l])
    if abs(sa) > 0.02 or abs(sm) > 0.02:
        print(f"  layer {l:2d}: attention {sa:+.3f}  MLP {sm:+.3f}")
print(f"  sum attention, layers 0-15 {sum(share(attn[:, l]) for l in range(16)):+.3f}, 16-19 {sum(share(attn[:, l]) for l in range(16, 20)):+.3f}, "
      f"20-23 {sum(share(attn[:, l]) for l in range(20, 24)):+.3f}; MLP all {sum(share(mlp[:, l]) for l in range(L)):+.3f}")

# 平均で置き換える（mean ablation）: 層 < k のすべてと、各層の MLP
comp = np.concatenate([d["soap_dec_embed"][:, None], attn, mlp], 1)   # (n, 1 + 2L)
base = R - comp.sum(1)
for k in (0, 12, 16, 18, 20, 22):
    keep = np.r_[[False], np.arange(L) >= k, np.arange(L) >= k]
    Rk = base + comp[:, keep].sum(1) + comp[:, ~keep].mean(0).sum()
    print(f"  only direct effects of layers >= {k:2d} kept (others replaced by their mean): r with rating {rr(Rk, y):+.3f}, with full readout {rr(Rk, R):+.3f}")
Rk = base + comp[:, :1 + L].sum(1) + comp[:, 1 + L:].mean(0).sum()
print(f"  all MLPs replaced by their mean: r with rating {rr(Rk, y):+.3f}")

hs_ = ht.sum(3)                                   # (n, L, H)
sh = np.array([[share(hs_[:, l, h]) for h in range(16)] for l in range(L)])
top = np.dstack(np.unravel_index(np.argsort(-np.abs(sh), axis=None)[:10], sh.shape))[0]
print("  top heads by |share|: " + ", ".join(f"L{l}H{h} {sh[l, h]:+.3f}" for l, h in top))
print(f"  heads with |share| > 0.05: {(np.abs(sh) > 0.05).sum()} of {L * 16}; top 10 heads sum {sum(sh[l, h] for l, h in top):+.3f}")
for l, h in top[:5]:
    print(f"    L{l}H{h}: r with rating {rr(hs_[:, l, h], y):+.2f}")

# 空間: パッチごとの寄与の地図（全層・全ヘッドの和）と、遮蔽地図 O との対応
oc = np.load("D:/project/image-to-3d-diffusion/data/soap_occlusion.npz")
O, cf, lum = oc["O"], oc["cellfrac"], oc["lum16"]
tokmap = ht[..., 1:].sum((1, 2)).reshape(-1, 16, 16)          # (n, 16, 16)
late = ht[:, 20:, :, 1:].sum((1, 2)).reshape(-1, 16, 16)
cls_self = ht[..., 0].sum((1, 2))
print(f"\n  share via the CLS token itself {share(cls_self):+.3f}, via patch tokens {share(ht[..., 1:].sum((1, 2, 3))):+.3f}")
obj = cf >= 0.5
edge = obj & (cf < 0.999)
# 物体の外も含む全セルで: 寄与のどれだけが物体の上 / 輪郭のセル / 背景にあるか
for nm, M in (("token map (all layers)", tokmap), ("token map (layers 20-23)", late)):
    tot = np.abs(M).sum((1, 2))
    print(f"  {nm}: |contribution| on object cells {np.median(np.abs(M * obj).sum((1, 2)) / tot):.2f} "
          f"(object area {np.median(obj.mean((1, 2))):.2f}), on outline cells {np.median(np.abs(M * edge).sum((1, 2)) / tot):.2f} "
          f"(area {np.median(edge.mean((1, 2))):.2f})")
    ro = [rr(M[i][obj[i]], O[i][obj[i]]) for i in range(len(y))]
    rl = [rr(M[i][obj[i]], lum[i][obj[i]]) for i in range(len(y))]
    print(f"     within object, r with occlusion map O median {np.median(ro):+.2f}, with luminance {np.median(rl):+.2f}")

# ------------------------------------------------------------------ (C) 濁りに同調するユニット
print("\n(C) MLP units on renders: variance shares (density / lighting / shape) of patch-mean activations, then tested on soaps")


def shares(X):
    gm = X.mean(0); ss = ((X - gm) ** 2).sum(0) + 1e-12
    out = []
    for f in (logc, light, shape):
        s = np.zeros(X.shape[1])
        for v in np.unique(f):
            s += ((X[f == v].mean(0) - gm) ** 2) * (f == v).sum()
        out.append(s / ss)
    return out


def within_rho(X):
    """形・照明・回転を固定した 48 組の中での、濁りとの順位相関。符号がそろっている割合と平均。"""
    rk = np.argsort(np.argsort(logc))
    rh = []
    for c in np.unique(cell):
        idx = cell == c
        Xc = X[idx]; Xc = Xc - Xc.mean(0)
        lc = logc[idx] - logc[idx].mean()
        rh.append((Xc * lc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0) * (lc ** 2).sum()) + 1e-12))
    rh = np.array(rh)
    return rh.mean(0), np.maximum((rh > 0).mean(0), (rh < 0).mean(0))


ys = (y - y.mean()) / y.std()
for key in ("mlp_mean", "mlp_cls"):
    print(f" {key}:  layer | density units (share>=.5, lighting<.1, sign in >=90% of 48 cells) | soap: index r with rating (pred. sign) | lighting units -> r | random 50 units -> r (median of 200)")
    for l in range(0, L, 2):
        Xr = d["rend_" + key][:, l].astype(np.float64)
        Xs = d["soap_" + key][:, l].astype(np.float64)
        sd, sl, ss_ = shares(Xr)
        mrho, cons = within_rho(Xr)
        act = Xr.std(0) > 1e-3
        dens = act & (sd >= 0.5) & (sl < 0.1) & (cons >= 0.9)
        lit = act & (sl >= 0.5) & (sd < 0.1)
        zs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-9)
        # 濁り（density 係数）が大きいほど不透明 -> 評定は下がるはず: 符号 = -sign(濁りとの相関)
        idx_d = (zs[:, dens] * -np.sign(mrho[dens])).mean(1) if dens.sum() else np.zeros(len(y))
        idx_l = zs[:, lit].mean(1) if lit.sum() else np.zeros(len(y))
        rnd = [rr((zs[:, s] * -np.sign(mrho[s])).mean(1), y) for s in (rng.choice(np.where(act)[0], 50, replace=False) for _ in range(200))]
        frac = np.mean(np.sign([rr(zs[:, j], y) for j in np.where(dens)[0]]) == -np.sign(mrho[dens])) if dens.sum() else np.nan
        print(f"          {l:2d}  | {dens.sum():5d} of {act.sum()} (lighting units {lit.sum():4d})                               "
              f"| {rr(idx_d, y) if dens.sum() else np.nan:+.2f} (units with pred. sign {frac:.0%})   | {rr(idx_l, y) if lit.sum() else np.nan:+.2f}             | {np.median(rnd):+.2f}")

# 読み出しへの直接の寄与が大きいニューロン（CLS の位置）は、人工刺激で濁りに同調しているか
nr = d["soap_dec_neuron"].astype(np.float64)        # (n, L, 4096)
nsh = ((nr - nr.mean(0)) * (R - R.mean())[:, None, None]).mean(0) / vR
flat = np.argsort(-np.abs(nsh), axis=None)[:20]
print("\n  neurons with the largest direct share of the soap readout (CLS position), and their tuning on renders (CLS activations):")
for f in flat:
    l, j = np.unravel_index(f, nsh.shape)
    xr = d["rend_mlp_cls"][:, l, j].astype(np.float64)
    sd, sl, s_ = [s[0] for s in shares(xr[:, None])]
    mrho, cons = within_rho(xr[:, None])
    print(f"    L{l:2d} n{j:4d}: share {nsh[l, j]:+.3f} | renders: density {sd:.2f} lighting {sl:.2f} shape {s_:.2f}, within-cell rho {mrho[0]:+.2f} (sign agree {cons[0]:.0%})")
print(f"  total direct share of all MLP neurons {nsh.sum():+.3f}; top 20 {sum(nsh.flat[f] for f in flat):+.3f}")
np.savez(HERE / "interp_results.npz", A=np.array([A[l] for l in range(L + 1)]), sh=sh, tokmap=tokmap, late=late, nsh=nsh)
