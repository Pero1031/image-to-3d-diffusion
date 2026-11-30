# 遮蔽地図 O が物体のどこに集まるか（縁 / 内側、明るさ、ぼかしで消える量、上下）
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load

IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
MASKS = ROOT / "data" / "soap_masks" / "final"
S256, G, CELL, RADIUS, BLUR = 256, 16, 16, 16, 8.0
data, names, groups, Z, y = load()
d = np.load(ROOT / "data" / "soap_occlusion.npz")
assert list(d["names"]) == names
O, lum16, cellfrac = d["O"], d["lum16"], d["cellfrac"]
n = len(names)

def down(a, g):
    k = a.shape[0] // g
    return a.reshape(g, k, g, k).mean((1, 3))

yy, xx = np.mgrid[-RADIUS:RADIUS + 1, -RADIUS:RADIUS + 1]
disk = (np.hypot(xx, yy) <= RADIUS).astype(float); disk /= disk.sum()
cy = cx = (np.arange(G) * CELL + CELL / 2).astype(int)

rows = []   # (img, absO, O, z_hf_in, z_hf_out, z_lum, edge, z_height, hf_share_out)
for i, nm in enumerate(names):
    m = np.asarray(Image.open(MASKS / (Path(nm).stem + ".png"))) > 0
    m256 = down(m.astype(float), S256) >= 0.5
    im = np.asarray(Image.open(IMAGES / nm).convert("RGB").resize((S256, S256), Image.LANCZOS), float) / 255
    bl = np.stack([ndimage.gaussian_filter(im[..., c], BLUR, mode="reflect") for c in range(3)], -1)
    D = ((im - bl) ** 2).sum(-1)                         # ぼかしで変わる量
    Din = ndimage.convolve(D * m256, disk, mode="constant")[np.ix_(cy, cx)]
    Dout = ndimage.convolve(D * ~m256, disk, mode="constant")[np.ix_(cy, cx)]
    dist = ndimage.distance_transform_edt(m256)[np.ix_(cy, cx)]   # 輪郭までの距離（256 画素）
    obj = cellfrac[i] >= 0.5
    r_, c_ = np.where(obj)
    h = (np.arange(G)[:, None] * np.ones(G) - r_.min()) / max(r_.max() - r_.min(), 1)
    z = lambda v: (v[obj] - v[obj].mean()) / (v[obj].std() + 1e-12)
    for k, (a, b) in enumerate(zip(*np.where(obj))):
        rows.append((i, abs(O[i, a, b]), O[i, a, b], z(np.log(Din + 1e-6))[k], z(np.log(Dout + 1e-6))[k],
                     z(lum16[i])[k], float(dist[a, b] < RADIUS), z(h)[k], Dout[a, b] / (Din[a, b] + Dout[a, b])))
R = np.array(rows)
img = R[:, 0].astype(int)
ids = sorted(set(groups)); gi = {g: np.where(groups == g)[0] for g in ids}
rng = np.random.default_rng(0)

def boot(fn, nb=2000):
    est = fn(np.arange(n))
    bs = [fn(np.concatenate([gi[g] for g in rng.choice(ids, len(ids))])) for _ in range(nb)]
    return est, np.percentile(bs, [2.5, 97.5])

def per_image(fn):
    out = np.array([fn(R[img == i]) for i in range(n)])
    return lambda sel: np.nanmean(out[sel], 0)

edge = R[:, 6] == 1
print(f"object cells {len(R)}; cells whose disk crosses the outline {edge.mean():.2f}")
f = per_image(lambda r: r[r[:, 6] == 1, 1].sum() / r[:, 1].sum())
e, ci = boot(f); print(f"share of |O| in outline cells {e:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] (share of cells {np.mean([np.mean(R[img==i,6]) for i in range(n)]):.2f})")
for lab, col in (("|O|", 1), ("O", 2)):
    f = per_image(lambda r, col=col: [r[r[:, 6] == 1, col].mean() - r[r[:, 6] == 0, col].mean() if (r[:, 6] == 0).any() and (r[:, 6] == 1).any() else np.nan])
    e, ci = boot(lambda s: f(s)[0]); print(f"{lab}: outline minus interior {e:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  (mean |O| {R[:,1].mean():.4f})")
# 物体の中の相関
names_f = ["hf_in", "hf_out", "lum", "outline", "height"]
for lab, col in (("|O|", 1), ("O", 2)):
    f = per_image(lambda r, col=col: [np.corrcoef(r[:, col], r[:, j])[0, 1] for j in range(3, 8)])
    e = f(np.arange(n)); bs = np.array([f(np.concatenate([gi[g] for g in rng.choice(ids, len(ids))])) for _ in range(1000)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    print(f"r with {lab}: " + ", ".join(f"{nm_} {a:+.2f} [{l:+.2f}, {h_:+.2f}]" for nm_, a, l, h_ in zip(names_f, e, lo, hi)))
# 重回帰（写真ごと、標準化した説明変数）
for lab, col in (("|O|", 1), ("O", 2)):
    def coef(r, col=col):
        X = np.column_stack([np.ones(len(r)), r[:, 3:8]])
        if len(r) < 8: return [np.nan] * 5
        yv = r[:, col] / (R[:, col].std())
        return np.linalg.lstsq(X, yv, rcond=None)[0][1:]
    f = per_image(coef)
    e = f(np.arange(n)); bs = np.array([f(np.concatenate([gi[g] for g in rng.choice(ids, len(ids))])) for _ in range(1000)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    print(f"joint, {lab} (SD units): " + ", ".join(f"{nm_} {a:+.3f} [{l:+.3f}, {h_:+.3f}]" for nm_, a, l, h_ in zip(names_f, e, lo, hi)))
# 上位 10% のセルはどこか
top = np.zeros(len(R), bool)
for i in range(n):
    s = np.where(img == i)[0]; k = max(1, int(round(0.1 * len(s))))
    top[s[np.argsort(-R[s, 1])[:k]]] = True
print(f"top-10% |O| cells: outline {R[top,6].mean():.2f} (all {R[:,6].mean():.2f}); positive O {np.mean(R[top,2]>0):.2f}; "
      f"z lum {R[top,5].mean():+.2f}; z hf_in {R[top,3].mean():+.2f}; z hf_out {R[top,4].mean():+.2f}; z height {R[top,7].mean():+.2f}")
for sgn, lab in ((1, "pushes toward translucent (O>0)"), (-1, "pushes toward opaque (O<0)")):
    sel = top & (np.sign(R[:, 2]) == sgn)
    print(f"  top cells that {lab}: {sel.sum()}, outline {R[sel,6].mean():.2f}, z lum {R[sel,5].mean():+.2f}, z hf_in {R[sel,3].mean():+.2f}, z height {R[sel,7].mean():+.2f}")
# 輪郭にかかるセルだけで: 物体の内側の変化と外側（背景）の変化のどちらが O と結びつくか
print("\nwithin outline cells only")
def within(r):
    r = r[r[:, 6] == 1]
    if len(r) < 8: return [np.nan] * 4
    zz = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    X = np.column_stack([np.ones(len(r)), zz(r[:, 3]), zz(r[:, 4]), zz(r[:, 5]), zz(r[:, 7])])
    return np.linalg.lstsq(X, r[:, 2] / R[:, 2].std(), rcond=None)[0][1:]
f = per_image(within)
e = f(np.arange(n)); bs = np.array([f(np.concatenate([gi[g] for g in rng.choice(ids, len(ids))])) for _ in range(1000)])
lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
print("joint, O (SD units): " + ", ".join(f"{nm_} {a:+.3f} [{l:+.3f}, {h_:+.3f}]" for nm_, a, l, h_ in zip(["hf_in", "hf_out", "lum", "height"], e, lo, hi)))
