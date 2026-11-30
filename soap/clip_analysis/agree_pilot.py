# 予備確認: 広く見た試行 / 多く注視した試行ほど、評定はほかの人と（写真の読み出しと）よく一致するか
import sys
import numpy as np
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load
data, names, groups, Z, y = load()
d = np.load(ROOT / "data" / "soap_occlusion.npz")
people = [str(p) for p in d["people"]]
cov, nfix, R0 = d["coverage"], d["nfix"], d["R0"]
keep = [k for k, p in enumerate(people) if p != "P003"]
ids = sorted(set(groups)); gi = {g: np.where(groups == g)[0] for g in ids}
rng = np.random.default_rng(0)

def fe(M):  # 参加者と写真の 2 方向の固定効果を除く（欠損なしを仮定）
    return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()

def stats(cols):
    Zs, C, N = Z[np.ix_(keep, cols)], cov[np.ix_(keep, cols)], nfix[np.ix_(keep, cols)]
    loo = (Zs.sum(0, keepdims=True) - Zs) / (len(keep) - 1)          # ほかの 4 人の平均
    dev = np.abs(Zs - loo)
    out = [np.corrcoef(fe(dev).ravel(), fe(C).ravel())[0, 1], np.corrcoef(fe(dev).ravel(), fe(N).ravel())[0, 1]]
    # 参加者ごとに広さの中央値で 2 分し、評定と写真の読み出しの相関を比べる
    lo, hi = [], []
    for p in range(len(keep)):
        c = C[p] - np.median(C[p])
        lo.append(np.corrcoef(Zs[p][c <= 0], R0[cols][c <= 0])[0, 1]); hi.append(np.corrcoef(Zs[p][c > 0], R0[cols][c > 0])[0, 1])
    out += [np.mean(lo), np.mean(hi), np.mean(hi) - np.mean(lo)]
    return np.array(out)

allc = np.arange(len(names))
assert not np.isnan(Z[keep]).any() and not np.isnan(cov[keep]).any()
est = stats(allc)
bs = np.array([stats(np.concatenate([gi[g] for g in rng.choice(ids, len(ids))])) for _ in range(2000)])
lo, hi = np.percentile(bs, [2.5, 97.5], 0)
labs = ["r(|rating - others|, coverage)", "r(|rating - others|, n fixations)", "r(rating, readout) narrow-viewing half",
        "r(rating, readout) broad-viewing half", "broad minus narrow"]
for l, e, a, b in zip(labs, est, lo, hi):
    print(f"{l:42s} {e:+.3f} [{a:+.3f}, {b:+.3f}]")
print(f"coverage median {np.median(cov[keep]):.2f}, n fixations median {np.median(nfix[keep]):.0f}")
