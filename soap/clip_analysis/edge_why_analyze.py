# なぜ CLIP の根拠は縁に集まるか（2）: 保存した遮蔽の埋め込みから、いろいろな読み出しの遮蔽地図を作って比べる
#   指標: 輪郭のセル（円が輪郭をまたぐセル）に |地図| の何割が集まるか（写真ごとの中央値）。輪郭のセルの割合が基準。
#   仮説 1  ぼかしで調べること自体の性質: 何を読み出しても輪郭に集まるなら、縁は半透明に特有ではない
#           -> 乱数の目標で学習した読み出し、ほかの性質（明るさ・色・大きさ）の読み出し、埋め込みの変化の大きさと比べる
#   仮説 2  見本の偏り: 輪郭のくっきりさが評定と一緒に変わっている -> 写真ごとの輪郭のくっきりさと評定・読み出しの関係
#   仮説 3  言葉の軸: 「ガラス」「くっきりした写真」の軸から来ている -> 文の軸の遮蔽地図と、読み出しの向きとの近さ
#   仮説 4  CLIP に特有か -> DINO で同じことをする
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import LeaveOneGroupOut
from transformers import CLIPModel, CLIPTokenizer
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load, ridge, cv_predict

HERE = Path(__file__).parent
IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
MASKS = ROOT / "data" / "soap_masks" / "final"
rng = np.random.default_rng(0)
data, names, groups, Z, y = load()
n = len(names)
d = np.load(HERE / "edge_why_embeds.npz")
ci, outline = d["cell_img"], d["outline"]
rc = d["cell_rc"]
print(f"cells {len(ci)}, outline share {outline.mean():.2f}")


def rr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def fit_logo(E, t):
    """石けんを 1 つずつ外したリッジ。写真ごとの重み W と切片 b、外した側の予測。"""
    W, b, P = np.zeros((n, E.shape[1])), np.zeros(n), np.zeros(n)
    for tr, te in LeaveOneGroupOut().split(E, t, groups):
        m = ridge().fit(E[tr], t[tr]); w = m[1].coef_ / m[0].scale_
        W[te], b[te] = w, m[1].intercept_ - w @ m[0].mean_
        P[te] = m.predict(E[te])
    return W, b, P


def omap_linear(dE, W):
    """O = R(元) - R(遮蔽) = -(dE . w)（セルごと）"""
    return -np.einsum("kd,kd->k", dE, W[ci])


def share(M):
    """写真ごとに、|M| のうち輪郭のセルに集まる割合 -> 中央値"""
    s = [np.abs(M[(ci == i) & outline]).sum() / np.abs(M[ci == i]).sum() for i in range(n)]
    return float(np.median(s))


def signed(M):
    """写真ごとに標準化した M の、輪郭のセルの平均 - 内側のセルの平均 -> 平均"""
    out = []
    for i in range(n):
        v = M[ci == i]; o = outline[ci == i]
        v = v / (np.abs(v).mean() + 1e-12)
        out.append(v[o].mean() - v[~o].mean())
    return float(np.mean(out))


# ---------------------------------------------------------------- 画像の性質（読み出しの目標と、輪郭のくっきりさ）
def lin(rgb):
    c = rgb / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


props = {k: np.zeros(n) for k in ("obj_lum", "obj_contrast", "obj_sat", "obj_redness", "obj_area", "bg_lum", "edge_contrast", "edge_sharp")}
for i, nm in enumerate(names):
    rgb = np.asarray(Image.open(IMAGES / nm).convert("RGB"), np.float64)
    m = np.asarray(Image.open(MASKS / (Path(nm).stem + ".png"))) > 0
    L = lin(rgb) @ np.array([0.2126, 0.7152, 0.0722])
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    props["obj_lum"][i] = L[m].mean(); props["obj_contrast"][i] = L[m].std() / L[m].mean()
    props["obj_sat"][i] = sat[m].mean(); props["obj_redness"][i] = (rgb[..., 0] - rgb[..., 2])[m].mean() / 255
    props["obj_area"][i] = m.mean(); props["bg_lum"][i] = L[~m].mean()
    din = ndimage.distance_transform_edt(m); dout = ndimage.distance_transform_edt(~m)
    lin_in = L[(din > 4) & (din <= 16)].mean(); lin_out = L[(dout > 4) & (dout <= 16)].mean()
    props["edge_contrast"][i] = abs(lin_in - lin_out)
    Ls = ndimage.gaussian_filter(L, 1.0)
    g = np.hypot(ndimage.sobel(Ls, 0), ndimage.sobel(Ls, 1)) / 8
    bnd = (din > 0) & (din <= 2) | (dout > 0) & (dout <= 2)
    props["edge_sharp"][i] = g[bnd].mean() / max(abs(lin_in - lin_out), 1e-3)   # 段差あたりの勾配 = くっきりさ
print("\nimage properties vs mean rating (r):", ", ".join(f"{k} {rr(v, y):+.2f}" for k, v in props.items()))

# ---------------------------------------------------------------- 文の軸
tm = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True).eval()
tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True)
pairs = {"translucent-opaque": ("a photo of a translucent object", "a photo of an opaque object"),
         "glass-clay": ("a photo of something made of clear glass", "a photo of something made of clay"),
         "glossy-matte": ("a photo of a glossy object", "a photo of a matte object"),
         "sharp-blurry": ("a sharp photo", "a blurry photo"),
         "sharp edges-rounded edges": ("a photo of an object with sharp edges", "a photo of an object with rounded edges"),
         "red-blue": ("a photo of a red object", "a photo of a blue object")}
with torch.no_grad():
    T = {k: tm.get_text_features(**tok(list(v), padding=True, return_tensors="pt")).double().numpy() for k, v in pairs.items()}
for k in T:
    T[k] /= np.linalg.norm(T[k], axis=1, keepdims=True)


def text_score(E, k):
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    return En @ T[k][0] - En @ T[k][1]


# ---------------------------------------------------------------- CLIP と DINO で同じ表
for model, E0, dE in (("CLIP", d["E0c"].astype(np.float64), d["dEc"].astype(np.float64)), ("DINO", d["E0d"].astype(np.float64), d["dEd"].astype(np.float64))):
    print(f"\n===== {model} =====")
    W, b, P = fit_logo(E0, y)
    O = omap_linear(dE, W)
    print(f"translucency readout: held-out r = {rr(P, y):+.3f}; occlusion outline share {share(O):.2f} (outline cells {outline.mean():.2f}), "
          f"signed outline-minus-interior {signed(O):+.2f}")
    if model == "CLIP":
        oc = np.load(ROOT / "data" / "soap_occlusion.npz")["O"]
        print(f"  check against saved occlusion map: r = {rr(O, oc[ci, rc[:, 0], rc[:, 1]]):+.4f}")
    # 仮説 1: 乱数の目標
    rs = []
    for _ in range(40):
        t = rng.standard_normal(n)
        Wr, _, _ = fit_logo(E0, t)
        rs.append(share(omap_linear(dE, Wr)))
    rs = np.array(rs)
    print(f"  random-target readouts (40): outline share median {np.median(rs):.2f} [{rs.min():.2f}, {rs.max():.2f}]")
    # ほかの性質の読み出し
    for k, t in props.items():
        if k.startswith("edge"):
            continue
        tz = (t - t.mean()) / t.std()
        Wp, _, Pp = fit_logo(E0, tz)
        print(f"  readout of {k:13s}: held-out r {rr(Pp, tz):+.2f}, outline share {share(omap_linear(dE, Wp)):.2f}, signed {signed(omap_linear(dE, Wp)):+.2f}")
    # 埋め込みの変化の大きさ（写真どうしのばらつきで標準化）
    sd = E0.std(0)
    mag = np.linalg.norm(dE / sd, axis=1)
    print(f"  size of the embedding change (standardised): outline share {share(mag):.2f}; outline / interior mean ratio "
          f"{np.mean([mag[(ci == i) & outline].mean() / mag[(ci == i) & ~outline].mean() for i in range(n)]):.2f}")
    # 読み出しの向きが、埋め込みの変化の大きい向きにどれだけ乗っているか: 輪郭のセルの dE の主成分との近さ
    w_std = W.mean(0) * sd; w_std /= np.linalg.norm(w_std)
    dz = dE / sd
    U = np.linalg.svd(dz[outline] - 0, full_matrices=False)[2][:10]
    Ui = np.linalg.svd(dz[~outline] - 0, full_matrices=False)[2][:10]
    print(f"  readout direction (standardised) in the top-10 directions of outline / interior changes: "
          f"{np.linalg.norm(U @ w_std) ** 2:.2f} / {np.linalg.norm(Ui @ w_std) ** 2:.2f} of its length^2 "
          f"(random direction expectation {10 / len(sd):.3f})")
    if model == "CLIP":
        # 仮説 3: 文の軸の遮蔽地図
        print("  zero-shot text axes (no training): r with rating | outline share of the occlusion map | cos(readout dir, text dir)")
        Wm = W.mean(0)
        for k in T:
            s0 = text_score(E0, k)
            M = s0[ci] - text_score(E0[ci] + dE, k)
            tdir = T[k][0] - T[k][1]
            print(f"    {k:26s} r {rr(s0, y):+.2f} | share {share(M):.2f}, signed {signed(M):+.2f} | cos {Wm @ tdir / np.linalg.norm(Wm) / np.linalg.norm(tdir):+.2f}")
    # 仮説 2: 見本の偏り（輪郭のくっきりさ）
    print("  sample confound: partial r(readout, rating | edge sharpness, edge contrast) = ", end="")
    X = np.column_stack([props["edge_sharp"], props["edge_contrast"], np.ones(n)])
    res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    print(f"{rr(res(P), res(y)):+.2f}; r(readout, edge sharpness) {rr(P, props['edge_sharp']):+.2f}; "
          f"r(outline part of O summed per photo, edge sharpness) {rr(np.array([O[(ci == i) & outline].sum() for i in range(n)]), props['edge_sharp']):+.2f}")
    # 輪郭の寄与が、評定の予測に要るか: 輪郭のセルの O の和 / 内側のセルの O の和を写真ごとに。評定との相関
    Oo = np.array([O[(ci == i) & outline].sum() for i in range(n)]); Oi = np.array([O[(ci == i) & ~outline].sum() for i in range(n)])
    print(f"  per photo: summed O on outline cells r with rating {rr(Oo, y):+.2f}; on interior cells {rr(Oi, y):+.2f}")
np.savez(HERE / "edge_why_props.npz", **props)
