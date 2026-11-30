# 見る場所は違うのに、なぜ評定がよく合うか: 石けんどうしの差を生む情報は写真のどこにあるか
#   写真 122 枚すべてに同じ領域の操作をして、2 つを分けて測る。
#     感度: 読み出しが平均でどれだけ動くか（遮蔽地図が測っているのはこちら）
#     情報: 写真どうしの順位が保たれるか（評定の予測の良さを決めるのはこちら）
#   読み出しは元の写真で学習したもの（石けんを 1 つずつ外したリッジ）をそのまま当てる。学習し直した r も出す
#   （その領域の操作の後にも、評定を予測できる情報が残っているか）。
#   領域（256 画素、1 画素 = 0.1°）: 輪郭の帯 = シルエットの内外 1.2°、内側の縁 = 輪郭から内側 1.2°（物体の約 25%）、
#   本体 = それより内側。背景には触らない（背景は一様でないため）。
import sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import LeaveOneGroupOut
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import ROOT, load, ridge

HERE = Path(__file__).parent
IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
MASKS = ROOT / "data" / "soap_masks" / "final"
S, W, FE = 256, 12, 2.0           # 画像の大きさ、帯の幅（画素）、境目をなだらかにする幅
dev = "cuda"
data, names, groups, Z, y = load()
n = len(names)


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def gblur(x, sd):
    return np.stack([ndimage.gaussian_filter(c, sd, mode="reflect") for c in x])


def mblur(x, m, sd):
    """m の画素だけで平均したぼかし"""
    w = ndimage.gaussian_filter(m.astype(np.float32), sd, mode="reflect")
    return gblur(x * m, sd) / np.maximum(w, 1e-6)


CONDS = [("orig", "元の写真"), ("edge_blur", "輪郭の帯をぼかす\n（σ 0.8°）"), ("body_blur", "本体をぼかす\n（σ 0.8°）"),
         ("body_blur3", "本体を強くぼかす\n（σ 2.4°）"), ("band_flat", "内側の縁を\n平均色で塗る"), ("body_flat", "本体を\n平均色で塗る"),
         ("obj_flat", "物体全体を\n平均色で塗る"), ("whole_blur", "写真全体をぼかす\n（σ 0.8°）")]
imgs = {k: [] for k, _ in CONDS}
for nm in names:
    x = np.asarray(Image.open(IMAGES / nm).convert("RGB").resize((S, S), Image.LANCZOS), np.float32).transpose(2, 0, 1) / 255
    m = np.asarray(Image.open(MASKS / (Path(nm).stem + ".png"))) > 0
    k = m.shape[0] // S
    m = m.reshape(S, k, S, k).mean((1, 3)) >= 0.5
    s = np.where(m, ndimage.distance_transform_edt(m), -ndimage.distance_transform_edt(~m))
    ez = smooth((W + FE / 2 - np.abs(s)) / FE)                 # 輪郭の帯（内外）
    bz = smooth((s - W) / FE + 0.5)                            # 本体
    iz = m * (1 - bz)                                          # 内側の縁
    bm, im_ = s > W, m & (s <= W)
    mix = lambda a, b, w: a * (1 - w) + b * w
    imgs["orig"].append(x)
    imgs["edge_blur"].append(mix(x, gblur(x, 8), ez))
    imgs["body_blur"].append(mix(x, mblur(x, bm, 8), bz))
    imgs["body_blur3"].append(mix(x, mblur(x, bm, 24), bz))
    imgs["band_flat"].append(mix(x, x[:, im_].mean(1)[:, None, None] * np.ones_like(x), iz))
    imgs["body_flat"].append(mix(x, x[:, bm].mean(1)[:, None, None] * np.ones_like(x), bz))
    imgs["obj_flat"].append(np.where(m, x[:, m].mean(1)[:, None, None], x))
    imgs["whole_blur"].append(gblur(x, 8))
imgs = {k: np.clip(np.stack(v), 0, 1).astype(np.float32) for k, v in imgs.items()}

sys.path.insert(0, str(ROOT / "image_to_3d"))
from translucency_readout import Encoders  # noqa: E402
enc = Encoders()
CM = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
CS = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def embed(x, B=16):
    ec, ed = [], []
    for k in range(0, len(x), B):
        t0 = torch.from_numpy(np.ascontiguousarray(x[k:k + B])).to(dev)
        t = F.interpolate(t0, size=224, mode="bicubic", antialias=True)
        ec.append(enc.clip((t - CM) / CS).image_embeds.float().cpu().numpy())
        t5 = F.interpolate(t0, size=512, mode="bicubic").clamp(0, 1)
        ed.append(enc.tsr.image_tokenizer(t5[:, None])[:, 0].mean(-1).float().cpu().numpy())
    return np.concatenate(ec).astype(np.float64), np.concatenate(ed).astype(np.float64)


E = {k: embed(v) for k, v in imgs.items()}


def rr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def logo(Etr, t, Ete):
    P = np.zeros(n)
    for tr, te in LeaveOneGroupOut().split(Etr, t, groups):
        P[te] = ridge().fit(Etr[tr], t[tr]).predict(Ete[te])
    return P


res = {}
for mi, model in enumerate(("CLIP", "DINO")):
    print(f"\n===== {model} =====  (shift in SD of the rating; slope = regression of readout on original readout)")
    print(f"{'condition':12s} shift  r(orig readout)  slope  r(refit)")
    R0 = logo(E["orig"][mi], y, E["orig"][mi])
    for k, _ in CONDS:
        Ek = E[k][mi]
        R = logo(E["orig"][mi], y, Ek)
        refit = logo(Ek, y, Ek)
        shift = (R - R0).mean() / y.std()
        slope = np.polyfit(R0, R, 1)[0]
        res[(model, k)] = dict(shift=shift, r=rr(R, y), slope=slope, refit=rr(refit, y), r_change=rr(R - R0, y), sd_change=(R - R0).std() / y.std())
        print(f"{k:12s} {shift:+.2f}   {rr(R, y):.3f}           {slope:.2f}   {rr(refit, y):.3f}   "
              f"(change: sd {(R - R0).std() / y.std():.2f}, r with rating {rr(R - R0, y):+.2f})")
np.save(HERE / "region_test_res.npy", res, allow_pickle=True)
np.save(HERE / "region_test_example.npy", np.stack([imgs[k][int(np.argsort(y)[n // 2])] for k, _ in CONDS]))
