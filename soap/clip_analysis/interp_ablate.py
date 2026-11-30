# 予備解析: 止めると読み出しはどう変わるか（平均で置き換える ablation）。石けん 122 枚（背景あり）。
#   ヘッド: out_proj に入る前のそのヘッドの 64 次元を、写真の平均（トークンの位置ごと）で置き換える
#   ユニット: fc2 に入る前の MLP ユニットを、写真の平均（トークンの位置ごと）で置き換える
#   測るもの: (固定) 元の写真で学習した読み出し（石けんを 1 つずつ外す）をそのまま当てたときの評定との r、
#             元の読み出しとの r、元の読み出しに対する傾き（1 = 変わらない、0 = 個体差が消える）
#             (学習し直し) 止めた後の埋め込みで読み出しを学習し直したときの r（情報がほかに残っているか）
import sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from huggingface_hub import snapshot_download
from sklearn.model_selection import LeaveOneGroupOut
from transformers import CLIPVisionModelWithProjection
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import load, ridge, cv_predict

HERE = Path(__file__).parent
IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
dev = "cuda"
rng = np.random.default_rng(0)
data, names, groups, Z, y = load()
soap = np.stack([np.asarray(Image.open(IMAGES / nm).convert("RGB").resize((256, 256), Image.LANCZOS)) for nm in names]).astype(np.float32) / 255
repo = snapshot_download("bennyguo/zero123-xl-diffusers", local_files_only=True)
clip = CLIPVisionModelWithProjection.from_pretrained(repo, subfolder="image_encoder", variant="fp16", dtype=torch.float32).to(dev).eval()
layers = clip.vision_model.encoder.layers
L, H, hd = 24, 16, 64
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
X = torch.from_numpy(np.ascontiguousarray(soap.transpose(0, 3, 1, 2)))

state = {"mode": None, "heads": {}, "units": {}}
sum_pre = {l: torch.zeros(257, 1024, device=dev) for l in range(L)}
sum_act = {l: torch.zeros(257, 4096, device=dev) for l in range(L)}


def pre_hook(l):
    def f(mod, args):
        x = args[0]
        if state["mode"] == "collect":
            sum_pre[l] += x.sum(0)
        elif state["heads"].get(l):
            x = x.clone()
            for h in state["heads"][l]:
                x[..., h * hd:(h + 1) * hd] = mean_pre[l][:, h * hd:(h + 1) * hd]
            return (x,)
    return f


def act_hook(l):
    def f(mod, args):
        x = args[0]
        if state["mode"] == "collect":
            sum_act[l] += x.sum(0)
        elif l in state["units"] and len(state["units"][l]):
            x = x.clone(); u = state["units"][l]
            x[..., u] = mean_act[l][:, u]
            return (x,)
    return f


for l, lay in enumerate(layers):
    lay.self_attn.out_proj.register_forward_pre_hook(pre_hook(l))
    lay.mlp.fc2.register_forward_pre_hook(act_hook(l))


@torch.no_grad()
def embed(B=16):
    out = []
    for s in range(0, len(X), B):
        t = X[s:s + B].to(dev)
        out.append(clip(pixel_values=(F.interpolate(t, size=224, mode="bicubic", antialias=True) - MEAN) / STD).image_embeds.double().cpu())
    return torch.cat(out).numpy()


state["mode"] = "collect"; E0 = embed(); state["mode"] = None
mean_pre = {l: sum_pre[l] / len(X) for l in range(L)}
mean_act = {l: sum_act[l] / len(X) for l in range(L)}
W, b0, R0 = np.zeros((len(y), 768)), np.zeros(len(y)), np.zeros(len(y))
for tr, te in LeaveOneGroupOut().split(E0, y, groups):
    m = ridge().fit(E0[tr], y[tr]); w = m[1].coef_ / m[0].scale_
    W[te], b0[te] = w, m[1].intercept_ - w @ m[0].mean_
R0 = (E0 * W).sum(1) + b0
r_re0 = np.corrcoef(cv_predict(E0, y, groups), y)[0, 1]
print(f"no ablation: fixed readout r = {np.corrcoef(R0, y)[0, 1]:+.3f}, retrained r = {r_re0:+.3f}")


def measure(heads=None, units=None):
    state["heads"], state["units"] = heads or {}, units or {}
    E = embed(); state["heads"], state["units"] = {}, {}
    R = (E * W).sum(1) + b0
    slope = np.polyfit(R0, R, 1)[0]
    return np.corrcoef(R, y)[0, 1], np.corrcoef(R, R0)[0, 1], slope, np.corrcoef(cv_predict(E, y, groups), y)[0, 1]


def show(lab, res):
    print(f"{lab:58s} fixed: r with rating {res[0]:+.3f}, with original readout {res[1]:+.3f}, slope {res[2]:+.2f} | retrained r {res[3]:+.3f}")


def hd_(lst):
    d = {}
    for l, h in lst:
        d.setdefault(l, []).append(h)
    return d


top = [(23, 11), (23, 4), (20, 12), (23, 3), (19, 4), (22, 10), (22, 1), (19, 3), (21, 12), (17, 2)]
show("top 2 heads (L23H11, L23H4)", measure(hd_(top[:2])))
show("top 10 heads", measure(hd_(top)))
pool = [(l, h) for l in range(17, 24) for h in range(H) if (l, h) not in top]
rnd = np.array([measure(hd_([pool[i] for i in rng.choice(len(pool), 10, replace=False)])) for _ in range(20)])
print(f"{'10 random heads from layers 17-23 (20 draws), median [min, max]':58s} fixed: r with rating {np.median(rnd[:, 0]):+.3f} [{rnd[:, 0].min():+.3f}, {rnd[:, 0].max():+.3f}], "
      f"slope {np.median(rnd[:, 2]):+.2f} [{rnd[:, 2].min():+.2f}, {rnd[:, 2].max():+.2f}] | retrained {np.median(rnd[:, 3]):+.3f}")
show("all 112 heads of layers 17-23", measure(hd_([(l, h) for l in range(17, 24) for h in range(H)])))
show("all 64 heads of layers 20-23", measure(hd_([(l, h) for l in range(20, 24) for h in range(H)])))
show("all 64 heads of layers 8-11", measure(hd_([(l, h) for l in range(8, 12) for h in range(H)])))

# 濁りに同調するユニット（人工刺激で定義。interp_analyze.py と同じ基準）
d = np.load(HERE / "interp_feats.npz")
logc = np.log2(d["r_coef"].astype(float)); light = d["r_light"]
cell = np.array([f"{a}_{b}_{c}" for a, b, c in zip(d["r_shape"], light, d["r_rot"])])
dens_u, lit_u, act_u = {}, {}, {}
for l in range(5, 18):
    Xr = d["rend_mlp_mean"][:, l].astype(float); gm = Xr.mean(0); ss = ((Xr - gm) ** 2).sum(0) + 1e-12
    sh = lambda f: sum(((Xr[f == v].mean(0) - gm) ** 2) * (f == v).sum() for v in np.unique(f)) / ss
    sd, sl = sh(logc), sh(light)
    rh = []
    for c in np.unique(cell):
        i = cell == c; Xc = Xr[i] - Xr[i].mean(0); lc = logc[i] - logc[i].mean()
        rh.append((Xc * lc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0) * (lc ** 2).sum()) + 1e-12))
    rh = np.array(rh); cons = np.maximum((rh > 0).mean(0), (rh < 0).mean(0)); act = Xr.std(0) > 1e-3
    dens_u[l] = np.where(act & (sd >= .5) & (sl < .1) & (cons >= .9))[0]
    lit_u[l] = np.where(act & (sl >= .5) & (sd < .1))[0]
    act_u[l] = np.where(act & ~((sd >= .5) & (sl < .1) & (cons >= .9)))[0]
nd = sum(len(v) for v in dens_u.values())
show(f"density units, layers 5-17 ({nd} units)", measure(units={l: torch.as_tensor(v, device=dev) for l, v in dens_u.items()}))
show(f"lighting units, layers 5-17 ({sum(len(v) for v in lit_u.values())} units)", measure(units={l: torch.as_tensor(v, device=dev) for l, v in lit_u.items()}))
rr_ = np.array([measure(units={l: torch.as_tensor(rng.choice(act_u[l], len(dens_u[l]), replace=False), device=dev) for l in dens_u}) for _ in range(10)])
print(f"{f'random units, same count per layer ({nd}), 10 draws, median [min, max]':58s} fixed: r with rating {np.median(rr_[:, 0]):+.3f} [{rr_[:, 0].min():+.3f}, {rr_[:, 0].max():+.3f}], "
      f"slope {np.median(rr_[:, 2]):+.2f} [{rr_[:, 2].min():+.2f}, {rr_[:, 2].max():+.2f}] | retrained {np.median(rr_[:, 3]):+.3f} [{rr_[:, 3].min():+.3f}, {rr_[:, 3].max():+.3f}]")
