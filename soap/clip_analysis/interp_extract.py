# 予備解析: CLIP の中身を取り出す（石けん 122 枚、背景あり / 段階 1 の人工刺激 288 枚）
#   (1) 各層の残差ストリーム（CLS と、パッチの平均）
#   (2) 各層の MLP ユニットの活動（CLS と、パッチの平均）
#   (3) 石けん: 読み出しの値を、層・ヘッド・パッチごとの直接の寄与に分ける（Gandelsman ら 2024 の分解）
#       LayerNorm の平均と SD は画像ごとに固定して線形にする（その近似のもとで和は厳密に読み出しに戻る）
import sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from huggingface_hub import snapshot_download
from sklearn.model_selection import LeaveOneGroupOut
from transformers import CLIPVisionModelWithProjection
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap"); sys.path.insert(0, "D:/project/image-to-3d-diffusion/image_to_3d")
from ratings import load, ridge
from common import load_object

OUT = Path(__file__).parent / "interp_feats.npz"
IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
ST = Path("D:/kohinata/Blender/stage1")
dev = "cuda"

data, names, groups, Z, y = load()
soap = np.stack([np.asarray(Image.open(IMAGES / nm).convert("RGB").resize((256, 256), Image.LANCZOS)) for nm in names]).astype(np.float32) / 255

items = []
for shape in ("stim01", "stim02", "stim03"):
    for light, sub in (("studio", ""), ("rustig_koppie", "png_k051")):
        for rot in range(0, 360, 45):
            for c in (16, 32, 64, 128, 256, 512):
                d = ST / f"{shape}_{light}" / sub
                p = d / f"{shape}_rot{rot:03d}_coef{c:03d}_lowres.png"
                if not p.exists():
                    p = next(d.glob(f"{shape}_rot{rot:03d}_coef{c:03d}*.png"))
                items.append((shape, light, rot, c, p))
rend = np.stack([np.asarray(load_object(p, 512, bg=1.0).resize((256, 256), Image.LANCZOS)) for *_, p in items]).astype(np.float32) / 255

repo = snapshot_download("bennyguo/zero123-xl-diffusers", local_files_only=True)
clip = CLIPVisionModelWithProjection.from_pretrained(repo, subfolder="image_encoder", variant="fp16", dtype=torch.float32).to(dev).eval()
vm = clip.vision_model
L, H, D = len(vm.encoder.layers), vm.config.num_attention_heads, vm.config.hidden_size
hd = D // H
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
P = clip.visual_projection.weight            # (768, 1024)
gam, bet = vm.post_layernorm.weight, vm.post_layernorm.bias


@torch.no_grad()
def run(x, w=None, B=16):
    """x: (n, 256, 256, 3)。w: (n, 768) 画像ごとの読み出しの重み（埋め込みの単位）なら分解もする。"""
    keep = {k: [] for k in ("emb", "res_cls", "res_mean", "mlp_cls", "mlp_mean")}
    dec = {k: [] for k in ("head_tok", "attn_bias", "mlp", "embed", "const", "neuron", "sigma")}
    for s in range(0, len(x), B):
        t = torch.from_numpy(np.ascontiguousarray(x[s:s + B].transpose(0, 3, 1, 2))).to(dev)
        px = (F.interpolate(t, size=224, mode="bicubic", antialias=True) - MEAN) / STD
        out = clip(pixel_values=px, output_hidden_states=True)
        hs = out.hidden_states                          # L+1 個 (b, 257, 1024)。hs[0] は pre_layrnorm の後
        keep["emb"].append(out.image_embeds.cpu())
        keep["res_cls"].append(torch.stack([h[:, 0] for h in hs], 1).half().cpu())
        keep["res_mean"].append(torch.stack([h[:, 1:].mean(1) for h in hs], 1).half().cpu())
        b = t.shape[0]
        fin = hs[L][:, 0]
        sig = torch.sqrt(fin.var(-1, unbiased=False) + vm.post_layernorm.eps)          # (b,)
        if w is not None:
            ww = torch.from_numpy(w[s:s + B]).float().to(dev)                           # (b, 768)
            u = gam * (ww @ P)                                                          # (b, 1024)
            e = u - u.mean(-1, keepdim=True)
            dec["embed"].append(((hs[0][:, 0] * e).sum(-1) / sig).cpu())
            dec["const"].append((u @ torch.zeros(D, device=dev) + (ww @ P) @ bet).cpu())
            dec["sigma"].append(sig.cpu())
        mc, mm, ht, ab, ml, nr = [], [], [], [], [], []
        for l, lay in enumerate(vm.encoder.layers):
            h = hs[l]
            a_ = lay.self_attn
            xx = lay.layer_norm1(h)
            q = a_.q_proj(xx).view(b, -1, H, hd).transpose(1, 2)
            k = a_.k_proj(xx).view(b, -1, H, hd).transpose(1, 2)
            v = a_.v_proj(xx).view(b, -1, H, hd).transpose(1, 2)
            att = torch.softmax(q @ k.transpose(-1, -2) * a_.scale, -1)                # (b, H, 257, 257)
            ao = a_.out_proj((att @ v).transpose(1, 2).reshape(b, -1, D))
            mid = h + ao
            act = lay.mlp.activation_fn(lay.mlp.fc1(lay.layer_norm2(mid)))              # (b, 257, 4096)
            mo = lay.mlp.fc2(act)
            err = (mid + mo - hs[l + 1]).abs().max().item()
            assert err < 1e-2, (l, err)
            mc.append(act[:, 0].half().cpu()); mm.append(act[:, 1:].mean(1).half().cpu())
            if w is not None:
                WO = a_.out_proj.weight.view(D, H, hd)                                  # (1024, H, 64)
                g = torch.einsum("dhk,bd->bhk", WO, e)                                  # (b, H, 64)
                ht.append((att[:, :, 0, :] * torch.einsum("bhjk,bhk->bhj", v, g) / sig[:, None, None]).cpu())
                ab.append(((a_.out_proj.bias * e).sum(-1) / sig).cpu())
                ml.append(((mo[:, 0] * e).sum(-1) / sig).cpu())
                nr.append((act[:, 0] * (e @ lay.mlp.fc2.weight) / sig[:, None]).half().cpu())   # ニューロンごとの直接の寄与
        keep["mlp_cls"].append(torch.stack(mc, 1)); keep["mlp_mean"].append(torch.stack(mm, 1))
        if w is not None:
            dec["head_tok"].append(torch.stack(ht, 1)); dec["attn_bias"].append(torch.stack(ab, 1))
            dec["mlp"].append(torch.stack(ml, 1)); dec["neuron"].append(torch.stack(nr, 1))
        print(f"  {s + b}/{len(x)}", flush=True)
    res = {k: torch.cat(v).float().numpy() if k != "mlp_cls" and k != "mlp_mean" else torch.cat(v).numpy() for k, v in keep.items()}
    if w is not None:
        res.update({"dec_" + k: torch.cat(v).float().numpy() if k != "neuron" else torch.cat(v).numpy() for k, v in dec.items()})
    return res


# 石けん: 先に埋め込みを取り、石けんを 1 つずつ外した読み出しの重みを作ってから、分解つきでもう一度通す
E = run(soap[:4])["emb"]  # 動作確認
E = np.concatenate([run(soap[s:s + 32])["emb"] for s in range(0, len(soap), 32)])
saved = data["zero123_clip_bg"]
print("cos to saved", np.median(np.sum(E * saved, 1) / np.linalg.norm(E, axis=1) / np.linalg.norm(saved, axis=1)))
W, b0, R = np.zeros((len(names), 768)), np.zeros(len(names)), np.zeros(len(names))
for tr, te in LeaveOneGroupOut().split(E, y, groups):
    m = ridge().fit(E[tr], y[tr])
    w = m[1].coef_ / m[0].scale_
    W[te], b0[te] = w, m[1].intercept_ - w @ m[0].mean_
    R[te] = m.predict(E[te])
print("soap readout held-out r =", np.corrcoef(R, y)[0, 1])
S = run(soap, W.astype(np.float32))
recon = S["dec_head_tok"].sum((1, 2, 3)) + S["dec_attn_bias"].sum(1) + S["dec_mlp"].sum(1) + S["dec_embed"] + S["dec_const"] + b0
print("decomposition reconstructs the readout: max abs err", np.abs(recon - R).max())
Rd = run(rend)
np.savez_compressed(OUT, names=names, groups=groups, y=y, R=R, b0=b0, W=W,
                    **{"soap_" + k: v for k, v in S.items()}, **{"rend_" + k: v for k, v in Rd.items()},
                    r_shape=[it[0] for it in items], r_light=[it[1] for it in items], r_rot=[it[2] for it in items],
                    r_coef=[it[3] for it in items])
print("saved", OUT)
