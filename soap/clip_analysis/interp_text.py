# 予備解析: 言葉で見る。OpenAI CLIP ViT-L/14（zero123 の画像エンコーダと同じ重み）のテキスト側を使う。
#   (1) ゼロショット: 「translucent」と「opaque」などの文の埋め込みとの近さの差が、石けんの評定と相関するか
#   (2) 読み出しの重みの向きに近い文はどれか
#   (3) TextSpan（Gandelsman ら 2024）: 読み出しに効くヘッドの出力が石けんどうしで変わる向きを、文で順に説明する
#       文の候補はここで作った約 270 個（材質・見え方・色・照明・形・表面・写真の性質・物・背景）。
#       Gandelsman らの候補（約 3500 個の一般的な文）は使っていない。画像も石けん 122 枚だけ。
import sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPTokenizer
sys.path.insert(0, "D:/project/image-to-3d-diffusion/soap")
from ratings import load

HERE = Path(__file__).parent
IMAGES = Path("D:/project/vision-experiments/material_aoi_pilot/images")
dev = "cuda"
data, names, groups, Z, y = load()
soap = np.stack([np.asarray(Image.open(IMAGES / nm).convert("RGB").resize((256, 256), Image.LANCZOS)) for nm in names]).astype(np.float32) / 255
model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True).to(dev).eval()
tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True)
vm = model.vision_model
P, gam = model.visual_projection.weight, vm.post_layernorm.weight
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
HEADS = [(23, 11), (23, 4), (20, 12), (23, 3), (19, 4), (22, 10)]

# ---------------------------------------------------------------- 文の候補
cats = {
    "material": ("a photo of something made of {}", "soap, glycerin soap, wax, candle wax, jade, marble, alabaster, milk, jelly, gelatin, gummy candy, honey, amber, resin, plastic, frosted glass, clear glass, ice, skin, rubber, silicone, porcelain, ceramic, chalk, plaster, stone, granite, wood, paper, cloth, wool, metal, gold, silver, cheese, butter, cream, sugar, quartz, crystal, pearl, bone, sand, clay, foam, cotton, leather, concrete"),
    "appearance": ("a photo of a {} object", "translucent, transparent, opaque, semi-transparent, see-through, cloudy, milky, murky, hazy, frosted, glowing, luminous, waxy, glossy, shiny, matte, dull, reflective, sparkling, iridescent, pearlescent, soft-looking, hard-looking, wet-looking, dry-looking, sticky-looking, delicate, heavy, dense, hollow, solid, gel-like, creamy, powdery, crystalline, slimy"),
    "color": ("a photo of a {} object", "red, pink, orange, yellow, green, light green, blue, light blue, purple, violet, brown, beige, white, ivory, cream-colored, black, gray, golden, pastel-colored, brightly colored, dark-colored, pale, colorful, multicolored, turquoise, lavender, peach-colored, mint green, olive"),
    "lighting": ("a photo with {}", "bright lighting, dim lighting, soft diffuse lighting, harsh lighting, backlighting, side lighting, top lighting, studio lighting, natural daylight, warm light, cool light, strong shadows, soft shadows, no shadows, high contrast, low contrast, specular highlights, a bright highlight, glare, light passing through the object, light scattering inside the object, a dark background, a light background, colored light, sunlight, indoor lighting, overexposure, underexposure"),
    "shape": ("a photo of a {} object", "round, oval, rectangular, square, cube-shaped, cylindrical, spherical, flat, thick, thin, curved, rounded-edged, sharp-edged, irregularly shaped, symmetric, asymmetric, elongated, heart-shaped, star-shaped, flower-shaped, shell-shaped, egg-shaped, bar-shaped, carved, engraved, embossed, chipped, broken, small, large"),
    "surface": ("a photo of a {} surface", "smooth, rough, bumpy, grainy, porous, cracked, scratched, striped, speckled, spotted, marbled, layered, textured, patterned, polished, wrinkled, fibrous, wet, uniform, noisy"),
    "surface2": ("a photo of an object {}", "with letters embossed on it, with bubbles inside, with particles inside, with swirls inside, with a logo stamped on it, with text printed on it, with a sharp silhouette, with a blurry outline, with bright edges, with dark edges, with a glowing rim, with a shadow underneath"),
    "photo": ("a {} photo", "blurry, sharp, close-up, macro, zoomed-out, top-down, side-view, low-resolution, high-resolution, grainy, black and white, saturated, desaturated, product, studio, amateur, professional, centered, cropped"),
    "object": ("a photo of {}", "a bar of soap, a candle, a gummy bear, a jelly dessert, a piece of cheese, a block of butter, an ice cube, a glass bottle, a stone, a pebble, a gemstone, a jade carving, a marble statue, a plastic toy, a rubber eraser, a sponge, a cake, a cookie, a grape, a lemon slice, an orange, a strawberry, a tomato, a leaf, a flower petal, a human hand, an ear, a seashell, a ceramic cup, a coin, a piece of wood, a brick, a towel, a bathroom, a kitchen table, a dish, a tablecloth, a box"),
    "background": ("a photo of an object on {}", "a white background, a gray background, a black background, a wooden table, a cloth, a tile floor, a dish, a turntable, a plain backdrop, a cluttered background"),
}
texts = [tpl.format(w.strip()) for tpl, words in cats.values() for w in words.split(",")]
print(len(texts), "texts")


@torch.no_grad()
def tembed(ts):
    out = []
    for s in range(0, len(ts), 64):
        b = tok(ts[s:s + 64], padding=True, return_tensors="pt").to(dev)
        out.append(model.get_text_features(**b).float().cpu())
    t = torch.cat(out).numpy()
    return t / np.linalg.norm(t, axis=1, keepdims=True)


T = tembed(texts)

# ---------------------------------------------------------------- 画像の埋め込みと、ヘッドの出力（埋め込みの空間で）
heads_out = {hh: [] for hh in HEADS}
E = []
with torch.no_grad():
    for s in range(0, len(soap), 16):
        t = torch.from_numpy(np.ascontiguousarray(soap[s:s + 16].transpose(0, 3, 1, 2))).to(dev)
        px = (F.interpolate(t, size=224, mode="bicubic", antialias=True) - MEAN) / STD
        out = vm(pixel_values=px, output_hidden_states=True)
        hs = out.hidden_states
        E.append(model.visual_projection(out.pooler_output).cpu())
        fin = hs[24][:, 0]; sig = torch.sqrt(fin.var(-1, unbiased=False) + 1e-5)
        b = t.shape[0]
        for (l, h) in HEADS:
            a_ = vm.encoder.layers[l].self_attn
            xx = vm.encoder.layers[l].layer_norm1(hs[l])
            q = a_.q_proj(xx[:, :1]).view(b, 1, 16, 64).transpose(1, 2)
            k = a_.k_proj(xx).view(b, -1, 16, 64).transpose(1, 2)
            v = a_.v_proj(xx).view(b, -1, 16, 64).transpose(1, 2)
            att = torch.softmax(q @ k.transpose(-1, -2) * a_.scale, -1)            # (b, 16, 1, 257)
            o = (att @ v)[:, h, 0]                                                  # (b, 64)
            c = o @ a_.out_proj.weight[:, h * 64:(h + 1) * 64].T                    # (b, 1024) 残差への寄与
            c = gam * (c - c.mean(-1, keepdim=True)) / sig[:, None]
            heads_out[(l, h)].append((c @ P.T).cpu())                               # (b, 768)
E = torch.cat(E).double().numpy()
En = E / np.linalg.norm(E, axis=1, keepdims=True)
feat = np.load(HERE / "interp_feats.npz")
print("cosine to zero123 embeddings:", np.median(np.sum(E * np.load("D:/project/image-to-3d-diffusion/data/soap_features.npz")["zero123_clip_bg"], 1)
                                           / np.linalg.norm(E, axis=1) / np.linalg.norm(np.load("D:/project/image-to-3d-diffusion/data/soap_features.npz")["zero123_clip_bg"], axis=1)))

# ---------------------------------------------------------------- (1) ゼロショット
print("\n(1) zero-shot: r between [cos(image, text A) - cos(image, text B)] and the rating")
pairs = [("translucent", "opaque"), ("transparent", "opaque"), ("see-through", "solid"), ("clear", "cloudy"), ("glassy", "chalky"),
         ("jelly-like", "chalky"), ("glowing", "dull"), ("waxy", "chalky"), ("glossy", "matte")]
for a, b in pairs:
    for tpl in ("a photo of a {} object", "a photo of a {} soap"):
        ta, tb = tembed([tpl.format(a), tpl.format(b)])
        sc = En @ ta - En @ tb
        print(f"  {tpl.format(a):40s} vs {b:8s}: r = {np.corrcoef(sc, y)[0, 1]:+.2f}")

# ---------------------------------------------------------------- (2) 読み出しの重みに近い文
W = feat["W"]                                    # 石けんを外した各回の重み（埋め込みの単位）
w = W.mean(0); w /= np.linalg.norm(w)
Tc = T - T.mean(0); Tc /= np.linalg.norm(Tc, axis=1, keepdims=True)
cs = Tc @ w
o = np.argsort(cs)
print("\n(2) texts closest to the readout direction (centred text embeddings), toward translucent:")
print("   " + " | ".join(f"{texts[i]} {cs[i]:+.2f}" for i in o[::-1][:10]))
print("   toward opaque: " + " | ".join(f"{texts[i]} {cs[i]:+.2f}" for i in o[:10]))
null = [np.max(np.abs(Tc @ (v / np.linalg.norm(v)))) for v in np.random.default_rng(0).standard_normal((200, 768))]
print(f"   (max |cos| over texts for random directions: median {np.median(null):.2f})")

# ---------------------------------------------------------------- (3) TextSpan
print("\n(3) TextSpan on the heads (soap photos only): texts chosen in order, with the share of the head's variance each explains")
for hh in HEADS:
    C = torch.cat(heads_out[hh]).double().numpy()
    C = C - C.mean(0)
    tot = (C ** 2).sum()
    Tm = T.copy()
    picked = []
    for _ in range(6):
        Tn = Tm / (np.linalg.norm(Tm, axis=1, keepdims=True) + 1e-12)
        var = ((C @ Tn.T) ** 2).sum(0)
        j = int(np.argmax(var)); t = Tn[j]
        picked.append(f"{texts[j]} ({var[j] / tot:.0%})")
        C = C - np.outer(C @ t, t); Tm = Tm - np.outer(Tm @ t, t)
    Cfull = torch.cat(heads_out[hh]).double().numpy()
    sc = Cfull @ Tc.T
    rr = np.array([np.corrcoef(sc[:, j], y)[0, 1] for j in range(len(texts))])
    oo = np.argsort(rr)
    print(f"  L{hh[0]}H{hh[1]}: " + " -> ".join(picked))
    print(f"      texts whose projection tracks the rating: + {texts[oo[-1]]} {rr[oo[-1]]:+.2f}, {texts[oo[-2]]} {rr[oo[-2]]:+.2f}; "
          f"- {texts[oo[0]]} {rr[oo[0]]:+.2f}, {texts[oo[1]]} {rr[oo[1]]:+.2f}")
