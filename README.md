# Single-image 3D generation can read translucency but does not draw it

When the input image shows a translucent object, what do pretrained single-image-to-3D models (Zero-1-to-3,
TripoSR) put on the side they cannot see? The generated views are checked against physically based renders of the
true object and of an opaque control, and the models' features against human translucency ratings. Diffusion models
are first implemented from scratch (Part 1). Everything ran on one 8 GB GPU.

## Main findings

- **The models draw the far side as if the object were opaque.** Zero-1-to-3 gives it more contrast than the
  true translucent object in 18 of 18 conditions and less light in 16; TripoSR is darker in 15. The far side is
  copied from the visible front: it changes with the input's front view, not with the true far side.
- **Yet their features predict how translucent people find an object.** A linear readout of Zero-1-to-3's CLIP
  image embedding predicts the ratings of 122 soap photos (r = 0.93; 14 image statistics: 0.69), including the
  difference between two photos of the same soap under different light (r = 0.60; image statistics and colour: 0.01).
- **The generator barely uses what its encoder carries.** Pushing the embedding toward translucency across the
  whole range of the soaps makes the far side slightly brighter and softer, but only about 2% of the push reaches
  the output, as for random directions, and the images still look like metal. A better encoder alone would not
  close the gap.

![Truth, opaque control, Zero-1-to-3 and TripoSR from four directions](image_to_3d/figures/views_front_light.png)

*The true object stays bright from behind because light passes through it. Both models draw a darker,
opaque-looking object.*

Details and limits: [Part 2, the generated far side](docs/GENERATION.md) ·
[Part 3, the readout, embedding steering and the raters' eye movements](docs/READOUT.md).

## Part 1: diffusion from scratch

DDPM, classifier-free guidance and DDIM, written without a diffusion library and trained on a 2D spiral and MNIST.

| File | Contents |
|---|---|
| `diffusion/ddpm.py` | Noise schedule, forward process, epsilon-prediction loss, ancestral and DDIM samplers, classifier-free guidance |
| `diffusion/unet.py` | Small U-Net (0.94 M parameters) with time embedding and optional class embedding |
| `diffusion/train_2d.py` | DDPM on a 2D spiral |
| `diffusion/train_mnist.py`, `diffusion/train_mnist_cfg.py` | Unconditional and class-conditional MNIST; guidance scales and step counts |

## Files

| File | Contents |
|---|---|
| `image_to_3d/render_gt_views.py`, `render_all_gt.py` | Blender: orbit the camera, render the truth and the opaque control |
| `image_to_3d/run_zero123.py`, `run_triposr.py` | Zero-1-to-3 sampling on the pretrained weights; TripoSR inference and rendering |
| `image_to_3d/analyze_*.py` | Part 2 tables and figures |
| `image_to_3d/translucency_readout.py`, `readout_density.py`, `steer_embedding.py` | The soap-trained readout on the Part 2 images; embedding steering |
| `soap/` | Part 3: object regions, features, rating prediction, gaze analyses |

## Setup

```
python -m venv .venv
.venv\Scripts\pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple
.venv\Scripts\pip install -r requirements.txt
```

Part 2 also needs the TripoSR code in `data/third_party/TripoSR`, Blender 4.5 and the stimulus scenes. The soap
photos, ratings and gaze data are not in this repository either. Model weights (`stabilityai/TripoSR`,
`bennyguo/zero123-xl-diffusers`) are loaded from the Hugging Face cache.
