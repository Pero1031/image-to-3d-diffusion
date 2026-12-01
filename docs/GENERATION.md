# Part 2: translucency in single-image 3D generation

A translucent object lets light through, so its far side can be bright. A model that sees one image has to invent
the far side: does it invent that of a translucent object or of an opaque one?

- **Inputs.** Path-traced stimuli from a perception experiment: two blob shapes with a glass surface and a
  scattering volume at three densities (16, 128, 512; higher is more turbid), lit by a studio map (two
  rotations) or sunlight (front, side, back). 18 cells.
- **Models.** Zero-1-to-3 XL (3 seeds, 50 DDIM steps, guidance 3), with the sampling loop written by hand on the
  pretrained weights, and TripoSR (rendered from its own radiance field).
- **Truth.** The camera in the original Blender scene orbits the object by 90, 180 and 270 degrees with the
  original render settings; the 0-degree render reproduces the stimulus.
- **Opaque control.** Same shape, lighting and surface, but no light enters the object. Its reflectance is set
  so that the front view has the stimulus's mean luminance.
- **Measure.** Mean luminance and contrast (SD / mean of linear luminance) inside the object, averaged over the
  three unseen views. The models guess the far-side shape wrongly, so pixels are not compared.

## Results

Distance to each reference (mean absolute difference over cells, luminance / contrast). The two references differ
from each other by 0.174 / 0.394.

| Lighting | Cells | Zero-1-to-3 to truth | Zero-1-to-3 to opaque | TripoSR to truth | TripoSR to opaque |
|---|---|---|---|---|---|
| Front | 9 | 0.116 / 0.278 | 0.116 / 0.275 | 0.210 / 0.184 | 0.062 / 0.445 |
| Side | 3 | 0.228 / 0.405 | 0.252 / 0.282 | 0.186 / 0.188 | 0.210 / 0.242 |
| Back | 6 | 0.132 / 0.191 | 0.267 / 0.134 | 0.120 / 0.162 | 0.196 / 0.165 |
| All | 18 | 0.140 / 0.270 | 0.189 / 0.229 | 0.176 / 0.177 | 0.131 / 0.318 |

![summary](../image_to_3d/figures/summary_scatter.png)

*Each point is one cell; on the diagonal the model agrees with the reference on the horizontal axis. Error bars:
SD over 3 seeds.*

- **Zero-1-to-3 over-shades the unseen side**: contrast above the truth in 18 of 18 cells, luminance below it
  in 16. Seed variation is small (0.022 / 0.046).
- **Front-lit, it matches the opaque control; overall, it does not.** Over all cells it is closer to the truth
  in luminance (0.140 against 0.189). Under sunlight the opaque control casts hard shadows (contrast above 1.2)
  that the model does not draw.
- **Scattering density barely changes its far side** (front-lit studio: luminance 0.32 to 0.35, where the truth
  goes from 0.56 to 0.45).
- **Back light does not help.** Back-lit inputs show light coming through the object (no opaque reflectance
  reproduces their front view), yet the far side is too dark in 4 of 6 back-lit cells and too contrasty in all 6.
- **TripoSR** is darker than the truth in 15 of 18 cells; its blurry renders lower contrast whatever the material.

## Matched inputs: does the model tell the materials apart?

Zero-1-to-3 is given the translucent stimulus and the opaque control with the same front-view luminance (the 10
cells where this match is possible). The prediction, fixed before running, was that the far side would not change.

| Unseen views, 10 cells | Luminance | Contrast |
|---|---|---|
| Slope of the model's difference on the true difference | +0.21 | +0.35 |
| Mean absolute difference: truth / model / seeds alone | 0.215 / 0.057 / 0.026 | 0.541 / 0.199 / 0.060 |
| Model difference with the right sign | 7 / 10 | 9 / 10 |

![pairs](../image_to_3d/figures/pairs_scatter.png)

- The prediction was wrong: the far side does change, above seed noise and mostly in the right direction, but by
  a fifth to a third of the true difference.
- The change follows the input. The far-side contrast difference correlates 0.79 with the difference between the
  two input images and 0.48 with the true far-side difference, which are themselves unrelated (0.05).

## Is the far side drawn as glossy?

Highlight cues from a gloss-perception project, on the 10 matched cells:

| Unseen views | Highlight coverage | Highlight contrast | Highlight edge sharpness |
|---|---|---|---|
| Truth, translucent | 0.084 | 0.40 | 0.135 |
| Truth, opaque | 0.099 | 0.68 | 0.076 |
| Model, translucent input | 0.183 | 0.54 | 0.076 |
| Model, opaque input | 0.194 | 0.60 | 0.058 |

The model's far side has twice the highlight coverage of the true translucent object whatever the input material.
Only edge sharpness follows the input, again as in the front views. The cues also respond to shading edges and
relief, and perceived gloss was not measured.

## Limits

- Two blob shapes, two environment maps, one surface finish.
- The stimuli use a 5-degree field of view (Zero-1-to-3 was trained at about 49) and a 7.2-degree elevation
  (TripoSR assumes 0).
- The models get the far-side shape wrong, and shape changes shading; the opaque control does not remove this.
- Generated object regions come from thresholding the white background, so highlights touching the outline can
  be cut.

## Related work

From a short, non-exhaustive literature search (TRELLIS.2 read in full, the others from summaries):

- Recent image-to-3D models output albedo, roughness and metallic maps (for example Hunyuan3D 2.1), so there is no
  channel for light that passes through the object.
- TRELLIS.2 (Xiang et al., 2025) adds a per-voxel opacity in [0, 1] but models no scattering or refraction and
  reports no evaluation on translucent objects. It needs more GPU memory than was available here.
- Subsurface scattering is handled in multi-view reconstruction (SSS-3DGS, GTSR). DIAMOND-SSS fine-tunes diffusion
  models on translucent captures, which suggests that training data rather than architecture is missing.
- Marlow, Kim & Anderson (2017): perceived opacity depends on how intensity covaries with surface orientation,
  which needs an explicit 3D shape.

No study was found that compares the far side a single-image 3D model generates for a translucent object with a
physically based reference or with human judgements.

**What did not work:** Zero-1-to-3 did not produce coherent side views of a tall, thin wax statue (with an opaque
copy, rendered earlier), whatever the material. The scripts are kept in `image_to_3d/statue.py`; no result is
reported.
