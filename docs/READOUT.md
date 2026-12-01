# Part 3: do the models' features carry perceived translucency?

Part 2 (the generated far sides) is in [GENERATION.md](GENERATION.md).

- **Data.** 122 photos of 61 soaps (two each, under different light) from the Translucent Image Dataset (Liao,
  Sawayama & Xiao, 2023, CC BY 4.0), rated for translucency on a 7-point scale by 6 observers in our lab, with
  eye tracking. Photos, ratings and gaze data are not in this repository.
- **Target.** Ratings standardised per observer and averaged per photo (split-half r = 0.95; ceiling about
  r = 0.99).
- **Features.** Zero-1-to-3's CLIP image embedding and U-Net activations; TripoSR's DINO tokens. Baselines: 14
  image statistics used in the lab (luminance, contrast, highlight and spectral measures) and mean colour.
  Object regions come from a background-removal network checked against hand-drawn contours (mean IoU 0.94).
- **Prediction.** Ridge regression with whole soaps held out. Confidence intervals resample soaps; chance (from
  permutations) is 0.14 to 0.23.

| Features | r, held-out soaps (95% CI) |
|---|---|
| Mean colour | 0.57 (0.42 to 0.69) |
| 14 image statistics | 0.69 (0.61 to 0.75) |
| Zero-1-to-3 CLIP embedding, object on white | 0.93 (0.91 to 0.95) |
| Zero-1-to-3 U-Net, object on white, three noise levels | 0.87 to 0.89 |
| TripoSR DINO tokens, photo | 0.86 (0.82 to 0.90) |

Translucency can be read out linearly from both models' features, far better than from the image statistics
(+0.26 for the best model features, 95% CI +0.18 to +0.35). Removing the background changes little.

## Same soap, two photos

Only 5% of the rating variance lies within soaps, so a feature that just recognises the kind of soap (clear bar,
milky bar) would already score well. The two photos of a soap differ in lighting: diffuse, or a strong side or
back light. The readouts above, trained across soaps, are applied to both photos of the held-out soap, and the
difference between their predictions is compared with the difference between the ratings. Observer agreement on
these differences puts the ceiling at r = 0.91.

| Features | r within soaps (95% CI) | Right direction, 29 large differences |
|---|---|---|
| Image statistics + colour | 0.01 (-0.23 to 0.26) | 14 |
| Zero-1-to-3 CLIP, object on white | 0.60 (0.36 to 0.76) | 24 |
| Zero-1-to-3 U-Net, high noise, object on white | 0.55 (0.31 to 0.73) | 24 |
| TripoSR DINO, photo | 0.48 (0.22 to 0.68) | 19 |

- **The model features carry more than the kind of soap.** The CLIP readout follows within-soap differences
  (p = 0.001) although it was trained only across soaps.
- **The image statistics do not.** Across soaps they mostly say that low contrast looks translucent (luminance SD
  r = -0.59 with the rating). Within a soap the sign flips (+0.24): a back-lit translucent soap glows with high
  contrast and is rated more translucent.
- **The effect rests on pairs with a clear difference** (split at the median, chosen after seeing the result).
  Among the 29 larger differences, CLIP gets 24 directions right and two halves of the observers agree on 90%.
  Among the 32 smaller ones, even the observer halves agree on only 41%.

## The readout as a translucency measure for the Part 2 images

The CLIP readout (object on white), fitted to all 122 soap photos, is applied to the Part 2 images; values are in
units of the soap ratings. A readout from TripoSR's DINO tokens is a second measure. As a check, the true
translucent far side scores above the opaque control in 18 of 18 cells with both measures (front views, matched
in luminance: 13 and 16 of 18).

| Mean over 18 cells | CLIP | DINO |
|---|---|---|
| Input (true front view) | -0.06 | -0.67 |
| True far side, translucent | +0.11 | -0.47 |
| True far side, opaque control | -0.31 | -1.12 |
| Zero-1-to-3, same view as the input | -0.03 | -0.95 |
| Zero-1-to-3, far side | -0.02 | -1.22 |

![readout](../image_to_3d/figures/readout_scatter.png)

*Each point is one cell: readout of the input image (horizontal) against readout of the far side (vertical). On
the diagonal the far side scores the same as the front.*

- **The real object reads as more translucent from the far side**: +0.17 over the front with CLIP (higher in 15
  of 18 cells), +0.20 with DINO.
- **Zero-1-to-3's far side keeps the value of its input view** (+0.00 from its own 0-degree output; below the truth
  in 13 of 18 cells) but stays well above the opaque control. Across cells it follows the input (partial
  r = 0.66) more than the true far side (0.24).
- DINO, which Zero-1-to-3 never sees, agrees: the far side is 0.26 below the model's 0-degree output and below
  the truth in 18 of 18 cells, though DINO rates all generated images lower. For TripoSR the two measures
  disagree, so no conclusion is drawn.
- Because Zero-1-to-3 is conditioned on the CLIP embedding, staying close to the input in CLIP space is partly
  expected for any property.

## Does the readout follow density?

A check that the soap-trained readout measures material in the rendered stimuli, not only in soap photos. It is
applied to the 41 input images. Within each of the 6 cells, the images differ only in scattering density: 6 steps
from 16 to 512 for shape A, 11 for shape B. Expected before running: the higher the density, the lower the
readout.

| | CLIP readout | DINO readout | Mean luminance | Contrast |
|---|---|---|---|---|
| Rank correlation with density, range over the 6 cells | -0.77 to -1.00 | -0.09 to -1.00 | -1.00 to +1.00 | -0.55 to +0.60 |
| Share of variance from density (shape A, 5 cells) | 0.72 | 0.39 | 0.01 | 0.28 |
| Share of variance from the lighting cell | 0.04 | 0.26 | 0.17 | 0.42 |

![density](../image_to_3d/figures/readout_density.png)

- **The CLIP readout falls with density in all 6 cells.** It is in perfect rank order in 4 of them, and 30 of
  the 35 steps go down. Averaged over shape A, it drops from +0.31 at density 16 to -0.29 at 512, about two
  thirds of the SD of the soap ratings.
- **No single image statistic does this.** Mean luminance rises with density under front light and falls under
  back light, so its correlation with density flips sign with the lighting.
- **The lighting barely moves the readout** (4% of the variance), but density matters less under back light: the
  range is about 0.3 there, against 0.6 to 1.2 under front light. Observers also see back-lit objects as more
  translucent. Whether they show the same interaction needs a human experiment.

## Pushing the embedding toward translucency

If the CLIP embedding carries translucency, does Zero-1-to-3 use it? The embedding is moved along the
translucency direction, defined as the change in embedding per rating unit across the 122 soap photos. The input
latent and the noise stay fixed. Steps run from -2 to +2 rating units, and from end to end they span the whole
range of the soap photos along this direction. Two control directions of the same length come from shuffled
ratings. Step 0 reproduces the Part 2 images exactly. The prediction, written down before the run, was that the
far side would turn more translucent than under the controls.

| Far side, step +2 minus step -2, mean of 18 cells (cells that moved toward translucent) | Translucency | Control 1 | Control 2 |
|---|---|---|---|
| Luminance | +0.033 (17) | +0.004 (8) | -0.025 (4) |
| Contrast | -0.110 (17) | -0.016 (10) | +0.089 (0) |
| CLIP readout | +0.10 (16) | +0.03 (13) | -0.03 (5) |
| DINO readout | +0.22 (17) | +0.09 (14) | -0.14 (6) |

![steering](../image_to_3d/figures/steer_curves.png)

- **The direction is used, a little.** The far side gets brighter, lower in contrast and higher on both readouts
  in 16 or 17 of 18 cells. On average that is two to three times the change under the controls. The input view
  does not change.
- **Most of the push is lost.** The push moves the readout of the embedding by 3.6 rating units, but the output's
  CLIP readout moves by only 0.10. At +2 the far side closes about a quarter (CLIP) or a fifth (DINO) of the gap
  to the true translucent far side, and the images still look like metal (`steer_example.png`). Over the whole
  range, the contrast change is about two seed-to-seed SDs.
- **The loss applies to every direction.** About 2% of the push shows up in the output's own CLIP embedding
  along the pushed direction: 0.019 for translucency and 0.018 and 0.021 for the controls. The translucency
  direction still stands out: per cell it beats both controls in 7 to 11 of 18 cells, against about 3 if it were
  just another direction.
- **So the generator can use the information but barely listens to its CLIP embedding.** Even a push across the
  whole soap range closes only part of the gap. The far side is set mostly by the input latent and the model's
  prior, so a better encoder alone would not fix it.

## Where observers look

97% of fixations fall on the object, which is why summaries of how widely people look showed nothing. The
question here is where on the object they look. P003 fixated the object centre far more than the others (81% of
fixations near the centroid, against 30 to 58%) and is left out: 5 observers, a median of 36 fixations per
photo. Features are patch tokens of the photos (DINO 32 x 32, CLIP 16 x 16). The control is a typical gaze
layout: other soaps' fixations mapped onto this object's bounding box, with the same number of fixations.

| | DINO | CLIP |
|---|---|---|
| r, patches pooled uniformly over the object | 0.90 | 0.92 |
| r, pooled by this photo's gaze | 0.87 | 0.91 |
| r, pooled by the typical layout (median of 20 draws) | 0.85 | 0.91 |
| Luminance at fixations minus typical layout, SD (95% CI) | +0.26 (0.21 to 0.31) | +0.25 (0.20 to 0.30) |
| Readout at fixations minus typical layout, SD (95% CI) | +0.04 (-0.01 to +0.09) | +0.05 (+0.01 to +0.09) |

![gaze examples](../soap/figures/gaze_examples.png)

*Top: the two highest- and two lowest-rated photos with the fixations of 5 observers. Bottom: the DINO readout
per patch on one colour scale. In this map the signal covers the whole object.*

- **Gaze adds nothing to the readout.** Pooling by gaze is no better than by the typical layout (95% CI of the
  difference -0.01 to +0.04 for DINO), and the parts nobody looked at carry as much as the whole object.
- **Gaze follows brightness.** Fixations land on brighter parts in about 4 of 5 photos, whatever the rating, and
  hardly go where the readout is high (a fifth of the brightness effect; absent for DINO).
- So, by this map, the translucency information is spread over the object, and where people look does not change
  with translucency. The next section shows that this map does not locate what the embedding readout uses.

## Where the readout's evidence is, and whether gaze and ratings follow it

The patch map above applies a readout of pooled patch tokens to each patch. It is not a map of the CLIP embedding
readout (r = 0.92). Here that readout is tested directly on the photos the observers saw. A disc of 64 pixels
(1.6 degrees of visual angle) around each object cell is blurred (Gaussian, SD 0.8 degrees), and the drop in the
readout is recorded (occlusion map O; positive where blurring makes the photo read less translucent). The readout
is trained with the soap held out, on a 16 x 16 grid (one CLIP patch per cell). Fixations that started within
0.1 s of image onset are carried over from the fixation cross (median 34 pixels from the centre) and are dropped.
Predictions were written into the scripts before the run. A code test on placeholder maps had already printed
the real luminance and patch-map rows of the gaze analysis; the predictions were not changed after it.

| Object cells blurred in the order of | Readout change, mean over 10 steps | Minus random (95% CI) | Photos below random |
|---|---|---|---|
| Occlusion map O | -0.29 | -0.18 (-0.21 to -0.16) | 119 / 122 |
| Luminance | -0.19 | -0.08 (-0.11 to -0.06) | 89 / 122 |
| Patch map S (CLIP) | -0.12 | -0.01 (-0.03 to +0.01) | 65 / 122 |
| Random (2 orders) | -0.11 | | |

![occlusion examples](../soap/figures/occlusion_examples.png)

*Same photos as above. Middle: occlusion map of the CLIP readout on one scale (red: blurring here lowers the
readout). Bottom: the CLIP patch map, minus its mean, scaled per photo.*

- **The patch map does not show what the readout uses.** Blurring cells in its order lowers the readout no faster
  than random order (8% of the effect of the occlusion order), and the two maps are unrelated within the object
  (mean r = -0.03).
- **The evidence is concentrated.** The top 10% of cells hold 41% of |O| (patch map: 27%); in the examples they
  lie mostly along the top edges of the bars. |O| correlates +0.24 with luminance within the object.
- **To this readout, blur looks less translucent, not more** (predicted the opposite). Blurring the whole photo
  lowers the readout by 0.36 (in 82 of 122 photos).

Gaze against the maps (5 observers, 3,930 fixations on object cells). Left: map value at fixations minus the
value expected from the typical layout. Right: a model of which cell is fixated (conditional logit, fitted with
soaps held out), starting from the typical layout and luminance. The ceiling adds the other four observers'
fixations on the same photo.

| | At fixations minus typical, SD (95% CI) | Bits per fixation over typical layout + luminance (95% CI) |
|---|---|---|
| Luminance | +0.27 (+0.22 to +0.33) | (0.071 bits over the typical layout) |
| \|O\| | +0.11 (+0.06 to +0.15) | +0.000 (-0.002 to +0.003) |
| O | +0.01 (-0.03 to +0.05) | +0.002 (-0.002 to +0.005) |
| Patch map S, CLIP / DINO | +0.04 / +0.06 | +0.000 / +0.001 |
| All four maps | | +0.007 (-0.000 to +0.015) |
| Other four observers (ceiling) | | +0.080 (+0.049 to +0.111) |

![gaze gain](../soap/figures/gaze_readout_gain.png)

- **Observers look where the readout's evidence is, but only because it is bright.** With the typical layout and
  luminance in the model, no map adds information. All four maps together add 9% of what the other observers'
  gaze adds, and the CI touches 0.
- **Gaze is predictable beyond brightness.** The other observers' fixations add 0.08 bits per fixation, but
  whatever drives this is not in the readout maps.
- **Brightness pulls harder after the first two fixations** (+0.22 to +0.29 SD; predicted the opposite).

**Each observer's gaze and their own rating.** Within a photo, did an observer who looked at different parts give
a different rating? Each measure is taken relative to the photo mean and the observer mean (557 trials; 53 trials
with no fixation on object cells are left out). V is the readout of the photo blurred everywhere except within
64 pixels of this observer's fixations.

| Partial r with the observer's own rating (95% CI) | 5 observers | With P003 |
|---|---|---|
| V, readout of what this observer looked at | -0.04 (-0.13 to +0.07) | -0.01 |
| Luminance at fixations | +0.01 (-0.11 to +0.13) | +0.01 |
| O at fixations | +0.02 (-0.08 to +0.12) | +0.01 |
| Share of the object left sharp (a control, not a hypothesis) | -0.15 (-0.24 to -0.04) | -0.13 |

![trials](../soap/figures/gaze_readout_trials.png)

- **Where an observer looked does not predict how they rated the photo, relative to others.** With about 500
  trials, partial correlations beyond about 0.13 are ruled out.
- **The fixated parts carry the readout's information.** Keeping only them sharp (12% of the object, median)
  gives r = 0.86 with the mean rating, against 0.70 for the fully blurred photo and 0.92 for the sharp one.
  Whether unfixated parts of the same size would do as well was not tested.
- **Not planned:** observers rated a photo as less translucent when they spread their fixations over more of it
  than usual (p = 0.001 by permutation; also with P003). The measure was entered as a control, so this needs
  a new test before it counts. The direction of cause is unknown.

## Limits

- 61 soaps and 6 observers (5 for gaze). The within-soap result rests on about 30 pairs.
- The encoders are general-purpose and used as is, so this says nothing about what training for 3D added.
- The readout is trained on soap photos and applied to rendered blobs. It orders the rendered inputs by density,
  but whether observers see the generated far side as less translucent has not been measured.
- The steering test used one model, one seed and two control directions.
- The occlusion map uses one blur and one disc size, and blur is not the same as hiding a region from a person,
  who still sees it in the periphery. Each photo was rated once per observer, so an observer's deviation from the
  others includes rating noise of unknown size.
