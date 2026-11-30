# What CLIP uses to judge translucency (preliminary analyses)

Preliminary analyses from 2026-11-26/27: why the zero123-xl image encoder (OpenAI CLIP ViT-L/14) predicts the soap translucency ratings, and how this compares with people (ratings, lighting direction, gaze, edges).
The write-up is the Claude doc "CLIP は何を見て半透明を判断しているか" (https://claude.ai/artifact/MkmdtH2oVtW2Jx7TRVEXLq). A copy dated 20261127 is in the Google Drive folder 半透明感知覚研究.

Script comments are in Japanese. Each script's header states what it tests; some also state predictions written before the results.

## Running

From the repository root:

```
HF_HOME=data/hf .venv/Scripts/python.exe soap/clip_analysis/<script>.py
```

- Scripts read and write their intermediate files next to themselves (`Path(__file__).parent`).
- Figure scripts also save their PNG next to themselves. The copies in `figures/` were moved there by hand.
- The large intermediate files were not copied. To rerun an analysis that needs one, run its `*_extract.py` first:

  | File | Size | Made by | Run time |
  |---|---|---|---|
  | `interp_feats.npz` | 257 MB | `interp_extract.py` | ~5 min |
  | `edge_why_embeds.npz` | 40 MB | `edge_why_extract.py` | ~75 min |
  | `fill_embeds.npz` | 39 MB | `fill_extract.py` | ~75 min |
  | `backlight_imgs_white.npy` | 62 MB | `backlight.py` | ~1 min |

- Smaller results (`*.npz`, `*.npy`, `*.log`) are kept here so the figure scripts can run without recomputing. A local `.gitignore` keeps them out of git.

## Scripts

| Topic | Scripts | Figure |
|---|---|---|
| Spatial frequency (low-pass, high-pass, grayscale) | `freq_pilot.py`, `gray_pilot.py`, `periph_pilot.py`, `render_pilot.py` | `renders.png`: example Blender stimuli. It was made by hand, not by a script. |
| Inside CLIP: layers, heads, units | `interp_extract.py` → `interp_analyze.py`, `interp_check.py`, `interp_lowpass.py`, `interp_ablate.py`, `interp_text.py` (text side, zero-shot) | `interp_fig.py` → `interp_pilot.png` |
| Lighting direction (front / side / back light) | `backlight.py` → `backlight_nn.py`, `backlight_stats.py` | `backlight_fig.py` → `backlight.png` |
| Where the occlusion map falls | `where_O.py` (uses `data/soap_occlusion.npz` from `soap/occlusion_maps.py`) | — |
| Gaze breadth vs. agreement | `agree_pilot.py` | — |
| Edge-blurred example images for the human experiment | `edge_blur_demo.py` | `edge_blur_overview.png`, `edge_blur_closeup.png` |
| Why the blur-occlusion map concentrates on the outline | `edge_props.py`, `edge_why_extract.py` → `edge_why_analyze.py` | `edge_why_fig.py` → `edge_why.png` |
| Region manipulations: sensitivity vs. ranking | `region_test.py` | `region_fig.py` → `region_test.png` |
| Mean-colour fill occlusion, rank maps, gaze | `fill_extract.py` → `fill_analyze.py`, `fill_diag.py` | `fill_fig.py` → `fill_maps.png` |
| Composite renders: which part of the σt 16 − σt 512 difference moves the readout | `decomp_pilot.py` (reads `D:/kohinata/Blender/decompose_test/pilot_stimuli`) | — |
| Gloss rescaled at fixed σt (Glossy pass × 0 to 4): does the translucency readout follow gloss | `gloss_pilot.py` (reads `D:/kohinata/Blender/stimuli_final` and `decompose_test/gloss_ref`) | `gloss_pilot_examples.png` (written by the same script) |
| Motoyoshi (2010) experiment 2 on the renders: shading contrast scaled per band, highlights kept or removed | `shading_band_pilot.py` (same inputs as `gloss_pilot.py`) | `shading_band_examples.png` (written by the same script) |

## Not included

- Test runs of `soap/occlusion_maps.py` and `soap/gaze_readout.py` (3 photos or fake data). The real versions and their figures are already in `soap/` and `soap/figures/`.
- Text of the papers read for the literature checks, and the download helpers.
