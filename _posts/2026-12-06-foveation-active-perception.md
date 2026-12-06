---
layout: post
title: "Why uniform pixel grids don't scale: The logic behind Foveation and Active Perception"
date: 2026-12-06 12:00:00+0530
description: Why a ViT's compute explodes with image size, why sampling detail only where you look grows logarithmically instead of quadratically, and how a two-glance foveated classifier learns where to look with supervision, REINFORCE and expected information gain, with runnable code.
tags: foveation active-perception vision-transformers log-polar reinforce
categories: machine-learning
related_posts: false
toc:
  sidebar: left
---

<style>
  /* This post only: fill the whole window, and keep everything inside it so nothing slides sideways. */
  @media (min-width: 576px) {
    .container[role="main"], .navbar .container, footer .container { max-width: calc(100vw - 32px); }
    .container[role="main"] > .row > .col-sm-3 { flex: 0 0 16%; max-width: 16%; }
    .container[role="main"] > .row > .col-sm-9 { flex: 0 0 84%; max-width: 84%; }
  }
  .post-content img { max-width: 100% !important; height: auto; }
  /* display equations: the widest ones are split onto several lines; any leftover shrinks inside its own box */
  mjx-container[display="true"] { display: block; max-width: 100%; overflow-x: auto; overflow-y: hidden; }
  /* code and output lines wrap inside the column */
  article pre, article pre code { white-space: pre-wrap !important; overflow-wrap: anywhere; word-break: normal; overflow-x: hidden !important; }
  article p code, article li code, article td code { overflow-wrap: anywhere; }
  /* tables fit the column and wrap their text */
  .post-content table { width: 100%; table-layout: fixed; }
  .post-content th, .post-content td { overflow-wrap: anywhere; word-break: normal; }
  @media (max-width: 575px) {
    .post-content mjx-container[display] { font-size: 90% !important; }
    .post-content table { font-size: 82%; }
    .post-content table td, .post-content table th { padding: .4rem .3rem; }
  }
</style>

A Vision Transformer treats every part of an image as equally important. It cuts the image into patches, turns each patch into a token, and lets every token attend to every other one. A patch of clear sky costs exactly as much as a patch containing a small road sign, and because attention compares all pairs of tokens, the bill grows with the square of the token count. Doubling an image's height and width multiplies the attention cost by sixteen, while the amount of detail that actually matters for the task usually grows far more slowly.

Human vision handles the same problem differently. The eye sees sharply only in a small central region, the fovea, and moves several times a second to point that region at whatever matters. This post follows that idea from the geometry of the retina to a working model. It derives the log-polar sampling pattern behind foveated vision, turns it into a variable-size patch scheme that a transformer can use, and then builds a small classifier that first takes a coarse glance at an image and then reads a sharp crop of the region it selected. On a synthetic needle-in-a-canvas task, this two-glance model uses 32 tokens and matches a 256-token uniform ViT (81.2% versus 80.6% accuracy) at 7.8% of its compute. The final part asks how such a model can learn where to look without location labels, using REINFORCE, and what an ideal gaze policy looks like in terms of information gain.

The post assumes familiarity with CNNs, ViT patch embeddings and self-attention, cross-entropy and basic probability; log-polar maps, policy gradients and information gain are introduced from scratch. Each idea is presented intuitively first, then geometrically and mathematically, and then in code. All 13 code cells run on a laptop CPU in about 5.5 minutes without downloads, and were tested with Python 3.11.9, torch 2.13.0, numpy 2.3.3, scipy 1.16.2, scikit-learn 1.6.1 and matplotlib 3.10.8.

## Why bigger images cost so much more

A ViT divides an image into a grid of $$p \times p$$ patches and maps each one to a token. A patch of empty sky and a patch holding a 10-pixel stop sign receive the same embedding, the same attention and the same MLP. At 224×224 this uniform treatment is affordable. As images grow it stops being affordable, because the compute grows much faster than the information the image contains.

The cost can be counted directly. An $$H \times W$$ image with patch size $$p$$ produces

$$N = \frac{H}{p}\cdot\frac{W}{p}$$

tokens. Each transformer layer of width $$d$$ performs two kinds of work:

- Linear work (the Q, K, V and output projections, plus the MLP) processes each token independently, so it costs a constant multiple of $$N d^2$$ multiply-adds: $$4Nd^2$$ for the projections and $$2rNd^2$$ for an MLP with expansion ratio $$r$$.
- Attention compares every token with every other token: the score matrix $$QK^\top$$ and the weighted sum $$AV$$ each take $$N^2 d$$ multiply-adds.

Doubling $$H$$ and $$W$$ multiplies $$N$$ by 4, so the linear work grows 4× while attention grows $$4^2 = 16$$×. The two terms are equal when $$4N^2d = 2(4+2r)Nd^2$$, which for $$r = 4$$ gives $$N = 6d$$. For ViT-B ($$d = 768$$) the crossover is 4,608 tokens, an image of roughly 1,090×1,090 pixels. Below that size, the linear layers dominate. Above it, attention does.

Cell 1 pins package versions and fixes the random seeds. Cell 2 turns this accounting into a calculator for ViT-B/16 (12 layers, $$d = 768$$, $$r = 4$$), counting each multiply-add as 2 FLOPs. The main results are in the last column of its table, attention's share of the total, and in the two comparison lines at the bottom.

```python
%pip install -q "torch==2.13.0" "numpy==2.3.3" "scipy==1.16.2" "scikit-learn==1.6.1" "matplotlib==3.10.8"
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import map_coordinates, zoom
from sklearn.datasets import load_digits

SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_printoptions(precision=4, sci_mode=False)
print(f"torch {torch.__version__} | numpy {np.__version__} | everything runs on CPU")
```
```text
torch 2.13.0+cpu | numpy 2.3.3 | everything runs on CPU
```

```python
def vit_cost(n_tokens: int, dim: int = 768, depth: int = 12, mlp_ratio: int = 4,
             patch_px: int = 16 * 16 * 3) -> dict[str, float]:
    """Forward FLOPs (2 x multiply-adds) of a ViT encoder, split into attention scores vs everything else."""
    attn = depth * 2 * (2 * n_tokens**2 * dim)                  # QK^T and A.V: N^2 d MACs each
    linear = depth * 2 * ((4 + 2 * mlp_ratio) * n_tokens * dim**2)  # QKV + out proj (4Nd^2) + MLP (2rNd^2)
    linear += 2 * n_tokens * patch_px * dim                     # patch embedding
    return {"attn": attn, "linear": linear, "total": attn + linear}

PATCH = 16  # ViT-B/16
print(f"{'image':>11} | {'tokens':>6} | {'attention GFLOPs':>16} | {'total GFLOPs':>12} | attention share")
for h, w in [(224, 224), (384, 384), (1024, 1024), (2048, 2048), (2160, 3840)]:
    n = (h // PATCH) * (w // PATCH)
    c = vit_cost(n)
    print(f"{w:>5}x{h:<5} | {n:>6,} | {c['attn']/1e9:>16,.1f} | {c['total']/1e9:>12,.1f} | {c['attn']/c['total']:>15.0%}")

big, small = vit_cost(4096), vit_cost(576)
print(f"\n1024x1024 vs 384x384: tokens {4096/576:.2f}x -> attention {big['attn']/small['attn']:.1f}x, "
      f"whole model {big['total']/small['total']:.1f}x")
uni = vit_cost(1024)
for name, c in [("72 tokens, one joint pass", vit_cost(72)),
                ("36 + 36 tokens, two passes", {k: 2 * v for k, v in vit_cost(36).items()})]:
    print(f"{name:<27} vs 1,024 tokens: attention {c['attn']/uni['attn']:.2%} | "
          f"whole model {c['total']/uni['total']:.2%} ({uni['total']/c['total']:.0f}x cheaper)")
```
```text
      image | tokens | attention GFLOPs | total GFLOPs | attention share
  224x224   |    196 |              1.4 |         34.9 |              4%
  384x384   |    576 |             12.2 |        110.8 |             11%
 1024x1024  |  4,096 |            618.5 |      1,319.1 |             47%
 2048x2048  | 16,384 |          9,895.6 |     12,698.1 |             78%
 3840x2160  | 32,400 |         38,698.4 |     44,240.3 |             87%

1024x1024 vs 384x384: tokens 7.11x -> attention 50.6x, whole model 11.9x
72 tokens, one joint pass   vs 1,024 tokens: attention 0.49% | whole model 5.85% (17x cheaper)
36 + 36 tokens, two passes  vs 1,024 tokens: attention 0.25% | whole model 5.80% (17x cheaper)
```

At 224×224, attention accounts for 4% of the compute. At 1024×1024 its share is 47%, and for a 4K frame (32,400 tokens) it is 87% of roughly 44 TFLOPs. Moving from 384×384 to 1024×1024 multiplies the token count by 7.11 and the attention cost by $$7.11^2 = 50.6$$. (A figure of 64× is sometimes quoted for this comparison; the token counts do not support it.) The whole model grows by 11.9×, because the linear part scales only with $$N$$.

The last two lines matter for everything that follows. Suppose a foveated model uses 72 tokens where a uniform model uses 1,024. Its attention cost falls to 0.49% of the uniform model's, or 0.25% if the 72 tokens are processed as two separate passes of 36. These are the figures that tend to be quoted, and on their own they overstate the saving, because at 1,024 tokens attention is only part of the cost. Across the whole model the foveated version costs 5.8%, about 17× less, where the attention ratio alone would suggest roughly 200×. A 17× saving is still substantial, and it widens as resolution grows. For that reason, every attention-only figure in this post is reported alongside its whole-model counterpart.

## How the eye solves the same problem

The human visual system does not pay this price. The fovea, a small pit at the centre of the retina, packs photoreceptors densely but covers only a few degrees of the visual field. Outside it, resolution drops steeply, and the visual cortex mirrors this: far more cortical area is devoted to each degree near the centre of gaze than to each degree in the periphery. To see detail elsewhere, the eye moves in a rapid jump called a saccade, several times a second. The impression of a sharp, wide scene is assembled from a sequence of small, sharp samples.

This strategy works because natural images are highly redundant. Their power spectrum falls off roughly as $$1/f^2$$ with spatial frequency $$f$$ ([Field, 1987](https://doi.org/10.1364/JOSAA.4.002379)), so most of the signal energy lies in smooth, low-frequency structure that a coarse sample captures well. The fine detail a task depends on, such as a digit, a sign or a cell in a spreadsheet, is concentrated in small regions. A uniform grid spends most of its tokens on everything else.

Biology therefore suggests two separate ingredients, and the rest of the post builds each in turn:

1. A sampling geometry that places high resolution near the point of gaze and coarse resolution in the periphery. The sections on log-polar sampling and variable-size patches construct it twice, first as a continuous warp and then as tokens.
2. A gaze policy that decides where the high-resolution region goes. The model-building section trains one with supervision; the final section trains one from reward alone and examines what an ideal policy would look like.

## What foveation is

Foveation is a way of sensing or processing an image in which resolution is not uniform. Resolution is highest at one chosen point, the point of fixation or gaze, and decreases with distance from it. That point can be moved. The term comes from the fovea, but the idea is used well beyond biology: foveated rendering in virtual reality and foveated models in machine learning share the same two properties.

**Intuition.** A foveated observer resembles a reader holding a magnifying glass over a blurred page. One small region is sharp, and the rest of the page is only clear enough to suggest where the interesting regions might be. The amount of detail captured at any moment stays small and fixed. What makes the system effective is the choice of where to put it.

![A paragraph of text blurred in proportion to distance from an orange gaze ring; as the ring jumps between four words, the sharp, readable region moves with it]({{ '/assets/blog/foveation-active-perception/foveated-view.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 1. A simulated foveated view of a paragraph of text. The orange ring marks the point of gaze. Text near the ring is sharp, and it becomes more blurred the further it is from the ring, following the linear law described below. As the gaze jumps from word to word, the sharp region moves with it, so the whole page can be read one small region at a time.*

**Two ingredients, formally.** Let $$I$$ be an image and $$g$$ a gaze point. A foveated observation is $$O_g = \Phi_g(I)$$, where the sampling operator $$\Phi_g$$ reads $$I$$ with a spacing $$s(r)$$ that depends on the distance $$r = \lVert x - g \rVert$$ of each location $$x$$ from the gaze and grows with $$r$$. Over time, a gaze policy $$\pi$$ chooses each new fixation from what has been observed so far:

$$g_{t+1} \sim \pi\big(g \mid O_{g_1}, \dots, O_{g_t}\big).$$

The pair $$(s, \pi)$$ defines the system: $$s$$ is the sampling geometry and $$\pi$$ is the gaze policy. The sections that follow build each of them, and the loop they form is the same whether the sampler is a retina, a log-polar grid or a crop fed to a transformer.

![The active perception loop: from image I, a foveated sample O_t is taken at gaze g_t, the belief over the answer Y is updated, and the system either answers or lets the gaze policy pick the next fixation, which loops back as a saccade]({{ '/assets/blog/foveation-active-perception/active-perception-loop.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 2. The loop every foveated system runs. The system takes a sample that is sharp only around the current gaze, updates its belief about the answer, and either stops or decides where to look next. The two dashed boxes show which parts of this post implement each step.*

**How fast should resolution fall?** In human vision, the smallest resolvable detail, the minimum angle of resolution (MAR), grows roughly linearly with eccentricity $$E$$, the angular distance from the point of gaze:

$$\mathrm{MAR}(E) \approx \mathrm{MAR}_0\left(1 + \frac{E}{E_2}\right),$$

where $$\mathrm{MAR}_0$$ is the value at the centre of the fovea and $$E_2$$ is the eccentricity at which it has doubled. Its value depends strongly on the task, ranging from a fraction of a degree to a few degrees ([Strasburger et al., 2011](https://doi.org/10.1167/11.5.13)). The visual cortex follows the same form: [Horton and Hoyt (1991)](https://doi.org/10.1001/archopht.1991.01080060080030) estimated the linear magnification of human primary visual cortex as $$M(E) = 17.3/(E + 0.75)$$ millimetres of cortex per degree.

This linear law has a direct geometric consequence. Suppose the sample spacing in an image grows in the same way, $$s(r) = k\,(r + r_0)$$, where $$r_0$$ plays the role of $$E_2$$ and $$k$$ sets the overall resolution. If rings of samples are placed outward from the centre, each one local spacing beyond the previous one, the ring index $$n$$ satisfies $$dr/dn = k\,(r + r_0)$$, which integrates to

$$n(r) = \frac{1}{k}\,\ln\frac{r + r_0}{r_{\min} + r_0}.$$

The ring index is a logarithm of $$r + r_0$$, so the rings are equally spaced in $$u = \ln(r + r_0)$$, which is exactly the log-polar coordinate used in the next section. The number of samples that fit on a ring, its circumference divided by the spacing, is $$2\pi r / \big(k\,(r + r_0)\big)$$, which approaches the constant $$2\pi/k$$ far from the centre; this is why a log-polar grid places the same number of samples on every ring. Integrating Horton and Hoyt's magnification gives the same logarithm, $$\int M\,dE = 17.3\,\ln(E + 0.75) + \text{const}$$, the one-dimensional counterpart of Schwartz's complex-log map discussed below. Linearly growing spacing, logarithmic coordinates and the cortical map are three descriptions of the same law.

**Why foveation scales.** The number of samples needed to cover a disc of radius $$R$$ is the integral of the sample density $$1/s(r)^2$$ over its area:

$$\begin{aligned} N_{\text{fov}}(R) &= \int_0^{R} \frac{2\pi r\,dr}{k^2\,(r + r_0)^2} \\ &= \frac{2\pi}{k^2}\left[\ln\!\left(1 + \frac{R}{r_0}\right) - \frac{R}{R + r_0}\right]. \end{aligned}$$

A uniform grid with the foveal spacing $$k\,r_0$$ everywhere needs $$N_{\text{uni}}(R) = \pi R^2/(k\,r_0)^2$$ samples. The uniform count grows with the square of the image size, while the foveated count grows with its logarithm: doubling $$R$$ multiplies $$N_{\text{uni}}$$ by 4 but adds only about $$(2\pi/k^2)\ln 2$$ samples to $$N_{\text{fov}}$$. With a foveal spacing of one pixel ($$k = 0.1$$, $$r_0 = 10$$ px) and $$R = 1{,}000$$ px, the foveated sampler needs 2,278 samples against about 3.1 million for the uniform grid, roughly 1,400 times fewer. Doubling $$R$$ to 2,000 px raises the foveated count to 2,707, an increase of 19%, while the uniform count quadruples to 12.6 million. Because attention cost grows with the square of the token count, the corresponding gap in attention cost is wider still.

![Left: a log-polar sampling grid drawn for an image of radius R, which looks almost unchanged as R grows from 250 to 2,000 px. Right: on a log scale, the uniform sample count rises from about 196,000 to 12.6 million while the foveated count rises only from about 1,400 to 2,700]({{ '/assets/blog/foveation-active-perception/foveated-scaling.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 3. How the number of samples grows with image size. Left: the foveated sampling grid. As the image gets larger, new rings are added near the centre, but the pattern looks almost the same. Right: the number of samples needed as the image radius grows from 250 to 2,000 pixels, on a logarithmic scale. A uniform grid at the same central sharpness (grey) grows from about 200 thousand to 12.6 million samples, while the foveated grid (orange) only grows from about 1,400 to 2,700.*

Two caveats keep this comparison honest. A foveated sampler sees fine detail only near the gaze, so the saving holds only when a few well-chosen fixations are enough for the task, which places the burden on the gaze policy. And the comparison concerns sampling patterns, not trained models; the needle-in-a-canvas benchmark later in the post tests whether the saving survives training.

## Sampling like a retina: log-polar coordinates

**Intuition.** Consider sampling an image on a dartboard centred on the point of gaze rather than on a square grid. Rings are drawn around the fixation point, each a fixed *percentage* larger than the one inside it (about 6% in the code below), and every ring carries the same number of samples, evenly spaced in angle. Near the centre the rings are tightly packed and the samples sit close together; far out, both rings and samples are widely spaced. Resolution falls with distance from the gaze, as it does on the retina.

**Geometry.** Now unroll the dartboard, putting "which ring" on the horizontal axis and "which angle" on the vertical axis. Each ring becomes a vertical column, each spoke a horizontal row, and the disc becomes a rectangle that an ordinary CNN can process or a ViT can patchify. Two transformations become simple in this rectangle. When an object grows about the fixation point, every part of it moves outward by the same percentage, which is the same number of rings, so the object slides sideways without changing shape. When it rotates about the fixation point, every part moves through the same angle, so it slides vertically.

**Math.** Place the fixation at $$(x_0, y_0)$$ and use polar coordinates around it:

$$\begin{aligned} r &= \sqrt{(x - x_0)^2 + (y - y_0)^2}, \\ \theta &= \operatorname{atan2}(y - y_0,\ x - x_0). \end{aligned}$$

The log-polar coordinates are

$$u = \ln(r + r_0), \qquad v = \theta,$$

where $$r_0 \ge 0$$ is the offset introduced in the previous section, the image-space counterpart of $$E_2$$. Rings a fixed percentage apart are exactly rings equally spaced in $$u$$, because equal steps in $$\ln r$$ correspond to equal ratios in $$r$$.

How many samples land on each unit of image area? Sampling uniformly in $$(u, v)$$ means that the sample density in the image equals the area-scaling factor between $$du\,dv$$ and $$dx\,dy$$. Two facts give it: in polar coordinates $$dx\,dy = r\,dr\,d\theta$$, and differentiating $$u = \ln(r + r_0)$$ gives $$du = dr/(r + r_0)$$. Substituting,

$$du\,dv = \frac{dr\,d\theta}{r + r_0} = \frac{1}{r(r + r_0)}\,dx\,dy.$$

The density of samples per pixel is therefore $$1/(r(r + r_0))$$. Far from the centre ($$r \gg r_0$$) it falls as $$1/r^2$$: at twice the distance, a pixel receives a quarter as many samples. At the centre the density diverges, because every ray passes through the origin. Practical systems avoid this singularity in one of two ways. They either start the rings at an inner radius $$r_{\min} > 0$$, as the code below does, or cover the centre with an ordinary Cartesian patch and use log-polar sampling only in the periphery.

The brain appears to use a closely related map. [Schwartz (1977)](https://doi.org/10.1007/BF01885636) modelled the projection from the visual field to primary visual cortex with a complex logarithm. Writing a point in one half of the visual field as a complex number $$z = x + iy$$, the form of the model in common use places it in cortex at

$$w = \ln(z + a), \qquad a > 0,$$

with a local magnification (the length of cortex per unit length of visual field) of $$\lvert dw/dz \rvert = 1/\lvert z + a \rvert$$. The constant $$a$$ plays the role of $$r_0$$: it removes the singularity at the centre of gaze and keeps the magnification finite there, while far from the centre the map behaves like $$\ln z = \ln r + i\theta$$, which is exactly $$(u, v)$$.

**The shift property.** Set $$r_0 = 0$$. Zooming the image by a factor $$c$$ about the fixation point moves a point at radius $$r$$ to $$cr$$, so its $$u$$ coordinate becomes $$\ln(cr) = \ln r + \ln c$$: a shift by $$\ln c$$, identical for every point. Rotating the image by $$\phi$$ about the fixation turns $$v = \theta$$ into $$\theta + \phi$$, a shift by $$\phi$$. In symbols,

$$\begin{aligned} (r, \theta) &\mapsto (cr,\ \theta + \phi) \\ \Longrightarrow\quad (u, v) &\mapsto (u + \ln c,\ v + \phi). \end{aligned}$$

This matters because convolution is shift-equivariant by construction. A network that operates in log-polar space therefore gains some robustness to zoom and rotation about the fixation without any extra machinery. [Polar Transformer Networks](https://arxiv.org/abs/1709.01889) (Esteves et al., 2017) build a classifier on exactly this idea.

The property has four limits that are easy to overlook:

- It holds only about the fixation point. Zooming about any other point is not a shift in $$(u, v)$$.
- Translation breaks it. Moving an object changes $$r$$ and $$\theta$$ by different amounts at different points, so its log-polar image distorts rather than slides.
- $$v$$ is cyclic. Angle wraps around at $$2\pi$$, so a convolution in log-polar space needs circular padding along $$v$$ to respect rotations.
- The $$u$$-band is finite. The rings run from $$r_{\min}$$ to $$r_{\max}$$, so a 2× zoom pushes content out past $$r_{\max}$$ and pulls new content in from below $$r_{\min}$$; the shift is only approximately rigid. With $$r_0 > 0$$ the shift is approximate for a second reason as well, since $$\ln(cr + r_0) \ne \ln(r + r_0) + \ln c$$ near the centre.

![Log-polar sampling grid around a fixation crosshair, with an F that zooms 2x, rotates 90 degrees and then translates 12 px: in (u, v) the zoom and rotation are rigid slides by ln 2 and pi/2, while the translation distorts the F]({{ '/assets/blog/foveation-active-perception/logpolar-warp.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 4. Left: an image with the log-polar sampling grid drawn around the crosshair, which marks the point of gaze. Right: the same image unrolled into log-polar coordinates. When the letter F is zoomed or rotated around the crosshair, its unrolled copy simply slides, sideways for the zoom and upward for the rotation. When the F is moved sideways instead, the unrolled copy bends out of shape and turns red.*

Cell 3 tests the shift property numerically. It builds a log-polar grid with $$r_0 = 0$$, $$r_{\min} = 2$$ and $$r_{\max} = 64$$ px, 64 rings by 64 angles. In the code, `U` and `V` are $$u$$ and $$v$$, and `to_logpolar` samples the image at $$x = x_0 + e^u\cos v$$, $$y = y_0 + e^u \sin v$$ with bilinear interpolation. The test image is a cluster of randomly placed Gaussian blobs around the fixation, so it has no symmetry that could produce a spurious match. The cell renders four versions of it (original, zoomed 2×, rotated 90°, shifted 12 px), maps each to $$(u, v)$$, and uses cross-correlation to find the shift that best aligns each version with the original. The correlation wraps around in $$v$$, because angle is cyclic, and is zero-padded in $$u$$, because the band of radii is finite. If the theory holds, the zoom should appear at $$\Delta u = \ln 2$$, the rotation at $$\Delta v = \pi/2$$, and both should match almost perfectly.

```python
R_MIN, R_MAX, N_U, N_V, SIZE = 2.0, 64.0, 64, 64, 129   # r0 = 0 with an inner radius r_min avoids the singularity
u = np.linspace(np.log(R_MIN), np.log(R_MAX), N_U)
v = np.linspace(0, 2 * np.pi, N_V, endpoint=False)
U, V = np.meshgrid(u, v, indexing="ij")
C0 = SIZE // 2                                            # fixation at the image centre
BLOBS = np.random.default_rng(1).uniform([4, 0, 1.2, 0.4], [22, 2 * np.pi, 3.0, 1.0], size=(14, 4))

def scene(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Analytic test image: 14 Gaussian blobs (radius, angle, width, brightness) around the fixation."""
    return sum(a * np.exp(-((x - r * np.cos(t))**2 + (y - r * np.sin(t))**2) / (2 * s * s)) for r, t, s, a in BLOBS)

def render(f) -> np.ndarray:
    yy, xx = (np.mgrid[:SIZE, :SIZE] - C0).astype(float)
    return f(xx, yy)

def to_logpolar(img: np.ndarray) -> np.ndarray:
    """Bilinearly sample the image on the (u, v) grid: x = x0 + e^u cos v, y = y0 + e^u sin v."""
    return map_coordinates(img, [C0 + np.exp(U) * np.sin(V), C0 + np.exp(U) * np.cos(V)], order=1)

def shift_peak(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Cross-correlate two (u, v) maps: circular in v (angle wraps), zero-padded in u (finite radius band)."""
    fa, fb = (np.fft.fft2(np.pad(z, ((0, N_U), (0, 0)))) for z in (a, b))
    corr = np.fft.ifft2(fb * np.conj(fa)).real
    iu, iv = np.unravel_index(corr.argmax(), corr.shape)
    du = (iu if iu < N_U else iu - 2 * N_U) * (u[1] - u[0])
    return du, iv * (v[1] - v[0]), corr.max() / np.sqrt((a**2).sum() * (b**2).sum())

views = {"original": scene, "zoom 2x": lambda x, y: scene(x / 2, y / 2),
         "rotate 90 deg": lambda x, y: scene(y, -x), "translate 12 px": lambda x, y: scene(x - 12, y)}
imgs = {k: render(f) for k, f in views.items()}
lps = {k: to_logpolar(im) for k, im in imgs.items()}
print(f"bin size du = {u[1]-u[0]:.3f}, dv = {v[1]-v[0]:.3f} | expected: zoom du = ln 2 = {np.log(2):.3f}, "
      f"rotation dv = pi/2 = {np.pi/2:.3f}")
for k in list(views)[1:]:
    du, dv, peak = shift_peak(lps["original"], lps[k])
    print(f"{k:<16} -> du = {du:+.3f}, dv = {dv:.3f}, normalised peak = {peak:.2f}")
```
```text
bin size du = 0.055, dv = 0.098 | expected: zoom du = ln 2 = 0.693, rotation dv = pi/2 = 1.571
zoom 2x          -> du = +0.715, dv = 0.000, normalised peak = 0.99
rotate 90 deg    -> du = +0.000, dv = 1.571, normalised peak = 1.00
translate 12 px  -> du = -0.055, dv = 4.222, normalised peak = 0.70
```

The 2× zoom appears at $$\Delta u = 0.715$$. The prediction is $$\ln 2 = 0.693$$, and the grid resolves shifts only in steps of 0.055, so the match is within half a bin. The 90° rotation appears at exactly $$\Delta v = 1.571 = \pi/2$$, which is 16 of the 64 angle bins. Both normalised peaks are essentially perfect: 1.00 for the rotation and 0.99 for the zoom. The zoom's small shortfall is consistent with the finite-band limit above, since some blobs are pushed out past $$r_{\max}$$.

Translation behaves differently. Its best match is only 0.70, at a meaningless offset ($$\Delta v = 4.222$$), because shifting the scene by 12 px distorts its log-polar image instead of sliding it. Log-polar sampling therefore makes zoom and rotation easy, but only about the current point of gaze, and it says nothing about where that point should be. Choosing it is the job of the gaze policy, introduced later.

Cell 4 measures the other half of the claim, the sampling density. It counts the grid samples that fall in each ring-shaped band of the image, divides by the band's area, and fits a line on log-log axes. The theory predicts a slope of $$-2$$.

```python
ring_r = np.exp(u)                                         # every ring of the grid holds N_V samples
edges = np.exp(np.r_[u[::8] - (u[1] - u[0]) / 2, u[-1] + (u[1] - u[0]) / 2])
counts = np.histogram(np.repeat(ring_r, N_V), bins=edges)[0]
density = counts / (np.pi * np.diff(edges**2))             # samples per px^2 in each annulus
r_mid = np.sqrt(edges[:-1] * edges[1:])
slope = np.polyfit(np.log(r_mid), np.log(density), 1)[0]
print(f"density slope on log-log axes = {slope:.2f} (theory -2) | samples per px^2: "
      f"{density[0]:.2f} at r = {r_mid[0]:.1f} px vs {density[-1]:.3f} at r = {r_mid[-1]:.0f} px "
      f"({density[0]/density[-1]:.0f}x)")

fig, ax = plt.subplots(2, 5, figsize=(17, 6.8))
for j, k in enumerate(views):
    ax[0, j].imshow(imgs[k], cmap="magma"); ax[0, j].plot(C0, C0, "c+", ms=12); ax[0, j].set_title(k)
    ax[1, j].imshow(lps[k].T, cmap="magma", origin="lower", aspect="auto", extent=[u[0], u[-1], 0, 2 * np.pi])
    ax[1, j].set_xlabel("u = ln r"); ax[1, j].set_ylabel("v = angle (rad)")
ax[0, 4].imshow(imgs["original"], cmap="gray")
ax[0, 4].scatter(C0 + np.exp(U[::2, ::2]) * np.cos(V[::2, ::2]), C0 + np.exp(U[::2, ::2]) * np.sin(V[::2, ::2]), s=1, c="c")
ax[0, 4].set_title("log-polar sample points")
ax[1, 4].loglog(r_mid, density, "o", label="measured")
ax[1, 4].loglog(r_mid, density[0] * (r_mid / r_mid[0]) ** -2, "--", label="1/r^2")
ax[1, 4].set_xlabel("distance from fixation r (px)"); ax[1, 4].set_ylabel("samples per px^2"); ax[1, 4].legend()
plt.tight_layout(); plt.show()
```
```text
density slope on log-log axes = -2.00 (theory -2) | samples per px^2: 30.50 at r = 2.4 px vs 0.064 at r = 53 px (474x)
```
![Output of cell 4]({{ '/assets/blog/foveation-active-perception/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 5. Top row: the test scene in its four versions, with the point of gaze marked by a cross; the rightmost panel shows where the log-polar grid actually samples the image. Bottom row: each version unrolled into log-polar coordinates. The zoomed and rotated versions are shifted copies of the original, while the translated version looks different. The bottom-right plot shows the number of samples per pixel dropping by a factor of four each time the distance from the gaze doubles.*

The fitted slope is $$-2.00$$. Near the fixation ($$r = 2.4$$ px) the grid places 30.5 samples on every pixel, heavily oversampling the image, while at $$r = 53$$ px it places 0.064, about one sample per 16 pixels. The same 4,096 samples thus produce a 474× difference in sampling density. Spread uniformly, they would give the 128×128 image about 0.25 samples per pixel everywhere.

Among the $$(u, v)$$ maps in the bottom row of the figure, the zoomed map is the original slid to the right, and the rotated map is the original slid up by a quarter of its height and wrapped around. The translated map bears little resemblance to the original.

## From smooth warps to variable-size patches

Why not simply warp ViT inputs into log-polar space? There are three obstacles. The warp bends straight lines into curves, so edges, text and grid structure lose their familiar appearance. Square patches in $$(u, v)$$ correspond to curved wedges of varying size in the image, so patch statistics change with distance from the fixation. And pretrained ViT weights have never seen warped images, which removes much of the reason to use a pretrained ViT in the first place.

The practical alternative is **discrete foveation**: keep ordinary square patches but vary their size. Small patches are used near the fixation and large ones in the periphery. Every patch is resized to the same pixel count before the linear embedding, so each becomes one token, and each token carries its true 2D position and size. A quadtree makes the construction straightforward: starting from the whole image as a single tile, any tile larger than the patch size allowed at its distance from the fixation is split into four. Sampling density still falls with distance, in steps rather than smoothly, and every token still covers an ordinary, unwarped region of the image. [Ronen et al. (2023)](https://arxiv.org/abs/2304.00287) use a quadtree of this kind to tokenize ViT inputs at mixed resolution, and [FoveaTer](https://arxiv.org/abs/2105.14173) (Jonnalagadda et al., 2021) pools ViT features in a foveated pattern.

Testing whether this pays off requires a task in which the relevant detail is small and the rest is clutter. The **needle-in-a-canvas** benchmark used here follows the style of cluttered MNIST: a 128×128 canvas, one 16×16 handwritten digit at a random position, and eight 6×6 fragments of other digits scattered around as distractors. The label is the digit's class. Digits come from scikit-learn's bundled 8×8 digits dataset, upscaled to 16 px, so nothing has to be downloaded, and the test digits are disjoint from the training digits.

Three models are compared on this canvas:

- **Model A** (uniform, low resolution) shrinks the canvas 8× to 16×16 and uses 2×2 patches: 64 tokens. The digit becomes 2 px wide.
- **Model B** (uniform, full resolution) patchifies the 128×128 canvas with 8×8 patches: 256 tokens. The digit stays 16 px wide.
- **Model C** (glance and fovea) first takes a coarse glance, shrinking the canvas 4× to 32×32 and using 8×8 patches, for 16 tokens. From those tokens it predicts where the digit is, then crops a 32×32 window of the *original* canvas at that location and patchifies it with 8×8 patches, for 16 more tokens. It classifies from the crop.

A note on scale: the natural version of this benchmark uses a 512×512 canvas with 64, 1,024 and 72 tokens. A 1,024-token baseline took about 1.8 s per training step on a laptop CPU, far too slow to train in a few minutes, so the trained models here use a 128×128 canvas and the 1,024-token figures appear only in the calculator above. That the uniform model was the one too expensive to train is itself a small illustration of the argument.

Cell 5 builds the canvases, the three input views and the fovea crop, and prints each model's budget. The last column, the size of the digit in what each model actually sees, is the one to watch.

```python
CANVAS, TARGET, FRAG, N_FRAG, FOVEA = 128, 16, 6, 8, 32
digits = load_digits()                                     # 1,797 8x8 digits bundled with scikit-learn
glyphs = np.stack([zoom(d / 16, TARGET / 8, order=1) for d in digits.images]).clip(0, 1).astype(np.float32)
perm = np.random.default_rng(SEED).permutation(len(glyphs))
train_pool, test_pool = perm[:1300], perm[1300:]           # test digits never appear in training

def make_batch(n: int, pool: np.ndarray, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
    """Canvases with one target digit plus clutter: 6x6 fragments of other digits (cluttered-MNIST style)."""
    x, y, ctr = np.zeros((n, 1, CANVAS, CANVAS), np.float32), np.zeros(n, np.int64), np.zeros((n, 2), np.float32)
    for i in range(n):
        for _ in range(N_FRAG):
            src, (sy, sx), (py, px) = glyphs[rng.choice(train_pool)], rng.integers(0, TARGET - FRAG, 2), rng.integers(0, CANVAS - FRAG, 2)
            np.maximum(x[i, 0, py:py + FRAG, px:px + FRAG], src[sy:sy + FRAG, sx:sx + FRAG], out=x[i, 0, py:py + FRAG, px:px + FRAG])
        k, (py, px) = rng.choice(pool), rng.integers(0, CANVAS - TARGET, 2)
        np.maximum(x[i, 0, py:py + TARGET, px:px + TARGET], glyphs[k], out=x[i, 0, py:py + TARGET, px:px + TARGET])
        y[i], ctr[i] = digits.target[k], (px + TARGET / 2, py + TARGET / 2)
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(ctr)

def view_A(x: torch.Tensor) -> torch.Tensor:       # 8x downsample -> 16x16 px, 2x2 patches = 64 tokens
    return F.interpolate(x, size=16, mode="area")

def view_glance(x: torch.Tensor) -> torch.Tensor:  # 4x downsample -> 32x32 px, 8x8 patches = 16 tokens
    return F.interpolate(x, size=32, mode="area")

def crop(x: torch.Tensor, centers: torch.Tensor, size: int = FOVEA) -> torch.Tensor:
    """Full-resolution size x size crop around each fixation (x, y), clamped to the canvas: 16 tokens of 8x8 px."""
    tl = (centers - size / 2).round().long().clamp(0, CANVAS - size)
    return torch.stack([img[:, r:r + size, c:c + size] for img, (c, r) in zip(x, tl.tolist())])

print(f"{'model':<22} | {'input seen':<27} | tokens | target size in its input")
print(f"{'A uniform, low-res':<22} | {'16x16 view, 2x2 patches':<27} | {64:>6} | {TARGET/8:.0f} px")
print(f"{'B uniform, full-res':<22} | {'128x128 canvas, 8x8 patches':<27} | {256:>6} | {TARGET} px")
print(f"{'C glance + fovea':<22} | {'32x32 view + 32x32 crop':<27} | {'16+16':>6} | {TARGET/4:.0f} px, then {TARGET} px")
```
```text
model                  | input seen                  | tokens | target size in its input
A uniform, low-res     | 16x16 view, 2x2 patches     |     64 | 2 px
B uniform, full-res    | 128x128 canvas, 8x8 patches |    256 | 16 px
C glance + fovea       | 32x32 view + 32x32 crop     |  16+16 | 4 px, then 16 px
```

Model A has 64 tokens, but in its view the digit is 2 px wide, too small to distinguish a 3 from an 8. Model B sees the digit at full size and pays 256 tokens for it, all but a handful of which cover clutter or empty canvas. Model C spends 32 tokens in total. In its glance the digit is 4 px wide, enough to register that something digit-like is present but not enough to read it; in the crop it appears at the full 16 px.

Cell 6 draws one test canvas as each model sees it and applies the quadtree tiling described above, with the fixation on the target. The rule allows 8 px patches within 24 px of the fixation, 16 px patches within 48 px, and 32 px patches beyond that.

```python
def foveated_tiles(fix: tuple[float, float], size: int = CANVAS, x0: int = 0, y0: int = 0) -> list[tuple[int, int, int]]:
    """Quadtree: split a tile while it is larger than the patch size allowed at its distance from the fixation."""
    d = math.dist(fix, (x0 + size / 2, y0 + size / 2))
    allowed = 8 if d < 24 else 16 if d < 48 else 32
    if size <= allowed:
        return [(x0, y0, size)]
    h = size // 2
    return [t for dx in (0, h) for dy in (0, h) for t in foveated_tiles(fix, h, x0 + dx, y0 + dy)]

x, y, ctr = make_batch(1, test_pool, np.random.default_rng(5))
tiles = foveated_tiles(tuple(ctr[0].tolist()))
sizes = {s: sum(t[2] == s for t in tiles) for s in (8, 16, 32)}
print(f"label {y.item()} at (x, y) = {tuple(ctr[0].int().tolist())}")
print(f"quadtree around the target: {len(tiles)} tokens ({sizes[8]} x 8px, {sizes[16]} x 16px, {sizes[32]} x 32px) "
      f"vs {(CANVAS // 8)**2} uniform 8px tokens")

fig, ax = plt.subplots(1, 5, figsize=(17, 3.8))
panels = [(x[0, 0], "canvas (B sees this)"), (view_A(x)[0, 0], "A: 16x16 view"),
          (view_glance(x)[0, 0], "C step 1: 32x32 glance"), (crop(x, ctr)[0, 0], "C step 2: 32x32 fovea crop"),
          (x[0, 0], "foveated quadtree tiling")]
for a, (im, title) in zip(ax, panels):
    a.imshow(im, cmap="gray"); a.set_title(title); a.axis("off")
for tx, ty, s in tiles:
    ax[4].add_patch(plt.Rectangle((tx - 0.5, ty - 0.5), s, s, fill=False, ec="c", lw=0.6))
plt.tight_layout(); plt.show()
```
```text
label 4 at (x, y) = (109, 70)
quadtree around the target: 52 tokens (28 x 8px, 13 x 16px, 11 x 32px) vs 256 uniform 8px tokens
```
![Output of cell 6]({{ '/assets/blog/foveation-active-perception/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 6. One test canvas as each model sees it. From left to right: the full canvas that Model B processes; Model A's shrunken view, where the digit is reduced to a few bright pixels; Model C's coarse glance, where the digit shows up as a blob that cannot be read; Model C's sharp crop, where it is clearly a 4; and the quadtree tiling, with small patches around the digit and large ones elsewhere.*

The target is a 4 near the right edge, at (109, 70). In Model A's 16×16 view it is the brightest smudge on the canvas, which reveals *where* it is but not *what* it is. In Model C's glance it is a few pixels larger, still unreadable but clearly bigger than the 6 px fragments around it. In the fovea crop it is unmistakably a 4. The quadtree uses 52 tokens: 28 small 8 px tokens around the target, and 13 medium and 11 large tokens for the rest of the canvas. That is about a fifth of Model B's 256, while the region that matters keeps Model B's full 8 px resolution.

![A quadtree tiling of the 128x128 needle canvas re-subdivides as the gaze hops between three points: small 8 px patches follow the fixation, the rest stays coarse, and the token count stays at 49-55 while a uniform 8 px grid needs 256]({{ '/assets/blog/foveation-active-perception/token-budget.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 7. The same tiling rule applied as the point of gaze (the orange crosshair) moves between three locations. Small patches follow the gaze and the rest of the canvas stays coarse. The total stays at around 50 tokens wherever the gaze lands, compared with 256 for a uniform grid at the fine resolution.*

## Building a classifier that glances before it looks

Figure 6 already contains the whole design of Model C. A coarse view is enough to find the target, and a sharp view of a small window is enough to read it; neither task requires the full canvas at full resolution.

![Model C's pipeline: the 128x128 canvas is downsampled to a 32x32 glance (16 tokens), a glance TinyViT predicts a per-token logit and offset that set the fixation, a full-resolution 32x32 crop (16 tokens) goes to the reader TinyViT, and logsumexp over tokens gives the digit; Baseline B below patchifies the whole canvas into 256 tokens (3.3 vs 41.9 MFLOPs)]({{ '/assets/blog/foveation-active-perception/two-glance-pipeline.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 8. How Model C works (top), compared with Model B (bottom). Model C first looks at a small, blurred copy of the canvas to decide where the digit is, then cuts out a sharp 32×32 window around that spot and classifies only that window. Model B reads the entire canvas at full resolution. The labels on the arrows give the number of tokens at each step: Model C needs 32 in total against Model B's 256, and about 13 times fewer FLOPs.*

All three models share a single small backbone, defined in cell 7: one transformer block with width 64, 4 heads and a learned positional embedding for each token. It is deliberately small so that everything trains on a CPU. A textbook from-scratch ViT, with non-overlapping patches and a CLS token, failed to learn the task at all: Model B stayed at chance for more than 400 training steps. When almost all of the 256 tokens show background, the signal from the few tokens that contain the digit is averaged away before the model has learned to find them. Three changes fixed this, and they are applied identically to every model:

1. **Overlapping patch embedding.** Each token is computed from a $$2p \times 2p$$ window with stride $$p$$, so every token sees twice the width of its own patch and strokes that cross a patch boundary are not cut in half.
2. **Zero-initialised attention output.** The attention block's output projection starts at zero, so at initialisation the block reduces to the identity plus an MLP, which acts as a per-token detector. Attention is blended in gradually as training finds it useful. The idea is the same as in ReZero ([Bachlechner et al., 2020](https://arxiv.org/abs/2003.04887)) and LayerScale ([Touvron et al., 2021](https://arxiv.org/abs/2103.17239)).
3. **Logsumexp pooling.** Each token predicts its own class logits, and the image's logits are the logsumexp over tokens, a smooth maximum. The few tokens that see the digit dominate, rather than being averaged with hundreds of background tokens as they would be under mean pooling or a CLS token.

None of these changes affects the token count or the attention cost. The cell also defines `tiny_flops`, which applies the calculator from cell 2 to this model's dimensions, and `train`, a standard AdamW loop with a cosine learning-rate schedule. Each step draws a fresh batch of 64 canvases, so the models practically never see the same canvas twice.

```python
class Block(nn.Module):
    """Pre-norm transformer block with fused scaled-dot-product attention."""
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads, self.n1, self.n2 = heads, nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.n2(x))

class TinyViT(nn.Module):
    """Overlapping patchify -> 1 transformer block -> logsumexp-pooled per-token class logits, plus the tokens.

    Three choices keep a from-scratch ViT out of the 'predict chance forever' plateau on a needle task:
    each token sees a 2p x 2p window (stride p), the attention output starts at zero so the block begins
    as a per-token detector, and logsumexp pooling lets the few target tokens dominate instead of being
    averaged away among hundreds of background tokens.
    """
    def __init__(self, img: int, patch: int, dim: int = 64, heads: int = 4, n_cls: int = 10) -> None:
        super().__init__()
        self.embed = nn.Conv2d(1, dim, 2 * patch, patch, padding=patch // 2)
        self.pos = nn.Parameter(torch.randn(1, (img // patch) ** 2, dim) * 0.02)
        self.block, self.norm, self.head = Block(dim, heads), nn.LayerNorm(dim), nn.Linear(dim, n_cls)
        nn.init.zeros_(self.block.proj.weight); nn.init.zeros_(self.block.proj.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.norm(self.block(self.embed(x).flatten(2).transpose(1, 2) + self.pos))
        return self.head(t).logsumexp(1), t

def tiny_flops(n_tokens: int, patch: int) -> float:
    return vit_cost(n_tokens, dim=64, depth=1, mlp_ratio=2, patch_px=(2 * patch) ** 2)["total"]

def train(model: nn.Module, loss_fn, steps: int, batch: int = 64, lr: float = 2e-3, seed: int = 0) -> float:
    """AdamW + cosine schedule on freshly generated canvases; returns wall-clock seconds."""
    rng, opt = np.random.default_rng(seed), torch.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
    sched, t0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps), time.time()
    for _ in range(steps):
        loss = loss_fn(model, *make_batch(batch, train_pool, rng))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return time.time() - t0
```

Cell 8 trains the two uniform baselines for 900 steps each and evaluates them on a fixed test set of 500 canvases whose digits never appear in training. It reports each model's test accuracy, token count, analytic FLOPs per canvas and training time.

```python
TEST_X, TEST_Y, TEST_C = make_batch(500, test_pool, np.random.default_rng(123))
STEPS = 900
results = {}
for name, view, model, (n_tok, ppx) in [("A uniform 16x16", view_A, TinyViT(16, 2), (64, 2)),
                                        ("B uniform 128x128", lambda z: z, TinyViT(128, 8), (256, 8))]:
    secs = train(model, lambda m, x, y, c, view=view: F.cross_entropy(m(view(x))[0], y), STEPS)
    with torch.no_grad():
        acc = (model(view(TEST_X))[0].argmax(1) == TEST_Y).float().mean().item()
    results[name] = (n_tok, acc, tiny_flops(n_tok, ppx), secs)
    print(f"{name:<18} | {n_tok:>4} tokens | test acc {acc:6.1%} | {tiny_flops(n_tok, ppx)/1e6:6.1f} MFLOPs/canvas | train {secs:5.1f}s")
```
```text
A uniform 16x16    |   64 tokens | test acc  27.0% |    5.4 MFLOPs/canvas | train  40.2s
B uniform 128x128  |  256 tokens | test acc  80.6% |   41.9 MFLOPs/canvas | train 140.0s
```

Model A reaches 27.0%. Chance is 10%, so it has learned something, probably from coarse cues such as the overall brightness of the blob, but it cannot read the digit. Model B reaches 80.6% at 41.9 MFLOPs per canvas, almost 8× Model A's 5.4, and takes 140 s to train against Model A's 40 s. Wall-clock time includes generating canvases in NumPy, which costs the same for every model, so it understates the FLOP gap. This is the uniform trade-off in its simplest form: a coarse grid is cheap and loses the detail, while a fine grid keeps the detail and pays for every patch of empty canvas.

Model C needs two networks, defined in cell 9. The **glance** network is a TinyViT on the 32×32 view. Each of its 16 output tokens predicts two quantities: a logit for "the target's centre lies in my 32×32 cell of the canvas", and an offset $$(dx, dy)$$ within that cell, squashed by $$\tanh$$ so that it stays inside the cell. At test time, `fixate` selects the most likely cell and adds its offset; `cell_centres` holds the canvas coordinates of the 16 cells.

The glance is trained with supervision, since the canvas generator knows where it placed each digit. `glance_loss` combines cross-entropy over which cell holds the target centre with a squared-error term on the offset within that cell. The **reader** is a second TinyViT that sees only the 32×32 crop. `fovea_loss` trains it on crops centred on the true target with up to ±6 px of random jitter, so that it can read digits that are not perfectly centred; the glance will not be perfect either.

```python
CELL = CANVAS // 4                                         # each glance token covers a 32x32 px canvas cell
cell_centres = torch.stack(torch.meshgrid(torch.arange(4), torch.arange(4), indexing="xy"), -1).reshape(16, 2) * CELL + CELL / 2

class Glance(nn.Module):
    """Coarse 16-token pass -> per-token 'target is here' logit and an (dx, dy) offset inside that token's cell."""
    def __init__(self) -> None:
        super().__init__()
        self.vit, self.head = TinyViT(32, 8), nn.Linear(64, 3)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.head(self.vit(view_glance(x))[1])
        return out[..., 0], out[..., 1:].tanh() / 2

    def fixate(self, x: torch.Tensor) -> torch.Tensor:
        logit, off = self(x)
        k = logit.argmax(1)
        return cell_centres[k] + off[torch.arange(len(x)), k] * CELL

def glance_loss(m: Glance, x: torch.Tensor, y: torch.Tensor, ctr: torch.Tensor) -> torch.Tensor:
    ij = (ctr // CELL).long()
    k = ij[:, 1] * 4 + ij[:, 0]                             # which coarse token holds the target centre
    logit, off = m(x)
    return F.cross_entropy(logit, k) + 10 * F.mse_loss(off[torch.arange(len(x)), k], (ctr - cell_centres[k]) / CELL)

def fovea_loss(m: TinyViT, x: torch.Tensor, y: torch.Tensor, ctr: torch.Tensor) -> torch.Tensor:
    jitter = (torch.rand_like(ctr) - 0.5) * 12              # +-6 px, so the reader tolerates imperfect fixations
    return F.cross_entropy(m(crop(x, ctr + jitter))[0], y)
```

Cell 10 trains both networks for 900 steps each, the same budget Model B received, and then runs the complete pipeline on the test set: glance, fixate, crop, read. It reports how far the fixation lands from the true centre, how often the whole digit falls inside the 32×32 fovea (which requires the fixation to be within 8 px of the centre on both axes), and Model C's accuracy and cost next to Model B's. It also saves 12 example rollouts for the animation below.

```python
glance, fovea = Glance(), TinyViT(FOVEA, 8)
secs = train(glance, glance_loss, STEPS, seed=1) + train(fovea, fovea_loss, STEPS, seed=2)
with torch.no_grad():
    fix = glance.fixate(TEST_X)
    pred = fovea(crop(TEST_X, fix))[0].argmax(1)
err = (fix - TEST_C).abs()
inside = (err <= (FOVEA - TARGET) / 2).all(1)              # whole digit lands inside the 32x32 fovea
acc, flops = (pred == TEST_Y).float().mean().item(), 2 * tiny_flops(16, 8)
n_b, acc_b, flops_b, _ = results["B uniform 128x128"]
print(f"fixation error: median {err.norm(dim=1).median():.1f} px | digit fully inside fovea: {inside.float().mean():.1%}")
print(f"{'C glance + fovea':<18} | {32:>4} tokens | test acc {acc:6.1%} | {flops/1e6:6.1f} MFLOPs/canvas | train {secs:5.1f}s")
miss = f"{(pred == TEST_Y)[~inside].float().mean():.1%} on {(~inside).sum()} misses" if (~inside).any() else "no misses on this test set"
print(f"accuracy when the fovea lands on the digit: {(pred == TEST_Y)[inside].float().mean():.1%} | when it misses: {miss}")
attn_c, attn_b = 2 * vit_cost(16, 64, 1, 2)["attn"], vit_cost(n_b, 64, 1, 2)["attn"]
print(f"C vs B: attention {attn_c/attn_b:.1%} | whole model {flops/flops_b:.1%} | accuracy {acc - acc_b:+.1%} points")

Path(".blog").mkdir(exist_ok=True)                          # saved for the saccade animation
with torch.no_grad():
    probs = glance(TEST_X[:12])[0].softmax(1).reshape(-1, 4, 4).numpy()
np.savez_compressed(".blog/foveation_rollouts.npz", canvas=TEST_X[:12, 0].numpy(), view_a=view_A(TEST_X[:12])[:, 0].numpy(),
                    glance_probs=probs, fixation=fix[:12].numpy(), target=TEST_C[:12].numpy(),
                    crop=crop(TEST_X[:12], fix[:12])[:, 0].numpy(), pred=pred[:12].numpy(), label=TEST_Y[:12].numpy())
```
```text
fixation error: median 1.2 px | digit fully inside fovea: 100.0%
C glance + fovea   |   32 tokens | test acc  81.2% |    3.3 MFLOPs/canvas | train  51.9s
accuracy when the fovea lands on the digit: 81.2% | when it misses: no misses on this test set
C vs B: attention 0.8% | whole model 7.8% | accuracy +0.6% points
```

The glance is accurate: the median fixation error is 1.2 px, and the whole digit lands inside the fovea on all 500 test canvases. Model C reaches 81.2% against Model B's 80.6%. On 500 test canvases the standard error of an accuracy near 80% is about 1.8 points, so the 0.6-point difference is a tie. Where the models differ is cost. Model C's attention is 0.8% of Model B's, and its whole-model cost is 7.8% of Model B's FLOPs, 3.3 MFLOPs against 41.9. Model C is even cheaper than Model A (5.4 MFLOPs), which never sees the digit clearly.

Because the fovea never missed, accuracy on hits equals overall accuracy, and all remaining errors come from the reader. On this task the reader, rather than the glance, is the bottleneck, and a larger backbone would likely improve Model C and Model B alike. The perfect hit rate also hides Model C's main weakness. Had the glance missed, the reader would have received a crop of clutter, and nothing in this two-step pipeline could have recovered. With one target and small, sparse clutter, finding the digit from a 4 px blob is easy; on a canvas with distractors that resemble the target at low resolution, it would be much harder.

At this scale the token ratio is 1:8. At the 512×512 scale, with 72 tokens against 1,024, cell 2 gives 0.49% of the attention cost and 5.8% of the whole-model FLOPs. The two-glance design stays the same; only the uniform baseline becomes more expensive.

![Three test canvases from cell 10: Baseline A's 16x16 view is unreadable, the coarse glance's heatmap lights up the target's cell, one saccade puts the 32x32 fovea on the digit, and the enlarged crop is read (two correct, one 9 misread as 1), with C's cost at 0.8% of B's attention and 7.8% of its whole-model FLOPs]({{ '/assets/blog/foveation-active-perception/saccade-rollout.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 9. Three test examples, shown one after another. Left: Model A's tiny view, in which the digit cannot be read. Middle: the full canvas, with the glance network's guess about the digit's location shaded in orange; a red arrow marks the jump of attention and a red square the region that is cut out. Right: that region enlarged, as the reader sees it, with the predicted and true labels underneath (green when correct, red when wrong; the third example, a 9, is misread as a 1). The bars at the bottom compare Model C's cost with Model B's.*

## What active perception is

Foveation determines how much detail a single look provides. Active perception concerns the sequence of looks. [Bajcsy (1988)](https://doi.org/10.1109/5.5968) framed perception as a problem of control: instead of processing whatever data a fixed sensor delivers, the observer decides where and how to sense next, guided by the task. In the same year, [Aloimonos, Weiss and Bandyopadhyay (1988)](https://doi.org/10.1007/BF00133571) showed that several vision problems that are ill-posed, nonlinear or unstable for a passive observer become well-posed, linear or stable for an observer that controls its own viewpoint.

**Passive and active observers.** Let $$Y$$ be the quantity of interest, such as the identity or location of a target. A passive observer receives observations from a fixed process, $$O \sim p(O \mid Y)$$, and can only interpret them. An active observer chooses an action $$g_t$$ before each observation, such as a gaze point, a crop or a zoom level, so that observations follow $$O_t \sim p(O_t \mid Y, g_t)$$. The choice of action changes what can be learned about $$Y$$.

![Passive perception on the left: a fixed camera sends every pixel to a model that outputs an answer. Active perception on the right: a loop in which the observer's belief chooses an action g_t, takes a small look O_t, updates the belief with Bayes' rule, and stops to answer when confident or out of budget]({{ '/assets/blog/foveation-active-perception/passive-vs-active.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 10. The difference between the two kinds of observer. A passive system (left) receives the whole image every time and can only interpret it. An active system (right) runs a loop: it decides where to look, takes a small look, updates what it believes, and repeats until it is confident enough to answer.*

**The loop as a belief update.** The active observer maintains a belief $$b_t(y) = p(Y = y \mid O_1, \dots, O_t)$$. After choosing $$g_t$$ and observing $$O_t$$, it updates the belief with Bayes' rule:

$$b_t(y) = \frac{p(O_t \mid y, g_t)\, b_{t-1}(y)}{\sum_{y'} p(O_t \mid y', g_t)\, b_{t-1}(y')}.$$

A policy maps the current belief to the next action, $$g_{t+1} = \pi(b_t)$$, and the loop stops when the belief is confident, $$\max_y b_t(y) \ge \tau$$, or when a budget of $$T$$ glimpses is exhausted. Choosing $$\pi$$ well is a sequential decision problem under partial observability, usually written as a partially observable Markov decision process. A common objective rewards a correct answer $$\hat Y$$ and charges a cost $$\lambda$$ for each glimpse:

$$\max_{\pi}\; \mathbb{E}\big[R(\hat Y, Y)\big] - \lambda\, \mathbb{E}[T].$$

**Why the order of looks matters.** The chain rule of mutual information splits the total information gathered by $$T$$ glimpses into per-glimpse contributions:

$$I(Y; O_1, \dots, O_T) = \sum_{t=1}^{T} I(Y; O_t \mid O_1, \dots, O_{t-1}).$$

Each term is the information that glimpse $$t$$ adds given everything seen before it, and its value depends on where that glimpse is pointed. A passive observer, or one that looks at random, accepts whatever each term happens to be. An active observer can choose $$g_t$$ to make each term large; the expected information gain introduced later in this post is this term evaluated for the history actually observed (the chain-rule term is its average over possible histories), and the greedy policy in cell 13 maximises it one glimpse at a time.

![Two 8x8 belief grids searching for the same hidden target over 12 noisy 3x3 glimpses: the greedy information-gain searcher on the left ends with its belief concentrated on the target at 1.78 bits of entropy, while the random searcher on the right ends at 3.81 bits with the belief still spread out]({{ '/assets/blog/foveation-active-perception/belief-update.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 11. One example search on the toy problem from cell 13. Each grid shows how strongly the searcher believes the hidden target (white dot) is in each cell; brighter means more likely. The orange square is where it looks next, and the label shows the noisy yes-or-no answer it gets. The active searcher on the left picks each look to learn as much as possible; the passive searcher on the right looks at random. Early on either can be ahead, but after 12 looks the active searcher has narrowed the target down to a few cells (1.78 bits of uncertainty left), while the passive one is still unsure (3.81 bits). This is a single episode; averaged over 400 episodes, cell 13 below reports 1.98 versus 3.85 bits.*

Model C is a minimal active perceiver with $$T = 2$$: one coarse glance and one fixation. Its policy is either supervised (cell 10) or learned from reward with REINFORCE (cell 12), greedy expected information gain (cell 13) is the principled one-step benchmark, and the VLMs that call a crop tool, discussed below, are active perception at the scale of a multimodal LLM.

## Learning where to look

The fovea turned out to be the easy part. The glance did most of the work, and it was trained with information that real datasets rarely provide: the exact location of the target in every training image. Real datasets carry class labels, not annotations such as "the evidence is at pixel (109, 70)", and for many tasks there is no single correct place to look. The natural question is whether a model can learn where to look from the outcome of the task alone.

**Why backpropagation does not work directly.** The crop is a hard, discrete choice: select a location, copy those pixels. The classifier's loss does not change when the crop location moves by a tiny amount (the pixel indices are rounded), so its gradient with respect to the location is zero almost everywhere. Training the location requires a gradient estimator that works through a discrete choice.

**REINFORCE.** The glance is turned into a *policy*: a probability distribution $$\pi_\theta(g \mid x)$$ over fixation points $$g$$ with parameters $$\theta$$. A fixation is sampled, the crop is taken, the frozen reader is run, and the result is scored with a reward $$R(g)$$. Here $$R$$ is the log-probability that the reader assigns to the correct digit, which is high when the crop shows the digit and low when it shows clutter. The objective is the expected reward $$J(\theta) = \mathbb{E}_{g \sim \pi_\theta}[R(g)]$$. Differentiating, and using $$\nabla \pi = \pi \nabla \log \pi$$,

$$\begin{aligned} \nabla_\theta J &= \sum_g R(g)\,\nabla_\theta \pi_\theta(g) \\ &= \sum_g \pi_\theta(g)\,R(g)\,\nabla_\theta \log \pi_\theta(g) \\ &= \mathbb{E}_{g \sim \pi_\theta}\big[R(g)\,\nabla_\theta \log \pi_\theta(g)\big]. \end{aligned}$$

This is the score-function, or REINFORCE, estimator ([Williams, 1992](https://doi.org/10.1007/BF00992696)), which needs only sampled values of $$g$$ and their rewards; the reward itself is never differentiated. In plain terms, fixations that earned a high reward are made more likely, in proportion to the reward. [Mnih et al. (2014)](https://arxiv.org/abs/1406.6247) trained hard-glimpse recurrent models in this way.

The difficulty is variance, since a single sample of $$R\,\nabla\log\pi$$ can point almost anywhere. The standard remedy is a **baseline** $$b$$: $$R$$ is replaced by $$R - b$$. This does not bias the gradient, because

$$\begin{aligned} \mathbb{E}_{g \sim \pi_\theta}\big[b\,\nabla_\theta \log \pi_\theta(g)\big] &= b\,\nabla_\theta \sum_g \pi_\theta(g) \\ &= b\,\nabla_\theta 1 = 0. \end{aligned}$$

It does, however, change the variance, which is roughly minimised when $$b$$ is close to the average reward. Good fixations then receive a positive push and poor ones a negative push, instead of all fixations being pushed in the same direction with slightly different strengths.

Cell 11 sets this up. `ACTIONS` is a grid of 64 fixation points spaced 16 px apart, four in each of the glance's 16 cells. `Policy` is the same coarse glance network with a head that outputs 64 logits, one per fixation point. `reward` runs the frozen reader from cell 10 on the crop, so no location labels are used anywhere. `pg_loss` builds a surrogate loss whose gradient is the REINFORCE estimate: the gradient of $$-(R - b)\log\pi(g)$$ is $$-(R - b)\nabla\log\pi(g)$$. The cell then measures, at initialisation, the variance of the gradient across 16 batches, both without a baseline and with a constant baseline equal to the mean reward.

```python
SUB = torch.tensor([(-1, -1), (1, -1), (-1, 1), (1, 1)]) * CELL / 4
ACTIONS = (cell_centres[:, None, :] + SUB[None]).reshape(-1, 2)   # 16 tokens x 4 sub-positions = 64 fixations, 16 px apart

class Policy(nn.Module):
    """Same coarse 16-token glance, but it outputs a categorical distribution over 64 fixation points."""
    def __init__(self) -> None:
        super().__init__()
        self.vit, self.head = TinyViT(32, 8), nn.Linear(64, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.vit(view_glance(x))[1]).reshape(len(x), -1)

fovea.eval()
def reward(x: torch.Tensor, y: torch.Tensor, fix: torch.Tensor) -> torch.Tensor:
    """log p(correct digit) from the frozen fovea reader: no location labels are used."""
    with torch.no_grad():
        return F.log_softmax(fovea(crop(x, fix))[0], 1)[torch.arange(len(y)), y]

def pg_loss(pol: Policy, x: torch.Tensor, y: torch.Tensor, baseline: float | None) -> tuple[torch.Tensor, ...]:
    dist = torch.distributions.Categorical(logits=pol(x))
    a = dist.sample()
    r = reward(x, y, ACTIONS[a])
    adv = r - baseline if baseline is not None else r
    return -(adv * dist.log_prob(a)).mean(), r, a  # surrogate whose gradient is the score-function estimate of -grad E[R]

torch.manual_seed(3)
pol0, rng = Policy(), np.random.default_rng(3)
x0, y0, _ = make_batch(256, train_pool, rng)
with torch.no_grad():
    b0 = reward(x0, y0, ACTIONS[torch.distributions.Categorical(logits=pol0(x0)).sample()]).mean().item()
grads = {False: [], True: []}
for _ in range(16):
    x, y, _ = make_batch(64, train_pool, rng)
    for use_b in grads:
        torch.manual_seed(len(grads[use_b]))                # same sampled actions for both estimators
        g = torch.autograd.grad(pg_loss(pol0, x, y, b0 if use_b else None)[0], list(pol0.parameters()), allow_unused=True)
        grads[use_b].append(torch.cat([gi.flatten() for gi in g if gi is not None]))  # the ViT's class head is unused here
var = {k: torch.stack(v).var(0).sum().item() for k, v in grads.items()}
print(f"gradient variance at init: no baseline {var[False]:.3g} | baseline b = {b0:.2f}: {var[True]:.3g} "
      f"({var[False]/var[True]:.0f}x lower)")
```
```text
gradient variance at init: no baseline 358 | baseline b = -4.00: 106 (3x lower)
```

The average reward at initialisation is $$-4.00$$, worse than uniform guessing ($$\ln 0.1 = -2.30$$). A random fixation usually crops clutter, and on clutter the reader tends to be confidently wrong. Because the log-probability is always negative, the raw estimator pushes *every* sampled fixation down, with good ones pushed down only slightly less than bad ones. Subtracting $$b = -4.00$$ recentres the reward around zero, and the gradient variance falls from 358 to 106, a 3× reduction, with the same sampled fixations and the same expected gradient.

Cell 12 trains the policy for 1,200 steps twice, once without a baseline and once with a running-mean baseline that tracks the recent average reward. It logs the hit rate, the fraction of each batch whose fixation places the whole digit inside the fovea, and then evaluates each trained policy on the test set using its most likely fixation.

```python
def train_reinforce(use_baseline: bool, steps: int = 1200, seed: int = 4) -> tuple[Policy, np.ndarray]:
    """Learn where to look from the reader's log-likelihood alone; log the fovea hit rate per batch."""
    torch.manual_seed(seed)
    rng, pol, b = np.random.default_rng(seed), Policy(), math.log(0.1)   # start b at chance-level log-likelihood
    opt, hits = torch.optim.Adam(pol.parameters(), 1e-3), []
    for _ in range(steps):
        x, y, ctr = make_batch(64, train_pool, rng)
        loss, r, a = pg_loss(pol, x, y, b if use_baseline else None)
        opt.zero_grad(); loss.backward(); opt.step()
        b = 0.9 * b + 0.1 * r.mean().item()                               # running-mean baseline
        hits.append(((ACTIONS[a] - ctr).abs() <= (FOVEA - TARGET) / 2).all(1).float().mean().item())
    return pol, np.array(hits)

curves = {}
for use_b, name in [(False, "REINFORCE, no baseline"), (True, "REINFORCE + baseline")]:
    t0 = time.time()
    pol, curves[name] = train_reinforce(use_b)
    with torch.no_grad():
        fix_rl = ACTIONS[pol(TEST_X).argmax(1)]
        acc_rl = (fovea(crop(TEST_X, fix_rl))[0].argmax(1) == TEST_Y).float().mean().item()
    hit_rl = ((fix_rl - TEST_C).abs() <= (FOVEA - TARGET) / 2).all(1).float().mean().item()
    smooth = np.convolve(curves[name], np.ones(50) / 50, "valid")
    first = int(np.argmax(smooth >= 0.8)) + 50 if (smooth >= 0.8).any() else None
    print(f"{name:<23} | test hit rate {hit_rl:6.1%} | test acc {acc_rl:6.1%} | "
          f"steps to 80% hit rate: {first if first else 'never'} | {time.time() - t0:4.1f}s")

for name, h in curves.items():
    plt.plot(np.convolve(h, np.ones(50) / 50, "valid"), label=name)
plt.axhline(inside.float().mean().item(), ls="--", c="k", label=f"supervised glance ({STEPS} steps, with labels)")
plt.axhline(1 / 16, ls=":", c="gray", label="random fixation (approx.)")
plt.xlabel("training step (batch of 64)"); plt.ylabel("fovea hit rate (50-step mean)"); plt.legend(); plt.ylim(0, 1.02)
plt.show()
```
```text
REINFORCE, no baseline  | test hit rate  90.0% | test acc  81.8% | steps to 80% hit rate: 381 | 39.5s
REINFORCE + baseline    | test hit rate  92.2% | test acc  83.0% | steps to 80% hit rate: 356 | 39.4s
```
![Output of cell 12]({{ '/assets/blog/foveation-active-perception/cell-12-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 12. How often the learned policy puts the whole digit inside the crop during training, averaged over 50-step windows. Both REINFORCE runs (blue without a baseline, orange with one) start near random and climb to about 90%, without ever being told where the digit is. The dashed line at the top is the supervised glance, trained with location labels, which reaches 100%; the dotted line near the bottom is random guessing.*

REINFORCE does learn where to look. Starting from close to random fixations, both runs pass an 80% hit rate within about 400 steps and level off near 90%, without ever being told where a digit is. On the test set the two policies hit the digit 90.0% and 92.2% of the time. Their accuracies, 81.8% and 83.0%, are statistically indistinguishable from those of Model B and the supervised Model C: on 500 test canvases, the difference between two accuracies has a standard error of about 2.5 points. Accuracy can match despite the lower hit rate, probably because the policy optimises the reader's confidence directly rather than the strict "whole digit inside" criterion, so a fixation that clips a corner of the digit can still be read correctly.

The policy does level off below the supervised glance's 100% hit rate. With labels, the glance is told the correct answer for every example; with rewards, it must discover the answer by sampling, from a noisy signal. That gap is the usual price of learning from reward.

The baseline helped less than expected. With it, the policy reached an 80% hit rate in 356 steps, against 381 without it, and the two curves overlap for most of training; between roughly steps 80 and 250, the run without a baseline is actually ahead. The 3× variance reduction measured in cell 11 is real, but on this task it makes little difference. The reward is dense (a log-likelihood rather than a 0/1 outcome), there are only 64 actions, each episode is a single decision, and Adam already rescales each parameter's update by its running gradient magnitude. Baselines matter much more when rewards are sparse and binary, when the action space is large, or when rewards are summed over long sequences of decisions, which is the regime of multi-step glimpse models and RL-trained VLMs.

REINFORCE answers how to *train* a gaze policy. It does not say what a *good* one looks like. For that question, it helps to return to what the gaze is for: locating the target and identifying it. Before each glimpse, the model holds a belief, a probability distribution over the unknown $$Y$$. A good glimpse is one expected to reduce that uncertainty the most.

Uncertainty is measured by **entropy**, $$H(Y) = -\sum_y p(y)\log_2 p(y)$$, the average number of bits needed to pin $$Y$$ down. A uniform belief over 64 locations has $$\log_2 64 = 6$$ bits; certainty has 0. The **expected information gain** of looking at $$g$$ is the amount of entropy expected to disappear once the glimpse's outcome $$O_g$$ is observed:

$$\mathrm{EIG}(g) = I(Y; O_g) = H(Y) - \mathbb{E}_{O_g}\big[H(Y \mid O_g)\big].$$

This is the mutual information between the unknown and the observation, the quantity [Lindley (1956)](https://doi.org/10.1214/aoms/1177728069) proposed for measuring how informative an experiment is. Informally, the best glimpse is the one after which the model expects to be least uncertain. Because mutual information is symmetric, it can also be written $$I(Y; O_g) = H(O_g) - \mathbb{E}_Y[H(O_g \mid Y)]$$. This form is easier to compute when the observation is simple. It is large when the outcome of the glimpse is hard to predict ($$H(O_g)$$ large) but would be reliable if the truth were known ($$H(O_g \mid Y)$$ small).

Cell 13 tests this on a toy search problem. A target hides in one of 64 cells of an 8×8 grid. Each glimpse examines a 3×3 block and returns a noisy yes or no: "yes" with probability 0.85 if the target is in the block, and with probability 0.10 if it is not. After each glimpse, the belief is updated with Bayes' rule. Three policies receive 12 glimpses each over the same 400 episodes:

- greedy EIG, which looks where the expected information gain is highest;
- "look at most likely", which looks at the single most probable cell;
- random, which looks anywhere.

For a binary observation, the second form of the expected information gain is straightforward to evaluate. If the block holds posterior mass $$m$$, then $$P(\text{yes}) = 0.85m + 0.10(1 - m)$$, so $$H(O_g)$$ is the binary entropy of that probability, and $$\mathbb{E}_Y[H(O_g \mid Y)] = m\,h_2(0.85) + (1 - m)\,h_2(0.10)$$, where $$h_2$$ is the binary entropy function. The `eig` function evaluates this for all 64 glimpse positions at once.

```python
G, P_HIT, P_FA, T, EPISODES = 8, 0.85, 0.10, 12, 400
cells_xy = np.array([(i, j) for i in range(G) for j in range(G)])
footprint = (np.abs(cells_xy[:, None] - cells_xy[None]).max(-1) <= 1).astype(float)  # a glimpse sees a 3x3 block

def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1)
    return -(p * np.log2(p)).sum(-1)

def h2(p: np.ndarray) -> np.ndarray:
    return entropy(np.stack([p, 1 - p], -1))

def eig(post: np.ndarray) -> np.ndarray:
    """I(Y; O_g) = H(O_g) - E_Y[H(O_g | Y)] in bits, for every glimpse position g at once."""
    m = footprint @ post                                   # posterior mass inside each glimpse
    return h2(P_HIT * m + P_FA * (1 - m)) - (m * h2(P_HIT) + (1 - m) * h2(P_FA))

def run(policy, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    target, post, ent = rng.integers(G * G), np.full(G * G, 1 / G**2), [np.log2(G * G)]
    for _ in range(T):
        g = policy(post, rng)
        o = rng.random() < (P_HIT if footprint[g, target] else P_FA)       # noisy "is it here?" detector
        like = np.where(footprint[g] > 0, P_HIT if o else 1 - P_HIT, P_FA if o else 1 - P_FA)
        post = post * like / (post * like).sum()                          # Bayes update
        ent.append(entropy(post))
    return np.array(ent), post.argmax() == target

policies = {"greedy EIG": lambda p, r: int(eig(p).argmax()),
            "look at most likely": lambda p, r: int(p.argmax()),
            "random": lambda p, r: int(r.integers(G * G))}
for name, policy in policies.items():
    rng = np.random.default_rng(0)                         # same episodes for every policy
    res = [run(policy, rng) for _ in range(EPISODES)]
    ent, found = np.mean([e for e, _ in res], 0), np.mean([f for _, f in res])
    print(f"{name:<20} entropy after 0/4/8/12 glimpses: {ent[0]:.2f} / {ent[4]:.2f} / {ent[8]:.2f} / {ent[12]:.2f} bits"
          f" | target found: {found:.0%}")
    plt.plot(ent, marker="o", ms=3, label=name)
plt.xlabel("glimpses"); plt.ylabel("posterior entropy over target location (bits)"); plt.legend(); plt.show()
```
```text
greedy EIG           entropy after 0/4/8/12 glimpses: 6.00 / 4.79 / 3.29 / 1.98 bits | target found: 62%
look at most likely  entropy after 0/4/8/12 glimpses: 6.00 / 5.34 / 4.55 / 3.82 bits | target found: 14%
random               entropy after 0/4/8/12 glimpses: 6.00 / 5.19 / 4.44 / 3.85 bits | target found: 20%
```
![Output of cell 13]({{ '/assets/blog/foveation-active-perception/cell-13-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 13. How much uncertainty about the target's location remains after each glimpse, averaged over 400 searches (lower is better). All three strategies start at 6 bits, which corresponds to 64 equally likely cells. Choosing each glimpse by expected information gain (blue) reduces the uncertainty much faster than looking at the most likely cell (orange) or looking at random (green).*

All three policies start at 6.00 bits. After 12 glimpses, greedy EIG is down to 1.98 bits and has the target as its most likely cell in 62% of episodes. Random glimpses leave 3.85 bits and find the target 20% of the time. The surprise is "look at most likely", at 3.82 bits and 14%: *worse than random* at finding the target. Because it aims at a single cell, it ignores how much probability the rest of the glimpse covers. Early on, its favourite cell is barely more likely than any other, the 3×3 block around it holds only a small share of the probability, and the answer is almost always an unsurprising "no" that carries little information. After a false "yes", it keeps re-checking the same spot. Greedy EIG instead chooses the glimpse whose answer it can least predict, given that the answer is fairly reliable, so either outcome shifts a large amount of probability.

Greedy EIG is still myopic: it chooses the best single next glimpse, not the best sequence of 12. For problems with a property called adaptive submodularity, greedy selection is provably within a constant factor of the best adaptive policy ([Golovin & Krause, 2010](https://arxiv.org/abs/1003.3967)). Information gain under noisy observations does not always have this property, so greedy EIG is best regarded as a strong, principled heuristic rather than an optimum. It also requires an explicit probabilistic model of what each glimpse will show, which is easy to write for a toy grid and hard to write for a natural image. Practical systems therefore learn the policy instead.

There are three main ways to train such a policy, each with different trade-offs:

1. **Soft, differentiable glimpses.** [Spatial Transformer Networks](https://arxiv.org/abs/1506.02025) (Jaderberg et al., 2015) make the crop differentiable by sampling it with bilinear interpolation, so the location receives gradients from ordinary backpropagation. The limitation is that bilinear interpolation's gradient depends only on the pixels immediately around each sample point. If the target lies far outside the current window, nothing in the gradient points toward it. Soft glimpses are therefore good at refining a roughly correct location and poor at finding a distant one.
2. **Hard crops trained with REINFORCE**, as in cells 11 and 12 and in [Mnih et al. (2014)](https://arxiv.org/abs/1406.6247) and [Ba et al. (2014)](https://arxiv.org/abs/1412.7755). The model processes only the crop, so the compute savings are real, and the reward can come from anything, including a non-differentiable task. The price is noisier gradients and slower learning.
3. **Vision-language models that call a crop tool.** A VLM looks at a coarse version of the image, writes out the coordinates of a box it wants to inspect, and a high-resolution crop of that box is appended to its context. [V\*](https://arxiv.org/abs/2312.14135) (Wu & Xie, 2023) guides this search with an LLM. [DeepEyes](https://arxiv.org/abs/2505.14362) (Zheng et al., 2025) trains the zoom behaviour end-to-end with reinforcement learning, rewarding correct final answers. It is the second approach, reinforcement learning over hard crops, applied at the scale of a multimodal LLM.

![Three ways to learn where to look: a soft STN glimpse is differentiable but its gradients come only from nearby pixels; a hard crop trained with REINFORCE processes only the crop but has high-variance gradients; a VLM that calls a crop tool appends the zoomed crop to its context and is trained with RL on answer correctness, at the cost of one more sequential model call per zoom]({{ '/assets/blog/foveation-active-perception/glance-training-paradigms.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 14. The three approaches side by side, each with its main advantage (green) and drawback (red). A soft glimpse (left) can be trained with ordinary gradients, but those gradients come only from pixels right at the glimpse, so they cannot point toward a digit far away. A hard crop trained with REINFORCE (middle) samples a location, scores the crop with the reader and updates the policy from that score. A vision-language model (right) requests a zoomed crop by writing out box coordinates, then reads the crop as part of its input.*

## Where foveation is used today

Among image classifiers, [Glance and Focus](https://arxiv.org/abs/2010.05300) (Wang et al., 2020) is the closest published relative of Model C. It classifies from a cheap low-resolution glance, then crops high-resolution patches chosen by a learned policy one at a time, and stops early once it is confident. Adaptive stopping is the piece Model C lacks. Easy images should receive one glimpse and hard ones several. [Peripheral Vision Transformer](https://arxiv.org/abs/2206.06801) (Min et al., 2022) takes a different route and builds a peripheral bias into ViT attention itself.

High-resolution VLMs, document parsers and GUI agents are where the scaling problem is most pressing today. A 4K screenshot is 32,400 tokens at patch size 16 (cell 2), and dense content such as spreadsheets, schematics and user interfaces needs fine detail in a few small places. The zoom-and-inspect loop described above is the main response. [V\*](https://arxiv.org/abs/2312.14135) searches for small objects with LLM guidance, [ZoomEye](https://arxiv.org/abs/2411.16044) (Shen et al., 2024) explores an image as a tree of zoom levels without additional training, and [DeepEyes](https://arxiv.org/abs/2505.14362), [Chain-of-Focus](https://arxiv.org/abs/2505.15436) (Zhang et al., 2025) and [Mini-o3](https://arxiv.org/abs/2509.07969) (Lai et al., 2025) train the zooming behaviour into the model itself, with Mini-o3 scaling up the number of zoom-and-look turns per question.

In robotics and driving, the same split appears as a design pattern: a wide, low-resolution stream monitors the whole scene for anything that moves, and high-resolution crops go to the few places that need precision, such as a gripper's contact point or a distant traffic light.

In eye-tracked virtual reality, foveation runs in reverse. Instead of sampling an image cheaply, the renderer *shades* it cheaply, with full detail where the user is looking and a reduced shading rate in the periphery, where the eye cannot resolve the difference. [Patney et al. (2016)](https://doi.org/10.1145/2980179.2980246) designed and user-tested a foveated renderer of this kind.

## What foveation costs

Foveation trades compute for risk, and in some settings for latency. Several limitations deserve attention before adopting it:

- A wrong glance is unrecoverable in a fixed two-step pipeline. Model C never missed on this canvas, but the coarse view only has to be fooled once, by a distractor that resembles the target at low resolution, for the reader to receive a crop of clutter. Additional glances or a confidence check before answering help, at additional cost.
- Several targets require several glances. A uniform model reads a whole page in one pass, while a foveated one reads it one fixation at a time, and a task such as counting every error in a spreadsheet might require dozens.
- Fewer FLOPs do not guarantee lower latency. Each glance depends on the previous one, so glances run sequentially, and two small passes can take longer on a GPU than one large, well-parallelised pass. All cost figures in this post are analytic FLOPs; the CPU timings are a sanity check rather than a benchmark.
- Pretrained weights expect uniform patches. Mixed patch sizes and warped inputs both depart from what a pretrained ViT saw during training. The usual remedies are fine-tuning, or cropping and resizing so that each pass looks like an ordinary image, as Model C and the VLM crop tools do.
- The log-polar geometry is centred on the fixation. Its zoom and rotation equivariance holds only about the gaze point, and translation breaks it (cell 3), so it complements a gaze policy and cannot replace one.
- The toy task is easy: one target, sparse clutter, a 128 px canvas and a reader that fits in one transformer block. The cost ratios carry over to larger images through the arithmetic in cell 2, but the accuracies are specific to this task.

## Conclusion

A uniform grid pays for every pixel, while the information a task needs usually sits in a few places. Cell 2 quantified the mismatch: attention grows with the square of the token count, so a 4K frame spends 87% of a ViT-B's compute on attention, and a 72-token foveated model needs about 5.8% of a 1,024-token model's whole-model FLOPs (17× less), not the 0.5% that attention alone would suggest. The geometry of a fovea, a sampling density that falls as $$1/r^2$$, concentrates resolution at the point of gaze and turns zoom and rotation about that point into shifts. The gaze policy can be learned: with supervision when the location of the evidence is known, with REINFORCE when only the correctness of the answer is known, and measured against the ideal of expected information gain.

Natural extensions include giving Model C a third glance and a stopping rule, and adding distractors that resemble digits at low resolution, to see how the hit rate and the value of the REINFORCE baseline change. That is the regime in which the trade-offs above begin to matter.

## Further reading

- [Mnih et al., 2014, *Recurrent Models of Visual Attention*](https://arxiv.org/abs/1406.6247): the original hard-glimpse model trained with REINFORCE; cells 11 and 12 implement a one-step version of it.
- [Jaderberg et al., 2015, *Spatial Transformer Networks*](https://arxiv.org/abs/1506.02025): differentiable soft glimpses, and a useful reference for the far-away-target limitation of bilinear sampling discussed above.
- [Esteves et al., 2017, *Polar Transformer Networks*](https://arxiv.org/abs/1709.01889): predicts a fixation and then classifies in log-polar coordinates, using the shift property from cell 3 in a full network.
- [Wang et al., 2020, *Glance and Focus: a Dynamic Approach to Reducing Spatial Redundancy in Image Classification*](https://arxiv.org/abs/2010.05300): glance-then-crop classification with early stopping.
- [Ronen et al., 2023, *Vision Transformers with Mixed-Resolution Tokenization*](https://arxiv.org/abs/2304.00287): cell 6's quadtree at full scale.
- [Wu & Xie, 2023, *V\*: Guided Visual Search as a Core Mechanism in Multimodal LLMs*](https://arxiv.org/abs/2312.14135): why multimodal LLMs miss small details, and a search loop that addresses it.
- [Zheng et al., 2025, *DeepEyes: Incentivizing "Thinking with Images" via Reinforcement Learning*](https://arxiv.org/abs/2505.14362): crop-tool use learned with reinforcement learning in a VLM.
- [Lai et al., 2025, *Mini-o3: Scaling Up Reasoning Patterns and Interaction Turns for Visual Search*](https://arxiv.org/abs/2509.07969): what happens when a VLM is trained to take many zoom-and-look turns per question.
