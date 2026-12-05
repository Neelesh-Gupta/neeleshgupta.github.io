---
layout: post
title: "Why millions of fuzzy ellipsoids beat neural ray-marching: the linear algebra and GPU systems of 3D Gaussian Splatting"
date: 2026-12-05 14:00:00+0530
description: "How 3D Gaussian Splatting replaces NeRF's ray-marching with explicit ellipsoids: a covariance that stays valid under gradient descent, the EWA projection and where it breaks, differentiable alpha blending, adaptive density control and the GPU tile rasteriser, checked with small runnable experiments."
tags: gaussian-splatting nerf neural-rendering differentiable-rendering gpu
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
  @media (max-width: 359px) { .post-content mjx-container[display] { font-size: 78% !important; } }
</style>

Neural radiance fields made photorealistic novel-view synthesis practical. They are slow to render, however, because every pixel requires a neural network to be evaluated hundreds of times along a camera ray. In 2023, Kerbl and colleagues showed that a scene can instead be stored as a few million small, semi-transparent 3D Gaussians and drawn by projecting, sorting and blending them, much as a game engine rasterises triangles. The result, 3D Gaussian Splatting (3DGS), renders large real scenes in real time at image quality comparable to the strongest NeRF variants, although it pays for that speed with a far larger memory footprint.

This article works through the method from intuition to geometry, mathematics and code. It explains why each Gaussian is parameterised so that gradient descent cannot break it, how a 3D Gaussian is projected onto the screen and where that projection loses accuracy, why the blending step is differentiable, how the model adds Gaussians where detail is missing, and how the renderer is organised to run fast on a GPU. Each step is checked with small PyTorch and NumPy experiments, and the article closes with the method's known weaknesses and its growing role in simulation and robotics.

*The material assumes familiarity with gradient descent, PyTorch autograd, multivariate Gaussians, eigendecompositions and Jacobians; no graphics background is needed. All code was tested with Python 3.11.9, torch 2.13.0, numpy 2.3.3 and matplotlib 3.10.8, and the six cells run on a laptop CPU in about 3 minutes, most of it in the training cell.*

## Trading a small network for millions of ellipsoids

Table 1 of [Kerbl et al. (2023)](https://arxiv.org/abs/2308.04079) compares the methods on the Mip-NeRF 360 benchmark of large real-world scenes. Three of its rows tell most of the story:

| Method | PSNR (dB) | Training | FPS | Memory |
|---|---|---|---|---|
| [Mip-NeRF 360](https://arxiv.org/abs/2111.12077) | 27.69 | 48 h | 0.06 | 8.6 MB |
| [Instant-NGP](https://arxiv.org/abs/2201.05989) (big) | 25.59 | 7 min 30 s | 9.43 | 48 MB |
| 3D Gaussian Splatting (30K iterations) | 27.21 | 41 min 33 s | 134 | 734 MB |

Mip-NeRF 360 stores a scene in 8.6 MB of MLP weights and needs about 17 seconds per frame. 3DGS stores the same scene as 734 MB of explicit primitives and draws a frame in about 7.5 ms, with a PSNR less than half a decibel lower and roughly 85 times the storage.

The difference lies in how each method answers the question "what is at this point?". A NeRF asks it hundreds of times along every pixel's ray, and most of the answers are empty space. 3DGS stores the answers in advance as millions of fuzzy, coloured, semi-transparent ellipsoids, so rendering reduces to three steps: project each ellipsoid onto the screen once, sort by depth, and blend. Three pieces of linear algebra make this possible (a covariance that gradient descent cannot break, an approximate closed-form projection, and a blending rule with a one-line gradient), together with a tile-and-sort rasteriser that suits GPU hardware. The animation below previews the small 2D experiment built later in the article.

![150 random 2D Gaussians stretch, rotate and recolour toward the target image; at step 150 adaptive density control clones 13 and splits 62 of them (150 to 225 Gaussians, new ones outlined in orange), PSNR dips briefly and then climbs to 25.3 dB, past the 20.6 dB of a run that keeps 150 Gaussians]({{ '/assets/blog/3d-gaussian-splatting-explained/splat-timelapse.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*In this animation, 150 coloured blobs (2D Gaussians) learn to reproduce the target image on the right. They start blurry and misplaced, and gradient descent gradually moves, stretches and recolours them until the shapes and letters emerge. At step 150 the model adds Gaussians where detail is missing, and the new ones flash orange. Quality dips briefly. It then climbs well above a run that keeps only 150 Gaussians (the grey curve).*

## How NeRF renders a pixel, and what 3DGS keeps from it

A neural radiance field, or NeRF ([Mildenhall et al., 2020](https://arxiv.org/abs/2003.08934)), represents a scene as a function. A multilayer perceptron (MLP) maps a 3D point $$\mathbf{x}$$ and a viewing direction $$\mathbf{d}$$ to a density $$\sigma \ge 0$$, which measures how much matter is at $$\mathbf{x}$$ and depends on position only, and to a colour $$\mathbf{c}$$, which also depends on the viewing direction. A pixel is rendered by casting the ray $$\mathbf{r}(t) = \mathbf{o} + t\,\mathbf{d}$$ from the camera centre $$\mathbf o$$ through that pixel and integrating:

$$\begin{gathered} C(\mathbf{r}) = \int_{t_n}^{t_f} T(t)\,\sigma(\mathbf{r}(t))\,\mathbf{c}(\mathbf{r}(t), \mathbf{d})\,dt, \\ T(t) = \exp\!\Big(-\int_{t_n}^{t} \sigma(\mathbf{r}(u))\,du\Big). \end{gathered}$$

$$T(t)$$ is the transmittance: the fraction of light that travels from depth $$t$$ back to the camera without being absorbed. The integral has no closed form. NeRF therefore divides the ray into $$N$$ intervals of length $$\delta_i$$ and treats density and colour as constant within each, so light entering interval $$i$$ with transmittance $$T_i$$ decays as $$T_i e^{-\sigma_i u}$$ inside it, and the interval contributes

$$\mathbf{c}_i \int_0^{\delta_i} T_i\,\sigma_i\,e^{-\sigma_i u}\,du = \mathbf{c}_i\,T_i\,\big(1 - e^{-\sigma_i\delta_i}\big),$$

while passing on $$T_{i+1} = T_i\,e^{-\sigma_i \delta_i}$$. Calling $$\alpha_i = 1 - e^{-\sigma_i\delta_i}$$ the opacity of interval $$i$$ turns the pixel colour into

$$C = \sum_{i=1}^{N} \mathbf{c}_i\,\alpha_i\,T_i, \qquad T_i = \prod_{j<i}(1-\alpha_j).$$

This is front-to-back alpha compositing, and it is exactly the formula 3D Gaussian Splatting (3DGS) uses. The two methods differ only in where $$\alpha_i$$ and $$\mathbf c_i$$ come from. The original NeRF draws 64 coarse and 128 fine samples per ray, queries its coarse network at the first 64 and its fine network at all 192, and therefore spends about 256 MLP evaluations per pixel, most of them in empty space or behind a surface. At 1080p that amounts to roughly 530 million evaluations per frame. 3DGS reads the same quantities from a list of primitives that already sit where the content is.

![NeRF evaluates its MLPs about 256 times along each ray (64 coarse plus 192 fine queries), most of them in empty space, while 3DGS projects a few explicit ellipsoids onto the image plane once; both feed the same compositing equation C = Σ cᵢ αᵢ Tᵢ]({{ '/assets/blog/3d-gaussian-splatting-explained/nerf-vs-3dgs.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Both methods compute a pixel's colour with the same blending equation. What differs is how they obtain the colours and opacities: NeRF (left) evaluates a neural network at many points along the camera ray, most of which hit nothing, whereas 3DGS (right) already stores coloured blobs where the objects are and only has to project them onto the image.*

## What a single Gaussian is

Intuitively, each primitive is a soft blob with a position, a shape, an opacity and a colour. Its density falls off smoothly from the centre:

$$G(\mathbf{x}) = \exp\!\Big(-\tfrac{1}{2}(\mathbf{x}-\boldsymbol\mu)^\top \Sigma^{-1} (\mathbf{x}-\boldsymbol\mu)\Big),$$

the multivariate Gaussian familiar from any ML course, with centre $$\boldsymbol\mu \in \mathbb{R}^3$$ and $$3\times3$$ covariance $$\Sigma$$. There is no $$1/\sqrt{(2\pi)^3\lvert\Sigma\rvert}$$ normaliser: the peak is 1, and a separate opacity $$o \in (0, 1)$$ scales it.

Geometrically, the surfaces of constant $$G$$ are ellipsoids. If $$\Sigma = Q\Lambda Q^\top$$, the columns of $$Q$$ give the axes and $$\sqrt{\lambda_k}$$ give the radii. One tiny eigenvalue produces a flat pancake, which is how 3DGS covers surfaces; two tiny eigenvalues produce a needle, which is how it draws thin edges.

The difficulty lies in training. A covariance must stay positive definite ($$\mathbf{x}^\top\Sigma\,\mathbf{x} > 0$$ for every $$\mathbf{x}\neq 0$$), but a gradient step knows nothing about that constraint. Consider a pancake whose thin axis $$\mathbf n$$ has eigenvalue $$9\times10^{-4}$$, and an upstream gradient $$G_\Sigma = \partial L/\partial\Sigma$$ that pushes it to become thinner. A step of size $$\eta$$ lowers that eigenvalue by about $$\eta\,\mathbf n^\top G_\Sigma\,\mathbf n$$. If that amount exceeds $$9\times10^{-4}$$, the Gaussian acquires a negative variance and $$G(\mathbf x)$$ grows without bound away from its centre. Keeping the matrix symmetric is easy; keeping it positive definite is the hard part.

3DGS avoids the problem by never storing $$\Sigma$$ directly. It stores a log-scale vector $$\mathbf{s}\in\mathbb{R}^3$$ and a quaternion $$\mathbf{q}\in\mathbb{R}^4$$ and builds

$$\begin{gathered} \Sigma = R\,S\,S^\top R^\top, \\ S = \operatorname{diag}\big(e^{s_x}, e^{s_y}, e^{s_z}\big), \\ R = R\big(\mathbf q / \lVert\mathbf q\rVert\big). \end{gathered}$$

A one-line argument shows that this matrix is always positive definite. For any $$\mathbf{x}\neq 0$$,

$$\begin{aligned} \mathbf{x}^\top\Sigma\,\mathbf{x} &= \big(S^\top R^\top\mathbf{x}\big)^\top\big(S^\top R^\top\mathbf{x}\big) \\ &= \big\lVert S^\top R^\top \mathbf{x}\big\rVert^2 > 0, \end{aligned}$$

and the inequality is strict because $$S^\top R^\top$$ is invertible (a rotation times nonzero exponentials). Since $$SS^\top = S^2$$ is diagonal, $$\Sigma = R\,S^2 R^\top$$ is itself the eigendecomposition: the axes are the columns of $$R$$ and the radii are $$e^{s_k}$$. Any three real log-scales and any nonzero quaternion therefore describe a valid ellipsoid. The quaternion is a convenient choice for the rotation: normalising any nonzero four-vector yields a valid rotation, it avoids the gimbal-lock singularities of Euler angles, and it maps to $$R$$ in closed form (`quat_to_rotmat` in the code below).

![A 3D Gaussian is an ellipsoid whose axes are the columns of R and whose radii are e^s; building Σ = R S Sᵀ Rᵀ from a normalised quaternion q and exponentiated scales s makes it positive definite for any raw parameters]({{ '/assets/blog/3d-gaussian-splatting-explained/covariance-geometry.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each Gaussian is an ellipsoid. Its orientation comes from a rotation R and its size along each axis from an exponentiated scale. Because the covariance is assembled from these two pieces instead of being learned entry by entry, it remains a valid ellipsoid whatever values training produces.*

Colour also depends on viewpoint. Shiny surfaces change colour with the viewing direction $$\mathbf d$$, so 3DGS stores colour as spherical harmonics, a Fourier basis on the sphere: $$c(\mathbf d) = \sum_{\ell=0}^{3}\sum_{m=-\ell}^{\ell} k_{\ell m}\,Y_{\ell m}(\mathbf d)$$ per channel. Degree 3 needs $$1+3+5+7 = 16$$ coefficients per channel, or 48 for RGB, which brings the cost of one Gaussian to

$$\underbrace{3}_{\boldsymbol\mu} + \underbrace{3}_{\mathbf s} + \underbrace{4}_{\mathbf q} + \underbrace{1}_{o} + \underbrace{48}_{\text{SH}} = 59 \text{ floats}.$$

This count explains the 734 MB in the table above.

All code that follows runs on CPU in float64, so every printed check reproduces exactly. Cell 1 pins package versions and random seeds.

```python
%pip install -q --disable-pip-version-check "torch==2.13.0" "numpy==2.3.3" "matplotlib==3.10.8"
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle

SEED = 0
np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_default_dtype(torch.float64)  # float64 so gradient checks agree to ~1e-12, not float32 noise
device = "cpu"  # every experiment is tiny; CPU keeps the printed numbers identical for every reader
ARTIFACTS = Path(".blog"); ARTIFACTS.mkdir(exist_ok=True)  # arrays saved here drive the animations
print(f"torch {torch.__version__} | numpy {np.__version__} | device={device} | dtype=float64")
```
```text
torch 2.13.0+cpu | numpy 2.3.3 | device=cpu | dtype=float64
```

Cell 2 builds $$\Sigma$$ from $$(\mathbf s, \mathbf q)$$ (`log_scale` and `quat` in the code) and applies the same upstream gradient `G` twice: directly to the nine entries of $$\Sigma$$, and through the chain rule to $$(\mathbf s, \mathbf q)$$. It then checks the eigenvalue claims on 10,000 random draws.

```python
def quat_to_rotmat(quat: torch.Tensor) -> torch.Tensor:
    """Quaternion (w, x, y, z) of shape (..., 4) -> rotation matrix (..., 3, 3). Normalises first."""
    w, x, y, z = (quat / quat.norm(dim=-1, keepdim=True)).unbind(-1)
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
        2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)], dim=-1)
    return R.reshape(*quat.shape[:-1], 3, 3)

def covariance_from_params(log_scale: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """Sigma = R S S^T R^T with S = diag(exp(log_scale)): positive definite for ANY raw inputs."""
    M = quat_to_rotmat(quat) @ torch.diag_embed(torch.exp(log_scale))
    return M @ M.transpose(-1, -2)

# A thin "pancake" Gaussian and an upstream gradient dL/dSigma, as backprop through a renderer would hand us.
log_s0 = torch.log(torch.tensor([1.0, 1.0, 0.03]))
q0 = torch.tensor([0.9, 0.1, -0.3, 0.2])
n_thin = quat_to_rotmat(q0)[:, 2]                      # the pancake's thin axis
G = 0.3 * torch.outer(n_thin, n_thin) + 0.05 * torch.tensor([[1.0, 0.2, 0.0], [0.2, -1.0, 0.3], [0.0, 0.3, 0.5]])
lr = 0.01                                              # G says "be even thinner along n_thin", plus some noise

# (a) Optimise the 9 entries of Sigma directly: one plain step Sigma <- Sigma - lr * G.
Sigma_naive = covariance_from_params(log_s0, q0) - lr * G
# (b) Optimise (s, q) instead: same upstream gradient, chain rule does the rest.
log_s, q = log_s0.clone().requires_grad_(), q0.clone().requires_grad_()
(covariance_from_params(log_s, q) * G).sum().backward()  # a loss whose dL/dSigma is exactly G
with torch.no_grad():
    Sigma_factored = covariance_from_params(log_s - lr * log_s.grad, q - lr * q.grad)
print("eigenvalues before the step:     ", torch.linalg.eigvalsh(covariance_from_params(log_s0, q0)).numpy().round(5))
print("after a raw-Sigma step:          ", torch.linalg.eigvalsh(Sigma_naive).numpy().round(5))
print("after an (s, q) step:            ", torch.linalg.eigvalsh(Sigma_factored).numpy().round(5))

# 10,000 random raw parameter draws: the eigen-structure is always exactly (R, exp(2s)).
gen = torch.Generator().manual_seed(SEED)
s_draw, q_draw = 2.0 * torch.randn(10_000, 3, generator=gen), torch.randn(10_000, 4, generator=gen)
Sigmas, Rs = covariance_from_params(s_draw, q_draw), quat_to_rotmat(q_draw)
eig = torch.linalg.eigvalsh(Sigmas)
expected = torch.sort(torch.exp(2 * s_draw), dim=-1).values
axes_err = (Sigmas @ Rs - Rs * torch.exp(2 * s_draw)[:, None, :]).abs().max()  # Sigma r_k = exp(2 s_k) r_k
print(f"10,000 draws | min eigenvalue {eig.min():.3e} > 0: {bool((eig > 0).all())}")
print(f"max relative error eig vs exp(2s): {((eig - expected).abs() / expected).max():.1e} | "
      f"max |Sigma R - R S^2|: {axes_err:.1e}")
print(f"floats per Gaussian in 3DGS: 3 + 3 + 4 + 1 + 48 = {3 + 3 + 4 + 1 + 48} "
      f"-> 3M Gaussians = {3e6 * 59 * 4 / 1e6:.0f} MB in float32")
```
```text
eigenvalues before the step:      [9.e-04 1.e+00 1.e+00]
after a raw-Sigma step:           [-0.0023   0.99956  1.00039]
after an (s, q) step:             [9.00000e-04 9.98360e-01 1.00146e+00]
10,000 draws | min eigenvalue 9.105e-08 > 0: True
max relative error eig vs exp(2s): 1.1e-06 | max |Sigma R - R S^2|: 3.7e-09
floats per Gaussian in 3DGS: 3 + 3 + 4 + 1 + 48 = 59 -> 3M Gaussians = 708 MB in float32
```

A single raw step was enough to break the matrix. At learning rate 0.01 the thin eigenvalue moved from $$9\times10^{-4}$$ to $$-0.0023$$, a negative variance. Routed through $$(\mathbf s, \mathbf q)$$, the same gradient left it at $$9.0\times10^{-4}$$; that eigenvalue equals $$e^{2s_z}$$, so it can only shrink multiplicatively and never cross zero. Across 10,000 draws the smallest eigenvalue is $$9.1\times10^{-8}$$ and still positive, the eigenvalues match $$e^{2\mathbf s}$$ to a relative $$1.1\times10^{-6}$$ (float64 round-off across about 13 orders of magnitude), and $$\Sigma R = R S^2$$ holds to $$3.7\times10^{-9}$$. The final line gives the storage cost: three million Gaussians at 59 floats occupy 708 MB in float32, the same order as the paper's 734 MB.

## Projecting a 3D Gaussian onto the screen

A camera describes the world in its own coordinates. The world-to-camera transform is $$\mathbf t = W\mathbf x + \mathbf b$$ with $$W$$ a rotation, and because a linear map sends a Gaussian to another Gaussian, the covariance in camera space is $$W\Sigma W^\top$$ by the rule $$\operatorname{Cov}(A\mathbf x) = A\operatorname{Cov}(\mathbf x)A^\top$$.

The perspective divide is harder. A pinhole camera with focal lengths $$f_x, f_y$$ (in pixels) and principal point $$(c_x, c_y)$$ maps a camera-space point to the pixel

$$\pi(\mathbf t) = \begin{pmatrix} f_x\,t_x/t_z + c_x \\ f_y\,t_y/t_z + c_y \end{pmatrix}.$$

Dividing by the depth $$t_z$$ is what makes distant objects small, and it is nonlinear, so the image of a 3D Gaussian under $$\pi$$ is not exactly a 2D Gaussian. EWA splatting ([Zwicker et al., 2002](https://doi.org/10.1109/TVCG.2002.1021576)), which 3DGS adopts, replaces $$\pi$$ near the Gaussian's centre $$\mathbf t_0$$ with its first-order Taylor expansion $$\pi(\mathbf t)\approx\pi(\mathbf t_0) + J(\mathbf t-\mathbf t_0)$$. The Jacobian contains three partial derivatives per row:

$$J = \frac{\partial \pi}{\partial \mathbf t}\bigg|_{\mathbf t_0} = \begin{pmatrix} f_x/t_z & 0 & -f_x\,t_x/t_z^2 \\ 0 & f_y/t_z & -f_y\,t_y/t_z^2 \end{pmatrix}.$$

Read row by row, a sideways step moves the pixel by $$f/t_z$$, less for distant points, while the third column couples depth to screen position, more strongly away from the image centre. With $$\pi$$ now affine, the covariance rule applies once more:

$$\Sigma' = J\,W\,\Sigma\,W^\top J^\top \in \mathbb{R}^{2\times 2}.$$

This is Eq. 5 of the 3DGS paper, which takes $$J$$ to be the $$3\times3$$ Jacobian of the full projective map (including depth) and then drops the third row and column of $$\Sigma'$$; the result is identical. It is an approximation of the true footprint, and its error grows with how much $$1/t_z$$ varies across the Gaussian, roughly the ratio of its size to its depth.

The reference rasteriser then adds 0.3 to both diagonal entries of $$\Sigma'$$ so that every Gaussian covers at least about one pixel. This acts as a simple low-pass filter against aliasing. Its size, however, is fixed and ignores the zoom level, a weakness discussed later. [3DGUT (Wu et al., 2024)](https://arxiv.org/abs/2412.12507) removes the Jacobian altogether and pushes a handful of sigma points through the exact projection (an unscented transform), which also lets it handle fisheye and rolling-shutter cameras.

Cell 3 measures how good the approximation is. It projects one Gaussian with radii (0.30, 0.08, 0.45) through a 640x480 camera with $$f = 500$$ px in two ways: with the EWA formula, and by pushing 400,000 samples through the exact $$\pi$$ and measuring their covariance. It tests three placements and then a 24-step sweep toward the camera, which drives the animation further below. In the code, `perspective_jacobian` is $$J$$ and `W_rot` is $$W$$.

```python
FX = FY = 500.0; CX, CY = 320.0, 240.0  # a 640x480 pinhole camera, focal length in pixels

def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])

W_rot, b_cam = rot_y(10.0), np.array([0.2, -0.1, 0.5])  # world -> camera: t = W x + b

def project(t: np.ndarray) -> np.ndarray:
    """Exact pinhole projection of camera-space points (..., 3) to pixels (..., 2)."""
    return np.stack([FX * t[..., 0] / t[..., 2] + CX, FY * t[..., 1] / t[..., 2] + CY], -1)

def perspective_jacobian(t: np.ndarray) -> np.ndarray:
    """2x3 Jacobian of project() at camera-space point t: the first-order (EWA) approximation."""
    x, y, z = t
    return np.array([[FX / z, 0.0, -FX * x / z**2], [0.0, FY / z, -FY * y / z**2]])

def ewa_vs_monte_carlo(mu_cam: np.ndarray, Sigma: np.ndarray, n: int, rng: np.random.Generator):
    """Linearised screen covariance J W Sigma W^T J^T vs covariance of n exactly projected samples."""
    mu_world = W_rot.T @ (mu_cam - b_cam)
    J = perspective_jacobian(mu_cam)
    cov_lin = J @ W_rot @ Sigma @ W_rot.T @ J.T
    samples = rng.multivariate_normal(mu_world, Sigma, size=n) @ W_rot.T + b_cam
    samples = samples[samples[:, 2] > 0.05]  # points behind the camera have no projection
    uv = project(samples)
    cov_mc = np.cov(uv.T)
    err = np.linalg.norm(cov_lin - cov_mc) / np.linalg.norm(cov_mc)
    return project(mu_cam), cov_lin, uv.mean(0), cov_mc, uv, err

rng = np.random.default_rng(SEED)
Sigma_3d = covariance_from_params(torch.log(torch.tensor([0.30, 0.08, 0.45])),
                                  torch.tensor([0.95, 0.2, 0.15, 0.1])).numpy()
CASES = {"centre, z = 6": np.array([0.0, 0.0, 6.0]),
         "image edge, z = 6": np.array([3.4, 2.4, 6.0]),
         "close to camera, z = 1.6": np.array([0.0, 0.0, 1.6])}
results = {}
for name, mu_cam in CASES.items():
    results[name] = ewa_vs_monte_carlo(mu_cam, Sigma_3d, 400_000, rng)
    centre, cov_lin, mean_mc, cov_mc, _, err = results[name]
    print(f"{name:26s} | rel. covariance error {100 * err:5.1f}% | centre shift "
          f"{np.linalg.norm(mean_mc - centre):5.2f} px | 2D std (linear) {np.sqrt(np.linalg.eigvalsh(cov_lin)).round(1)} px")

# The 0.3 px^2 low-pass "dilation" the reference code adds to every 2D covariance.
far_centre, far_cov, *_ = ewa_vs_monte_carlo(np.array([0.0, 0.0, 60.0]), 0.02**2 * np.eye(3), 1000, rng)
print(f"tiny far Gaussian: 2D std {np.sqrt(far_cov[0, 0]):.2f} px -> {np.sqrt(far_cov[0, 0] + 0.3):.2f} px after +0.3 on the diagonal")

# Sweep for the animation: slide from the centre towards the edge and the camera while rotating.
sweep = {"mu_cam": [], "centre": [], "cov_lin": [], "mean_mc": [], "cov_mc": [], "uv": [], "err": []}
for k, s in enumerate(np.linspace(0, 1, 24)):
    mu_cam = (1 - s) * np.array([0.0, 0.0, 6.0]) + s * np.array([2.2, 1.4, 2.2])
    half = 0.5 * math.pi * s  # rotate the ellipsoid about the camera's y axis as it slides
    Sig = covariance_from_params(torch.log(torch.tensor([0.30, 0.08, 0.45])),
                                 torch.tensor([math.cos(half), 0.0, math.sin(half), 0.0])).numpy()
    c, cl, mm, cm, uv, err = ewa_vs_monte_carlo(mu_cam, Sig, 100_000, rng)
    for key, val in zip(sweep, (mu_cam, c, cl, mm, cm, uv[:2000], err)):
        sweep[key].append(val)
np.savez_compressed(ARTIFACTS / "ewa_projection.npz", **{k: np.array(v) for k, v in sweep.items()})
print("sweep rel. error (%):", " ".join(f"{100 * e:.1f}" for e in sweep["err"][::4]))

def draw_cov_ellipse(ax, centre, cov, **kw) -> None:
    vals, vecs = np.linalg.eigh(cov)
    angle = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse(centre, 4 * math.sqrt(vals[1]), 4 * math.sqrt(vals[0]), angle=angle, fill=False, **kw))

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (name, (centre, cov_lin, mean_mc, cov_mc, uv, err)) in zip(axes, results.items()):
    ax.scatter(uv[:3000, 0], uv[:3000, 1], s=1, alpha=0.25, color="gray")
    draw_cov_ellipse(ax, mean_mc, cov_mc, ls="--", lw=2, color="black", label="exact projection (2σ, Monte Carlo)")
    draw_cov_ellipse(ax, centre, cov_lin, lw=2, color="tab:orange", label="EWA: J W Σ Wᵀ Jᵀ (2σ)")
    ax.set_title(f"{name}  (error {100 * err:.1f}%)"); ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xlabel("u (px)"); ax.set_ylabel("v (px)")
    span = 2.6 * math.sqrt(np.linalg.eigvalsh(cov_mc).max())
    ax.set_xlim(mean_mc[0] - span, mean_mc[0] + span); ax.set_ylim(mean_mc[1] + span, mean_mc[1] - span)
axes[0].legend(loc="lower left", fontsize=8)
plt.tight_layout(); plt.show()
```
```text
centre, z = 6              | rel. covariance error   1.9% | centre shift  1.17 px | 2D std (linear) [15.5 28.7] px
image edge, z = 6          | rel. covariance error   2.2% | centre shift  1.88 px | 2D std (linear) [22.8 32.1] px
close to camera, z = 1.6   | rel. covariance error  35.6% | centre shift 19.26 px | 2D std (linear) [ 58.  107.5] px
tiny far Gaussian: 2D std 0.17 px -> 0.57 px after +0.3 on the diagonal
sweep rel. error (%): 2.8 1.4 0.8 2.5 7.3 18.5
```
![Output of cell 3]({{ '/assets/blog/3d-gaussian-splatting-explained/cell-03-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each panel shows where the samples of one 3D Gaussian land on the image (grey dots). The dashed black ellipse marks their true spread; the orange ellipse is the EWA shortcut. Far from the camera the two coincide. Close to the camera the shortcut comes out too small and in the wrong place.*

At depth 6 the approximation holds wherever the Gaussian sits: 1.9% error at the image centre and 2.2% at the edge. At depth 1.6 the error rises to 35.6%, and the right panel shows why: the exact footprint (dashed) is larger, lopsided and centred 19 px away, because the near half of the Gaussian is magnified more than the far half. Contrary to the initial expectation that the image edge would be the weak spot, screen position barely matters. What breaks EWA is a Gaussian that is large relative to its depth. The printed sweep values confirm this, staying between 0.8% and 2.8% while the Gaussian is far away and reaching 18.5% as it nears the camera; the animation below follows the sweep to its closest position, where the error passes 30%. The last printed line shows the dilation at work: a footprint with a standard deviation of 0.17 px is drawn with 0.57 px.

![A 3D Gaussian slides from depth 6 toward the camera while rotating: its exact projected footprint (dashed white) and the EWA ellipse J W Σ Wᵀ Jᵀ (orange) coincide while it is far away, with a covariance error under 3%, and pull apart as it approaches, reaching about 33%]({{ '/assets/blog/3d-gaussian-splatting-explained/ewa-projection.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*On the left, seen from above, a 3D Gaussian (teal) moves toward the camera and out toward the edge of its field of view, ending partly outside the image. The right side shows where it lands on the image, with the true footprint as a dashed white outline and the EWA approximation in orange. Far away, they agree. As the Gaussian comes close they drift apart, and the error counter rises.*

## Blending the splats, and why gradients flow through it

With every Gaussian projected to a 2D mean $$\boldsymbol\mu'_i$$ and covariance $$\Sigma'_i$$, the opacity it contributes at pixel $$\mathbf p$$ is

$$\alpha_i(\mathbf p) = o_i \exp\!\Big(-\tfrac12(\mathbf p-\boldsymbol\mu'_i)^\top\Sigma_i'^{-1}(\mathbf p-\boldsymbol\mu'_i)\Big),$$

and with the Gaussians sorted front to back, the pixel colour is the NeRF formula from earlier plus whatever light reaches the background:

$$\begin{gathered} C(\mathbf p) = \sum_{i=1}^{N} \mathbf c_i\,\alpha_i\,T_i + T_{N+1}\,\mathbf c_{\text{bg}}, \\ T_i = \prod_{j<i}(1-\alpha_j). \end{gathered}$$

The reference code adds two safeguards: at each pixel it skips Gaussians with $$\alpha_i < 1/255$$, and it clamps $$\alpha_i$$ to at most 0.99.

For the gradient, $$\alpha_k$$ enters $$C$$ in two places: in its own term $$\mathbf c_k\alpha_kT_k$$, and through the factor $$(1-\alpha_k)$$ inside $$T_i$$ for every splat behind it, so that $$\partial T_i/\partial\alpha_k = -T_i/(1-\alpha_k)$$ for $$i > k$$, the background included. Combining the two:

$$\begin{gathered} \frac{\partial C}{\partial \alpha_k} = \mathbf c_k\,T_k \;-\; \frac{S_k}{1-\alpha_k}, \\ S_k = \sum_{i>k}\mathbf c_i\,\alpha_i\,T_i + T_{N+1}\,\mathbf c_{\text{bg}}. \end{gathered}$$

Making splat $$k$$ more opaque adds its own colour but dims everything behind it, and $$S_k$$ is the colour accumulated behind it. The chain rule carries this gradient on to $$o_k$$, $$\boldsymbol\mu'_k$$ and $$\Sigma'_k$$, and back through the projection to $$\boldsymbol\mu$$, $$\mathbf s$$ and $$\mathbf q$$.

The same structure explains why the CUDA backward pass runs back to front. Storing every $$T_i$$ for every pixel would be costly in memory, so the implementation keeps only the final $$T_{N+1}$$ and walks the list in reverse, recovering $$T_k = T_{k+1}/(1-\alpha_k)$$ while accumulating $$S_k$$. The 0.99 clamp keeps that division numerically safe.

Cell 4 builds the 2D renderer used from this point on. `splat_alphas` computes $$\alpha_i(\mathbf p)$$ with the skip and the clamp (each 2D Gaussian is parameterised by log-scales and an angle $$\theta$$, so it is valid by construction), and `composite` blends onto a white background with `torch.cumprod`. The cell then checks the gradient formula against autograd at the pixel covered by the most splats and replays the back-to-front recovery.

```python
H = W = 96
BACKGROUND = torch.ones(3)  # white canvas: whatever light survives every splat lands here
xs, ys = torch.meshgrid(torch.arange(W) + 0.5, torch.arange(H) + 0.5, indexing="xy")
PIXELS = torch.stack([xs, ys], -1).reshape(-1, 2)  # (H*W, 2) pixel centres as (x, y)

def init_gaussians(n: int, seed: int = SEED) -> dict[str, torch.Tensor]:
    """Random 2D Gaussians: centre, log-scales, rotation angle, colour logits, opacity logit, fixed depth."""
    g = torch.Generator().manual_seed(seed)
    return {"mu": torch.rand(n, 2, generator=g) * W,
            "log_scale": math.log(4.0) + 0.3 * torch.randn(n, 2, generator=g),
            "theta": torch.rand(n, generator=g) * math.pi,
            "color_logit": 0.1 * torch.randn(n, 3, generator=g),
            "opacity_logit": torch.zeros(n),           # sigmoid(0) = 0.5
            "depth": torch.rand(n, generator=g)}      # fixed: sets the blend order, never trained

def precision_2d(log_scale: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Inverse covariance R S^-2 R^T of each 2D Gaussian, shape (N, 2, 2)."""
    c, s = torch.cos(theta), torch.sin(theta)
    R = torch.stack([c, -s, s, c], -1).reshape(-1, 2, 2)
    return R @ torch.diag_embed(torch.exp(-2 * log_scale)) @ R.transpose(1, 2)

def splat_alphas(g: dict[str, torch.Tensor], pixels: torch.Tensor = PIXELS):
    """alpha[p, i] = opacity_i * G_i(pixel p), with 3DGS's clamp at 0.99 and skip below 1/255; front-to-back order."""
    order = torch.argsort(g["depth"])                                     # sort once by (fixed) depth
    mu, P_inv = g["mu"][order], precision_2d(g["log_scale"][order], g["theta"][order])
    dx, dy = pixels[:, :1] - mu[:, 0], pixels[:, 1:] - mu[:, 1]           # (P, N) offsets
    maha = P_inv[:, 0, 0] * dx**2 + 2 * P_inv[:, 0, 1] * dx * dy + P_inv[:, 1, 1] * dy**2
    alpha = (torch.sigmoid(g["opacity_logit"][order]) * torch.exp(-0.5 * maha)).clamp(max=0.99)
    return alpha * (alpha >= 1 / 255), torch.sigmoid(g["color_logit"][order])

def composite(alpha: torch.Tensor, color: torch.Tensor):
    """Front-to-back blending C = sum_i c_i alpha_i T_i + T_final * background. Returns (P, 3) and T (P, N+1)."""
    T = torch.cat([torch.ones(alpha.shape[0], 1), torch.cumprod(1 - alpha, 1)], 1)  # T_i = prod_{j<i}(1 - alpha_j)
    return (alpha * T[:, :-1]) @ color + T[:, -1:] * BACKGROUND, T

def render(g: dict[str, torch.Tensor]) -> torch.Tensor:
    return composite(*splat_alphas(g))[0].reshape(H, W, 3)

params0 = init_gaussians(150)
alpha, color = (t.detach() for t in splat_alphas(params0))
pix = int((alpha > 0.05).sum(1).argmax())  # the pixel covered by the most splats
a = alpha[pix].clone().requires_grad_()
w_rgb = torch.tensor([0.2, 0.7, 0.1])       # any fixed weighting turns the RGB pixel into a scalar loss
out, T = composite(a[None], color)
(out[0] @ w_rgb).backward()

# Hand-derived: dC/dalpha_k = c_k T_k - S_k / (1 - alpha_k), S_k = everything behind splat k (incl. background).
c_w, T_f, a_f = color @ w_rgb, T[0].detach(), a.detach()
contrib = c_w * a_f * T_f[:-1]
S_behind = torch.flip(torch.cumsum(torch.flip(contrib, [0]), 0), [0]) - contrib + T_f[-1] * (BACKGROUND @ w_rgb)
grad_formula = c_w * T_f[:-1] - S_behind / (1 - a_f)

# Backward pass trick: keep only the final T, recover each T_k walking back-to-front.
T_back = torch.empty_like(T_f); T_back[-1] = T_f[-1]
for k in range(len(a_f) - 1, -1, -1):
    T_back[k] = T_back[k + 1] / (1 - a_f[k])

print(f"pixel {pix} (x={pix % W}, y={pix // W}): {int((a_f > 0).sum())} of {len(a_f)} splats contribute, "
      f"final T = {T_f[-1]:.4f}")
print(f"max |autograd - formula| dC/dalpha: {(a.grad - grad_formula).abs().max():.1e}")
print(f"max |T forward - T recovered back-to-front|: {(T_back - T_f).abs().max():.1e}")
print(f"front-most 3 splats  dC/dalpha = {a.grad[a_f > 0][:3].numpy().round(4)}")
img0 = render(params0)
print(f"rendered image: {tuple(img0.shape)}, values in [{img0.min():.3f}, {img0.max():.3f}]")
```
```text
pixel 6684 (x=60, y=69): 17 of 150 splats contribute, final T = 0.1384
max |autograd - formula| dC/dalpha: 1.1e-16
max |T forward - T recovered back-to-front|: 2.8e-17
front-most 3 splats  dC/dalpha = [-0.0763 -0.0927 -0.1012]
rendered image: (96, 96, 3), values in [0.504, 0.998]
```

At pixel (60, 69), 17 of the 150 random Gaussians contribute and 13.8% of the light reaches the background. Autograd and the formula agree to $$1.1\times10^{-16}$$, which is float64 precision, and the back-to-front walk recovers every $$T_k$$ to $$2.8\times10^{-17}$$. The front splats have negative gradients. Being mid-grey, they hide brighter content behind them, the white background included.

## Building a 2D splatter that adds Gaussians where they are needed

Gradient descent can move, stretch and recolour a fixed set of Gaussians, but it cannot change how many there are, so regions with too few Gaussians stay blurry. The adaptive density control (ADC) of 3DGS uses the positional gradient as its signal: a Gaussian whose centre the loss keeps pulling hard is trying to cover detail it cannot represent alone. For Gaussians whose average view-space positional gradient exceeds $$\tau_{\text{pos}} = 0.0002$$, the paper

- clones small ones (under-reconstruction), creating a copy of the same size and moving it in the direction of the positional gradient;
- splits large ones (over-reconstruction) into two children sampled from the parent, with scales divided by $$\phi = 1.6$$;
- prunes near-transparent ones, and every 3000 iterations resets all opacities close to zero so that unnecessary Gaussians fade out and are removed.

The paper densifies every 100 iterations. The toy version here densifies once, at step 150 of 300. It sums each centre's gradient norm over the previous 50 steps, marks the top half as hot, clones hot Gaussians whose largest scale is at most 3 px, splits the rest, and prunes those below opacity 0.005. Its clones are placed directly on top of their parents and separated by the following optimisation steps. At step 150 the run also branches into a copy with ADC and a copy that keeps its 150 Gaussians, so the two can be compared. The loss is plain L1, whereas the paper uses $$0.8\,\mathcal L_1 + 0.2\,\mathcal L_{\text{D-SSIM}}$$.

Cell 5 draws the 96x96 target with matplotlib (two discs, a thin bar, a sharp triangle and the text "3DGS"), trains every parameter except the fixed depths with Adam, and saves the frames for the animation at the top of the article. One simplification: after densification the toy starts a fresh Adam state, whereas the reference implementation extends the existing one.

```python
def make_target(size: int = H) -> torch.Tensor:
    """A sharp procedural test image: two discs, a thin rotated bar, a hard-cornered triangle and text."""
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(0, size); ax.set_ylim(size, 0); ax.axis("off")
    ax.add_patch(Circle((22, 22), 14, color="#d62728"))
    ax.add_patch(Circle((52, 19), 9, color="#1f77b4"))
    ax.add_patch(Rectangle((10, 50), 76, 2.5, angle=-18, color="#2ca02c"))
    ax.add_patch(Polygon([(66, 5), (92, 5), (92, 42)], color="#9467bd"))
    ax.text(6, 89, "3DGS", fontsize=18, fontweight="bold", color="black")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.0
    plt.close(fig)
    return torch.tensor(img)

TRAINABLE = {"mu": 0.25, "log_scale": 0.02, "theta": 0.02, "color_logit": 0.05, "opacity_logit": 0.05}  # Adam lrs

def make_optimizer(g: dict[str, torch.Tensor]) -> torch.optim.Adam:
    return torch.optim.Adam([{"params": [g[k]], "lr": lr} for k, lr in TRAINABLE.items()])

def densify(g: dict[str, torch.Tensor], grad_norm: torch.Tensor, gen: torch.Generator,
            split_px: float = 3.0, prune_below: float = 0.005):
    """One round of adaptive density control: clone small hot Gaussians, split large hot ones, prune faint ones."""
    g = {k: v.detach() for k, v in g.items()}
    hot = grad_norm >= grad_norm.quantile(0.5)   # toy: top half by positional gradient (paper: fixed threshold)
    big = torch.exp(g["log_scale"]).max(1).values > split_px
    clone, split = hot & ~big, hot & big
    children = []
    for _ in range(2):                           # each split parent becomes two children sampled inside it
        child = {k: v[split].clone() for k, v in g.items()}
        c, s = torch.cos(child["theta"]), torch.sin(child["theta"])
        local = torch.exp(child["log_scale"]) * torch.randn(int(split.sum()), 2, generator=gen)
        child["mu"] = child["mu"] + torch.stack([c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1]], -1)
        child["log_scale"] = child["log_scale"] - math.log(1.6)
        child["depth"] = child["depth"] + 1e-4 * torch.rand(int(split.sum()), generator=gen)
        children.append(child)
    clones = {k: v[clone].clone() for k, v in g.items()}
    clones["depth"] = clones["depth"] + 1e-4 * torch.rand(int(clone.sum()), generator=gen)
    new = {k: torch.cat([g[k][~split], clones[k], children[0][k], children[1][k]]) for k in g}
    keep = torch.sigmoid(new["opacity_logit"]) >= prune_below
    stats = {"hot": int(hot.sum()), "cloned": int(clone.sum()), "split": int(split.sum()), "pruned": int((~keep).sum()),
             "new_mu": torch.cat([clones["mu"], children[0]["mu"], children[1]["mu"]])}
    return {k: v[keep].clone() for k, v in new.items()}, stats

def psnr(img: torch.Tensor, ref: torch.Tensor) -> float:
    return float(-10 * torch.log10(((img - ref) ** 2).mean()))

STEPS, DENSIFY_AT, ACCUM_WINDOW = 300, 150, 50

def trainable(g: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone().requires_grad_(k in TRAINABLE) for k, v in g.items()}

def optimise(g, opt, target, steps: range, curve: list, frames: dict | None, grad_accum: torch.Tensor | None = None):
    """Adam steps on an L1 photometric loss; optionally accumulate each centre's positional-gradient norm."""
    for step in steps:
        img = render(g)
        loss = (img - target).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        curve.append(psnr(img.detach(), target))
        if grad_accum is not None and step > DENSIFY_AT - ACCUM_WINDOW:
            grad_accum += g["mu"].grad.norm(dim=1)          # how hard each centre is being pulled
        if frames is not None and step % 10 == 0:
            frames[step] = {k: v.detach().numpy().copy() for k, v in g.items()}
        if step % 50 == 0:
            print(f"  step {step:3d} | N = {len(g['mu']):3d} | PSNR {curve[-1]:.2f} dB")

target = make_target()
frames, curve_shared = {0: {k: v.numpy() for k, v in params0.items()}}, []
g = trainable(params0); opt = make_optimizer(g); grad_accum = torch.zeros(150)
print(f"shared warm-up, steps 1-{DENSIFY_AT} (both runs are identical up to here):")
optimise(g, opt, target, range(1, DENSIFY_AT + 1), curve_shared, frames, grad_accum)

# Branch A: keep the same 150 Gaussians and the same Adam state.
g_fixed = trainable(g); opt_fixed = make_optimizer(g_fixed); opt_fixed.load_state_dict(opt.state_dict())
curve_fixed = list(curve_shared)
print("A) fixed 150 Gaussians:")
optimise(g_fixed, opt_fixed, target, range(DENSIFY_AT + 1, STEPS + 1), curve_fixed, None)

# Branch B: one round of adaptive density control, then continue.
before_adc = render(g).detach()
g_adc, stats = densify(g, grad_accum, torch.Generator().manual_seed(SEED))
g_adc = trainable(g_adc); opt_adc = make_optimizer(g_adc)  # fresh Adam state for the new set (paper extends it)
after_adc, curve_adc = render(g_adc).detach(), list(curve_shared)
print(f"B) ADC at step {DENSIFY_AT}: {stats['hot']} hot -> {stats['cloned']} cloned, {stats['split']} split into 2, "
      f"{stats['pruned']} pruned | N: 150 -> {len(g_adc['mu'])}")
optimise(g_adc, opt_adc, target, range(DENSIFY_AT + 1, STEPS + 1), curve_adc, frames)
print(f"final PSNR: with ADC {curve_adc[-1]:.2f} dB vs fixed 150 {curve_fixed[-1]:.2f} dB")

# Do the new Gaussians land on thin and sharp features? Edge mask = large image gradient, dilated by 1 px.
lum = target.mean(-1)
edge = (lum[1:-1, 2:] - lum[1:-1, :-2]).abs() + (lum[2:, 1:-1] - lum[:-2, 1:-1]).abs() > 0.2
edge = F.max_pool2d(F.pad(edge.double(), (1, 1, 1, 1))[None, None], 3, 1, 1)[0, 0] > 0
xy = stats["new_mu"].round().long().clamp(0, W - 1)
print(f"new Gaussians on edges/thin features: {100 * edge[xy[:, 1], xy[:, 0]].double().mean():.0f}% "
      f"(edges cover {100 * edge.double().mean():.0f}% of the image)")

np.savez_compressed(ARTIFACTS / "splat_timelapse.npz", target=target.numpy(), psnr=np.array(curve_adc),
                    psnr_fixed=np.array(curve_fixed), densify_at=DENSIFY_AT,
                    **{f"s{step:04d}_{k}": v for step, fr in frames.items() for k, v in fr.items()})

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
panels = [("target", target), ("init (150)", img0.detach()), (f"step {DENSIFY_AT}, before ADC", before_adc),
          (f"right after ADC ({len(g_adc['mu'])})", after_adc), (f"final, ADC ({curve_adc[-1]:.1f} dB)", render(g_adc).detach())]
for ax, (title, img) in zip(axes.flat, panels):
    ax.imshow(img.clamp(0, 1).numpy()); ax.set_title(title); ax.axis("off")
ax = axes.flat[5]
ax.plot(curve_adc, label=f"ADC at step {DENSIFY_AT}"); ax.plot(curve_fixed, label="fixed 150 Gaussians")
ax.axvline(DENSIFY_AT, color="gray", ls=":"); ax.set_xlabel("step"); ax.set_ylabel("PSNR (dB)"); ax.legend()
plt.tight_layout(); plt.show()
```
```text
shared warm-up, steps 1-150 (both runs are identical up to here):
  step  50 | N = 150 | PSNR 14.60 dB
  step 100 | N = 150 | PSNR 18.11 dB
  step 150 | N = 150 | PSNR 18.87 dB
A) fixed 150 Gaussians:
  step 200 | N = 150 | PSNR 19.42 dB
  step 250 | N = 150 | PSNR 20.09 dB
  step 300 | N = 150 | PSNR 20.55 dB
B) ADC at step 150: 75 hot -> 13 cloned, 62 split into 2, 0 pruned | N: 150 -> 225
  step 200 | N = 225 | PSNR 22.67 dB
  step 250 | N = 225 | PSNR 24.72 dB
  step 300 | N = 225 | PSNR 25.32 dB
final PSNR: with ADC 25.32 dB vs fixed 150 20.55 dB
new Gaussians on edges/thin features: 66% (edges cover 37% of the image)
```
![Output of cell 5]({{ '/assets/blog/3d-gaussian-splatting-explained/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Top row, left to right: the target image, the 150 random starting Gaussians, and the result just before densification. Bottom row: the image immediately after Gaussians are added, the final result, and the quality curve (PSNR, where higher is better) for the run with densification (blue) and the run without it (orange).*

Both runs reach 18.87 dB at step 150. ADC then marks 75 Gaussians as hot, clones 13, splits 62 and prunes none, taking the count from 150 to 225. PSNR immediately drops to about 13.5 dB, visible as the dip in the curve: each clone stacks a second, identical splat on its parent, making that region more opaque, and the split children start small and scattered. Within 50 steps the ADC run overtakes the fixed one (22.67 vs 19.42 dB), and it finishes at 25.32 vs 20.55 dB with the letters and the thin bar rendered sharply. The new Gaussians went to the difficult parts of the image: 66% of them sit on edges and thin features, which cover 37% of the image. This comparison does not separate placement from count, since a stricter control would start from 225 Gaussians; the edge statistic is the evidence that placement matters.

## Why the renderer is fast on a GPU

The renderer in the previous section evaluated every Gaussian at every pixel. At 1080p with three million Gaussians, that would be about $$6\times10^{12}$$ evaluations per frame. NeRF faces the mirror-image problem of marching every ray through empty space. The 3DGS rasteriser instead draws only what exists, only where it is, and organises the work around the GPU (Sec. 6 of the paper and `forward.cu`):

1. Cull and project the Gaussians whose 99% confidence region meets the view frustum, computing $$\boldsymbol\mu'$$ and $$\Sigma'$$ with EWA.
2. Bound each one with a square box of radius $$\lceil 3\sqrt{\lambda_{\max}(\Sigma')}\,\rceil$$ pixels.
3. Duplicate it once for every 16x16-pixel tile the box touches.
4. Key each copy with 64 bits: the tile index in the upper 32 and the float32 bits of its depth in the lower 32. Positive IEEE-754 floats sort like their bit patterns, so an integer sort is a depth sort.
5. Sort once with a GPU radix sort (CUB). Because the tile index sits in the high bits, the output comes out grouped by tile and depth-sorted within each tile.
6. Find each tile's contiguous range in the sorted list.
7. Blend with one 16x16 thread block per tile and one thread per pixel: load the range into shared memory in batches, composite front to back, skip $$\alpha < 1/255$$, clamp at 0.99, and stop once $$T$$ would drop below $$10^{-4}$$.

Every pixel in a tile reads the same list in the same order, so loads are shared and threads stay in lockstep, which is the access pattern GPUs handle best.

![The 3DGS loop: Gaussians are culled and projected with EWA, duplicated per 16x16 tile, keyed by tile and depth, radix-sorted once and blended per tile with early stopping; the rendered image is compared with the photo, gradients flow back to front, Adam updates the Gaussians and adaptive density control clones, splits and prunes every 100 iterations]({{ '/assets/blog/3d-gaussian-splatting-explained/3dgs-pipeline.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The complete 3DGS loop. The top row renders an image: the Gaussians are projected, assigned to screen tiles, sorted once and blended tile by tile in parallel. The bottom row trains the model: the image is compared with a real photograph, gradients flow back, the Gaussians are updated, and every 100 iterations Gaussians are added or removed.*

Cell 6 runs steps 2 to 7 in NumPy on the 225 Gaussians trained in cell 5: `bin_and_sort`, checked against a lexicographic sort on tile and depth, and `render_tiles`, with one loop iteration standing in for one thread block. A flat 2D scene rarely becomes opaque, so the cell adds a clearly labelled stress test: six copies of the scene stacked in depth at opacity 0.95, standing in for the several surfaces a ray crosses in a 3D scene.

```python
TILE, TILES_X, TILES_Y = 16, W // 16, H // 16

def bin_and_sort(mu: np.ndarray, prec: np.ndarray, depth: np.ndarray) -> dict[str, np.ndarray]:
    """Duplicate each Gaussian once per tile its 3-sigma box touches; key = (tile_id << 32) | depth bits; sort once."""
    radius = np.ceil(3 * np.sqrt(np.linalg.eigvalsh(np.linalg.inv(prec))[:, -1]))   # px, along the longest axis
    lo = np.clip(np.floor((mu - radius[:, None]) / TILE), 0, [TILES_X, TILES_Y]).astype(int)
    hi = np.clip(np.ceil((mu + radius[:, None]) / TILE), 0, [TILES_X, TILES_Y]).astype(int)
    gauss_ids = np.repeat(np.arange(len(mu)), (hi - lo).prod(1))
    tile_ids = np.concatenate([(ty * TILES_X + tx).ravel() for (x0, y0), (x1, y1) in zip(lo, hi)
                               for ty, tx in [np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing="ij")]])
    depth_bits = depth.astype(np.float32).view(np.uint32).astype(np.uint64)       # positive floats sort like uints
    keys = (tile_ids.astype(np.uint64) << np.uint64(32)) | depth_bits[gauss_ids]
    order = np.argsort(keys, kind="stable")                                       # stands in for the GPU radix sort
    assert np.array_equal(order, np.lexsort((depth.astype(np.float32)[gauss_ids], tile_ids)))
    sorted_tiles = tile_ids[order]
    return {"lo": lo, "hi": hi, "keys": keys, "order": order, "sorted_gauss": gauss_ids[order],
            "starts": np.searchsorted(sorted_tiles, np.arange(TILES_X * TILES_Y), "left"),
            "ends": np.searchsorted(sorted_tiles, np.arange(TILES_X * TILES_Y), "right")}

def render_tiles(mu, prec, opac, rgb, binned):
    """One 'thread block' per tile, one 'thread' per pixel: skip alpha < 1/255, clamp 0.99, stop once T < 1e-4."""
    image, evaluated, listed, traces = np.zeros((H, W, 3)), np.zeros((H, W)), np.zeros((H, W)), {}
    for t in range(TILES_X * TILES_Y):
        ids = binned["sorted_gauss"][binned["starts"][t]:binned["ends"][t]]
        ty, tx = divmod(t, TILES_X)
        py, px = (a.ravel() for a in np.mgrid[ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE])
        d = np.stack([px + 0.5, py + 0.5], -1)[None] - mu[ids][:, None]          # (n, 256, 2)
        alpha = np.minimum(0.99, opac[ids][:, None] * np.exp(-0.5 * np.einsum("npi,nij,npj->np", d, prec[ids], d)))
        alpha = np.where(alpha < 1 / 255, 0.0, alpha)
        T = np.vstack([np.ones((1, 256)), np.cumprod(1 - alpha, 0)])             # T[k] = transmittance before splat k
        done = T[1:] < 1e-4                                                      # splat k would push T below 1e-4
        k_stop = np.where(done.any(0), done.argmax(0), len(ids)) if len(ids) else np.zeros(256, int)
        weight = alpha * T[:-1] * (np.arange(len(ids))[:, None] < k_stop)          # only splats before the stop blend
        image[py, px] = weight.T @ rgb[ids] + T[k_stop, np.arange(256)][:, None]  # + leftover light on white
        evaluated[py, px], listed[py, px] = np.minimum(k_stop + 1, len(ids)), len(ids)
        traces[t] = (ids, alpha, T, k_stop)
    return image, evaluated, listed, traces

g_np = {k: v.detach().numpy() for k, v in g_adc.items()}
prec = precision_2d(g_adc["log_scale"].detach(), g_adc["theta"].detach()).numpy()
opac, rgb = 1 / (1 + np.exp(-g_np["opacity_logit"])), 1 / (1 + np.exp(-g_np["color_logit"]))
K = 6  # stress test: K stacked copies at increasing depth, opacity 0.95, like K surfaces behind each other in 3D
scenes = {"trained 2D scene": (g_np["mu"], prec, g_np["depth"], opac, rgb),
          f"stress test: {K} stacked layers, opacity 0.95": (np.tile(g_np["mu"], (K, 1)), np.tile(prec, (K, 1, 1)),
              np.concatenate([g_np["depth"] + layer for layer in range(K)]), np.full(K * len(opac), 0.95), np.tile(rgb, (K, 1)))}
for name, (mu_s, prec_s, depth_s, opac_s, rgb_s) in scenes.items():
    binned = bin_and_sort(mu_s, prec_s, depth_s)
    image, evaluated, listed, traces = render_tiles(mu_s, prec_s, opac_s, rgb_s, binned)
    print(f"[{name}] {len(mu_s)} Gaussians -> {len(binned['keys'])} keys "
          f"({len(binned['keys']) / len(mu_s):.2f} tiles each) | splats per pixel: dense {len(mu_s)}, "
          f"in tile list {listed.mean():.1f}, evaluated {evaluated.mean():.1f} "
          f"({100 * (1 - evaluated.sum() / listed.sum()):.0f}% skipped by early stop)")
    if name.startswith("trained"):
        trained_binned, trained_image = binned, image
        print(f"  max |tile render - dense render from cell 5|: {np.abs(image - render(g_adc).detach().numpy()).max():.1e}")

# One pixel to animate: the pixel in the busiest stress-test tile that stops earliest.
busy = int(np.argmax(binned["ends"] - binned["starts"]))
ids, alpha_t, T_t, k_stop_t = traces[busy]
px_local = int(np.argmin(np.where(k_stop_t < len(ids), k_stop_t, 10**9)))
print(f"busiest stress-test tile: {len(ids)} splats in its list; one pixel stops after blending {k_stop_t[px_local]}")
np.savez_compressed(ARTIFACTS / "tile_sort.npz", mu=g_np["mu"], prec=prec, depth=g_np["depth"], image=trained_image,
                    **{f"trained_{k}": v for k, v in trained_binned.items()}, busy_tile=busy, n_list=len(ids),
                    pixel_alpha=alpha_t[:, px_local], pixel_T=T_t[:, px_local], pixel_k_stop=k_stop_t[px_local])

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5))
ax0.imshow(np.clip(trained_image, 0, 1), extent=(0, W, H, 0))
for k in range(1, TILES_X):
    ax0.axvline(k * TILE, color="0.45", lw=0.8); ax0.axhline(k * TILE, color="0.45", lw=0.8)
for t, (s, e) in enumerate(zip(trained_binned["starts"], trained_binned["ends"])):
    ty, tx = divmod(t, TILES_X)
    ax0.text(tx * TILE + 8, ty * TILE + 8, str(e - s), ha="center", va="center", fontsize=8,
             bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.7, lw=0))
ax0.set_title("trained scene: splats in each 16x16 tile's sorted list"); ax0.axis("off")
ax1.semilogy(np.arange(len(ids) + 1), np.maximum(T_t[:, px_local], 1e-12), marker=".", label="transmittance T before splat k")
ax1.axhline(1e-4, color="red", ls="--", label="early stop at T < 1e-4")
ax1.axvline(k_stop_t[px_local], color="gray", ls=":", label=f"stop: {k_stop_t[px_local]} of {len(ids)} splats blended")
ax1.set_xlabel("splat k in front-to-back order"); ax1.set_ylabel("T"); ax1.legend()
ax1.set_title(f"one pixel, stress test ({K} stacked layers)")
plt.tight_layout(); plt.show()
```
```text
[trained 2D scene] 225 Gaussians -> 1279 keys (5.68 tiles each) | splats per pixel: dense 225, in tile list 35.5, evaluated 35.5 (0% skipped by early stop)
  max |tile render - dense render from cell 5|: 1.2e-03
[stress test: 6 stacked layers, opacity 0.95] 1350 Gaussians -> 7674 keys (5.68 tiles each) | splats per pixel: dense 1350, in tile list 213.2, evaluated 186.0 (13% skipped by early stop)
busiest stress-test tile: 360 splats in its list; one pixel stops after blending 139
```
![Output of cell 6]({{ '/assets/blog/3d-gaussian-splatting-explained/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the trained image divided into 16x16-pixel tiles, with the number of Gaussians each tile has to process. Right: for one pixel in the stress test, the fraction of light still getting through (T, on a log scale) as splats are blended front to back. The pixel stops just before its T would cross the red line.*

Tiling does most of the work. The 225 Gaussians become 1,279 keys (5.68 tiles each), and a pixel's list holds 35.5 splats instead of 225, a 6.3x reduction. The tiled render matches the dense one to $$1.2\times10^{-3}$$; the gap is light from Gaussian tails outside the 3-sigma box, where $$G \le e^{-4.5}$$. Early termination never fired on the flat scene. In the stress test it skips 13% of the work (186.0 of 213.2 splats evaluated per pixel), and the right plot shows one pixel's $$T$$ stepping down layer by layer until the 140th splat would push it below $$10^{-4}$$, so that pixel stops after blending 139 of its 360 splats. The benefit of early stopping therefore grows with the number of surfaces a ray crosses. The left panel also reveals a different cost, load imbalance: busy tiles hold up to 60 splats and background tiles about 20, and a thread block runs as long as its list.

![Ten Gaussians from the busiest 16x16-pixel tile are duplicated into every tile their 3-sigma boxes touch and one tile's (tile \| depth) keys sort into depth order; then, in a 6-layer stress test, one pixel's transmittance bar falls from 1 until the next splat would take it below the 1e-4 line, so the pixel stops after blending 139 of its tile's 360 splats and the remaining 221 are never blended]({{ '/assets/blog/3d-gaussian-splatting-explained/tile-sort-early-exit.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*First, ten Gaussians from the busiest tile are copied into every tile they overlap, and the per-tile counters fill in. Next, one tile's entries, each labelled with its tile and depth, are sorted front to back. Finally, in the stacked stress test, one pixel (the small red square on the image) blends its splats in order (blue squares) while its transmittance bar falls; as soon as the next splat would take the bar below the red line, the pixel stops and the remaining splats (grey) are never blended.*

## Where the method falls short

Popping comes from the sort. Each Gaussian receives a single depth, that of its centre, but the true order along a ray depends on where the ray crosses each ellipsoid. When two overlapping Gaussians swap centre depths as the camera turns, the blend order flips and the colour jumps. [StopThePop (Radl et al., 2024)](https://arxiv.org/abs/2402.00525) addresses this with a hierarchical rasteriser that re-sorts splats locally for each pixel, removing the popping while running only about 4% slower than 3DGS on average.

![Two overlapping Gaussians, a long tilted blue one and a round orange one, drawn from the camera's point of view: before the turn the centre-depth sort and the ray's entry order agree; after the camera turns 25 degrees the scene rotates relative to the camera, the centres swap depth order so the sort says orange first, while the same ray still enters blue first, so the blend order flips and the pixel colour pops]({{ '/assets/blog/3d-gaussian-splatting-explained/view-popping.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Two overlapping Gaussians, drawn from the camera's point of view. On the left, sorting by centre depth gives the same order in which the ray actually meets them. After the camera turns by 25° (right), the whole scene rotates relative to the camera and the two centres swap depth order, yet the same ray still meets the blue Gaussian first. The blending order is now wrong, and the colour of that pixel changes abruptly.*

Aliasing comes from the fixed 0.3 px² dilation, which suits only the training resolution. When the camera zooms out, the dilation enlarges small Gaussians and causes dilation and aliasing artefacts; when it zooms in, Gaussians that learned to be extra thin to compensate produce high-frequency artefacts. [Mip-Splatting (Yu et al., 2023)](https://arxiv.org/abs/2311.16493) replaces the dilation with a 3D smoothing filter that sets a minimum size for each Gaussian according to the highest sampling rate at which the training views see it, and a 2D Mip filter that approximates a pixel's box filter.

Memory is the most visible cost. At 734 MB per scene, 3DGS needs about 85 times the 8.6 MB of Mip-NeRF 360, and the 48 SH coefficients account for 81% of each Gaussian. [LightGaussian (Fan et al., 2023)](https://arxiv.org/abs/2311.17245) prunes low-importance Gaussians, distils the SH coefficients to a lower degree and quantises the remaining attributes, reporting an average 15x compression, while [HAC (Chen et al., 2024)](https://arxiv.org/abs/2403.14530) compresses anchor-based Gaussian models by entropy-coding their attributes with a hash-grid context model.

## Why explicit scenes matter for physical AI

Outside graphics, the explicit scene matters more than the frame rate, because a Gaussian can be moved, deleted, animated or handed to a physics engine, none of which is possible with MLP weights. That is why Gaussian splatting appears wherever ML systems need editable, photorealistic copies of the real world:

- Driving simulation: [Street Gaussians (Yan et al., 2024)](https://arxiv.org/abs/2401.01339) and [OmniRe (Chen et al., 2024)](https://arxiv.org/abs/2408.16760) reconstruct recorded drives as a static background plus separately modelled Gaussian actors, so a simulator can move vehicles (and, in OmniRe, people) and re-render the camera views along new trajectories. [3DGUT](https://arxiv.org/abs/2412.12507) adds the distorted, rolling-shutter cameras that real vehicles carry.
- Dynamic scenes: [4D Gaussian Splatting (Wu et al., 2023)](https://arxiv.org/abs/2310.08528) learns a deformation field that moves the Gaussians over time and renders dynamic scenes in real time.
- Physics: [PhysGaussian (Xie et al., 2023)](https://arxiv.org/abs/2311.12198) treats the Gaussians as particles of a continuum-mechanics simulation (the material point method), so a reconstructed object can be pushed or bent and rendered with the same primitives that are being simulated.

For robotics and digital twins these pieces combine: a space is reconstructed from photographs, edited and simulated, and rendered from new viewpoints fast enough for closed-loop training. How far such pipelines have reached production is difficult to judge from the published papers alone, so the list above describes what the representation makes possible, not established industrial practice.

## Costs, alternatives and recent work

Speed and editability come at roughly 85 times the storage of an MLP scene. The projection is approximate (about 2% error for the test Gaussian far from the camera and 36% for the same Gaussian close to it), the per-Gaussian depth sort causes popping, the fixed dilation trades aliasing for zoom artefacts, and training normally starts from a structure-from-motion point cloud and relies on hand-tuned densification schedules. 3DGS is a poor fit when the result must be small and no compression stage is available, or when the deliverable is a clean surface mesh rather than a radiance field.

Each of these approximations has a line of work aimed at removing it. [3D Gaussian Ray Tracing (Moenne-Loccoz et al., 2024)](https://arxiv.org/abs/2407.07090) traces rays through the particles with ray-tracing hardware instead of rasterising tiles, which enables secondary effects such as shadows and reflections as well as highly distorted cameras. [EVER (Mai et al., 2024)](https://arxiv.org/abs/2410.01804) renders constant-density ellipsoids exactly along each ray, which removes popping by construction. [3DGUT](https://arxiv.org/abs/2412.12507) keeps rasterisation but replaces the Jacobian with an unscented transform. [2D Gaussian Splatting (Huang et al., 2024)](https://arxiv.org/abs/2403.17888) flattens the primitives into oriented disks to recover accurate surfaces, and [Taming 3DGS (Mallick et al., 2024)](https://arxiv.org/abs/2406.15643) makes densification fit a fixed budget of Gaussians. For experimentation, [gsplat (Ye et al., 2024)](https://arxiv.org/abs/2409.06765) is an open-source library with a PyTorch interface that implements the tile rasteriser described above and several of these extensions.

## Conclusion

The move from NeRF to 3DGS was a change of representation, and the new representation turns rendering into projecting, sorting and blending. Three small results carry it: $$\Sigma = RSS^\top R^\top$$ keeps every Gaussian valid under gradient descent, $$\Sigma' = JW\Sigma W^\top J^\top$$ projects it in closed form (accurately, as long as it is small relative to its depth), and $$\partial C/\partial\alpha_k = \mathbf c_kT_k - S_k/(1-\alpha_k)$$ makes the blend trainable. The tile sort then turns all of this into work a GPU performs well. A natural next step is to replace the toy's 2D `splat_alphas` with a 3D version that feeds the covariances from cell 2 through the projection from cell 3 and renders two or three synthetic views, which covers most of the real method.

## Further reading

- [Kerbl et al., 2023, "3D Gaussian Splatting for Real-Time Radiance Field Rendering"](https://arxiv.org/abs/2308.04079): the paper; its Secs. 4-6 correspond to the covariance, projection, densification and rasteriser sections above.
- [graphdeco-inria/diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization): the reference CUDA rasteriser; `forward.cu` contains the rasteriser constants quoted in this article, and `config.h` sets the 16x16 tile size.
- [Zwicker et al., 2002, "EWA Splatting"](https://doi.org/10.1109/TVCG.2002.1021576): the origin of the $$J W \Sigma W^\top J^\top$$ projection.
- [Mildenhall et al., 2020, "NeRF"](https://arxiv.org/abs/2003.08934): the volume-rendering formulation that 3DGS shares.
- [Chen & Wang, "A Survey on 3D Gaussian Splatting"](https://arxiv.org/abs/2401.03890) (ACM Computing Surveys): a map of the follow-up work.
- [gsplat](https://arxiv.org/abs/2409.06765): the library to experiment with.
