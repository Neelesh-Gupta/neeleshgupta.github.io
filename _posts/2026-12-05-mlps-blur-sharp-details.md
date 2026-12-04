---
layout: post
title: "Why Standard MLPs Blur Out Sharp Details: How Fourier Features Trade Blur for False Detail"
date: 2026-12-05 00:30:00+0530
description: Why coordinate MLPs learn coarse structure long before sharp edges, how the neural tangent kernel explains it, and how the sigma of random Fourier features trades blur for false detail, from image fitting to multi-scale PINNs.
tags: spectral-bias fourier-features ntk neural-fields pinns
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

Coordinate networks have become a standard way to represent continuous signals. A small MLP receives a position (a pixel location, a point in space, an instant in time) and returns the value of a signal at that position: a brightness, a density, a signed distance, or the solution of a differential equation. Neural radiance fields, neural signed distance functions and physics-informed neural networks are all built on this idea, and they share a well-known weakness. Trained on raw coordinates, the network reproduces the broad shape of a signal and loses its fine detail. Edges soften, textures wash out, and sharp physical features are smoothed away.

The natural suspicion is that the network is too small to hold the detail. The experiments in this post point to a different cause: gradient descent learns coarse structure quickly and fine structure very slowly. The sections that follow trace this behaviour from a simple measurement, through its explanation by the neural tangent kernel, to a remedy that takes about ten lines of code: random Fourier features. The remedy has its own failure mode when it is pushed too far, and that is examined as well. The final part carries the same ideas into physics-informed networks, where a slow trend and a fast oscillation must be resolved together.

Each step is paired with a short PyTorch experiment that runs on a laptop CPU. The material assumes familiarity with a PyTorch training loop; eigenvectors, the Fourier transform and kernels are introduced from first principles. All code was tested with Python 3.11.9, torch 2.13.0, numpy 2.3.3, matplotlib 3.10.8 and scikit-image 0.26.0, and the eight cells run in about five minutes in total (307 s).

## The paradox: a network that can't memorise one photo

Consider a plain MLP with four hidden ReLU layers of 128 units, about 50,000 parameters in total. It is trained on every other pixel, in each direction, of a 128×128 photograph, 4,096 pixels presented as pairs $$(x, y) \to$$ brightness, with the sole objective of memorising them. After 500 Adam steps the network produces a blurred approximation of the photograph: 20.4 dB PSNR on the training pixels and the same 20.4 dB on the held-out pixels (cell 5). The model is not overfitting, since it fails equally on both sets. It has not learned the edges at all.

A single change reverses the outcome. When the coordinates are first passed through a fixed layer of sines and cosines, $$\gamma(v) = [\cos(2\pi B v), \sin(2\pi B v)]$$, the same network reaches 26 dB on pixels it has never seen, and with a larger frequency scale it reproduces its training pixels at 66.6 dB, which is essentially exact.

Capacity is therefore unlikely to be the obstacle. The raw network has roughly twelve parameters per training pixel, and the same hidden layers behind a Fourier-feature input (82,561 parameters, about twenty per pixel) memorise those pixels almost perfectly. What the raw network lacks is a fast route to the solution under gradient descent. Spectral bias is the name for this behaviour: gradient descent learns some frequencies far faster than others. The neural tangent kernel (NTK) makes the idea precise by assigning each frequency its own learning speed, and Fourier features reshape those speeds through a single parameter, σ. The parameter has to be chosen with care: if σ is too small the output stays blurry, and if it is too large the network fills the gaps between samples with false detail, an effect known as aliasing. The same mechanism also determines whether a physics-informed neural network (PINN) can capture a fast oscillation superimposed on a slow trend.

By the end, the reader should be able to do three things:

1. Explain why each frequency of the training error decays at its own rate, and why a ReLU MLP learns edges last.
2. Distinguish blur from aliasing using σ and the sample spacing, and select σ with a held-out sweep.
3. Implement a ten-line Fourier-feature encoder for any coordinate MLP or PINN, including a multi-scale variant.

Every experimental result reported below is produced by the eight code cells. Cell 1 pins package versions, fixes the random seeds and runs everything on the CPU, so the outputs are reproducible.

```python
%pip install -q "torch==2.13.0" "numpy==2.3.3" "matplotlib==3.10.8" "scikit-image==0.26.0"
import math
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from skimage import data, transform
from torch.func import functional_call, jacrev

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = "cpu"  # everything here is small; CPU keeps the printed numbers identical for every reader
ARTIFACTS = Path(".blog"); ARTIFACTS.mkdir(exist_ok=True)  # arrays saved here drive the animations
torch.set_printoptions(precision=4, sci_mode=False)
print(f"torch {torch.__version__} | numpy {np.__version__} | device={device}")
```
```text
torch 2.13.0+cpu | numpy 2.3.3 | device=cpu
```

## A short revision: frequency, the FFT and eigenvectors

Readers already comfortable with eigenvectors and the FFT can skip ahead to the next section.

**Frequency** measures how quickly a signal oscillates: on $$[0, 1)$$, $$\sin(2\pi k x)$$ completes $$k$$ cycles. A sharp edge is a jump from dark to bright within a single pixel. Building one takes many sines, fast ones included. The Fourier transform performs the reverse operation and reports how much of each sine a signal contains; the FFT computes it for sampled data. Failing to learn edges and failing to learn high frequencies are therefore the same problem.

**Eigenvectors** are the directions that a matrix stretches without rotating. Most vectors change direction when multiplied by a matrix. A few special directions only become longer or shorter, and the stretch factor along each one is its eigenvalue. For a symmetric matrix these directions are perpendicular, so any vector can be split into components along them and each component handled independently. The matrix $$A = \begin{pmatrix} 3 & 1 \\ 1 & 3 \end{pmatrix}$$ stretches $$(1, 1)$$ by a factor of 4 and $$(1, -1)$$ by a factor of 2, turning a unit circle into an ellipse with those axes.

![Left: the matrix A = [[3, 1], [1, 3]] turns a unit circle into an ellipse, stretching the (1, 1) direction by 4 and the (1, −1) direction by 2 while other vectors rotate toward the long axis. Right: a wiggly signal split into sines at k = 1, 5 and 20, with a bar chart of how much of each the FFT finds.]({{ '/assets/blog/mlps-blur-sharp-details/eigen-primer.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The left panel shows the matrix A acting on a circle. The blue and orange arrows lie along its eigenvectors, so they keep their direction and only grow, by 4 and by 2. The grey arrow points elsewhere and is both stretched and turned. The right panel shows that a wiggly signal is a sum of simple sines; the bar chart records how much of each sine it contains, which is exactly what the FFT measures.*

The NTK section connects the two ideas. For the matrix that governs training, the eigenvectors are (approximately) sines, so decomposing the error along eigenvectors amounts to decomposing it into frequencies.

Cell 2 sets up the frequency reference used throughout the post: four sines of unit amplitude at $$k = 1, 5, 10, 20$$, summed and passed through the FFT.

```python
N_1D = 256
x_1d = (torch.arange(N_1D) / N_1D).unsqueeze(-1)  # 256 evenly spaced points on [0, 1)
FREQS = [1, 5, 10, 20]  # cycles per unit length
signal = sum(torch.sin(2 * math.pi * k * x_1d) for k in FREQS).squeeze(-1)

def amplitude_spectrum(y: torch.Tensor) -> torch.Tensor:
    """Amplitude of each sine in y (index = frequency in cycles per unit)."""
    return torch.fft.rfft(y).abs() * 2 / y.shape[-1]

amps = amplitude_spectrum(signal)
peaks = torch.topk(amps, k=4).indices.sort().values
print("FFT peaks at k =", peaks.tolist(), "| amplitudes:", [f"{amps[k]:.3f}" for k in peaks])
print(f"largest amplitude anywhere else: {amps[[k for k in range(len(amps)) if k not in FREQS]].max():.1e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.2))
ax1.plot(x_1d.squeeze(), signal, lw=1.2); ax1.set(xlabel="x", ylabel="y", title="sum of four sines")
ax2.stem(range(41), amps[:41]); ax2.set(xlabel="frequency k (cycles per unit)", ylabel="amplitude", title="its FFT")
plt.tight_layout(); plt.show()
```
```text
FFT peaks at k = [1, 5, 10, 20] | amplitudes: ['1.000', '1.000', '1.000', '1.000']
largest amplitude anywhere else: 6.9e-07
```
![Output of cell 2]({{ '/assets/blog/mlps-blur-sharp-details/cell-02-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the test signal, four sines of different speeds added together. Right: its FFT, which separates the signal back into its ingredients and shows four spikes of equal height, one for each sine.*

The FFT recovers exactly the four planted frequencies, each at amplitude 1.000. Elsewhere the largest amplitude is 6.9e-07, which is floating-point noise. From this point on, the residual amplitude at $$k$$ refers to the bar at $$k$$ in the FFT of the error. A value of 1.0 means that sine has not been learned at all; a value of 0 means it has been learned perfectly.

## Watching spectral bias happen

Cell 3 defines the coordinate MLP used throughout the post (`make_mlp`: four hidden ReLU layers of width 128 followed by a linear readout) and fits it to the four-sine signal with full-batch Adam at a learning rate of 1e-3 for 2,000 steps. Every 20 steps it records the residual amplitude at each planted frequency. The four sines have equal amplitude, so any difference in learning speed can be attributed to frequency alone.

```python
def make_mlp(in_dim: int, width: int = 128, depth: int = 4, act: type[nn.Module] = nn.ReLU) -> nn.Sequential:
    """Coordinate MLP: `depth` hidden layers of `width` units, then a linear readout."""
    layers: list[nn.Module] = []
    for i in range(depth):
        layers += [nn.Linear(in_dim if i == 0 else width, width), act()]
    return nn.Sequential(*layers, nn.Linear(width, 1))

torch.manual_seed(SEED)
mlp_1d = make_mlp(1)
opt = torch.optim.Adam(mlp_1d.parameters(), lr=1e-3)
steps_1d, residual_log = [], []  # residual amplitude at each planted frequency, every 20 steps
for step in range(1, 2001):
    pred = mlp_1d(x_1d).squeeze(-1)
    loss = ((pred - signal) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 20 == 0:
        steps_1d.append(step)
        residual_log.append(amplitude_spectrum(pred.detach() - signal)[FREQS].numpy())
residual_log = np.array(residual_log)  # (n_logs, 4); starts near 1.0 = "not learned at all"

for j, k in enumerate(FREQS):
    below = np.nonzero(residual_log[:, j] < 0.1)[0]
    when = f"step {steps_1d[below[0]]}" if len(below) else "never (in 2000 steps)"
    print(f"k={k:2d}: residual {residual_log[-1, j]:.3f} at step 2000 | first below 0.1: {when}")

plt.figure(figsize=(6.5, 3.6))
for j, k in enumerate(FREQS):
    plt.plot(steps_1d, residual_log[:, j], label=f"k = {k}")
plt.xlabel("training step"); plt.ylabel("residual amplitude at k"); plt.ylim(0, 1.1)
plt.title("raw ReLU MLP: low frequencies first"); plt.legend(); plt.show()
```
```text
k= 1: residual 0.025 at step 2000 | first below 0.1: step 40
k= 5: residual 0.122 at step 2000 | first below 0.1: step 540
k=10: residual 0.305 at step 2000 | first below 0.1: never (in 2000 steps)
k=20: residual 0.728 at step 2000 | first below 0.1: never (in 2000 steps)
```
![Output of cell 3]({{ '/assets/blog/mlps-blur-sharp-details/cell-03-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each line follows one sine during training; the higher the line, the more of that sine is still missing (1 means not learned, 0 means learned). The k = 1 line is already close to 0.1 at the first record, k = 5 falls over the first few hundred steps, and k = 10 and k = 20 are still high after 2,000 steps.*

The residual at $$k = 1$$ falls below 0.1 by step 40, and at $$k = 5$$ by step 540. After 2,000 steps, $$k = 10$$ and $$k = 20$$ still retain 0.305 and 0.728 of their amplitude. The learning order follows frequency exactly. [Rahaman et al. (2019)](https://arxiv.org/abs/1806.08734) named this behaviour *spectral bias*: neural networks fit the low-frequency components of a target first and the high-frequency components much later. In the photograph, the edges play the role of the $$k = 20$$ sine. What remains to be explained is why the ordering tracks frequency so closely.

## Why it happens: the NTK gives each frequency its own speed

### What is NTK?

The neural tangent kernel (NTK) describes how training a network at one input changes its output at every other input. Because the weights are shared, a gradient step that reduces the error at one training point $$x'$$ also changes the prediction at every other point $$x$$. To first order, the size of that side effect is proportional to the dot product of the two gradients:

$$\Theta(x, x') = \nabla_\theta f(x)^\top \nabla_\theta f(x')$$

This quantity is the neural tangent kernel ([Jacot, Gabriel & Hongler, 2018](https://arxiv.org/abs/1806.07572)), where $$\nabla_\theta f(x)$$ is the derivative of the network's output at $$x$$ with respect to every weight $$\theta$$. When the two gradients are aligned, a step that corrects $$x'$$ also moves $$x$$ in the same direction. When they are orthogonal, the two points do not influence each other. Over $$n$$ training points the kernel forms an $$n \times n$$ matrix $$\Theta(X, X)$$.

The kernel has a simple geometric reading. Close to its initial weights $$\theta_0$$, the network is well approximated by its first-order Taylor expansion in the weights,

$$\begin{aligned} f(x; \theta) \approx\; & f(x; \theta_0) \\ & + \nabla_\theta f(x; \theta_0)^\top (\theta - \theta_0), \end{aligned}$$

which is a linear model whose features are the gradient vectors $$\phi(x) = \nabla_\theta f(x; \theta_0)$$. Every input is mapped to one such vector, with one coordinate per weight: about 50,000 coordinates for the cell 3 network. The NTK is the inner product of these vectors, $$\Theta(x, x') = \phi(x)^\top \phi(x')$$, so it measures how similar two inputs look from the network's point of view. Inputs whose gradient vectors point in nearly the same direction are tightly coupled, and a correction at one is largely shared with the other. Inputs with nearly orthogonal gradient vectors can be adjusted independently.

![Left: three inputs on a line, x and x' close together and x'' far away. Right: each input mapped to its gradient vector phi(x) = grad_theta f(x) in a space with one axis per weight; phi(x) and phi(x') point in nearly the same direction, so Theta(x, x') is large, while phi(x'') is perpendicular to phi(x'), so Theta(x'', x') is about zero]({{ '/assets/blog/mlps-blur-sharp-details/gradient-features.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each input is turned into one long list of numbers: how the output would change if each weight were nudged. Two inputs whose lists point the same way are linked, so training one also moves the other. Inputs whose lists are at right angles do not affect each other. The diagram shows the two extremes. In the networks used here, the raw network keeps almost every pair strongly linked, while the Fourier-feature network keeps a weaker link shared by all inputs plus a strong link only between close neighbours, as the next animation shows.*

This coupling decides what kind of change a single gradient step can make. A kernel that ties each input to everything around it over a wide range produces mostly broad, smooth changes, and sharp ones accumulate only slowly; a kernel that ties each input to a narrow neighbourhood can also produce sharp, local changes directly. The animation below measures both cases for the networks used in this post.

![Measured influence curves Theta(x, x') / Theta(x', x') of the post's MLP at initialisation as the training point x' slides from 0.15 to 0.85: for raw coordinates the curve stays nearly flat near 1, so one gradient step moves every prediction almost equally; with sigma = 10 Fourier features it sits near 0.8 with a narrow spike that travels with x']({{ '/assets/blog/mlps-blur-sharp-details/ntk-influence.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each curve shows how much a single training step at the yellow point x′ changes the network's output everywhere else (1 means as much as at x′ itself). For the raw network the curve is almost flat, so every step mostly lifts or lowers the whole function at once, and sharp, local changes build up only very slowly. With Fourier features the curve has a flat part, a shared shift of the whole output, plus a narrow spike that follows x′, so the network can also change one small region without disturbing the rest.*

The theory becomes exact in the limit of infinite width. Jacot et al. showed that as every hidden layer grows wider (under the NTK parameterisation, with random initialisation), $$\Theta$$ converges to a deterministic kernel that no longer depends on the random draw of the weights, and that it stays fixed throughout training. The network then trains exactly like kernel regression with kernel $$\Theta$$. After training to convergence on the squared error, its prediction at a new input is

$$\begin{aligned} f_\infty(x) = f_0(x) &+ \Theta(x, X)\,\Theta(X, X)^{-1} \\ &\times \big(y - f_0(X)\big), \end{aligned}$$

a combination of the training residuals weighted by how strongly $$x$$ is coupled to each training point. Everything the network can learn in this regime, and how quickly it learns it, is therefore determined by $$\Theta$$, and in particular by its eigenvectors and eigenvalues.

### How the NTK sets the learning speed of each frequency

With the kernel held fixed in this way, $$\Theta$$ can be treated as a constant matrix, and gradient descent on the squared error with learning rate $$\eta$$, taken in the limit of small steps and written for the summed loss ½‖f(X) − y‖² (the mean used in the code only rescales η), gives

$$f_t(X) - y = e^{-\eta\,\Theta t}\,\big(f_0(X) - y\big)$$

The residual at time $$t$$ equals the initial residual multiplied by the matrix $$e^{-\eta \Theta t}$$. Decomposing it along the eigenvectors $$v_k$$ of $$\Theta$$ makes the picture much simpler, because along each eigenvector the matrix only stretches and the matrix exponential reduces to a single number:

$$v_k^\top\big(f_t(X) - y\big) = e^{-\eta \lambda_k t}\; v_k^\top\big(f_0(X) - y\big)$$

Each component of the error therefore decays on its own schedule, at rate $$\eta\lambda_k$$; in discrete steps, each update multiplies it by $$1 - \eta\lambda_k$$. A component whose eigenvalue is a thousand times smaller takes a thousand times longer to disappear.

Two further results turn this into spectral bias. In the infinite-width limit, for inputs spread uniformly on a circle or sphere, the NTK of a ReLU MLP depends only on the angle between inputs, so its eigenvectors are sines (spherical harmonics in higher dimensions): eigenvector $$k$$ corresponds to frequency $$k$$. The eigenvalues also fall off polynomially, $$\lambda_k \propto k^{-d}$$ for inputs on the sphere in $$\mathbb{R}^d$$ ([Bietti & Mairal, 2019](https://arxiv.org/abs/1905.12173); [Basri et al., 2019](https://arxiv.org/abs/1906.00425)). The smooth part of the error is carried by large eigenvalues and disappears early. The edges are carried by very small eigenvalues and may not be learned within any practical training budget. The staircase in cell 3 is qualitatively explained by $$e^{-\eta \lambda_k t}$$ with a decreasing $$\lambda_k$$, although cell 3 trains with Adam on an interval rather than by gradient flow on a circle.

![Empirical NTK eigenvalue per frequency (log scale) lifting from a steep cliff for raw coordinates into a flat plateau as sigma goes 0, 1, 10, 50, with the matching decay curves exp(-eta lambda_k t) for k = 1, 5, 20, 60 going from flat to fast]({{ '/assets/blog/mlps-blur-sharp-details/ntk-spectrum.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The bars show how fast the network can learn each frequency, from slow wiggles on the left to fast ones on the right; taller bars mean faster learning (log scale). With raw coordinates the bars drop off a cliff. As σ grows from 0 to 50, the high-frequency bars rise until every frequency is learned at the same speed. The curves on the right apply the decay formula to four highlighted frequencies, using the measured values and an arbitrary time unit (k = 1 reaches 1% at t = 1); they compare speeds and are not a measured training error. A curve that stays nearly flat belongs to a frequency learned far more slowly than k = 1. Between the four measured values of σ, the bars are blended for the animation.*

Cell 4 measures $$\Theta$$ directly. It places 128 points on a circle of circumference 1, so that $$k$$ counts cycles as it does elsewhere in the post. It computes the empirical NTK of a freshly initialised MLP with `torch.func.jacrev` as $$\Theta = J J^\top$$, where $$J$$ is the Jacobian of all outputs with respect to all weights, then projects it onto the cosine at each $$k$$ and normalises by the value at $$k = 1$$. It also reports the off-diagonal fraction in this Fourier basis, which would be 0 if the sines were exact eigenvectors. The cell introduces `fourier_features(v, B)`, the one-line encoding from the opening experiment, and repeats the measurement for σ = 1, 10 and 50.

```python
def fourier_features(v: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """gamma(v) = [cos(2 pi B v), sin(2 pi B v)]: the whole Fourier-feature idea in one line."""
    proj = 2 * math.pi * v @ B.T
    return torch.cat([proj.cos(), proj.sin()], dim=-1)

def empirical_ntk(model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Theta[i, j] = grad_theta f(x_i) . grad_theta f(x_j), at the model's current weights."""
    params = {name: p.detach() for name, p in model.named_parameters()}
    jac = jacrev(lambda p: functional_call(model, p, (inputs,)).squeeze(-1))(params)
    J = torch.cat([j.reshape(inputs.shape[0], -1) for j in jac.values()], dim=1)
    return J @ J.T

N_CIRCLE = 128
theta = 2 * math.pi * torch.arange(N_CIRCLE) / N_CIRCLE
circle = torch.stack([theta.cos(), theta.sin()], dim=-1) / (2 * math.pi)  # circumference 1: sigma reads in cycles
k_axis = np.arange(1, N_CIRCLE // 2 + 1)
cos_modes = torch.stack([torch.cos(k * theta) for k in k_axis]); cos_modes /= cos_modes.norm(dim=1, keepdim=True)

ntk_by_freq = {}
for sigma in [0, 1, 10, 50]:  # sigma = 0 means raw (x, y) input
    B = torch.randn(128, 2, generator=torch.Generator().manual_seed(SEED)) * sigma
    inputs = circle if sigma == 0 else fourier_features(circle, B)
    torch.manual_seed(SEED)
    theta_gram = empirical_ntk(make_mlp(inputs.shape[1]), inputs)
    proj = cos_modes @ theta_gram @ cos_modes.T  # Theta seen in the Fourier basis
    off_diag = (proj - torch.diag(proj.diagonal())).norm() / proj.norm()
    lam = proj.diagonal().numpy(); ntk_by_freq[sigma] = lam / lam[0]  # eigenvalue at frequency k, relative to k = 1
    shown = "  ".join(f"k={k}:{ntk_by_freq[sigma][k - 1]:.0e}" for k in [2, 5, 10, 20, 40, 64])
    print(f"sigma={sigma:>2} | off-diagonal {off_diag:.2f} | lambda_k / lambda_1  {shown}")

np.savez(ARTIFACTS / "ntk_spectrum.npz", k=k_axis, **{f"sigma_{s}": v for s, v in ntk_by_freq.items()})
plt.figure(figsize=(6.5, 3.6))
for sigma, lam in ntk_by_freq.items():
    plt.semilogy(k_axis, lam, label="raw" if sigma == 0 else f"sigma = {sigma}")
plt.xlabel("frequency k (cycles around the circle)"); plt.ylabel("lambda_k / lambda_1")
plt.title("empirical NTK eigenvalue per frequency"); plt.legend(); plt.show()
```
```text
sigma= 0 | off-diagonal 0.22 | lambda_k / lambda_1  k=2:1e-01  k=5:1e-02  k=10:5e-03  k=20:2e-03  k=40:4e-04  k=64:4e-04
sigma= 1 | off-diagonal 0.16 | lambda_k / lambda_1  k=2:7e-01  k=5:7e-02  k=10:2e-02  k=20:4e-03  k=40:1e-03  k=64:1e-03
sigma=10 | off-diagonal 0.31 | lambda_k / lambda_1  k=2:8e-01  k=5:9e-01  k=10:6e-01  k=20:3e-01  k=40:8e-02  k=64:6e-02
sigma=50 | off-diagonal 0.43 | lambda_k / lambda_1  k=2:1e+00  k=5:1e+00  k=10:1e+00  k=20:1e+00  k=40:1e+00  k=64:1e+00
```
![Output of cell 4]({{ '/assets/blog/mlps-blur-sharp-details/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each curve plots, on a log scale, how strongly training responds to each frequency, relative to k = 1; a higher curve means faster learning. The raw network's curve drops steeply. Fourier features raise it, and at σ = 50 it is flat across all frequencies.*

For raw coordinates (σ = 0), the projected eigenvalue (the kernel's strength along the cosine at each frequency, which equals the true eigenvalue only when the off-diagonal fraction is 0) relative to $$k = 1$$ is 1e-02 at $$k = 5$$, 2e-03 at $$k = 20$$ and 4e-04 at $$k = 40$$, where the curve levels off. That is a span of more than three orders of magnitude, loosely following the $$k^{-2}$$ decay predicted for a circle in $$\mathbb{R}^2$$. The noisy floor and the off-diagonal fraction of 0.22 are most likely finite-width effects.

With σ = 1 the decay is somewhat gentler (1e-03 at $$k = 40$$). With σ = 10 the eigenvalue is still 6e-01 at $$k = 10$$ and 3e-01 at $$k = 20$$, and with σ = 50 every frequency up to 64 sits at 1e+00. The hidden layers are identical in every case; only the input encoding changes. The cliff is set by how the inputs are presented to the network, which means it can be reshaped. The off-diagonal fraction grows to 0.31 at σ = 10 and 0.43 at σ = 50, so with Fourier features the cosines are only approximate eigenvectors, and these values are best read as per-frequency learning speeds rather than exact eigenvalues.

One caveat applies. The gradient-flow formula is exact only for infinitely wide networks in the so-called lazy regime, where $$\Theta$$ remains fixed. In a width-128 network the kernel drifts during training, and the network learns features the NTK does not describe. The picture still gets the ordering right, and cells 3 and 4, measured independently, agree on it.

## The remedy: Fourier features in about ten lines

### What is a Fourier-feature encoding?

A Fourier-feature encoding is a fixed preprocessing layer placed in front of a coordinate network. Instead of passing a position directly to the MLP, it replaces the position with the sines and cosines of many random multiples of it, so that the network receives the same position described at many different frequencies. Before the coordinates $$v$$ enter the MLP, they are mapped to

$$\begin{gathered} \gamma(v) = \big[\cos(2\pi B v),\ \sin(2\pi B v)\big], \\ B_{ij} \sim \mathcal{N}(0, \sigma^2) \end{gathered}$$

Here $$B$$ is an $$m \times d$$ matrix of random frequencies ($$d$$ is the input dimension, 2 for an image), sampled once and never trained. In the code it is `FourierFeatures.B`, with $$m$$ = `n_features` = 128, so the MLP receives 256 inputs instead of 2.

Each row $$b_j$$ of $$B$$ is one random frequency vector, and it contributes two features, $$\cos(2\pi\, b_j^\top v)$$ and $$\sin(2\pi\, b_j^\top v)$$. The product $$b_j^\top v$$ measures how far $$v$$ lies along the direction of $$b_j$$, and the sine and cosine turn that distance into a wave that completes $$\|b_j\|$$ cycles per unit length in that direction. Rows with a small norm give features that vary slowly with position; rows with a large norm give features that change rapidly. The scale σ, the standard deviation of the Gaussian from which every entry of $$B$$ is drawn, sets the typical frequency: most rows have norms of the order of σ. Using both the sine and the cosine keeps every feature vector the same length, $$\|\gamma(v)\|^2 = m$$ for every $$v$$, so the encoding changes the shape of the input without changing its size. The encoding has no trainable parameters; all learning still happens in the MLP that follows.

![Six cosine features cos(2 pi b_j x) for sigma = 1 (frequencies 0.2 to 1.7) and sigma = 10 (frequencies 2.4 to 16.6), read off at a yellow position x that slides from 0.1 to 0.9; the sigma = 1 feature values change slowly while the sigma = 10 values change quickly]({{ '/assets/blog/mlps-blur-sharp-details/fourier-encoding.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each wavy line is one feature: a cosine of the position x at one random frequency b. The yellow line marks the current position, and the bars on the right are the feature values the network receives there. With σ = 1 the frequencies are low, so the bars barely change as x moves and nearby positions look almost identical to the network. With σ = 10 the frequencies are high, so the bars change quickly and even close positions get clearly different codes, which is what lets the network draw sharp detail. Only the cosine half of six features is shown; the encoding in the post uses 128 frequencies, each with a sine and a cosine.*

### Why the encoding flattens the spectrum

The reason this flattens the spectrum lies in the identity $$\cos a \cos b + \sin a \sin b = \cos(a - b)$$: the dot product of two encoded points depends only on the difference between them,

$$\begin{aligned} k_\gamma(v_1 - v_2) &= \frac{1}{m}\,\gamma(v_1)^\top \gamma(v_2) \\ &= \frac{1}{m}\sum_{j=1}^{m} \cos\!\big(2\pi\, b_j^\top (v_1 - v_2)\big) \end{aligned}$$

A kernel with this property is called *stationary*. It depends on how far apart two points are, and not on where they lie. The MLP's NTK is built from these dot products and inherits the property ([Tancik et al., 2020](https://arxiv.org/abs/2006.10739)). Averaged over Gaussian $$B$$, the sum becomes $$e^{-2\pi^2\sigma^2\|v_1 - v_2\|^2}$$, a bump roughly $$1/(2\pi\sigma)$$ wide. With small σ the bump is wide, so a gradient step at one pixel pulls its whole neighbourhood along and the output is smoothed. With large σ the bump is narrow. The network's NTK still keeps a shared component that moves the whole output together, as the NTK animation above shows, but beyond that each pixel can be adjusted almost independently, and sharp changes become easy to learn.

Bochner's theorem states the general principle: a stationary positive-definite kernel is the Fourier transform of a distribution over frequencies, so sampling $$B$$ from $$\mathcal{N}(0, \sigma^2)$$ determines which frequencies the network finds easy to learn. The construction is the random-features method of Rahimi and Recht (NeurIPS 2007), applied here as an input layer.

![Top: the image fit maps (x, y) through fixed random Fourier features γ(v) with B of shape 128 × 2 into 256 inputs for a 4-layer ReLU MLP that predicts brightness; the raw baseline skips γ. Bottom: the multi-scale PINN encodes x with two Fourier blocks (σ = 1 and σ = 20), concatenates them, passes them through a 4-layer tanh MLP to get u(x), takes u'' by autograd and scores the PDE residual plus the boundary penalty.]({{ '/assets/blog/mlps-blur-sharp-details/ff-pipeline.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Top: the image experiment. Each pixel position (x, y) is converted into 256 sine and cosine values before it enters the network, which then predicts that pixel's brightness. The dashed path is the baseline, which feeds the raw position straight in. Bottom: the physics experiment described later. The position x is encoded at two scales, one slow and one fast, the two encodings are joined, and the network's output u(x) is differentiated twice so that the loss can check it against the equation.*

Cell 5 wraps the cell 4 function as an `nn.Module` that stores $$B$$ as a buffer, adds a `coord_model` helper that returns either the raw MLP or the encoder followed by the MLP, and runs the opening experiment. The camera image is resized to 128×128; the models are trained on the 64×64 grid of even pixels and evaluated on the remaining 12,288. The four models differ only in their encoding: raw, σ = 1, 10 and 50. Each receives 500 full-batch Adam steps, and a full render is saved every 10 steps for the animation.

```python
class FourierFeatures(nn.Module):
    """Fixed random Fourier features: gamma(v) = [cos(2 pi B v), sin(2 pi B v)], B ~ N(0, sigma^2)."""

    def __init__(self, in_dim: int, n_features: int = 128, sigma: float = 10.0, seed: int = SEED) -> None:
        super().__init__()
        B = torch.randn(n_features, in_dim, generator=torch.Generator().manual_seed(seed)) * sigma
        self.register_buffer("B", B)  # sampled once, never trained
        self.out_dim = 2 * n_features

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return fourier_features(v, self.B)

def coord_model(in_dim: int, sigma: float | None, **mlp_kwargs) -> nn.Module:
    """sigma=None: raw coordinates straight into the MLP. Otherwise: Fourier features, then the same MLP."""
    if sigma is None:
        return make_mlp(in_dim, **mlp_kwargs)
    encoder = FourierFeatures(in_dim, sigma=sigma)
    return nn.Sequential(encoder, make_mlp(encoder.out_dim, **mlp_kwargs))

RES = 128
image = torch.from_numpy(transform.resize(data.camera(), (RES, RES), anti_aliasing=True).astype(np.float32))
grid = torch.stack(torch.meshgrid(torch.arange(RES) / RES, torch.arange(RES) / RES, indexing="xy"), dim=-1)
is_train = torch.zeros(RES, RES, dtype=torch.bool); is_train[::2, ::2] = True  # 64x64 training pixels
x_train, y_train, x_held, y_held = grid[is_train], image[is_train], grid[~is_train], image[~is_train]

def psnr(mse: float) -> float:
    return -10 * math.log10(mse)

MODELS = {"raw": None, "sigma_1": 1.0, "sigma_10": 10.0, "sigma_50": 50.0}
STEPS, SNAP_EVERY = 500, 10
snapshots: dict[str, list[np.ndarray]] = {name: [] for name in MODELS}
print(f"{x_train.shape[0]} training pixels, {x_held.shape[0]} held-out pixels")
for name, sigma in MODELS.items():
    torch.manual_seed(SEED)
    model = coord_model(2, sigma)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(1, STEPS + 1):
        loss = ((model(x_train).squeeze(-1) - y_train) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % SNAP_EVERY == 0:
            with torch.no_grad():
                snapshots[name].append(model(grid).squeeze(-1).numpy())
    with torch.no_grad():
        held_mse = ((model(x_held).squeeze(-1) - y_held) ** 2).mean().item()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name:>8} | {n_params:6d} params | train PSNR {psnr(loss.item()):5.1f} dB | held-out PSNR {psnr(held_mse):5.1f} dB")

snap_steps = np.arange(SNAP_EVERY, STEPS + 1, SNAP_EVERY)
np.savez_compressed(ARTIFACTS / "fft_race.npz", image=image.numpy(), steps=snap_steps,
                    **{name: np.stack(s).astype(np.float16) for name, s in snapshots.items()})

fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
for ax, (title, img) in zip(axes, [("ground truth", image.numpy())] + [(n, s[-1]) for n, s in snapshots.items()]):
    ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1); ax.set_title(title); ax.axis("off")
plt.suptitle(f"after {STEPS} steps (full 128x128 render: training + held-out pixels)"); plt.tight_layout(); plt.show()
```
```text
4096 training pixels, 12288 held-out pixels
     raw |  50049 params | train PSNR  20.4 dB | held-out PSNR  20.4 dB
 sigma_1 |  82561 params | train PSNR  28.3 dB | held-out PSNR  26.1 dB
sigma_10 |  82561 params | train PSNR  66.6 dB | held-out PSNR  25.4 dB
sigma_50 |  82561 params | train PSNR  62.4 dB | held-out PSNR   9.3 dB
```
![Output of cell 5]({{ '/assets/blog/mlps-blur-sharp-details/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The original photograph (left) and each model's reconstruction after 500 training steps. The raw network produces a blurred image. σ = 1 recovers the scene with soft edges, σ = 10 is sharper but adds a fine grain to flat areas such as the sky, and σ = 50 breaks down into noise.*

The raw MLP scores 20.4 dB on training and held-out pixels alike, the signature of underfitting: the edges are missing everywhere. σ = 1 and σ = 10 reach 26.1 and 25.4 dB on held-out pixels. σ = 10 memorises its training pixels (66.6 dB) and produces the sharpest render, although the fine stripes along the tripod legs show that part of that sharpness is false detail. σ = 50 also memorises (62.4 dB) but collapses to 9.3 dB on the held-out pixels, leaving a grid of noise over a faint photograph. This is the first appearance of the aliasing trap.

σ = 10 *looks* sharper than σ = 1, yet it scores 0.7 dB lower. Two effects likely contribute. The σ = 10 render carries a fine grain in flat regions such as the sky, an early sign of the aliasing discussed below, and the image contains detail finer than the 64×64 training grid can record, so PSNR favours a smoother estimate over a sharper but partly incorrect one. The fair conclusion is that a range of σ values works well and an excessive σ fails badly. The results are consistent with [Tancik et al.](https://arxiv.org/abs/2006.10739), who report 19.32 dB without a mapping and 25.57 dB with Gaussian features on natural images, training on a regularly spaced quarter of the pixels.

## Results: the spectrum race

The animation below replays two of these runs side by side, both as images and as spectra.

![Training replay over 500 steps: reconstructed image and windowed log-magnitude 2D FFT for the raw MLP and the sigma = 10 Fourier-feature MLP; the raw image stays a smudge with a spectrum concentrated at the centre, while the Fourier model sharpens and its spectrum takes on the overall shape of the photo's out to the 32-cycle Nyquist ring]({{ '/assets/blog/mlps-blur-sharp-details/fft-race.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The top row shows each model's reconstruction as training progresses. The bottom row shows the matching frequency content, with coarse detail at the centre and fine detail toward the edges; the dashed rings mark 8, 16 and 32 cycles across the image. The raw network's spectrum stays concentrated at the centre, so it acquires little fine detail. The Fourier-feature model starts out as noise, then settles into a pattern that resembles the photograph's out to the outermost ring. A similar-looking spectrum does not mean the detail is correct: the panels show only how strong each frequency is, and the measurement below shows how much of it is right.*

The raw spectrum remains concentrated at the centre, while the Fourier model's spectrum begins as broadband noise and takes on the overall shape of the photograph's spectrum out to the Nyquist ring. A similar shape does not mean the detail is correct, so cell 6 measures the error directly. It computes the FFT of the error in each saved render, groups frequencies into rings of 0-8, 8-16, 16-32 and 32+ cycles per image, and divides the error in each ring by the true image's content in that ring, so that 1.0 means the ring has not been learned at all. The value of 32 cycles is the Nyquist limit of the 64×64 training grid, the highest frequency those samples can determine.

```python
freq = np.fft.fftfreq(RES) * RES  # cycles per image
radius = np.hypot(freq[:, None], freq[None, :])
BANDS = {"0-8": (0, 8), "8-16": (8, 16), "16-32": (16, 32), "32+": (32, np.inf)}  # 32 = Nyquist of the 64x64 training grid
gt_fft = np.fft.fft2(image.numpy())

def band_errors(pred: np.ndarray) -> np.ndarray:
    """Relative error per radial frequency band: |FFT(pred - truth)| / |FFT(truth)| within the band."""
    err_fft = np.fft.fft2(pred.astype(np.float64)) - gt_fft
    return np.array([np.linalg.norm(err_fft[(radius >= lo) & (radius < hi)]) /
                     np.linalg.norm(gt_fft[(radius >= lo) & (radius < hi)]) for lo, hi in BANDS.values()])

band_err = {name: np.stack([band_errors(s) for s in snaps]) for name, snaps in snapshots.items()}  # (n_snaps, 4)
np.savez(ARTIFACTS / "band_error.npz", steps=snap_steps, bands=list(BANDS), **band_err)

print("relative error per band at step", STEPS, "(1.0 = band not learned at all)")
print(f"{'model':>8} | " + " | ".join(f"{b:>6}" for b in BANDS))
for name, err in band_err.items():
    print(f"{name:>8} | " + " | ".join(f"{e:6.2f}" for e in err[-1]))

fig, axes = plt.subplots(1, 4, figsize=(15, 3.2), sharey=True)
for ax, (j, band) in zip(axes, enumerate(BANDS)):
    for name, err in band_err.items():
        ax.plot(snap_steps, err[:, j], label=name)
    ax.set(title=f"band {band} cycles/image", xlabel="step"); ax.set_ylim(0, 1.5)
axes[0].set_ylabel("relative error"); axes[0].legend(); plt.tight_layout(); plt.show()
```
```text
relative error per band at step 500 (1.0 = band not learned at all)
   model |    0-8 |   8-16 |  16-32 |    32+
     raw |   0.10 |   0.78 |   0.90 |   0.91
 sigma_1 |   0.02 |   0.22 |   0.55 |   0.83
sigma_10 |   0.01 |   0.17 |   0.50 |   0.92
sigma_50 |   0.38 |   0.83 |   1.25 |   4.73
```
![Output of cell 6]({{ '/assets/blog/mlps-blur-sharp-details/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each panel covers one band of detail, from coarse (left) to finest (right), and each line shows how much of that band a model still gets wrong during training (1.0 means nothing learned). The σ = 1 and σ = 10 models drive the middle bands down quickly. The raw model barely improves beyond the coarsest band, and σ = 50 makes the fine bands worse, to the point that its curve leaves the chart in the last panel.*

After 500 steps the raw model has learned the coarse ring (0.10) and little else (0.78, 0.90 and 0.91), and its curves are nearly flat: the eigenvalue cliff from cell 4, now visible in an image. σ = 1 and σ = 10 reduce the 8-16 ring to about 0.2 and the 16-32 ring to about 0.5. No model performs well in the 32+ ring, which lies beyond what the training data contains (0.83 to 0.92). σ = 50 raises the error there to 4.73, almost five times the image's own content in that ring, and also degrades the coarse ring (0.38, against 0.01 for σ = 10).

## The aliasing trap: choosing sigma

A large σ makes the kernel bump narrow. Once the bump is narrower than the gap between training samples, each sample is fitted in isolation. The network passes through every training point and, because high frequencies are now cheap to learn, oscillates in between. This is aliasing: frequencies that the samples cannot resolve appear as false detail, structure that does not exist in the underlying signal.

![A 1D fit to 20 dots as sigma slides from 0.5 to 100: the fit first misses the 6-cycle wiggle, matches the truth near sigma = 3 when the inset kernel is about one dot spacing wide, then spikes through every dot with noise in between as the kernel collapses to a needle]({{ '/assets/blog/mlps-blur-sharp-details/aliasing-trap.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The white dots are the only data the network sees, and the grey curve is the true signal. As σ slides from 0.5 to 100, the fitted curve first smooths over the small wiggle, then matches the truth closely near σ ≈ 3, and finally spikes through every dot with noise in between; it turns red once the error between the dots exceeds 0.1. The inset shows the kernel narrowing. Once it becomes thinner than the spacing between dots (the yellow dashed lines), each dot is fitted on its own.*

Cell 7 reproduces the effect in one dimension. The target is a slow sine plus a 6-cycle wiggle, sampled at 20 points (a Nyquist limit of 10 cycles), and the cell fits it with 25 values of σ between 0.5 and 100. The directions in $$B$$ are held fixed so that only the scale changes, every model receives the same 100 Adam steps, and the error is measured at the 380 points that lie between the training samples. The kernels are saved for the inset in the animation.

```python
def target_1d(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(2 * math.pi * x) + 0.5 * torch.sin(2 * math.pi * 6 * x)  # slow trend + 6-cycle wiggle

x_dots = (torch.arange(20) / 20).unsqueeze(-1); y_dots = target_1d(x_dots)  # 20 samples: Nyquist = 10 cycles
x_dense = (torch.arange(400) / 400).unsqueeze(-1); y_dense = target_1d(x_dense)
between = torch.ones(400, dtype=torch.bool); between[::20] = False  # dense points that are NOT training dots
SIGMAS = np.geomspace(0.5, 100, 25)
lags = torch.linspace(-0.25, 0.25, 201)  # v1 - v2, for plotting the induced kernel
fits, kernels, train_mse, held_mse = [], [], [], []
for sigma in SIGMAS:
    torch.manual_seed(SEED)
    model = coord_model(1, float(sigma))  # same seed -> same B directions, only the scale sigma changes
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(100):  # same small budget for every sigma
        loss = ((model(x_dots) - y_dots) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        dense = model(x_dense)
        fits.append(dense.squeeze(-1).numpy()); train_mse.append(loss.item())
        held_mse.append(((dense - y_dense)[between] ** 2).mean().item())
        kernels.append(torch.cos(2 * math.pi * model[0].B @ lags[None, :]).mean(0).numpy())  # k(v1 - v2)

np.savez(ARTIFACTS / "aliasing_trap.npz", sigmas=SIGMAS, x_dense=x_dense.squeeze(-1).numpy(), y_dense=y_dense.squeeze(-1).numpy(),
         x_dots=x_dots.squeeze(-1).numpy(), y_dots=y_dots.squeeze(-1).numpy(), fits=np.stack(fits),
         lags=lags.numpy(), kernels=np.stack(kernels), train_mse=train_mse, held_mse=held_mse)
best = int(np.argmin(held_mse))
for i in sorted(set(range(0, 25, 4)) | {best}):
    tag = "  <- best held-out" if i == best else ""
    print(f"sigma {SIGMAS[i]:6.2f} | train MSE {train_mse[i]:.1e} | between-dots MSE {held_mse[i]:.1e}{tag}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.6))
ax1.loglog(SIGMAS, train_mse, "o-", ms=3, label="train (the 20 dots)"); ax1.loglog(SIGMAS, held_mse, "o-", ms=3, label="between the dots")
ax1.set(xlabel="sigma", ylabel="MSE", title="underfit -> sweet spot -> alias"); ax1.legend()
ax2.plot(x_dense, y_dense, "k", lw=1, alpha=0.4, label="truth")
for i in [0, best, 24]:
    ax2.plot(x_dense, fits[i], lw=1.2, label=f"sigma = {SIGMAS[i]:.1f}")
ax2.plot(x_dots, y_dots, "ko", ms=4); ax2.set(xlabel="x", ylim=(-2.5, 2.5)); ax2.legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.show()
```
```text
sigma   0.50 | train MSE 8.1e-02 | between-dots MSE 8.8e-02
sigma   1.21 | train MSE 1.6e-04 | between-dots MSE 2.2e-02
sigma   2.92 | train MSE 2.5e-06 | between-dots MSE 4.1e-03  <- best held-out
sigma   7.07 | train MSE 4.0e-06 | between-dots MSE 2.1e-02
sigma  17.10 | train MSE 7.3e-06 | between-dots MSE 2.5e-01
sigma  41.35 | train MSE 5.1e-06 | between-dots MSE 6.1e-01
sigma 100.00 | train MSE 4.2e-06 | between-dots MSE 6.9e-01
```
![Output of cell 7]({{ '/assets/blog/mlps-blur-sharp-details/cell-07-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the error on the 20 training dots and between them as σ increases (both axes logarithmic). The training error drops and stays near zero, while the error between the dots traces a rough U with its lowest point near σ ≈ 3. Right: three of the fits. σ = 0.5 is too smooth, σ ≈ 2.9 follows the true curve, and σ = 100 hits every dot but is wrong in between.*

At σ = 0.5 the training error is 8.1e-02. Within 100 steps the model has not fitted the samples, and its curve follows the slow sine while smoothing the wiggle almost flat: underfitting caused by slow learning, the same effect observed in cell 3. As σ increases, the training error drops to the order of 1e-06 to 1e-05 and stays there, while the between-sample error reaches its minimum of 4.1e-03 at σ = 2.92 and then rises, to 2.5e-01 at σ = 17.10 and 6.9e-01 at σ = 100. At σ = 100 the fit is a narrow spike at every sample.

The minimum is consistent with the kernel-width picture: $$1/(2\pi\sigma)$$ at σ = 2.92 is 0.054, and the samples are 0.05 apart. The agreement should not be over-read, since neighbouring values of σ score almost as well and the position of the minimum also depends on the 100-step budget. It nonetheless suggests a practical procedure:

- Diagnose first. A training error that is high and still falling indicates that σ is too small (blur); a training error near zero combined with a poor held-out error indicates that σ is too large (aliasing).
- Start the sweep near $$\sigma \approx 1/(2\pi\,\Delta x)$$, where $$\Delta x$$ is the spacing of the training samples.
- Choose σ at the bottom of the held-out U-curve.

The rule is a starting point rather than a prescription. For the image, where training pixels are $$2/128$$ apart, it suggests σ ≈ 10. That value falls within the good range from cell 5, although σ = 1 scored 0.7 dB higher there, plausibly because natural images concentrate most of their energy at low frequencies.

## The physics payoff: multi-scale PINNs

### What is a PINN?

A physics-informed neural network (PINN) is a coordinate MLP $$u_\theta(x)$$ trained so that its output satisfies a known differential equation, rather than to match measured values of the solution. The equation itself supplies the training signal. The derivatives of the network's output with respect to its input are computed exactly by automatic differentiation and substituted into the equation; the mismatch, called the residual, is then driven toward zero at a set of collocation points $$x_1, \dots, x_N$$ spread over the domain. Boundary conditions enter as an additional penalty. For the problem used below, $$u'' = f$$ on $$(0, 1)$$ with $$u(0) = u(1) = 0$$, the loss in cell 8 is

$$\begin{aligned} \mathcal{L}(\theta) = {} & \frac{\frac{1}{N}\sum_{i=1}^{N}\big(u_\theta''(x_i) - f(x_i)\big)^2}{\frac{1}{N}\sum_{i=1}^{N} f(x_i)^2} \\ & + 10 \cdot \frac{u_\theta(0)^2 + u_\theta(1)^2}{2} \end{aligned}$$

The first term is the mean squared residual of the equation over the $$N = 256$$ collocation points, divided by the mean square of $$f$$ so that it reads as a relative error: a value of 1 means the network is no better than outputting a function with $$u'' = 0$$. The second term penalises any violation of the boundary conditions, with a weight of 10. Apart from the boundary values u(0) = u(1) = 0, the network is never shown a value of the solution $$u$$. If both terms reach zero, the network obeys the equation at every collocation point and satisfies the boundary conditions; with enough collocation points, the only function that can do so is a close approximation of the true solution.

![Illustration of a PINN loss: a candidate solution that misses the fast wiggle and the zero boundary values moves to the exact solution of u'' = f; the residual u'' - f below it shrinks to zero, and the equation term falls from 1.00 to 0, the boundary term from 0.90 to 0]({{ '/assets/blog/mlps-blur-sharp-details/pinn-loss.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*An illustration of how a PINN is scored, not a training run. The teal curve is a candidate solution and the grey curve is the exact one. The candidate starts smooth, missing the fast wiggle, and sitting at 0.3 instead of 0 at both ends (yellow dots). The orange area below is the residual, the amount by which the candidate's second derivative misses f at each point; the small ticks mark every fourth collocation point. The equation term starts at 1.00 because the missing wiggle accounts for almost all of f, and the boundary term starts at 0.90. Both fall to 0 as the candidate turns into the exact solution, without the network ever being shown a value of u inside the domain.*

The experiment uses the 1D Poisson problem from [Wang, Wang & Perdikaris (2021)](https://arxiv.org/abs/2012.10047):

$$\begin{gathered} u''(x) = f(x), \quad x \in (0, 1), \\ u(0) = u(1) = 0, \\ u(x) = \sin(2\pi x) + 0.1\sin(50\pi x) \end{gathered}$$

The solution combines one slow cycle with 25 fast ones, a simple stand-in for a slow trend carrying sharp local structure, such as a boundary layer or a thermal spike. The right-hand side $$f$$ is obtained by differentiating this solution twice, so the PINN is asked to recover a function whose second derivative is known everywhere.

The network still learns low frequencies first, but two new factors appear. First, the loss measures $$u''$$ rather than $$u$$, and differentiating $$\sin(2\pi k x)$$ twice multiplies it by $$(2\pi k)^2$$, so the squared loss weights frequency $$k$$ by $$k^4$$. The same error therefore costs $$25^4 \approx 390{,}000$$ times more in the fast mode. Even at one tenth of the amplitude, the fast mode accounts for roughly 3,900 times more of the loss, which makes errors in the slow sine almost invisible to the optimiser. [He et al. (2026)](https://arxiv.org/abs/2603.00904) describe this tension between the network's low-frequency bias and the operator's amplification of high frequencies. Other mechanisms also cause PINNs to fail, including imbalance between loss terms ([Wang, Yu & Perdikaris, 2022](https://arxiv.org/abs/2007.14527)) and ill-conditioned loss landscapes ([Krishnapriyan et al., 2021](https://arxiv.org/abs/2109.01050)), so spectral bias is one major cause among several.

Second, ReLU cannot be used. Its second derivative is zero almost everywhere, so cell 8 uses tanh activations.

### What is a multi-scale PINN?

A problem is multi-scale when its solution has important structure at very different sizes at the same time. The test solution here is the simplest case: a slow component that completes one cycle over the domain, plus a fast component one tenth as tall that completes 25,

$$u(x) = \underbrace{\sin(2\pi x)}_{\text{slow: 1 cycle}} + \underbrace{0.1\sin(50\pi x)}_{\text{fast: 25 cycles}}$$

A single σ has to place its frequencies somewhere. If σ is too small, the encoding cannot reach 25 cycles; if it is too large, the slow mode is neglected, and the loss already gives that mode little weight. Wang, Wang & Perdikaris address this by using several scales at once. A multi-scale PINN gives the network several Fourier-feature blocks, each drawn with its own σ, and joins them into one input vector:

$$\gamma_{\text{multi}}(x) = \big[\gamma_{\sigma_1}(x),\ \gamma_{\sigma_2}(x)\big]$$

Because the dot product of two concatenated vectors is the sum of the blocks' dot products, the input kernel of the multi-scale encoding is the sum of two stationary kernels, a wide one from $$\sigma_1$$ and a narrow one from $$\sigma_2$$. The network can therefore learn the slow trend quickly through the first block and the fast oscillation through the second, without one σ having to serve both. In cell 8, $$\sigma_1 = 1$$ and $$\sigma_2 = 20$$, so the first block's frequencies lie mostly below 2 cycles and the second block's mostly below 40.

![Top: the test solution as a slow one-cycle sine plus a fast 25-cycle sine one tenth as tall. Middle: the spread of feature frequencies in a sigma = 1 block (concentrated below about 2 cycles) and a sigma = 20 block (spread thinly out to about 40 cycles), with the needed frequencies 1 and 25 marked. Bottom: sigma = 1 alone misses 25 cycles, sigma = 20 alone has few features near 1 cycle, both blocks together cover both]({{ '/assets/blog/mlps-blur-sharp-details/multi-scale-encoding.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The top row builds the test solution from its two parts: a slow wave and a fast ripple one tenth as tall. The middle row shows, for each Fourier-feature block, how its random frequencies are spread: the σ = 1 block puts nearly all of them below about 2 cycles, while the σ = 20 block spreads them thinly from 0 to about 40 cycles. The green lines mark the two frequencies the solution needs. A σ = 1 block alone has nothing near 25 cycles, and a σ = 20 block alone has only a few features near 1 cycle; using both blocks covers both. The curves show the shape of each spread; their heights are not drawn to scale.*

The `MultiScaleFF` module in this post concatenates one 64-feature block per σ at the input, whereas the original design passes each block through a shared MLP and concatenates the outputs.

Cell 8 trains five width-64 tanh PINNs. They differ only in their encoder: none, σ = 1, σ = 10, σ = 20 and multi-scale {1, 20}. Each receives 1,000 Adam steps followed by up to 500 L-BFGS iterations on the loss defined above, with the residual normalised by the mean of $$f^2$$. Besides the relative $$L^2$$ error, the cell reports the amplitude each PINN recovers for each sine.

```python
def u_exact(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(2 * math.pi * x) + 0.1 * torch.sin(50 * math.pi * x)  # 1 slow cycle + 25 fast cycles

def f_rhs(x: torch.Tensor) -> torch.Tensor:
    return -(2 * math.pi) ** 2 * torch.sin(2 * math.pi * x) - 0.1 * (50 * math.pi) ** 2 * torch.sin(50 * math.pi * x)  # = u''

class MultiScaleFF(nn.Module):
    """One Fourier-feature block per sigma, concatenated: each block covers its own frequency band."""

    def __init__(self, sigmas: list[float], n_features: int = 64) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(FourierFeatures(1, n_features, s, seed=SEED + i) for i, s in enumerate(sigmas))
        self.out_dim = sum(b.out_dim for b in self.blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([b(x) for b in self.blocks], dim=-1)

def pinn_model(sigmas: list[float]) -> nn.Module:
    # tanh, not ReLU: a ReLU net is piecewise linear, so its u'' is zero almost everywhere
    if not sigmas:
        return make_mlp(1, width=64, act=nn.Tanh)
    encoder = MultiScaleFF(sigmas)
    return nn.Sequential(encoder, make_mlp(encoder.out_dim, width=64, act=nn.Tanh))

x_col = torch.linspace(0, 1, 256).unsqueeze(-1); f_col = f_rhs(x_col)  # collocation points, ~10 per fast cycle
x_bc = torch.tensor([[0.0], [1.0]])  # u(0) = u(1) = 0

def pinn_loss(model: nn.Module) -> torch.Tensor:
    x = x_col.clone().requires_grad_(True)
    u = model(x)
    du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
    return ((d2u - f_col) ** 2).mean() / f_col.pow(2).mean() + 10 * (model(x_bc) ** 2).mean()

x_eval = torch.linspace(0, 1, 2001).unsqueeze(-1); u_eval = u_exact(x_eval)
PINNS = {"plain": [], "sigma 1": [1.0], "sigma 10": [10.0], "sigma 20": [20.0], "multi {1, 20}": [1.0, 20.0]}
pinn_curves = {}
for name, sigmas in PINNS.items():
    torch.manual_seed(SEED)
    model = pinn_model(sigmas)
    adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(1000):
        loss = pinn_loss(model); adam.zero_grad(); loss.backward(); adam.step()
    lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=500, history_size=50, line_search_fn="strong_wolfe",
                              tolerance_grad=1e-12, tolerance_change=1e-15)  # same Adam -> L-BFGS recipe for every model

    def closure() -> torch.Tensor:
        lbfgs.zero_grad(); l = pinn_loss(model); l.backward(); return l

    lbfgs.step(closure)
    with torch.no_grad():
        u_pred = model(x_eval)
    pinn_curves[name] = u_pred.squeeze(-1).numpy()
    rel_l2 = ((u_pred - u_eval).norm() / u_eval.norm()).item()
    slow = 2 * (u_pred * torch.sin(2 * math.pi * x_eval)).mean().item()   # recovered amplitude of the slow mode
    fast = 2 * (u_pred * torch.sin(50 * math.pi * x_eval)).mean().item()  # recovered amplitude of the fast mode
    print(f"{name:>13} | rel L2 {rel_l2:.1e} | slow amp {slow:5.2f} (true 1.00) | fast amp {fast:5.2f} (true 0.10)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.6))
for ax, (lo, hi) in [(ax1, (0, 1)), (ax2, (0.2, 0.3))]:
    keep = (x_eval.squeeze(-1) >= lo) & (x_eval.squeeze(-1) <= hi)
    ax.plot(x_eval[keep], u_eval[keep], "k", lw=2.5, alpha=0.3, label="exact")
    for name, curve in pinn_curves.items():
        ax.plot(x_eval[keep], curve[keep.numpy()], lw=1, label=name)
    ax.set(xlabel="x", ylabel="u(x)", title=f"x in [{lo}, {hi}]")
ax1.legend(fontsize=8, ncol=3); plt.tight_layout(); plt.show()
```
```text
        plain | rel L2 1.0e+00 | slow amp -0.00 (true 1.00) | fast amp  0.00 (true 0.10)
      sigma 1 | rel L2 1.1e+00 | slow amp  0.23 (true 1.00) | fast amp  0.07 (true 0.10)
     sigma 10 | rel L2 4.8e-03 | slow amp  1.00 (true 1.00) | fast amp  0.10 (true 0.10)
     sigma 20 | rel L2 9.6e-01 | slow amp  0.04 (true 1.00) | fast amp  0.10 (true 0.10)
multi {1, 20} | rel L2 2.1e-01 | slow amp  0.96 (true 1.00) | fast amp  0.10 (true 0.10)
```
![Output of cell 8]({{ '/assets/blog/mlps-blur-sharp-details/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the exact solution (thick grey) and the five trained PINNs over the whole domain. Right: a close-up of x between 0.2 and 0.3. The σ = 10 curve lies on top of the exact solution, and the multi-scale curve has the right shape but bulges upward between the two ends. The σ = 20 curve captures only the fast wiggle around zero, the plain network stays flat at zero, and σ = 1 has the wrong shape altogether.*

- The plain network recovers 0.00 of both sines ($$u \approx 0$$, error 1.0). Spectral bias blocks the fast mode, and the $$k^4$$ weighting hides the slow one.
- σ = 1 recovers most of the fast amplitude (0.07 of 0.10) but only 0.23 of the slow one, with an error of 1.1. Its encoding contains no frequency near 25 cycles, so the fast content it does produce comes from the MLP's nonlinearity, and the overall fit has the wrong shape.
- σ = 10 recovers both modes, 1.00 and 0.10, with an error of 4.8e-03. A Gaussian with σ = 10 draws frequencies both near 1 cycle and above 20 cycles.
- σ = 20 overshoots. It captures the fast mode exactly (0.10) but loses the slow one (0.04, error 0.96).
- Multi-scale {1, 20} recovers both amplitudes, 0.96 and 0.10, without retuning. Its error of 0.21 comes from a smooth upward bulge that is zero at the two boundaries, visible in the close-up panel; the fast oscillation itself is reproduced.

A well-chosen single σ is far more accurate. The value of the multi-scale encoding is robustness: a single σ = 20 encoder loses the slow physics, while the multi-scale encoder, which places a σ = 1 block next to a σ = 20 block, recovers it. The σ = 20 block inside the multi-scale model is a separate random draw, so the comparison is indicative rather than perfectly controlled. In real multi-scale problems the relevant scales are rarely known in advance, and every σ trial requires a full PDE solve. A digital-twin surrogate that must track a slow trend while still catching a local spike ahead of a failure faces exactly this situation.

These results do not fully match the paper. Wang, Wang & Perdikaris report errors "ranging from 10% to above 100%" for plain PINNs and for single-scale Fourier features with σ between 1 and 50, and 1.36e-03 for multi-scale {1, 10} after 40,000 Adam iterations. The most likely difference is the optimiser: [Khodakarami et al. (2026)](https://arxiv.org/abs/2602.19265) find that second-order methods recover high-frequency modes earlier, and L-BFGS approximates a second-order method. The multi-scale run here also uses the simpler concatenated input and under a minute of CPU time, so its error of 0.21 says little about the original architecture.

[SIREN (Sitzmann et al., 2020)](https://arxiv.org/abs/2006.09661) applies $$\sin(\omega_0 W x + b)$$ in every layer instead of only at the input. The derivative of a sine network is itself a sine network, so $$u''$$ stays smooth and well scaled, the same property that leads cell 8 to use tanh instead of ReLU. The cost is a sensitive initialisation. Its frequency factor $$\omega_0$$ (30 in the paper) plays much the same role as σ here.

## Where the idea appears in practice

Frequency encodings placed in front of coordinate MLPs are common across the field. NeRF ([Mildenhall et al., 2020](https://arxiv.org/abs/2003.08934)) encodes 3D position and viewing direction with octave-spaced sines and cosines, and its ablations become blurry without them. Neural signed distance functions used for robot collision checking need sharp surfaces. Coordinate networks for CT and MRI reconstruction must resolve fine anatomy from few measurements, and neural compression stores a signal in the weights of a small coordinate MLP; all of them face the same eigenvalue cliff. [Instant-NGP (Müller et al., 2022)](https://arxiv.org/abs/2201.05989) replaces the sinusoids with a multi-resolution hash grid of learned features, which turns fine detail into a table lookup. [Audia et al. (2025)](https://arxiv.org/abs/2504.13412) apply the same NTK tools to learnable multigrid encodings, close relatives of hash grids, to explain how such grids recover fine detail.

## Takeaways and further reading

1. The NTK assigns each frequency of the error a decay $$e^{-\eta \lambda_k t}$$, and on raw coordinates a ReLU MLP's $$\lambda_k$$ spans more than three orders of magnitude (cell 4). Edges are learned last, and often not within the training budget.
2. A training error that is high and still falling means σ is too small; a training error near zero with a poor held-out error means σ is too large. A sweep should start near $$\sigma \approx 1/(2\pi\Delta x)$$ and settle at the bottom of the held-out U-curve (cell 7).
3. `FourierFeatures` adds about ten lines in front of any coordinate MLP. For PDEs whose scales are unknown, concatenating a few σ blocks provides inexpensive insurance (cell 8).

Trade-offs:

- σ must be tuned, and too large a value fails far more severely than too small a one (9.3 dB against the raw model's 20.4 dB on held-out pixels).
- Fourier features make high frequencies fast to learn; they cannot supply frequencies the data does not contain. Detail above the training grid's Nyquist limit remains out of reach (the 32+ ring in cell 6).
- Multi-scale encodings buy robustness rather than accuracy (0.21, against 4.8e-03 for a well-tuned σ).

Further reading:

- [Tancik et al., 2020](https://arxiv.org/abs/2006.10739), "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains": the method and the NTK argument behind it.
- [Jacot, Gabriel & Hongler, 2018](https://arxiv.org/abs/1806.07572), "Neural Tangent Kernel": the origin of $$\Theta$$ and the gradient-flow formula.
- [Rahaman et al., 2019](https://arxiv.org/abs/1806.08734), "On the Spectral Bias of Neural Networks": the phenomenon, measured.
- [Wang, Wang & Perdikaris, 2021](https://arxiv.org/abs/2012.10047), "On the eigenvector bias of Fourier feature networks": multi-scale Fourier features for PINNs and the Poisson problem used here.
- [Khodakarami et al., 2026](https://arxiv.org/abs/2602.19265), "Spectral bias in physics-informed and operator learning": why the optimiser changes the order in which frequencies are learned.
- [He et al., 2026](https://arxiv.org/abs/2603.00904), "From Frequency Bias to Spectral Balance": the operator side of the PINN story, and a preconditioner for it.
- [Ou & Zhuang, 2025](https://arxiv.org/abs/2512.15169), "Understanding NTK Variance in Implicit Neural Representations": an NTK-conditioning view of why positional encodings and related techniques work.
