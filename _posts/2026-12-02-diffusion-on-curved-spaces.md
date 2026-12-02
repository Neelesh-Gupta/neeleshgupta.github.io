---
layout: post
title: "When Gaussian Noise Breaks Rotations, Spheres and Molecules: Diffusion on Curved Spaces"
date: 2026-12-02 18:00:00+0530
description: Why plain Gaussian noise breaks data on spheres and rotations, why projecting it back works for tiny steps but not one big jump, and how to diffuse on curved spaces instead.
tags: diffusion generative-models geometry riemannian proteins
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
  /* the table of formulas: wide middle column, and one block per row on narrow screens */
  .post-content table:has(td mjx-container) th:nth-child(1) { width: 16%; }
  .post-content table:has(td mjx-container) th:nth-child(2) { width: 46%; }
  @media (max-width: 991px) {
    .post-content table:has(td mjx-container) thead { display: none; }
    .post-content table:has(td mjx-container), .post-content table:has(td mjx-container) tbody,
    .post-content table:has(td mjx-container) tr, .post-content table:has(td mjx-container) td { display: block; width: 100%; }
    .post-content table:has(td mjx-container) td { border: 0; padding: .15rem 0; }
    .post-content table:has(td mjx-container) tr { border-bottom: 1px solid rgba(128, 128, 128, .35); padding: .5rem 0; }
  }
  @media (max-width: 359px) { .post-content mjx-container[display] { font-size: 78% !important; } }
</style>

A model that learns where earthquakes happen could invent new ones that look plausible. A diffusion model seems like a good choice, because that's what works so well for images. Random noise is added to the data, a little at a time, until nothing recognisable is left, and then a network is trained to run the whole thing backwards. But an earthquake is a point on the globe. Nudged with some Gaussian noise, it ends up happening somewhere up in the sky, or deep underground.

There's no bug. The recipe just assumes that any numbers can be added to the data and the result will still be data. That works for a grid of pixels. It doesn't work for a point on a globe, or for the way a robot is holding its hand. And when every atom of a molecule is jiggled separately, bonds that should keep their length get stretched.

The natural fix is to add the noise anyway and then push the point back onto the surface. It's tempting to say that this simply fails, but tests show something more interesting. With lots of tiny steps it works beautifully, and with one big step it goes badly wrong. Sadly, the big step is the one that makes training fast.

This post is about why that happens and what to do instead. It starts with what a curved space is and how to take a step on one. Then the Gaussian gets swapped for its curved cousin, and two clusters of points spread out over a sphere and come back together. After that, the same ideas carry over to rotations, where there's a factor-of-two trap waiting, and to molecules. There are plenty of formulas along the way but no derivations, and most of them get checked in code.

## What goes wrong, and when it matters

Here's that first experiment as a picture. Every dot begins on the sphere and gets its own push of Gaussian noise.

![Points spread over a sphere drift off its surface as Gaussian noise grows from 0 to 0.6, turning orange, while the average squared length rises from 1.00 to 2.08; then they return.]({{ '/assets/blog/diffusion-on-curved-spaces/noise-leaves-sphere.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*As the noise grows, the dots drift off the surface and turn orange. By the end most of them are floating outside the sphere.*

A rotation suffers in its own way. It's usually stored as a small matrix, and once noise is added to that matrix, whatever it was meant to turn comes out stretched, sheared or even mirrored.

So data on a curved space needs noise that stays on that space. That means swapping three parts of an ordinary diffusion model. (The score is the arrow a diffusion model learns. It points from noise back towards the data.)

| Part | Flat version | Curved version |
|---|---|---|
| The step | add a vector | walk along the surface (exp map) |
| The noise | Gaussian | heat kernel |
| The score | arrow towards the data | arrow along the surface towards the data |

This only matters if the data is **stored** as directions, rotations or angles, and it doesn't have to be. [AlphaFold 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11168924) stores a molecule as raw atom positions. Any position in 3D space is allowed, so there's nothing for plain noise to break. Whether other models should do the same is a fair question, and the last part of the post comes back to it.

Vectors, matrices, some basic probability and a little NumPy are enough to follow along. Nothing is trained here. Where a real model would use a neural network, the code uses an exact formula instead. That shows how the method works, but it says nothing about how well a network would learn it. Everything runs on a CPU in about two minutes, and the first cell just pins the versions and sets up the colours.

```python
%pip install -q "numpy==2.3.3" "matplotlib==3.10.8"
import numpy as np
from numpy.polynomial import legendre
import matplotlib
import matplotlib.pyplot as plt

SEED = 0
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"   # correct curved method / broken method / exact formula
INK, GRAY = "#33322e", "#8a8984"
plt.rcParams.update({
    "figure.figsize": (7.5, 4.2), "figure.dpi": 110, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "lines.linewidth": 2, "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
})
print(f"numpy {np.__version__} | matplotlib {matplotlib.__version__} | seed {SEED}")
```
```text
numpy 2.3.3 | matplotlib 3.10.8 | seed 0
```

Those are the versions behind every result below. Each cell sets its own random seed, so a fresh run should give the same numbers.

How far off the sphere does the noise push things? A point $$x$$ on the unit sphere in $$d+1$$ dimensions has length 1. Once Gaussian noise $$\epsilon$$ with standard deviation $$\sigma$$ is added in every direction, its average squared length becomes

$$\mathbb{E}\left[\lVert x+\epsilon\rVert^2\right] = 1+(d+1)\sigma^2.$$

where $$\mathbb{E}$$ means "average of" and $$\lVert\cdot\rVert$$ is length. An ordinary sphere has $$d=2$$, which gives $$1+3\sigma^2$$, and that is more than 1 for any noise at all.

For rotations there are two rules to break. A rotation is a $$3\times3$$ matrix $$R$$ with $$R^\top R=I$$, which says that it keeps lengths and angles, and $$\det R=1$$, which says that it doesn't mirror anything. The next cell adds noise to points and rotations and measures the damage.

```python
def unit(x: np.ndarray) -> np.ndarray:
    """Rescale every row to length 1, which puts it on the sphere."""
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

rng = np.random.default_rng(SEED)
points = unit(rng.normal(size=(100_000, 3)))               # valid: every point has length 1
fig, ax = plt.subplots()
for sigma, color in zip((0.1, 0.3, 0.6), (GREEN, BLUE, ORANGE)):
    noisy = points + sigma * rng.normal(size=points.shape)
    length = np.linalg.norm(noisy, axis=1)
    print(f"sphere   sigma={sigma}: average squared length {np.mean(length**2):.3f} | formula {1 + 3 * sigma**2:.3f}")
    ax.hist(length, bins=120, density=True, histtype="step", lw=2, color=color, label=f"sigma = {sigma}")
ax.axvline(1, color=INK, ls="--", lw=1.5, label="the sphere (length 1)")
ax.set(xlabel="length of the noisy point", ylabel="density", title="Gaussian noise moves points off the sphere")
ax.legend(frameon=False)

R = np.eye(3)                                              # a valid rotation: R^T R = I and det = 1
for sigma in (0.1, 0.3, 0.6):
    noisy = R + sigma * rng.normal(size=(20_000, 3, 3))
    det = np.linalg.det(noisy)
    off = np.linalg.norm(noisy.transpose(0, 2, 1) @ noisy - np.eye(3), axis=(1, 2)).mean()
    print(f"rotation sigma={sigma}: det is off 1 by {np.abs(det - 1).mean():.3f} on average"
          f" | R^T R is off I by {off:.3f} | mirrored (det < 0): {np.mean(det < 0):.1%}")
plt.show()
```
```text
sphere   sigma=0.1: average squared length 1.029 | formula 1.030
sphere   sigma=0.3: average squared length 1.271 | formula 1.270
sphere   sigma=0.6: average squared length 2.080 | formula 2.080
rotation sigma=0.1: det is off 1 by 0.139 on average | R^T R is off I by 0.473 | mirrored (det < 0): 0.0%
rotation sigma=0.3: det is off 1 by 0.439 on average | R^T R is off I by 1.517 | mirrored (det < 0): 0.5%
rotation sigma=0.6: det is off 1 by 1.070 on average | R^T R is off I by 3.663 | mirrored (det < 0): 21.5%
```
![Output of cell 2]({{ '/assets/blog/diffusion-on-curved-spaces/cell-02-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*How long the points are after the noise is added. Valid points would all sit on the dashed line at length 1. With more noise they spread wider and drift further out.*

The measured averages land within 0.001 of the formula each time: 1.029 against 1.030, 1.271 against 1.270, and 2.080 against 2.080.

The rotations come off worse. At $$\sigma=0.3$$ the determinant is already off by 0.439 on average. By $$\sigma=0.6$$, 21.5% of the matrices have a negative determinant, which means there's a mirror flip hiding inside them. In chemistry that's serious, because the mirror image of a molecule can be a different molecule.

Everything could still be pushed back onto the surface afterwards, of course. Judging whether that works, though, takes a clear idea of what moving on a curved space even means.

## What a curved space is

To an ant on a globe, the ground looks perfectly flat, and only a very long walk would show it that the world is round. A **Riemannian manifold** is that idea made precise: a smooth space that looks flat up close, with a ruler at every point.

The ruler is called the **metric**, written $$g_x(u,v)$$. It takes two small arrows $$u$$ and $$v$$ at the point $$x$$ and returns their inner product, which is enough to measure lengths and angles there:

$$\lVert v\rVert_x = \sqrt{g_x(v,v)}.$$

For a sphere sitting in ordinary 3D space, the metric is just the everyday dot product, $$g_x(u,v)=u\cdot v$$. Adding up the lengths of lots of tiny arrows along a path gives the length of the path. The straightest possible path is called a **geodesic**. On a sphere these are the great circles, which are roughly the routes that planes fly.

Curvature shows up in two geodesics that start side by side, pointing the same way. On a flat sheet they keep the same distance forever. On a sphere they drift together, and on a saddle they drift apart.

![Two ants walk straight ahead side by side on a flat sheet, a sphere and a saddle: the yellow gap between them stays the same, shrinks and grows.]({{ '/assets/blog/diffusion-on-curved-spaces/three-curvatures.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Two ants set off side by side and walk straight ahead. The yellow line is the gap between them: it stays the same on the flat sheet, shrinks on the sphere and grows on the saddle.*

It also shows up in what happens to an arrow carried around a closed loop without ever being twisted. On a flat sheet it comes home exactly as it left. On a sphere it comes home turned, and the angle is the curvature $$K$$ added up over the area inside the loop:

$$\text{turn} = \int_{\text{inside}} K\,dA.$$

A sphere of radius 1 has $$K=1$$ everywhere, so there the turn is simply the area. One example is the triangle that runs from the north pole down to the equator, a quarter of the way around, and back up again. It covers one eighth of the sphere, an area of $$4\pi/8=\pi/2$$, so the arrow comes back turned by 90 degrees.

![A yellow arrow is carried without twisting around a triangle covering one eighth of a sphere, and returns to the top turned by 90 degrees from the orange arrow left behind.]({{ '/assets/blog/diffusion-on-curved-spaces/parallel-transport.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The yellow arrow slides around the triangle without ever twisting, and yet when it gets back to the top it points 90 degrees away from the orange copy that stayed behind.*

That is also why flat formulas go wrong on a sphere. They compare directions at two different places as if nothing had turned in between.

The last tool for now is the **gradient** of a function $$f$$, meaning the direction along the surface in which $$f$$ grows fastest. It's the usual gradient of $$f$$ in the space around the surface, with whatever part sticks out dropped:

$$\nabla_{\mathcal M} f(x) = \Pi_x\big(\nabla f(x)\big),$$

Here $$\mathcal M$$ is the manifold, and $$\Pi_x$$ is the operation that does the dropping, which comes next.

## Moving on a curved space

A short walk on a globe can be planned with a flat map. The map is laid on the globe at the starting point, the step is drawn on it, and then the map is bent down until the step touches the globe. That flat map is the **tangent plane**. At a point $$x$$ it's written $$T_x\mathcal M$$, and it holds every arrow at $$x$$ that lies flat against the surface. On a unit sphere, three operations are needed:

| Operation | Formula | In words |
|---|---|---|
| Project | $$\Pi_x(u)=u-(u\cdot x)\,x$$ | remove the part of $$u$$ that sticks out |
| Exp map | $$\exp_x(v)=\cos(\lVert v\rVert)\,x+\sin(\lVert v\rVert)\,\dfrac{v}{\lVert v\rVert}$$ | walk from $$x$$ in direction $$v$$, for distance $$\lVert v\rVert$$ |
| Log map | $$\log_x(y)=\operatorname{dist}(x,y)\,\dfrac{\Pi_x(y)}{\lVert\Pi_x(y)\rVert}$$ | the arrow at $$x$$ that lands on $$y$$ |

The distance along the surface is $$\operatorname{dist}(x,y)=\arccos(x\cdot y)$$. Project and exp are easy to confuse: project flattens an arrow onto the map, and exp bends it onto the globe. (When $$v$$ is zero there's no step to take, and exp stays at $$x$$.)

![A straight blue step on the tangent plane bends onto the sphere with the exp map and lands on the green point, then straightens again with the log map; plain x + v lies off the sphere.]({{ '/assets/blog/diffusion-on-curved-spaces/exp-log-map.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The blue arrow starts on the flat tangent plane. Exp bends it onto the sphere until it lands on the green dot, and log straightens it out again. Plain addition would end at the orange dot, off the sphere.*

In the code, `to_tangent` is $$\Pi_x$$, `exp_map` is $$\exp_x$$ and `log_map` is $$\log_x$$. The distance is computed with `arctan2`, which stays accurate even when two points are very close. If it's all correct, exp should undo log, and everything that comes out of exp should have length 1.

```python
def to_tangent(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Remove the part of u that points off the sphere at x."""
    return u - np.sum(u * x, axis=-1, keepdims=True) * x

def exp_map(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Walk from x along the great circle in direction v, for distance |v|."""
    d = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.cos(d) * x + np.sinc(d / np.pi) * v          # sinc gives sin(d)/d and is safe at d = 0

def log_map(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The tangent step at x that lands on y (undefined when y is exactly opposite x)."""
    flat = to_tangent(x, y)
    s = np.linalg.norm(flat, axis=-1, keepdims=True)
    d = np.arctan2(s, np.sum(x * y, axis=-1, keepdims=True))   # distance along the surface
    return d * flat / s

rng = np.random.default_rng(SEED)
x, y = unit(rng.normal(size=(10_000, 3))), unit(rng.normal(size=(10_000, 3)))
v = log_map(x, y)
back = exp_map(x, v)
print(f"v lies in the tangent plane:   largest |v . x|      = {np.abs(np.sum(v * x, 1)).max():.0e}")
print(f"exp undoes log:                largest |back - y|   = {np.abs(back - y).max():.0e}")
print(f"exp stays on the sphere:       largest ||back| - 1| = {np.abs(np.linalg.norm(back, axis=1) - 1).max():.0e}")
straight = np.linalg.norm(x + v, axis=1)
print(f"plain x + v without exp:       average length       = {straight.mean():.3f}")
north = np.array([0.0, 0.0, 1.0])
for nudge in (1e-3, -1e-3):                                # two targets almost opposite the north pole
    w = log_map(north, unit(np.array([nudge, 0.0, -1.0])))
    print(f"near the opposite point, nudge {nudge:+.3f}: log points towards x = {w[0]:+.3f}")
```
```text
v lies in the tangent plane:   largest |v . x|      = 2e-14
exp undoes log:                largest |back - y|   = 1e-15
exp stays on the sphere:       largest ||back| - 1| = 4e-16
plain x + v without exp:       average length       = 1.918
near the opposite point, nudge +0.001: log points towards x = +3.141
near the opposite point, nudge -0.001: log points towards x = -3.141
```

Exp undoes log to about 15 decimal places, and the lengths are 1 to within 4e-16. With plain $$x+v$$, by contrast, the average length is 1.918.

The last two lines show the one place where this breaks. The code picks two targets almost exactly opposite the north pole, only 0.002 apart, and log points towards $$x=+3.141$$ for one and $$-3.141$$ for the other. From the North Pole, every direction leads to the South Pole and none is shorter than the rest, so log has no single answer to give.

## Noise on a curved space

A step on a curved space can also be random. In flat space, noise spreads out like ink in water. On a sphere, a better picture is a metal ball with a flame held to one spot, where the heat creeps outwards until the whole ball is equally warm.

The maths of spreading uses the **Laplace-Beltrami operator** $$\Delta_{\mathcal M}$$, which is the curved version of adding up second derivatives. At each point it measures how far a value sits below the average of its neighbours:

$$\Delta_{\mathcal M} f = \frac{1}{\sqrt{\lvert g\rvert}}\sum_{i,j}\partial_i\left(\sqrt{\lvert g\rvert}\;g^{ij}\,\partial_j f\right).$$

Here the metric is written as a matrix $$g$$ in some coordinates. Then $$\lvert g\rvert$$ is its determinant, $$g^{ij}$$ are the entries of its inverse, and $$\partial_i$$ is the slope along coordinate $$i$$. In flat space $$g$$ is the identity matrix, and what's left is the ordinary sum of second derivatives.

The spread $$p_t$$ of a crowd of random points at time $$t$$ follows the **heat equation**

$$\frac{\partial p_t}{\partial t} = \tfrac12\,\Delta_{\mathcal M}\,p_t.$$

while each single point in the crowd follows **Brownian motion**. On the unit sphere of dimension $$d$$, if $$dB$$ is ordinary noise in the space around the sphere, that motion is

$$dX = \Pi_X\,dB-\frac{d}{2}\,X\,dt.$$

The first part is noise pressed flat against the surface. The second part pulls inwards, because a point that only took flat steps would slowly drift off the sphere. In code there's an easier way to get the same motion, called a **geodesic random walk**, which takes a tiny flat step and bends it with exp:

$$X_{\text{next}}=\exp_X\left(\sqrt{\Delta t}\;\Pi_X z\right),\qquad z\sim\mathcal N(0,I),$$

Here $$\Delta t$$ is the length of one time step and $$z$$ is plain Gaussian noise. The inward pull is gone because exp already lands on the sphere. This is the walk that [De Bortoli et al. (2022)](https://arxiv.org/abs/2202.02763) use.

A walk follows one point at a time. The **heat kernel** $$p_t(x,x_0)$$ gives the answer straight away: where a point that started at $$x_0$$ is likely to be at time $$t$$. It does the job that the Gaussian does in flat space. On the ordinary sphere it's a sum:

$$p_t(x,x_0)=\sum_{\ell=0}^{\infty}\frac{2\ell+1}{4\pi}\,e^{-\ell(\ell+1)t/2}\,P_\ell(x\cdot x_0),$$

The $$P_\ell$$ are Legendre polynomials, a standard family of wavy functions, and a larger $$\ell$$ means finer detail. Fine detail fades fastest. As $$t$$ grows only $$\ell=0$$ is left, and that term equals $$1/4\pi$$ everywhere, which is a perfectly even spread. Nothing has to pull the points back to a centre, either. A sphere has a limited area, so the noise has nowhere to run off to.

![Heat starts as one hot spot at the top of a sphere and spreads until the whole sphere is nearly one even green colour, while the average height falls from 0.95 to 0.05.]({{ '/assets/blog/diffusion-on-curved-spaces/heat-spreads.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Heat starts at the top and spreads until the whole sphere is nearly the same green, the colour for an even spread. The average height falls from near 1 to near 0, because an even spread has as much below the equator as above it.*

There's a tidy way to check all this. If every point starts at the north pole, where the height is 1, the formula says that the average height at time $$t$$ is exactly $$e^{-t}$$. The next cell sends 100,000 points on a random walk and compares.

```python
def random_walk(x: np.ndarray, t: float, steps: int, rng: np.random.Generator) -> np.ndarray:
    """Brownian motion on the sphere: many tiny tangent steps, each bent onto the surface by exp."""
    for _ in range(steps):
        x = exp_map(x, to_tangent(x, np.sqrt(t / steps) * rng.normal(size=x.shape)))
    return unit(x)

def height_density(z: np.ndarray, t: float, terms: int = 80) -> np.ndarray:
    """Heat kernel as a density over height z, for points started at the north pole (z = 1)."""
    l = np.arange(terms)
    return legendre.legval(z, (2 * l + 1) / 2 * np.exp(-l * (l + 1) * t / 2))

rng = np.random.default_rng(SEED)
N = 100_000
start = np.tile(north, (N, 1))
z_line = np.linspace(-1, 1, 400)
fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.2), sharex=True)
for ax, t in zip(axes, (0.1, 0.5, 1.0, 2.0)):
    z = random_walk(start, t, 200, rng)[:, 2]
    ax.hist(z, bins=40, range=(-1, 1), density=True, color=BLUE, alpha=0.35)
    ax.plot(z_line, height_density(z_line, t), color=GREEN)
    ax.set(title=f"t = {t}", xlabel="height z", ylim=(0, None))
    print(f"t={t}: average height  random walk {z.mean():.3f} | exact e^-t {np.exp(-t):.3f}")
axes[0].set_ylabel("density")
fig.suptitle("Bars: random walk.  Line: heat kernel formula")
fig.tight_layout()
plt.show()
```
```text
t=0.1: average height  random walk 0.904 | exact e^-t 0.905
t=0.5: average height  random walk 0.607 | exact e^-t 0.607
t=1.0: average height  random walk 0.365 | exact e^-t 0.368
t=2.0: average height  random walk 0.136 | exact e^-t 0.135
```
![Output of cell 4]({{ '/assets/blog/diffusion-on-curved-spaces/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The bars are the random walk and the green line is the heat kernel. Early on almost every point is still near the top (height 1), and by t = 2 they cover the whole sphere with only a slight lean towards the top.*

The bars follow the line at all four times, and the averages stay within 0.003 of $$e^{-t}$$, for example 0.607 against 0.607 at $$t=0.5$$ and 0.136 against 0.135 at $$t=2$$. That's reassuring, because the simulation never uses a Legendre polynomial and the formula never takes a step.

## The twist: one big jump fails

The shortcut from the introduction can now be tested. It adds plain Gaussian noise, pushes the point back to length 1, and forgets about the geometry.

Why would anyone want one big jump at all? Because of training. Every training example needs the data at some random noise level $$t$$. In flat space a single formula gives it straight away, and the slow route is to walk every little step in between. On curved spaces people do both. De Bortoli et al. walk the steps, while [FrameDiff (Yim et al., 2023)](https://arxiv.org/abs/2302.02277), a model for proteins, draws straight from the heat kernel for rotations. A projected jump would be just as quick and wouldn't need a heat kernel, provided it gives the same points.

![Two spheres with the same noise time: one big projected jump leaves the average height at 0.36 at t = 2, while many tiny projected steps reach the exact 0.14.]({{ '/assets/blog/diffusion-on-curved-spaces/jump-vs-steps.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Both spheres get the same amount of noise time. The single big jump (orange) leaves too many points near the top, while the many tiny steps (blue) keep up with the exact average height in green.*

Four things seem worth testing. How far off is the big jump? Can a better noise size rescue it? Does all that projecting make evenly spread points bunch up somewhere? And if tiny steps are the cure, how many are needed?

```python
def project_steps(x: np.ndarray, t: float, steps: int, rng: np.random.Generator) -> np.ndarray:
    """Add plain Gaussian noise, project back to length 1, and repeat. steps = 1 is the big jump."""
    for _ in range(steps):
        x = unit(x + np.sqrt(t / steps) * rng.normal(size=x.shape))
    return x

rng = np.random.default_rng(SEED)
for t in (0.1, 1.0, 2.0):
    jump, tiny = (project_steps(start, t, k, rng)[:, 2].mean() for k in (1, 200))
    print(f"t={t}: average height  one jump {jump:.3f} | 200 tiny steps {tiny:.3f} | exact {np.exp(-t):.3f}")

# Is the big jump only using the wrong noise size? Tune it until the average height is right at t = 1.
lo, hi = 1.0, 4.0
noise = rng.normal(size=start.shape)
for _ in range(40):
    mid = (lo + hi) / 2
    z = unit(start + np.sqrt(mid) * noise)[:, 2]
    lo, hi = (mid, hi) if z.mean() > np.exp(-1) else (lo, mid)
exact_sq = (1 + 2 * np.exp(-3)) / 3
print(f"tuned jump at t=1: average height {z.mean():.3f} (exact {np.exp(-1):.3f})"
      f" | average z^2 {np.mean(z**2):.3f} (exact {exact_sq:.3f})")

even = project_steps(unit(rng.normal(size=(N, 3))), 20 * 0.5**2, 20, rng)
print(f"even sphere, 20 projected rounds:    average z {even[:, 2].mean():+.3f} (even: 0)"
      f" | average z^2 {np.mean(even[:, 2]**2):.3f} (even: 0.333)")

def nearest_rotation(M: np.ndarray) -> np.ndarray:
    """Project each 3x3 matrix onto the closest rotation, using the SVD."""
    U, _, Vt = np.linalg.svd(M)
    U[:, :, 2] *= np.sign(np.linalg.det(U @ Vt))[:, None]  # flip one axis if the result is a mirror image
    return U @ Vt

Rs = nearest_rotation(rng.normal(size=(20_000, 3, 3)))     # evenly spread random rotations
for _ in range(20):
    Rs = nearest_rotation(Rs + 0.5 * rng.normal(size=Rs.shape))
trace = np.trace(Rs, axis1=1, axis2=2)
print(f"even rotations, 20 projected rounds: average trace {trace.mean():+.3f} (even: 0)"
      f" | average trace^2 {np.mean(trace**2):.3f} (even: 1)")

ts = np.linspace(0.02, 3, 25)
counts = np.array([1, 2, 4, 8, 16, 32, 64, 128])
jumps = [project_steps(start, t, 1, rng)[:, 2].mean() for t in ts]
by_count = [project_steps(start, 1.0, k, rng)[:, 2].mean() for k in counts]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
a.plot(ts, jumps, color=ORANGE, label="one big projected jump")
a.plot(ts, np.exp(-ts), color=GREEN, label="exact")
a.set(xlabel="noise time t", ylabel="average height", title="The gap grows with time", ylim=(0, 1))
b.plot(counts, by_count, "o-", color=BLUE, mec="white", label="projected steps")
b.axhline(np.exp(-1), color=GREEN, label="exact")
b.set(xscale="log", xlabel="number of steps (t = 1 in total)", title="Many tiny steps reach the exact answer")
b.set_xticks(counts, [str(k) for k in counts]); b.minorticks_off()
for ax in (a, b):
    ax.legend(frameon=False)
fig.tight_layout()
plt.show()
```
```text
t=0.1: average height  one jump 0.900 | 200 tiny steps 0.904 | exact 0.905
t=1.0: average height  one jump 0.483 | 200 tiny steps 0.369 | exact 0.368
t=2.0: average height  one jump 0.358 | 200 tiny steps 0.132 | exact 0.135
tuned jump at t=1: average height 0.368 (exact 0.368) | average z^2 0.399 (exact 0.367)
even sphere, 20 projected rounds:    average z +0.000 (even: 0) | average z^2 0.333 (even: 0.333)
even rotations, 20 projected rounds: average trace -0.002 (even: 0) | average trace^2 0.996 (even: 1)
```
![Output of cell 5]({{ '/assets/blog/diffusion-on-curved-spaces/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*On the left, the average height after one projected jump (orange) against the exact value (green). On the right, the same total noise is split into more and more projected steps, until the dots settle on the exact line.*

For a small amount of noise the jump is fine, with 0.900 against 0.905 at $$t=0.1$$. From there it falls further and further behind: 0.483 against 0.368 at $$t=1$$, and 0.358 against 0.135 at $$t=2$$. Meanwhile 200 tiny steps stay within 0.003 of the exact answer at all three times.

Maybe the jump just has the wrong amount of noise. The code therefore tunes it until the average height at $$t=1$$ comes out right, and the spread is still wrong: the average squared height is 0.399, where the exact value is 0.367. Tuning fixes the size of the noise but not its shape.

Bunching up turns out not to be a problem. After 20 rounds of noise and projection, points that were evenly spread over the sphere still are (average height +0.000, average height squared 0.333). The same goes for rotations, checked here with the trace, the sum of a matrix's diagonal. Its average is -0.002 where it should be 0, and its average square is 0.996 where it should be 1. Plain Gaussian noise has no favourite direction, so on these two spaces projecting can't create one.

The right-hand plot shows how many steps are enough. Going from one step to two already helps a lot, 4 to 8 steps dip slightly below the exact line, and from a few dozen onwards the dots sit right on it.

A wrong jump matters because the reverse process undoes many tiny steps. A network trained on points from a big projected jump learns its arrows for a different set of points from the ones it will meet.

## The score and the reverse process

The **score** $$\nabla_{\mathcal M}\log p_t(x)$$ is the arrow from the table near the start. It points along the surface towards places where the data is denser, and generating something new means starting from noise and following it backwards.

For plain Brownian motion, the whole reverse process fits on one line. If $$T$$ is the final noise time and $$Y$$ is the point being cleaned up, then

$$dY_s = \nabla_{\mathcal M}\log p_{T-s}(Y_s)\,ds+dW_s^{\mathcal M},$$

where $$s$$ runs from 0 (pure noise) to $$T$$ and $$W^{\mathcal M}$$ is Brownian motion on the surface. The score comes in with a plus sign, so it pulls points towards the data. In practice each step is the same move as before, a flat step that gets bent onto the sphere:

$$Y_{\text{next}}=\exp_Y\left(\Delta t\,\nabla_{\mathcal M}\log p_t(Y)+\sqrt{\Delta t}\;\Pi_Y z\right).$$

![Score arrows on a sphere are almost invisible at noise time 2 and grow as it falls to 0.1, pointing to the top cluster in the upper half and to the bottom cluster in the lower half.]({{ '/assets/blog/diffusion-on-curved-spaces/score-field.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Arrows show which way each place is pulled. With a lot of noise around they're too weak to see, and as time runs backwards they grow and point to the nearest pole.*

Normally a network has to learn the score, but with data this simple it can be written down. One cluster sits at each pole, $$m_1$$ and $$m_2$$, and $$h_t(z)$$ stands for the heat kernel sum from before, with $$z=x\cdot x_0$$. The density is the average of two such kernels, so the score is

$$\nabla_{\mathcal M}\log p_t(x)=\frac{\sum_k h_t'(x\cdot m_k)\,\Pi_x(m_k)}{\sum_k h_t(x\cdot m_k)},$$

where $$h_t'$$ is the slope of $$h_t$$. Every $$\Pi_x(m_k)$$ is a flat arrow at $$x$$ that points towards cluster $$k$$, and $$h_t'$$ decides how hard it pulls. In the code this is `score`.

![Two clusters of points at opposite poles spread over a sphere as noise is added, then fresh even noise follows the score back into two clusters; every point stays on the sphere.]({{ '/assets/blog/diffusion-on-curved-spaces/diffuse-and-reverse.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Two clusters spread until they cover the sphere evenly, and then the score pulls fresh noise back into two clusters. At no point does anything leave the surface.*

The next cell starts from an even spread, takes 300 reverse steps, and should end up with two clusters. Each cluster has size 0.03 in noise time. The noise runs all the way up to 4.03, by which point the spread is almost perfectly even.

```python
POLES = np.array([[0, 0, 1.0], [0, 0, -1.0]])
T_START, T_END = 0.03, 4.03                                # cluster size at the start, and full noise
LOWEST = []                                                # smallest density seen, to prove no rounding trouble

def score(x: np.ndarray, t: float, terms: int = 120) -> np.ndarray:
    """Exact score of two equal heat-kernel clusters: the tangent arrow towards higher density."""
    l = np.arange(terms)
    series = (2 * l + 1) / (4 * np.pi) * np.exp(-l * (l + 1) * t / 2)
    density, slope = 0.0, 0.0
    for pole in POLES:
        z = np.clip(x @ pole, -1, 1)
        density = density + legendre.legval(z, series) / 2
        slope = slope + legendre.legval(z, legendre.legder(series))[:, None] * to_tangent(x, pole) / 2
    LOWEST.append(density.min())
    return slope / density[:, None]

rng = np.random.default_rng(SEED)
n = 4_000
times = np.geomspace(T_END, T_START, 301)                  # small steps near the end, where detail appears
cloud = unit(rng.normal(size=(n, 3)))                      # start from pure noise: an even spread
snapshots = {T_END: cloud}
show_at = [1.0, 0.3, T_START]
for t, t_next in zip(times[:-1], times[1:]):
    dt = t - t_next
    step = dt * score(cloud, t) + np.sqrt(dt) * rng.normal(size=cloud.shape)
    cloud = unit(exp_map(cloud, to_tangent(cloud, step)))  # unit() only mops up rounding
    for s in show_at:
        if t > s >= t_next:
            snapshots[s] = cloud

first = random_walk(POLES[rng.integers(0, 2, n)], T_START, 50, rng)     # the two data clusters
forward = [first, *(random_walk(first, s - T_START, 200, rng) for s in (0.3, 1.0, T_END))]
backward = [snapshots[s] for s in (T_END, 1.0, 0.3, T_START)]
z = cloud[:, 2]
print(f"share ending at the north cluster:  {np.mean(z > 0):.3f}  (target 0.500)")
print(f"average distance from the equator:  {np.abs(z).mean():.3f}  (target e^-0.03 = {np.exp(-0.03):.3f})")
print(f"farthest any point is off the sphere: {np.abs(np.linalg.norm(cloud, axis=1) - 1).max():.0e}")
print(f"smallest density met on the way: {min(LOWEST):.1e}")

fig = plt.figure(figsize=(10.5, 5.6))
for row, clouds, labels in ((0, forward, ("t = 0.03", "t = 0.3", "t = 1", "t = 4.03")),
                            (1, backward, ("t = 4.03", "t = 1", "t = 0.3", "t = 0.03"))):
    for col, (c, label) in enumerate(zip(clouds, labels)):
        ax = fig.add_subplot(2, 4, 4 * row + col + 1, projection="3d")
        c = c[:1500]
        ax.scatter(*c.T, s=2, c=np.where(c[:, 2] > 0, BLUE, ORANGE), alpha=0.6)
        ax.set_box_aspect((1, 1, 1), zoom=1.45); ax.set_axis_off(); ax.view_init(15, 30)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
        ax.set_title(("forward: " if row == 0 else "reverse: ") + label, fontsize=10)
fig.subplots_adjust(0, 0, 1, 0.94, 0.02, 0.08)
plt.show()
```
```text
share ending at the north cluster:  0.490  (target 0.500)
average distance from the equator:  0.969  (target e^-0.03 = 0.970)
farthest any point is off the sphere: 1e-16
smallest density met on the way: 1.6e-05
```
![Output of cell 6]({{ '/assets/blog/diffusion-on-curved-spaces/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The top row goes forward, from two clusters to an even spread. The bottom row goes back, from fresh even noise to two clusters. Points on the top half of the sphere are blue and points on the bottom half are orange.*

It works. Starting from noise with no trace of the clusters in it, 0.490 of the points end up at the north one. A perfect split would be 0.500, and 4,000 random points typically miss that by about 0.008, so there's nothing odd here. The average distance from the equator is 0.969, where the target was 0.970, and every point is on the sphere to within 1e-16.

One more number to look at is the lowest density met on the way, 1.6e-05. The score divides by that density, so if it got too close to zero the arrows would turn to garbage. Here it stays safely clear. A trained network would take the place of `score` and bring its own errors with it.

## Rotations and IGSO(3)

The same three swaps work for rotations, whose space is called $$SO(3)$$. Any rotation is a turn by some angle $$\theta$$ about some axis $$u$$. Both fit into a single **rotation vector** $$w=\theta u$$ with three numbers, whose length is the angle in radians. That gives a nice picture: all rotations together fill a solid ball of radius $$\pi$$. The only odd thing about this ball is that opposite points on its surface are glued together, because half a turn one way ends in the same place as half a turn the other way.

![A point moves out from the centre of a ball to its edge and reappears on the opposite side, while the cube it describes keeps turning smoothly through 360 degrees.]({{ '/assets/blog/diffusion-on-curved-spaces/so3-ball.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Every point in the ball is one rotation. Its direction from the centre is the axis, and its distance is the angle. When the dot reaches the edge it reappears on the opposite side, but the cube keeps turning smoothly, since those two edge points are the same rotation.*

The flat space at $$R$$ (a tangent space now, since it has three dimensions) holds matrices $$R\,\hat w$$, where $$\hat w$$ is the skew-symmetric matrix built from $$w$$. For the exp map there's a closed form called **Rodrigues' formula**. With $$\hat u$$ as the skew-symmetric matrix of the axis $$u$$, it reads

$$\exp(\theta\hat u)=I+\sin\theta\,\hat u+(1-\cos\theta)\,\hat u^2.$$

and a step from $$R$$ lands on $$R\exp(\hat w)$$. Going the other way, the angle between two rotations and the log map are

$$\begin{gathered}Q=R_0^\top R_t,\\ \omega=\arccos\!\left(\frac{\operatorname{tr}(Q)-1}{2}\right),\\ \log_{R_0}(R_t)=R_0\,\frac{\omega}{2\sin\omega}\,(Q-Q^\top),\end{gathered}$$

where $$\operatorname{tr}$$ is the trace. The log formula holds for $$0<\omega<\pi$$ and breaks at $$\omega=\pi$$, for the same reason it broke on the sphere.

![Left: a cube tumbles under rotation noise and keeps its shape, with determinant 1. Right: plain matrix noise stretches and shears the cube until its determinant is 2.68.]({{ '/assets/blog/diffusion-on-curved-spaces/frame-tumble.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The cube on the left turns but keeps its shape. The one on the right gets stretched and sheared, and its determinant wanders away from 1.*

Sampling the noise is where the trap is. One recipe draws a $$3\times3$$ Gaussian matrix and projects it onto the tangent space, which is the natural thing to try after the sphere. Another draws three independent numbers, one per axis, and treats them as a rotation vector. These sound like the same thing. The next cell runs both and compares the average trace with its exact value, $$3e^{-t}$$.

```python
def rotation_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues' formula: turn rotation vectors (axis times angle) into rotation matrices."""
    angle = np.linalg.norm(w, axis=-1)[:, None, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 2, 1], K[:, 0, 2], K[:, 1, 0] = w.T
    K -= K.transpose(0, 2, 1)                              # skew-symmetric matrix of w
    half = np.sinc(angle / (2 * np.pi))
    return np.eye(3) + np.sinc(angle / np.pi) * K + half**2 / 2 * (K @ K)

def rotation_walk(t: float, steps: int, n: int, rng: np.random.Generator, matrix_noise: bool) -> np.ndarray:
    """Brownian motion on rotations, starting from the identity."""
    R = np.tile(np.eye(3), (n, 1, 1))
    for _ in range(steps):
        if matrix_noise:                                   # project a 3x3 Gaussian onto the tangent space
            E = R.transpose(0, 2, 1) @ rng.normal(size=(n, 3, 3))
            S = (E - E.transpose(0, 2, 1)) / 2
            w = np.stack([S[:, 2, 1], S[:, 0, 2], S[:, 1, 0]], axis=-1)
        else:                                              # three independent numbers, one per axis
            w = rng.normal(size=(n, 3))
        R = R @ rotation_exp(np.sqrt(t / steps) * w)
    return R

rng = np.random.default_rng(SEED)
for t in (0.2, 1.0):
    by_matrix, by_vector = (np.trace(rotation_walk(t, 100, 40_000, rng, m), axis1=1, axis2=2).mean()
                            for m in (True, False))
    print(f"t={t}: average trace  3x3 matrix noise {by_matrix:.3f} | three-number noise {by_vector:.3f}"
          f" | formula 3e^-t {3 * np.exp(-t):.3f} | formula at t/2 {3 * np.exp(-t / 2):.3f}")
E = rng.normal(size=(200_000, 3, 3))
print(f"variance of each rotation number from matrix noise: {((E[:, 2, 1] - E[:, 1, 2]) / 2).var():.3f}  (wanted 1)")
```
```text
t=0.2: average trace  3x3 matrix noise 2.714 | three-number noise 2.457 | formula 3e^-t 2.456 | formula at t/2 2.715
t=1.0: average trace  3x3 matrix noise 1.824 | three-number noise 1.101 | formula 3e^-t 1.104 | formula at t/2 1.820
variance of each rotation number from matrix noise: 0.500  (wanted 1)
```

They aren't the same. At $$t=1$$ the three-number recipe gives 1.101, right next to the exact 1.104. The matrix recipe gives 1.824, which is the value expected after **half** the time, $$3e^{-t/2}=1.820$$. The same thing happens at $$t=0.2$$.

The last printed line shows why. With matrix noise, each rotation number has a variance of 0.500 where it should have 1. Projecting takes half the difference of two matrix entries, and for two independent numbers that halves the variance. In other words, the space of matrices measures rotations with a different ruler.

FrameDiff has a factor of two as well. Its rotation formula matches earlier work "up to a two-fold deceleration of time", and the authors stress that it matters. A safe habit is to use three numbers, and to check the scale against a formula with a known average.

Now for the heat kernel. On rotations it has a name, **IGSO(3)**, which is short for isotropic Gaussian on $$SO(3)$$. Isotropic means that no direction is favoured, so the density depends only on the angle $$\omega$$:

$$f_t(\omega)=\sum_{\ell=0}^{\infty}(2\ell+1)\,e^{-\ell(\ell+1)t/2}\,\frac{\sin\big((\ell+\tfrac12)\,\omega\big)}{\sin(\omega/2)}.$$

This $$f$$ is measured against an even spread of rotations, for which $$f=1$$ everywhere. Sampling an angle from it takes one more factor, because there's more room at larger angles:

$$p_t(\omega)=\frac{1-\cos\omega}{\pi}\,f_t(\omega).$$

The ball makes it clear why. A shell far from the centre holds many more rotations than a shell close to it, so a random rotation is likely to be a big one. For an even spread the average angle is $$\pi/2+2/\pi\approx2.21$$ radians, or about 126 degrees.

![A yellow shell grows inside a ball as the rotation angle goes from 0 to 180 degrees; the matching curve shows that most random rotations have large angles, with only 40% below 121 degrees.]({{ '/assets/blog/diffusion-on-curved-spaces/big-angles.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The yellow shell is every rotation with one particular angle. Small shells don't hold much and large ones hold a lot, so most random rotations turn an object by a large angle.*

The score runs straight along the path between the two rotations:

$$\nabla\log p_t=\frac{f_t'(\omega)}{f_t(\omega)}\;\times\;\text{(unit arrow away from }R_0\text{)}.$$

Since $$f$$ falls as $$\omega$$ grows, the number in front is negative and the arrow points back to $$R_0$$, as it should. For small times there's also a shortcut that works on any of these spaces, as long as the two points aren't opposite each other. With $$\log_x(x_0)$$ as the arrow from $$x$$ back to the start, it says

$$\nabla\log p_t(x)\approx\frac{\log_x(x_0)}{t}.$$

which for rotations comes to $$-\omega/t$$ along the path. The next cell samples IGSO(3), checks the score against a measured slope, and then looks at what happens when $$t$$ gets small.

```python
def igso3(w: np.ndarray, t: float, terms: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """IGSO(3) density f and its slope f' at rotation angle w (density 1 everywhere = even spread)."""
    l = np.arange(terms)[:, None]
    weight = (2 * l + 1) * np.exp(-l * (l + 1) * t / 2)
    a, half, sin_half = l + 0.5, w / 2, np.sin(w / 2)
    f = np.sum(weight * np.sin(a * w), 0) / sin_half
    slope = np.sum(weight * a * np.cos(a * w), 0) / sin_half - f * np.cos(half) / (2 * sin_half)
    return f, slope

def sample_angles(t: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw rotation angles by inverting the running total of (1 - cos w)/pi * f(w)."""
    grid = np.linspace(1e-4, np.pi, 4_000)
    pdf = (1 - np.cos(grid)) / np.pi * np.clip(igso3(grid, t)[0], 0, None)
    cdf = np.cumsum(pdf)
    return np.interp(rng.random(n), cdf / cdf[-1], grid)

rng = np.random.default_rng(SEED)
grid = np.linspace(1e-3, np.pi, 500)
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
for t, color in zip((0.1, 0.5, 2.0), (GREEN, BLUE, ORANGE)):
    trace = np.trace(rotation_walk(t, 100, 20_000, rng, False), axis1=1, axis2=2)
    walked = np.arccos(np.clip((trace - 1) / 2, -1, 1))
    drawn = sample_angles(t, 20_000, rng)
    print(f"t={t}: average angle  random walk {walked.mean():.3f} | IGSO(3) samples {drawn.mean():.3f} radians")
    a.hist(walked, bins=50, range=(0, np.pi), density=True, color=color, alpha=0.3)
    a.plot(grid, (1 - np.cos(grid)) / np.pi * igso3(grid, t)[0], color=color, label=f"t = {t}")
a.plot(grid, (1 - np.cos(grid)) / np.pi, "--", color=INK, label="even spread")
a.set(xlabel="rotation angle w (radians)", ylabel="density", title="Bars: random walk.  Lines: IGSO(3)")
a.legend(frameon=False)

w0, h = np.array([0.5, 1.5, 2.5]), 1e-5
f, slope = igso3(w0, 0.5)
numeric = (np.log(igso3(w0 + h, 0.5)[0]) - np.log(igso3(w0 - h, 0.5)[0])) / (2 * h)
print(f"score at t=0.5, formula: {np.round(slope / f, 4)} | measured slope: {np.round(numeric, 4)}")
print(f"density at w=2, t=0.02, from the series: {igso3(np.array([2.0]), 0.02)[0][0]:.1e}  (a density cannot be negative)")
f, slope = igso3(grid, 0.05)
b.plot(grid, slope / f, color=ORANGE, label="series (rounding breaks it)")
b.plot(grid, -grid / 0.05, "--", color=GREEN, label="shortcut -w/t")
b.set(xlabel="rotation angle w (radians)", ylabel="score", ylim=(-80, 40), title="Score at t = 0.05")
b.legend(frameon=False)
fig.tight_layout()
plt.show()
```
```text
t=0.1: average angle  random walk 0.502 | IGSO(3) samples 0.500 radians
t=0.5: average angle  random walk 1.101 | IGSO(3) samples 1.099 radians
t=2.0: average angle  random walk 1.954 | IGSO(3) samples 1.952 radians
score at t=0.5, formula: [-0.9582 -2.87   -4.7605] | measured slope: [-0.9582 -2.87   -4.7605]
density at w=2, t=0.02, from the series: -2.1e-15  (a density cannot be negative)
```
![Output of cell 8]({{ '/assets/blog/diffusion-on-curved-spaces/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*On the left, rotation angles from a random walk (bars) and from IGSO(3) (lines), with an even spread as the dashed line. On the right, the score at $$t=0.05$$. The series (orange) agrees with the shortcut (dashed green) until about 1.9 radians, and then it breaks into noise.*

The average angles agree to within 0.002 at every time, for example 1.101 against 1.099 at $$t=0.5$$, and the score matches the measured slope to all four decimals shown. The trouble starts at small times. At $$t=0.02$$ and $$\omega=2$$ the series returns a density of about $$-2.1\times10^{-15}$$, and a density can't be negative. The true value there is far too tiny for the computer's rounding to resolve. Dividing by that junk is what makes the spikes on the right.

So it makes sense to use the series when $$t$$ is moderate or large and the shortcut when $$t$$ is small. De Bortoli et al. describe both approximations. The shortcut is wrong very close to $$\omega=\pi$$, where symmetry forces the true score down to zero, but for small $$t$$ almost no samples get that far. [Lou et al. (2023)](https://arxiv.org/abs/2310.20030) give more accurate heat kernels for many such spaces.

## Molecules: twist angles on a torus

A molecule's bond lengths and bond angles can be found quickly and accurately with standard chemistry tools. Most of what's left to learn is how the parts twist around single bonds ([Jing et al., 2022](https://arxiv.org/abs/2206.01729)). A twist is an angle, and an angle is a point on a circle, because 360 degrees is the same as 0. Two twists together make a point on a **torus**, and $$m$$ twists make a point on an $$m$$-dimensional one.

![A yellow dot moves across a square whose opposite edges are joined, and a small molecule twists smoothly around two bonds to match, with bond lengths fixed.]({{ '/assets/blog/diffusion-on-curved-spaces/torus-twist.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The yellow dot on the square sets the two twist angles. Whenever it leaves one edge it comes back on the opposite one, and the molecule carries on smoothly with its bond lengths unchanged.*

A torus is usually drawn as a doughnut, but the distances that matter here are those of the flat square with its edges joined. There's no curvature at all in that, which makes the heat kernel easy: it's a Gaussian wrapped around the circle,

$$p_t(\tau\mid\tau_0)=\sum_{k=-\infty}^{\infty}\frac{1}{\sqrt{2\pi t}}\exp\!\left(-\frac{(\tau-\tau_0+2\pi k)^2}{2t}\right).$$

where $$\tau$$ is the twist, $$\tau_0$$ is where it started, and each $$k$$ counts one full turn. A bond that has gone around once looks the same as one that has gone around twice, so the chances of all those possibilities get added up. [Torsional diffusion](https://arxiv.org/abs/2206.01729) runs its diffusion on the twists alone. Its authors report needing two orders of magnitude fewer denoising steps than GeoDiff, a model that diffuses atom positions.

## Is curved noise always needed?

No, and some well-known models do without it. [AlphaFold 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11168924) stores proteins and their partners as plain atom positions, and [MCF](https://arxiv.org/abs/2311.17932) does the same for small molecules. MCF reports beating torsional diffusion on the GEOM-DRUGS benchmark across the whole range of test thresholds. Its paper also points out that the rules used to find twistable bonds can fail on complex molecules.

The same change shows up within one family of protein-design models. [RFdiffusion](https://pmc.ncbi.nlm.nih.gov/articles/PMC10468394/), from 2023, noised the rotation of each residue (one building block of a protein) with Brownian motion, and predicted the clean structure directly instead of a score. FrameDiff predicts clean frames too, and works out the score from them. Then in 2025 [RFdiffusion3](https://pmc.ncbi.nlm.nih.gov/articles/PMC12458353/) modelled all the atoms, with a network similar to AlphaFold 3's diffusion module.

What raw positions give up is the guarantee. They're simple and they scale well, but the network has to learn which shapes are valid, and it doesn't always manage. AlphaFold 3 reports a chirality (handedness) violation rate of 4.4% on the PoseBusters benchmark, despite a penalty for it, and it sometimes produces atoms that overlap. Curved noise can't produce an invalid rotation in the first place. In exchange, it asks for a heat kernel and some care with scales.

| Question | Lean towards curved noise | Lean towards plain noise |
|---|---|---|
| How is the data stored? | directions, rotations, angles | raw positions, pixels |
| Must every sample be valid? | yes, by construction | mostly, and it can be learned |
| Is a heat kernel or a fast walk available? | sphere, rotations, torus | complicated surface |
| How much data and compute? | limited, so use the known geometry | plenty, so let it learn |

The last row is only a rule of thumb, going by the trend in these papers. A related method called Riemannian flow matching ([Chen and Lipman, 2023](https://arxiv.org/abs/2302.03660)) keeps the geometry and needs no simulation to train on simple spaces.

## Conclusion

Diffusion on a curved space turns out to be ordinary diffusion with three parts swapped:

1. The step is a flat arrow, bent with the exp map.
2. The noise is the heat kernel, or a walk of tiny steps where there isn't one.
3. The score is an arrow that runs along the surface back to the data.

The shortcut of projecting plain noise back onto the surface is fine, so long as the steps are tiny. It's the single big jump that puts points in the wrong places (0.358 against 0.135 at $$t=2$$). Tuning the noise size to make up for it still left the spread with the wrong shape.

Two checks are worth running first in any code that uses these ideas. One compares an average height or trace with its known formula. The other makes sure that rotation noise comes from three numbers and not from a projected matrix.

## Further reading

- [De Bortoli et al., 2022](https://arxiv.org/abs/2202.02763) is where to start for diffusion models on curved spaces, and it's the source of the geodesic random walk.
- [FrameDiff (Yim et al., 2023)](https://arxiv.org/abs/2302.02277) has the IGSO(3) formula used here, applied to protein frames.
- [Torsional diffusion (Jing et al., 2022)](https://arxiv.org/abs/2206.01729) diffuses over twist angles only.
- [AlphaFold 3 (Abramson et al., 2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11168924) is a strong case for plain noise on raw atom positions.
- [Swallowing the Bitter Pill (Wang et al., 2023)](https://arxiv.org/abs/2311.17932) makes the same choice for small molecules.
- [Lou et al., 2023](https://arxiv.org/abs/2310.20030) works out accurate heat kernels for larger families of spaces.
