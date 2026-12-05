---
layout: post
title: "Zero Loss, Zero Learning: How JEPA World Models Collapse, and How Geometry Prevents It"
date: 2026-12-05 13:30:00+0530
description: Why pixel world models predict a blurred average future, why latent prediction (JEPA) can collapse to a constant, and how VICReg's variance and covariance terms prevent it while an EMA target alone did not in a small toy world, with runnable code and a latent CEM planner.
tags: jepa representation-collapse vicreg world-models self-supervised-learning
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

A world model is a network that learns how an environment responds to actions, so that an agent can imagine the consequences of a move before making it. The most direct way to build one is to predict the next camera frame, pixel by pixel. That approach has a well-known weakness. Real scenes are full of detail that cannot be predicted from the past, such as flickering lights, sensor noise or leaves moving in the wind, and when the future is uncertain, a pixel predictor trained with squared error learns to hedge. Its predictions turn into a blurred average of everything that might happen.

Joint-Embedding Predictive Architectures, or JEPAs, take a different route. Instead of predicting the next frame itself, they predict a compact embedding of it, which allows the model to ignore whatever it cannot forecast. The same freedom introduces a new failure mode. An encoder that maps every input to the same vector makes the prediction task trivial, and the loss falls to zero while the model learns nothing. This failure is known as representation collapse, and preventing it is one of the central design problems for this family of models.

This post examines both problems on a deliberately small example: a ball moving in a 16×16 box, occasionally kicked in a random direction and overlaid with flickering TV static. The example trains in about three minutes on a laptop CPU, yet it reproduces each phenomenon clearly. A pixel predictor learns the blurred average future, an unregularised JEPA collapses to a single point, and a JEPA regularised only for variance collapses to what is nearly a line. With both of VICReg's geometric constraints, the JEPA learns an embedding that tracks the ball, ignores the static and supports a simple planner. The post also tests the asymmetric alternative used by BYOL and I-JEPA and finds that, at this scale, it does not prevent collapse.

*Prerequisites: mean squared error and gradient descent, basic PyTorch CNNs and MLPs, conditional expectation, covariance matrices and eigenvalues, and PCA. The code was tested with Python 3.11.9, torch 2.13.0, numpy 2.3.3 and scikit-learn 1.6.1, and runs on a CPU in about 190 s.*

## When a perfect loss means nothing

The standard pixel-space recipe works as follows. Given frame $$x_t$$ and action $$a_t$$, a network predicts frame $$x_{t+1}$$ and is penalised by the squared difference. Where the future is uncertain, squared error rewards a prediction that covers every possibility at once, each drawn faintly, and this is the origin of the blur.

A JEPA encodes both frames into vectors and predicts the *vector* of the next frame, so the encoder can discard what cannot be predicted. Nothing in the objective stops it from discarding everything. If every frame is mapped to the same vector $$c$$ and the predictor outputs $$c$$, the loss is exactly zero.

The question that runs through the rest of the post is therefore geometric: what has to be true of the cloud of embeddings for latent prediction to learn something useful? The sections below build up to four results:

1. the squared-error-optimal pixel predictor is $$\mathbb{E}[x_{t+1} \mid x_t, a_t]$$, and on a multimodal future it produces a ghosted image of the ball;
2. complete collapse (a point) and dimensional collapse (a line or a flat sheet) can be told apart from the eigenvalues of the embedding covariance;
3. VICReg's variance and covariance terms make collapsed solutions costly in the loss itself, whereas an EMA target with stop-gradient (the BYOL and I-JEPA approach) discourages collapse only through the training dynamics, which is not sufficient in this toy setting;
4. a small regularised JEPA learns a latent space that tracks the ball, ignores the static, and is good enough for a planner that never inspects a pixel.

## Why squared error in pixel space produces blur

Suppose the ball is pushed one pixel to the right. Most of the time it moves exactly one pixel, but in 40% of cases a random kick also moves it 3 pixels up, down, left or right. From the same frame and the same action there are five possible positions for the ball in the next frame, and squared error leaves no freedom in what the predictor should output. Let $$y = x_{t+1}$$ be the next frame, $$f(x, a)$$ any predictor, and $$\mu(x,a) = \mathbb{E}[y \mid x, a]$$ the conditional mean. Adding and subtracting $$\mu$$ inside the loss gives

$$
\mathbb{E}\big\Vert f(x,a) - y \big\Vert^2 = \mathbb{E}\big\Vert f(x,a) - \mu(x,a)\big\Vert^2 + \mathbb{E}\big\Vert \mu(x,a) - y \big\Vert^2 .
$$

The cross term $$2\,\mathbb{E}\big[(f-\mu)^\top(\mu - y)\big]$$ vanishes because, given $$(x,a)$$, the difference $$f - \mu$$ is fixed and $$\mathbb{E}[\mu - y \mid x, a] = 0$$. The second term does not depend on $$f$$ at all: it is irreducible noise. The loss is therefore minimised by $$f = \mu$$, which means that the best possible pixel predictor outputs the average future.

Geometrically, each possible future (ignoring the static for the moment) is a sharp image, a single point in $$\mathbb{R}^{H \times W}$$. Their weighted average is the five images summed with weights $$0.6, 0.1, 0.1, 0.1, 0.1$$. Because the set of frames containing one sharp ball is not convex, the average of its members lies outside it, and the result is a ghosted image that no camera could record.

The background behaves in the same way. If each static pixel is independently 0 or 0.5, its conditional mean is 0.25 regardless of the input, so the optimal predictor paints flat grey and still pays the static's variance, $$(0.5 - 0.25)^2 = 0.0625$$ per pixel (each of the two values lies 0.25 from the mean). The pixel model trained later in the post levels off close to this value.

![Five possible next frames (no kick with p = 0.6, four kicks with p = 0.1 each) merging into their pixel-space average, a ghosted plus-shaped blur, while the same five futures in a (ball x, ball y) latent average to one crisp point]({{ '/assets/blog/jepa-representation-collapse/pixel-blur-vs-latent.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*On the left, the five possible next frames from the same starting situation (drawn without the static, for clarity), labelled with their probabilities, slide together and blend into their probability-weighted average: a bright central blob with four faint copies around it. That blended image is what a squared-error pixel predictor is trained to output. On the right, the same five outcomes are drawn as points in an idealised latent space that records only the ball's position, and their average (orange) is a single, sensible point: the expected position. Image brightness is boosted slightly so that the faint copies remain visible.*

Latent prediction does not remove this averaging, since an embedding predictor trained with squared error also learns a conditional mean. What changes is the quantity being averaged. If the embedding encodes something like the ball's position and ignores the static, its mean is the expected position, which is a useful summary for planning and is never required to look like a valid frame.

## Predicting embeddings instead of pixels

A JEPA has three networks:

- an *encoder* $$E_\theta$$, which maps a frame to a vector $$z_t = E_\theta(x_t) \in \mathbb{R}^d$$ (`enc` in the code, with $$d = 8$$);
- a *predictor* $$P_\psi$$, which takes the current embedding and the action and outputs an estimate of the next embedding, $$\hat z_{t+1} = P_\psi(z_t, a_t)$$ (`pred`);
- a *target encoder* $$E_{\bar\theta}$$, which embeds the real next frame. It can be the same network as $$E_\theta$$ or a slowly updated copy of it (`target_enc`).

The loss compares embeddings and never touches pixels:

$$
\mathcal{L}_{\text{JEPA}} = \Big\Vert P_\psi\big(E_\theta(x_t), a_t\big) - \operatorname{sg}\big(E_{\bar\theta}(x_{t+1})\big) \Big\Vert_2^2 ,
$$

Here $$\operatorname{sg}(\cdot)$$ denotes the *stop-gradient*: its argument is treated as a constant during backpropagation (`torch.no_grad()` in the code). In this post the stop-gradient is used only in the EMA variant. The naive, variance-only and VICReg runs embed both frames with the same encoder and let gradients flow through both branches, as VICReg itself does. Nothing in this objective asks the encoder to keep information it cannot use for prediction, which is what allows it to discard the static.

![Architecture comparison: in the JEPA, an encoder maps x_t to z_t, a predictor combines z_t with the action a_t to predict z_t+1, and a target encoder (the same network, or a slow EMA copy behind a stop-gradient) embeds x_t+1, with the loss computed between embeddings; in the pixel baseline, a conv net predicts the full next frame and the loss is computed on pixels]({{ '/assets/blog/jepa-representation-collapse/jepa-architecture.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The diagram compares the two designs. In the JEPA (top), both frames are encoded and the loss is measured between the predicted and the actual embedding; the red arrow marks the stop-gradient on the target side, which only the EMA variant uses. In the pixel model (bottom), the network outputs a complete next frame and the loss is measured pixel by pixel.*

Published JEPAs differ mainly in what plays the role of "the future". In I-JEPA ([Assran et al., 2023](https://arxiv.org/abs/2301.08243)), a Vision Transformer sees part of an image and predicts the embeddings of hidden blocks; V-JEPA ([Bardes et al., 2024](https://arxiv.org/abs/2404.08471)) applies the same idea to masked regions of video. The version in this post is a one-step, action-conditioned case, close in spirit to the action-conditioned predictor V-JEPA 2 uses for robot planning ([Assran et al., 2025](https://arxiv.org/abs/2506.09985)) at a far larger scale.

## Two ways for the embedding space to collapse

Consider any encoder that ignores its input, $$E_\theta(x) = c$$ for all $$x$$, and use it as the target encoder as well. The predictor in this post is written as $$P_\psi(z, a) = z + g_\psi(z, a)$$, so that it predicts a change in the embedding. With $$g_\psi \equiv 0$$ it outputs $$c$$, and

$$
\mathcal{L}_{\text{JEPA}} = \Vert c - c \Vert^2 = 0 .
$$

Since the loss is non-negative, this is a global minimum. Gradient descent also tends to drift towards it, because moving all embeddings closer together shrinks every prediction error at once.

Collapse is easiest to see by looking at the whole cloud of embeddings. Stack $$n$$ embeddings as the rows of $$Z \in \mathbb{R}^{n \times d}$$ and form their covariance

$$
C(Z) = \frac{1}{n-1}\sum_{i=1}^{n} (z_i - \bar z)(z_i - \bar z)^\top \in \mathbb{R}^{d \times d}.
$$

Its eigenvectors are the principal axes of the cloud, and its eigenvalues $$\lambda_1 \ge \dots \ge \lambda_d \ge 0$$ are the variances along those axes. Following [Jing et al. (2021)](https://arxiv.org/abs/2110.09348), two failure modes can be distinguished:

- *Complete collapse*: every $$\lambda_k \approx 0$$. The cloud is a single point, and the total variance $$\operatorname{tr} C(Z) = \sum_k \lambda_k$$ is zero.
- *Dimensional collapse*: a few eigenvalues are large and the rest are close to zero. The cloud is a line or a flat sheet; it still varies, but most dimensions are redundant copies of one another.

A single number that summarises the spectrum is the effective rank of Roy and Vetterli (2007), applied here to the eigenvalues of the covariance. The eigenvalues are normalised to $$p_k = \lambda_k / \sum_j \lambda_j$$, and the exponential of their entropy is taken:

$$
\operatorname{erank}(Z) = \exp\Big(-\sum_{k=1}^{d} p_k \log p_k\Big) \in [1, d].
$$

A line gives 1 and a perfectly round cloud gives $$d$$. Effective rank has one important limitation: it is scale-free. A cloud that has shrunk to $$10^{-7}$$ still has a shape, so its effective rank can read 5 while the cloud is, for practical purposes, a point. It should always be read together with the total variance, and the code reports both.

## Shaping the embedding cloud with VICReg

If the problem lies in the shape of the cloud, the shape can be written into the loss. VICReg ([Bardes, Ponce and LeCun, 2021](https://arxiv.org/abs/2105.04906)) adds two terms to the prediction term. (In the paper the third term is an "invariance" loss between two augmented views of an image; here the prediction loss plays that role.) With $$Z_{:,j}$$ denoting the $$j$$-th coordinate across a batch:

$$
v(Z) = \frac{1}{d}\sum_{j=1}^{d} \max\!\Big(0,\; \gamma - \sqrt{\operatorname{Var}(Z_{:,j}) + \epsilon}\Big),
\qquad
c(Z) = \frac{1}{d}\sum_{i \neq j} \big[C(Z)\big]_{i,j}^2 .
$$

The variance term is a hinge on the standard deviation along each *coordinate axis*. It is zero once every axis has a spread of at least $$\gamma$$ (this post uses $$\gamma = 1$$) and grows as the spread falls below that level. A point has zero spread on every axis, so complete collapse becomes expensive. A line, however, can still satisfy the term. If every embedding lies on the diagonal $$z = s\,(1, \dots, 1)/\sqrt{d}$$, each axis has standard deviation $$\operatorname{std}(s)/\sqrt{d}$$, which exceeds $$\gamma$$ once the line is long enough. The variance term alone therefore blocks the point but not the line.

The covariance term penalises every off-diagonal entry of $$C(Z)$$, so coordinates cannot vary together. At the minimum of both terms, $$C(Z)$$ is diagonal, its eigenvalues are exactly the per-axis variances, $$\lambda_j = \operatorname{Var}(Z_{:,j}) \ge \gamma^2$$ (up to $$\epsilon$$), and each of them is bounded away from zero. The cloud must then be full rank, which excludes a point, a line and a flat sheet alike.

VICReg is sometimes summarised as pushing $$C(Z)$$ towards the identity matrix. That is not quite accurate: the hinge pushes standard deviations *up to* $$\gamma$$ and exerts no force above it, so the target is a diagonal matrix with entries of at least $$\gamma^2$$.

![Three sketched embedding clouds: a single point (complete collapse, zero spread on every axis, blocked by the variance term v(Z)); a diagonal line whose x and y projections are both wide but move together (dimensional collapse, blocked by the covariance term c(Z)); and an axis-aligned round cloud with spread of at least gamma on each axis (diagonal C(Z), full rank)]({{ '/assets/blog/jepa-representation-collapse/vicreg-geometry.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The sketch summarises the argument. Left: every embedding sits at the same point, so there is no spread at all, and the variance term rules this out. Middle: the points lie along a diagonal line, so each axis on its own looks wide enough, but the two coordinates always move together, and the covariance term rules this out. Right: a round, axis-aligned cloud with enough spread in every direction, which is what the two terms produce together.*

Nothing in the variance-only loss rewards diversity. One feature copied into all eight dimensions satisfies the hinge just as well as eight different features, and in practice training tends to amplify a single dominant direction, which produces the line. The covariance term forbids such copies, so the encoder is pushed to spread the ball's $$x$$ and $$y$$ coordinates across several decorrelated features.

![Three embedding clouds growing from the same tiny initial cloud: the naive JEPA shrinks to a point (total variance 0), variance-only stretches into a thin diagonal band with one dominant eigenvalue (effective rank 1.13), and VICReg opens into a round cloud ordered by ball position with seven similar eigenvalues (effective rank 6.83)]({{ '/assets/blog/jepa-representation-collapse/collapse-geometry.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Three versions of the embedding cloud evolve during training, all starting from the same tiny cloud. Without regularisation (left), the cloud shrinks to a single point. With the variance term only (middle), it stretches into a thin band, close to a line, and almost all of its variance sits in one eigenvalue. With both VICReg terms (right), it opens into a round cloud whose colours, which encode the ball's true position, are neatly ordered. The bars under each panel are the eigenvalues of the covariance matrix. The point clouds are illustrative. The start and end readouts (total variance and effective rank) and the final eigenvalue bars match the measurements in the experiments later in the post; the frames in between are interpolated.*

## Breaking the symmetry with an EMA target

EMA stands for *exponential moving average*: a running average in which each older value counts for exponentially less than the newer ones. The second family of fixes keeps the loss unchanged and alters *how* it is optimised. BYOL ([Grill et al., 2020](https://arxiv.org/abs/2006.07733)) and I-JEPA combine three ingredients:

1. a stop-gradient on the target, so that the target encoder is never pushed towards the prediction;
2. a target encoder that is an exponential moving average (EMA) of the online encoder, updated after every step as
$$
\bar\theta \leftarrow \tau\,\bar\theta + (1 - \tau)\,\theta, \qquad \tau = 0.99 \text{ here};
$$
3. a predictor network between the online encoder and the loss.

The EMA target deserves a brief explanation. Two copies of the encoder exist. The *online* encoder $$E_\theta$$ embeds the current frame and is trained by gradient descent in the usual way. The *target* encoder $$E_{\bar\theta}$$ embeds the next frame, but no gradient ever reaches its weights. Instead, after every training step its weights move a small fraction $$1 - \tau$$ (here 1%) of the way towards the online weights. Unrolling the update shows what this means:

$$
\bar\theta_t = \tau^t\,\bar\theta_0 + (1 - \tau)\sum_{k=0}^{t-1} \tau^k\,\theta_{t-k},
$$

so the target is a weighted average of the online encoder's recent weights, in which a step $$k$$ updates ago carries weight proportional to $$\tau^k$$. With $$\tau = 0.99$$ the average effectively spans the last $$1/(1-\tau) = 100$$ steps. The target therefore behaves like a slightly older, smoothed version of the online encoder: it changes slowly and steadily rather than jumping with every minibatch, which gives the online encoder and predictor a stable target to fit. In the code, the target is created as a copy of the online encoder, used only under `torch.no_grad()`, and updated with `p_bar.lerp_(p, 1 - ema_tau)` (cell 4).

The intuition is as follows. With a symmetric loss, both branches can meet in the middle at a constant. With a stop-gradient and a lagging target, the online network chases a target it cannot pull towards itself, and that target still reflects the structure of the data. [SimSiam (Chen and He, 2020)](https://arxiv.org/abs/2011.10566) showed that the stop-gradient is the critical component: without it, their models collapse.

[Tian, Chen and Ganguli (2021)](https://arxiv.org/abs/2102.06810) analysed why this works in linear networks. They showed that the predictor's weights come to share eigenvectors with the correlation matrix of the online embeddings, and that whether training settles on a useful solution or on collapse depends on the EMA rate, the weight decay and the predictor's relative learning rate. The constant solution nevertheless remains a global minimum of $$\mathcal{L}_{\text{JEPA}}$$. Asymmetry changes the path that gradient descent takes across the loss surface, whereas VICReg changes the surface itself, so training both on the same world gives a direct comparison of the two approaches.

## A toy world for testing both fixes

The test environment is a 16×16 box containing a single Gaussian ball. An action $$a \in [-1, 1]^2$$ moves the ball by up to one pixel along each axis, and with probability 0.4 a kick then moves it a further 3 pixels up, down, left or right, chosen at random. Walls keep the ball's centre between 2 and 13. Each frame is drawn over fresh TV static, with every pixel independently 0 or 0.5, so the static carries no information about the future. Five models are trained on the same 6,000 transitions $$(x_t, a_t, x_{t+1})$$:

| Model | Question it answers | Evidence examined |
|---|---|---|
| Pixel predictor (cell 3) | Does MSE in pixel space learn $$\mathbb{E}[y \mid x, a]$$? | its output vs a Monte-Carlo estimate of the mean |
| Naive JEPA (cell 4) | Does an unregularised JEPA collapse? | total variance and eigenvalues of $$C(Z)$$ |
| Variance only (cell 5) | Is $$v(Z)$$ enough? | effective rank, correlation between dimensions |
| VICReg (cell 6) | Do $$v(Z) + c(Z)$$ give a useful, full-rank latent? | spectrum, linear probes for ball and static |
| EMA + stop-grad (cell 7) | Does asymmetry alone avoid collapse here? | same spectrum and probes |

A *linear probe* measures what an embedding contains. The encoder is frozen, a ridge regression is fitted from embeddings to a ground-truth quantity, and $$R^2$$ is reported on held-out frames (1 means perfectly linearly decodable; 0 means no better than predicting the mean). The probes target the ball's $$(x, y)$$, which a world model must retain, and the 256 static pixels, which it should discard.

The encoder also receives two extra input channels that hold each pixel's own $$x$$ and $$y$$ coordinates ([CoordConv, Liu et al., 2018](https://arxiv.org/abs/1807.03247)). Convolutions are translation-equivariant, and Liu et al. showed that this makes mapping an object to its *coordinates* surprisingly hard for a CNN. In early runs without these channels (which also used a slightly smaller ball), the best model reached only $$R^2 \approx 0.3$$ on the ball's position.

### Environment setup

Cell 1 pins the package versions and fixes every random seed, so the numbers quoted below are reproducible.

```python
%pip install -q "torch==2.13.0" "numpy==2.3.3" "matplotlib==3.10.8" "scikit-learn==1.6.1"
import copy
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(8)
device = "cpu"  # the whole post runs on CPU so every reader sees the same numbers
torch.set_printoptions(precision=4, sci_mode=False)
print(f"torch {torch.__version__} | numpy {np.__version__} | device={device}")
```
```text
torch 2.13.0+cpu | numpy 2.3.3 | device=cpu
```

### A ball with an uncertain future

Cell 2 defines the physics (`step_ball`), the renderer (`render`, which also returns the static it drew so that it can be probed later) and the dataset. It then fixes one situation, the ball at $$(8, 8)$$ pushed right with $$a = (1, 0)$$, and samples 2,000 possible futures from it.

```python
H = W = 16
STEP, KICK, P_KICK = 1.0, 3.0, 0.4    # an action moves the ball <= 1 px; a kick adds 3 px in a random direction
KICK_DIRS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float32)
LO, HI = 2.0, W - 3.0                 # walls
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rng = np.random.default_rng(SEED)

def step_ball(pos: np.ndarray, action: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One physics step: controlled move, plus a random kick with probability P_KICK."""
    kicked = rng.random(len(pos)) < P_KICK
    kick = KICK * KICK_DIRS[rng.integers(0, 4, len(pos))] * kicked[:, None]
    return np.clip(pos + STEP * action + kick, LO, HI).astype(np.float32)

def render(pos: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian ball (intensity 1) drawn over i.i.d. flickering TV static (each pixel 0 or 0.5)."""
    d2 = (xx - pos[:, 0, None, None]) ** 2 + (yy - pos[:, 1, None, None]) ** 2
    ball = np.exp(-d2 / (2 * 1.0 ** 2))
    static = 0.5 * (rng.random((len(pos), H, W)) < 0.5)
    return np.maximum(ball, static).astype(np.float32), static.astype(np.float32)

def make_dataset(n: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
    """Transitions (x_t, a_t, x_{t+1}) from random states and actions, plus ground truth for probing."""
    pos = rng.uniform(LO, HI, (n, 2)).astype(np.float32)
    act = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
    x_t, static_t = render(pos, rng)
    x_next, _ = render(step_ball(pos, act, rng), rng)   # fresh static: it is unpredictable by construction
    t = torch.from_numpy
    return dict(x=t(x_t)[:, None], a=t(act), y=t(x_next)[:, None], pos=t(pos), static=t(static_t))

train, test = make_dataset(6000, rng), make_dataset(1000, rng)
print({k: tuple(v.shape) for k, v in train.items()})

# Same frame, same action, many possible futures
pos0, a0 = np.array([[8.0, 8.0]], np.float32), np.array([[1.0, 0.0]], np.float32)
futures = step_ball(np.repeat(pos0, 2000, 0), np.repeat(a0, 2000, 0), rng)
modes, counts = np.unique(futures, axis=0, return_counts=True)
for m, c in sorted(zip(modes.tolist(), counts), key=lambda mc: -mc[1]):
    print(f"next ball position {tuple(m)}: p = {c / len(futures):.2f}")

episode = [pos0]
for _ in range(3):
    episode.append(step_ball(episode[-1], rng.uniform(-1, 1, (1, 2)).astype(np.float32), rng))
fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
for t_, ax in enumerate(axes[:4]):
    ax.imshow(render(episode[t_], rng)[0][0], cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"frame t={t_}"); ax.axis("off")
axes[4].scatter(modes[:, 0], modes[:, 1], s=3000 * counts / len(futures), c="C1", alpha=0.8)
axes[4].scatter(*pos0[0], marker="x", c="k", s=80, label="ball at t")
axes[4].set(xlim=(0, W), ylim=(H, 0), aspect="equal", title="next position (same frame, same action)\nmarker area = probability")
axes[4].legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.show()
```
```text
{'x': (6000, 1, 16, 16), 'a': (6000, 2), 'y': (6000, 1, 16, 16), 'pos': (6000, 2), 'static': (6000, 16, 16)}
next ball position (9.0, 8.0): p = 0.61
next ball position (6.0, 8.0): p = 0.10
next ball position (12.0, 8.0): p = 0.10
next ball position (9.0, 5.0): p = 0.10
next ball position (9.0, 11.0): p = 0.10
```
![Output of cell 2]({{ '/assets/blog/jepa-representation-collapse/cell-02-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The first four panels show consecutive frames as the models see them: a bright ball under static that changes completely from one frame to the next. The right panel shows where the ball can land one step later from the same frame and the same action; each circle's area is proportional to its probability.*

The printout quantifies this uncertainty. From the same frame and action, the ball lands at $$(9, 8)$$ with probability 0.61 and at each of the four kicked positions with probability 0.10. No function of $$(x_t, a_t)$$ can predict which outcome will occur.

### What the pixel-space model learns

Cell 3 trains a small fully convolutional network on $$(x_t, a_t) \mapsto x_{t+1}$$ with plain MSE. The action is broadcast into two constant input channels, and dilated convolutions give each output pixel a 13-pixel receptive field, more than the largest possible move. The network's prediction for the fixed situation is then compared with a Monte-Carlo estimate of $$\mathbb{E}[y \mid x, a]$$, obtained by averaging the 2,000 rendered futures.

```python
class PixelPredictor(nn.Module):
    """Fully convolutional next-frame predictor; the action is broadcast as two extra input channels."""

    def __init__(self, ch: int = 16) -> None:
        super().__init__()
        layers, c_in = [], 3
        for dil in (1, 2, 2):                        # dilated 3x3 convs: receptive field 13 px > kick + move
            layers += [nn.Conv2d(c_in, ch, 3, padding=dil, dilation=dil), nn.ReLU()]
            c_in = ch
        self.net = nn.Sequential(*layers, nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        a_maps = a[:, :, None, None].expand(-1, -1, *x.shape[-2:])
        return self.net(torch.cat([x, a_maps], 1))

def batches(data: dict[str, torch.Tensor], bs: int, steps: int, gen: torch.Generator):
    """Yield `steps` random minibatches."""
    n = len(data["x"])
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), generator=gen)
        yield {k: v[idx] for k, v in data.items()}

torch.manual_seed(SEED)
pix = PixelPredictor()
opt = torch.optim.Adam(pix.parameters(), lr=3e-3)
for step, b in enumerate(batches(train, 32, 1200, torch.Generator().manual_seed(SEED))):
    loss = F.mse_loss(pix(b["x"], b["a"]), b["y"])
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 300 == 0 or step == 1199:
        print(f"step {step:4d} | pixel MSE {loss.item():.4f}")

with torch.no_grad():
    pred = pix(torch.from_numpy(render(pos0, rng)[0])[:, None], torch.from_numpy(a0))[0, 0].numpy()
cond_mean = render(futures, rng)[0].mean(0)                  # Monte-Carlo estimate of E[y | x, a]
sharp = render(np.array([[9.0, 8.0]], np.float32), rng)[0][0]  # one real future (no kick)
at = lambda img, x, y: img[y, x]
far = (xx - 9) ** 2 + (yy - 8) ** 2 > 6 ** 2                 # pixels far from every possible ball position
print(f"\nball centre (9,8) | real future {at(sharp, 9, 8):.2f} | E[y|x,a] {at(cond_mean, 9, 8):.2f} | network {at(pred, 9, 8):.2f}")
print(f"kick ghost (12,8) | real future {at(sharp, 12, 8):.2f} | E[y|x,a] {at(cond_mean, 12, 8):.2f} | network {at(pred, 12, 8):.2f}")
print(f"static far from ball: real frame std {sharp[far].std():.3f} | network mean {pred[far].mean():.3f}, std {pred[far].std():.3f}")
print(f"MSE(network, E[y|x,a]) = {((pred - cond_mean) ** 2).mean():.4f}   vs   MSE(network, real future) = {((pred - sharp) ** 2).mean():.4f}")

fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, img, title in zip(axes, [sharp, cond_mean, pred], ["one real future", "E[y | x, a] (2000 samples)", "pixel-MSE network"]):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1); ax.set_title(title); ax.axis("off")
plt.tight_layout(); plt.show()
```
```text
step    0 | pixel MSE 0.1036
step  300 | pixel MSE 0.0621
step  600 | pixel MSE 0.0619
step  900 | pixel MSE 0.0615
step 1199 | pixel MSE 0.0628

ball centre (9,8) | real future 1.00 | E[y|x,a] 0.71 | network 0.72
kick ghost (12,8) | real future 0.50 | E[y|x,a] 0.33 | network 0.28
static far from ball: real frame std 0.250 | network mean 0.251, std 0.014
MSE(network, E[y|x,a]) = 0.0004   vs   MSE(network, real future) = 0.0604
```
![Output of cell 3]({{ '/assets/blog/jepa-representation-collapse/cell-03-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: one real next frame, with a sharp ball and high-contrast static. Middle: the average of 2,000 possible next frames, which is the optimal prediction under squared error. Right: what the trained network actually predicts. The middle and right images are very close, so the network has learned the blurred average, with grey fog in place of the static.*

The output agrees with the derivation in three respects. First, the training loss falls from 0.1036 to about 0.062 and then levels off (0.0621, 0.0619, 0.0615, 0.0628), essentially at the static's variance of 0.0625. The model has reached the noise floor; it is not underfitting.

Second, the ghosts appear where the derivation predicts. At the ball's most likely position, the real future has intensity 1.00, the Monte-Carlo mean 0.71 and the network 0.72. By hand, $$0.6 \times 1 + 0.4 \times 0.25 = 0.70$$, since the ball is present with probability 0.6 and otherwise that pixel shows static with mean 0.25. At the kicked position $$(12, 8)$$, the mean is $$0.1 + 0.9 \times 0.25 = 0.325$$, printed as 0.33, and the network gives 0.28.

Third, the static turns into uniform grey. Far from the ball, the real frame has a standard deviation of 0.250, while the network outputs a flat 0.251 with a standard deviation of 0.014. Overall, the prediction lies within MSE 0.0004 of $$\mathbb{E}[y \mid x, a]$$ but 0.0604 away from a real future. The network has learned the average future, which is not a frame that could ever occur.

### A naive JEPA collapses to a point

Cell 4 defines the components reused in the rest of the post: `Encoder` (two strided convolutions with the CoordConv channels, followed by an MLP to $$\mathbb{R}^8$$); `Predictor`, which implements $$P_\psi(z, a) = z + g_\psi([z, a])$$; `collapse_stats` (eigenvalues, total variance and effective rank); `train_jepa` (600 Adam steps on the prediction loss, computed as a mean squared error over the batch and the $$d$$ coordinates, so $$\mathcal{L}_{\text{JEPA}}/d$$, and weighted by 25, with an optional regulariser `reg` and an optional EMA target `ema_tau`); and `show_latent` (a PCA scatter coloured by the true ball position, next to the eigenvalue bars). The naive run uses neither option: the *same* encoder embeds both frames, and gradients flow through both.

```python
D = 8  # latent dimension
COORDS = torch.stack(torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"))[None]

class Encoder(nn.Module):
    """16x16 frame -> D-dimensional embedding. Two extra (x, y) coordinate channels (CoordConv) make 'where' easy to express."""

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2, 1), nn.ReLU(),    # 8x8
            nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),   # 4x4
            nn.Flatten(), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, COORDS.expand(len(x), -1, -1, -1)], 1))

class Predictor(nn.Module):
    """(z_t, a_t) -> predicted z_{t+1}, as z_t plus a learned change."""

    def __init__(self, d: int = D) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 2, 128), nn.ReLU(), nn.Linear(128, d))

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], 1))

def collapse_stats(z: torch.Tensor) -> dict[str, float | np.ndarray]:
    """Eigenvalues of the embedding covariance C(Z), its trace, and the effective rank exp(H(p)).
    Effective rank is scale-free: on a cloud with ~0 total variance it only measures the shape of numerical dust,
    so always read it together with the total variance."""
    eig = torch.linalg.eigvalsh(torch.cov(z.T)).flip(0).clamp_min(0)
    p = eig / eig.sum().clamp_min(1e-12)
    eff_rank = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())
    return dict(eig=eig.numpy(), trace=eig.sum().item(), eff_rank=eff_rank.item())

def train_jepa(reg=None, ema_tau: float | None = None, steps: int = 600, log_every: int = 150):
    """Train encoder + predictor on L = 25 * ||P(E(x), a) - E'(y)||^2 + reg(z_t, z_next)."""
    torch.manual_seed(SEED)
    enc, pred = Encoder(), Predictor()
    target_enc = copy.deepcopy(enc).requires_grad_(False) if ema_tau else None
    opt = torch.optim.Adam([*enc.parameters(), *pred.parameters()], lr=1e-3)
    for step, b in enumerate(batches(train, 128, steps, torch.Generator().manual_seed(SEED))):
        z_t = enc(b["x"])
        if target_enc is None:
            z_next = enc(b["y"])                    # symmetric: gradients flow into the target as well
        else:
            with torch.no_grad():
                z_next = target_enc(b["y"])         # stop-gradient through a slow EMA copy
        pred_loss = F.mse_loss(pred(z_t, b["a"]), z_next)
        loss = 25.0 * pred_loss + (reg(z_t, z_next) if reg else 0.0)   # prediction weight 25, as VICReg's invariance term
        opt.zero_grad(); loss.backward(); opt.step()
        if target_enc is not None:
            with torch.no_grad():                   # theta_bar <- tau * theta_bar + (1 - tau) * theta
                for p_bar, p in zip(target_enc.parameters(), enc.parameters()):
                    p_bar.lerp_(p, 1 - ema_tau)
        if step % log_every == 0 or step == steps - 1:
            s = collapse_stats(z_t.detach())
            print(f"step {step:4d} | pred loss {pred_loss.item():.6f} | total variance {s['trace']:9.5f} | eff. rank {s['eff_rank']:.2f}")
    return enc, pred

def embed(enc: nn.Module, data: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        return enc(data["x"])

def show_latent(enc: nn.Module, title: str) -> dict:
    """PCA scatter of test embeddings (colour = true ball position) next to the eigenvalue spectrum of C(Z)."""
    z = embed(enc, test)
    s = collapse_stats(z)
    zc = z - z.mean(0)
    pcs = zc @ torch.linalg.svd(zc, full_matrices=False).Vh[:2].T
    pos = test["pos"].numpy()
    rgb = np.stack([(pos[:, 0] - LO) / (HI - LO), (pos[:, 1] - LO) / (HI - LO), np.full(len(pos), 0.5)], 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.scatter(pcs[:, 0], pcs[:, 1], c=rgb, s=6)
    a1.set(title=f"{title}: test embeddings (PCA)\ncolour = true ball (x, y)", xlabel="PC 1", ylabel="PC 2")
    a1.set_aspect("equal", adjustable="datalim")   # equal axes, so a line looks like a line
    a2.bar(range(1, D + 1), s["eig"], color="C0")
    a2.set(title=f"eigenvalues of C(Z) | eff. rank {s['eff_rank']:.2f}", xlabel="eigenvalue index", ylabel="variance")
    plt.tight_layout(); plt.show()
    return s

enc_naive, pred_naive = train_jepa()
s = show_latent(enc_naive, "Naive JEPA")
print("eigenvalues of C(Z):", np.array2string(s["eig"], precision=8, separator=", "))
```
```text
step    0 | pred loss 0.008275 | total variance   0.00013 | eff. rank 7.13
step  150 | pred loss 0.000010 | total variance   0.00001 | eff. rank 5.70
step  300 | pred loss 0.000005 | total variance   0.00000 | eff. rank 5.37
step  450 | pred loss 0.000003 | total variance   0.00000 | eff. rank 5.07
step  599 | pred loss 0.000002 | total variance   0.00000 | eff. rank 5.13
eigenvalues of C(Z): [6.4797098e-07, 1.6017333e-07, 1.4735774e-07, 1.0506208e-07, 9.1362303e-08,
 9.0166857e-08, 6.2548757e-08, 5.6905122e-08]
```
![Output of cell 4]({{ '/assets/blog/jepa-representation-collapse/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the embeddings of 1,000 test frames, projected onto their two main directions and coloured by the ball's true position. The entire cloud is only a few thousandths wide and the colours are completely mixed, so the embedding carries no information about the ball. Right: all eight eigenvalues of the covariance are below one millionth (note the 1e-7 scale on the axis).*

Judged by the loss, the run is a success: it falls from 0.008275 to 0.000002. Judged by the total variance, it is a failure. The variance starts small (0.00013, as produced by this network's default initialisation) and shrinks until it prints as 0.00000, with every eigenvalue of $$C(Z)$$ below $$6.5 \times 10^{-7}$$. The loss is low precisely because the encoder has stopped responding to its input. The scatter spans only about $$\pm 0.002$$ and its colours are thoroughly mixed, which is complete collapse. The effective rank of 5.13 in the training log illustrates the earlier caveat, since the residual numerical noise happens to be roughly round.

### Variance alone produces a line

Cell 5 adds the variance hinge to both embeddings, with weight 25 and $$\gamma = 1$$. In the code, $$\sqrt{\operatorname{Var}(Z_{:,j}) + \epsilon}$$ is `torch.sqrt(z.var(0) + eps)` and the hinge is `F.relu(gamma - std)`. The derivation predicts that the point is now blocked but the line is not.

```python
GAMMA = 1.0

def variance_loss(z: torch.Tensor, gamma: float = GAMMA, eps: float = 1e-4) -> torch.Tensor:
    """VICReg v(Z): hinge pushing the std of every embedding dimension up to at least gamma."""
    std = torch.sqrt(z.var(0) + eps)
    return F.relu(gamma - std).mean()

enc_var, pred_var = train_jepa(reg=lambda z_t, z_n: 25.0 * (variance_loss(z_t) + variance_loss(z_n)))
s = show_latent(enc_var, "Variance only")
z = embed(enc_var, test)
corr = torch.corrcoef(z.T)
print("per-dimension std:", np.array2string(z.std(0).numpy(), precision=2, separator=", "))
print(f"mean |correlation| between different dims: {(corr.abs().sum() - D).item() / (D * D - D):.3f}")
print("eigenvalues of C(Z):", np.array2string(s["eig"], precision=3, separator=", "))
```
```text
step    0 | pred loss 0.008275 | total variance   0.00013 | eff. rank 7.13
step  150 | pred loss 0.734666 | total variance   8.07159 | eff. rank 1.97
step  300 | pred loss 0.522785 | total variance   5.99513 | eff. rank 1.70
step  450 | pred loss 0.501620 | total variance   7.66018 | eff. rank 1.36
step  599 | pred loss 0.386062 | total variance   9.78570 | eff. rank 1.12
per-dimension std: [1.09, 1.07, 1.07, 1.09, 1.05, 1.1 , 1.1 , 1.09]
mean |correlation| between different dims: 0.976
eigenvalues of C(Z): [9.172e+00, 1.364e-01, 4.649e-02, 8.810e-03, 3.624e-03, 1.755e-03,
 9.523e-04, 3.182e-04]
```
![Output of cell 5]({{ '/assets/blog/jepa-representation-collapse/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the embeddings now spread out, but mostly along one direction, forming a long band about seven times longer than it is wide. The colour changes smoothly along its length, so the long direction follows one feature of the ball's position; a weaker trace of the other coordinate survives across the band's narrow width. Right: one eigenvalue (about 9.2) dominates and the other seven are close to zero.*

Every dimension now has a standard deviation between 1.05 and 1.10, and the total variance has grown to about 9.8, so the cloud is no longer a point. However, the mean absolute correlation between dimensions is 0.976, and the eigenvalues are 9.172, then 0.136, then six values below 0.05. The effective rank falls from 1.97 at step 150 to 1.12 at step 599. Plotted with equal axes, the scatter is a long band whose colour changes smoothly along its length: essentially one predictable feature of the ball's position, copied into all eight coordinates. This is dimensional collapse, close to the diagonal-line case from the derivation. The ball probe still reaches $$R^2 = 0.770$$, but not from the dominant feature alone. A linear probe on any single scalar feature can explain at most half of the combined variance of two independent, equally spread coordinates, so most of the remaining information sits in the weak directions (eigenvalue 0.136 and below), which the probe's standardisation amplifies.

### Adding the covariance term

Cell 6 adds `covariance_loss`, which centres the batch, forms $$C(Z)$$ as `zc.T @ zc / (n - 1)`, zeroes the diagonal, sums the squares and divides by $$d$$. One setting differs from the paper. VICReg weights prediction, variance and covariance as 25 : 25 : 1 at $$d = 8192$$, but with $$d = 8$$ the covariance sum is very small, so this post weights it at 5. The cell also fits the two linear probes.

```python
def covariance_loss(z: torch.Tensor) -> torch.Tensor:
    """VICReg c(Z): sum of squared off-diagonal covariances, divided by d."""
    zc = z - z.mean(0)
    cov = zc.T @ zc / (len(z) - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return off_diag.pow(2).sum() / z.shape[1]

def vicreg(z_t: torch.Tensor, z_n: torch.Tensor) -> torch.Tensor:
    # VICReg uses 25 : 25 : 1 for d = 8192; with only d = 8 the off-diagonal sum is tiny, so we weight it 5
    return 25.0 * (variance_loss(z_t) + variance_loss(z_n)) + 5.0 * (covariance_loss(z_t) + covariance_loss(z_n))

def probe(enc: nn.Module) -> tuple[float, float]:
    """Linear-probe R^2 on held-out frames: ball (x, y) and the 256 static pixels."""
    sc = StandardScaler().fit(embed(enc, train).numpy())
    z_tr, z_te = sc.transform(embed(enc, train).numpy()), sc.transform(embed(enc, test).numpy())
    r2_pos = r2_score(test["pos"], Ridge(1.0).fit(z_tr, train["pos"]).predict(z_te))
    r2_static = r2_score(test["static"].flatten(1), Ridge(1.0).fit(z_tr, train["static"].flatten(1)).predict(z_te))
    return r2_pos, r2_static

enc_vic, pred_vic = train_jepa(reg=vicreg)
s = show_latent(enc_vic, "VICReg")
z = embed(enc_vic, test)
off = torch.cov(z.T) - torch.diag(torch.diag(torch.cov(z.T)))
print("per-dimension std:", np.array2string(z.std(0).numpy(), precision=2, separator=", "))
print(f"largest |off-diagonal covariance|: {off.abs().max().item():.3f}")
print("eigenvalues of C(Z):", np.array2string(s["eig"], precision=3, separator=", "))
r2_pos, r2_static = probe(enc_vic)
print(f"linear probe R^2 | ball (x, y): {r2_pos:.3f} | TV static pixels: {r2_static:.3f}")
```
```text
step    0 | pred loss 0.008275 | total variance   0.00013 | eff. rank 7.13
step  150 | pred loss 0.558494 | total variance   5.38549 | eff. rank 5.33
step  300 | pred loss 0.558967 | total variance   6.62328 | eff. rank 6.63
step  450 | pred loss 0.552503 | total variance   7.86148 | eff. rank 6.53
step  599 | pred loss 0.425325 | total variance   6.63203 | eff. rank 6.76
per-dimension std: [0.94, 0.97, 0.91, 0.94, 0.94, 0.9 , 0.86, 0.92]
largest |off-diagonal covariance|: 0.334
eigenvalues of C(Z): [1.345, 1.233, 1.038, 0.876, 0.818, 0.784, 0.71 , 0.002]
linear probe R^2 | ball (x, y): 0.852 | TV static pixels: 0.001
```
![Output of cell 6]({{ '/assets/blog/jepa-representation-collapse/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the embeddings form a broad cloud in which the colours, and therefore the ball's position, vary smoothly in two directions at once. Right: seven eigenvalues of similar size and one close to zero, so seven of the eight dimensions carry distinct information.*

This is the intended outcome: seven eigenvalues between 0.71 and 1.35, an effective rank of 6.83, and a largest remaining off-diagonal covariance of 0.334. In the scatter, colour varies smoothly across both PCA axes, which means that moving the ball in $$x$$ and moving it in $$y$$ shift the embedding in different directions.

The probes confirm this. A linear map recovers the ball's $$(x, y)$$ with $$R^2 = 0.852$$ on unseen frames, and the 256 static pixels with $$R^2 = 0.001$$. The encoder was never told that the static is a distractor. It discards the static because static cannot be predicted, so encoding it would only add prediction error. This is the behaviour expected of a latent world model, here demonstrated at toy scale.

Two qualifications apply. The eighth eigenvalue is 0.002, and the standard deviations (0.86 to 0.97) lie slightly *below* $$\gamma = 1$$. The penalties are soft and are traded off against the prediction term, and the off-diagonal covariances are not exactly zero (up to 0.334), so one combination of the eight coordinates can stay nearly constant even though every individual coordinate varies. A plausible reading is that the world has only two predictable degrees of freedom, and an eighth decorrelated feature is not worth its prediction cost. The full-rank guarantee holds at the optimum of the penalty, not at every step of a 600-step training run.

### Testing the EMA target on the same task

Cell 7 calls `train_jepa(ema_tau=0.99)`. The target encoder starts as a copy of the online encoder, embeds $$x_{t+1}$$ under `torch.no_grad()` (the stop-gradient), and after each step moves 1% of the way towards the online weights via `p_bar.lerp_(p, 1 - ema_tau)`. No regulariser is used. The cell then prints a summary table for all four latent models.

```python
enc_ema, pred_ema = train_jepa(ema_tau=0.99)
show_latent(enc_ema, "EMA + stop-grad")

print(f"\n{'model':<18}{'total var':>11}{'eff. rank':>11}{'R2 ball (x,y)':>15}{'R2 static':>11}")
for name, enc in [("naive JEPA", enc_naive), ("variance only", enc_var), ("VICReg", enc_vic), ("EMA + stop-grad", enc_ema)]:
    s = collapse_stats(embed(enc, test))
    r2_pos, r2_static = probe(enc)
    print(f"{name:<18}{s['trace']:>11.4f}{s['eff_rank']:>11.2f}{r2_pos:>15.3f}{r2_static:>11.3f}")
```
```text
step    0 | pred loss 0.008275 | total variance   0.00013 | eff. rank 7.13
step  150 | pred loss 0.000016 | total variance   0.00003 | eff. rank 5.44
step  300 | pred loss 0.000010 | total variance   0.00002 | eff. rank 5.00
step  450 | pred loss 0.000006 | total variance   0.00001 | eff. rank 4.49
step  599 | pred loss 0.000005 | total variance   0.00001 | eff. rank 4.55

model               total var  eff. rank  R2 ball (x,y)  R2 static
naive JEPA             0.0000       5.36          0.038      0.015
variance only          9.3701       1.13          0.770      0.005
VICReg                 6.8056       6.83          0.852      0.001
EMA + stop-grad        0.0000       4.42          0.017      0.018
```
![Output of cell 7]({{ '/assets/blog/jepa-representation-collapse/cell-07-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: as in the naive run, the embeddings have shrunk to a tiny cloud, about a hundredth wide, with mixed colours, so the ball's position has been lost. Right: all eigenvalues are of the order of one millionth. The EMA target did not prevent collapse in this setting.*

The asymmetric model collapses as well. Its log closely follows the naive one (prediction loss 0.000005, total variance 0.00001), and its probes ($$R^2$$ 0.017 for the ball and 0.018 for the static) match those of the naive JEPA (0.038 and 0.015). The scatter is again a small cloud, about $$\pm 0.006$$ wide, with the colours mixed.

To rule out a single unlucky configuration, several variants suggested by the literature were also tried while preparing the post: a BYOL-style cosine loss, an I-JEPA-style LayerNorm on the targets, a predictor learning ten times faster, $$\tau = 0.996$$, weight decay, and a predictor without the residual connection. All of them collapsed. Adding BatchNorm to the encoder and predictor heads kept the variance up, but the resulting latent barely encoded the ball's position ($$R^2 \approx 0.2$$). This echoes the 2020 discussion of whether BYOL depends on batch statistics ([Richemond et al., 2020](https://arxiv.org/abs/2010.10241)). These variants are not included in the cells, to keep them short.

A likely reason the same recipe succeeds in I-JEPA and V-JEPA is that those models have ingredients this toy lacks: masking tasks over many patches that demand rich features, millions of images or videos, large Vision Transformers, and schedules tuned over many runs. In those regimes, the training dynamics evidently settle away from the constant solution. The toy world is small, has only two predictable degrees of freedom and a large unpredictable component in its targets, so the constant solution is close and attractive.

Taken together, the summary table shows that the naive JEPA and EMA + stop-grad are points (total variance 0.0000, ball $$R^2$$ 0.038 and 0.017), variance only is a line (effective rank 1.13, ball $$R^2$$ 0.770), and VICReg is a full cloud that keeps the ball and discards the static (effective rank 6.83, ball $$R^2$$ 0.852, static $$R^2$$ 0.001). The contrast between the last two rows is the main result of the post. VICReg makes collapsed solutions costly in the loss itself, whereas asymmetry leaves them as minima and relies on the optimiser not reaching them. When that reliance fails, the loss gives no warning, because it is lowest precisely when the model has collapsed.

## Planning in the learned latent space

A world model is only useful if an agent can act with it. With a working latent space, planning becomes a search that never touches pixels: encode the current and goal frames, imagine action sequences by rolling the predictor forward, and choose the sequence whose imagined end state is closest to the goal. This post uses the Cross-Entropy Method (CEM), as [PlaNet (Hafner et al., 2018)](https://arxiv.org/abs/1811.04551) did in its learned latent space. With horizon $$H = 3$$, each planning step works as follows:

1. Maintain a Gaussian over action sequences $$a_{1:H}$$, starting with mean 0 and standard deviation 1.
2. Sample 64 sequences and roll each one out, $$\hat z_{k+1} = P_\psi(\hat z_k, a_k)$$ from $$\hat z_0 = E_\theta(x_t)$$.
3. Score each sequence by $$\Vert \hat z_{H} - z_{\text{goal}} \Vert^2$$ and refit the Gaussian to the best 8 (the *elites*).
4. After 3 iterations, execute the first action of the mean sequence, observe the new frame, and plan again.

Replanning after every observation, known as model-predictive control, is what compensates for the random kicks. The goal embedding $$z_{\text{goal}}$$ is averaged over 16 renderings of the goal frame with different static.

![A full CEM planning episode: at each step 64 imagined 3-step rollouts fan out from the ball, coloured blue (far from the goal) to yellow (close), are pruned to 8 elites, and only the first action is executed; after one random kick and 13 replanning steps the ball reaches the goal]({{ '/assets/blog/jepa-representation-collapse/cem-fan.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The animation follows one complete planning episode. The orange dot labelled "ball" is the object the planner controls, starting from the grey circle and heading for the red star. In the first planning step, 64 candidate three-step action sequences are imagined from the ball's position, each drawn as a thin path coloured from blue (ending far from the goal) to yellow (ending close to it). The best 8, called elites, are kept, a new set of candidates is drawn around them, and after three rounds the paths point towards the goal. Only the first action of the refined plan is executed; the ball moves one step, its new position is observed, and planning starts again. Later steps are sped up and show only the final round. The red dashed segment is a random kick that knocks the ball 3 pixels off course. Kicks stand for the unpredictable part of the world: in the toy environment one happens after any move with probability 0.4, so no plan can be followed blindly. Because the plan is recomputed after every move, the planner simply continues from wherever the ball lands, and after 13 planning steps the ball reaches the goal (within 0.5 pixels). In the actual planner these paths exist in the 8-dimensional embedding space; they are drawn here in ball coordinates for readability, and this simulated episode is separate from the run in cell 8.*

Cell 8 runs this planner with the VICReg encoder and predictor for 25 steps in the real environment, with kicks included, from $$(3, 3)$$ towards $$(12, 12)$$.

```python
def encode_obs(enc: nn.Module, pos: np.ndarray, rng: np.random.Generator, n_static: int = 1) -> torch.Tensor:
    """Encode a rendered frame of the ball at `pos` (averaged over n_static static draws)."""
    frames = render(np.repeat(pos, n_static, 0), rng)[0]
    with torch.no_grad():
        return enc(torch.from_numpy(frames)[:, None]).mean(0, keepdim=True)

def cem_plan(pred: nn.Module, z0: torch.Tensor, z_goal: torch.Tensor, gen: torch.Generator,
             horizon: int = 3, n_samples: int = 64, n_elite: int = 8, iters: int = 3) -> np.ndarray:
    """Cross-Entropy Method: sample action sequences, roll them out in latent space, refit to the elites."""
    mu, sigma = torch.zeros(horizon, 2), torch.ones(horizon, 2)
    for _ in range(iters):
        acts = (mu + sigma * torch.randn(n_samples, horizon, 2, generator=gen)).clamp(-1, 1)
        z = z0.expand(n_samples, -1)
        with torch.no_grad():
            for h in range(horizon):
                z = pred(z, acts[:, h])
        cost = (z - z_goal).pow(2).sum(1)                     # || z_hat_{t+H} - z_goal ||^2
        elite = acts[cost.topk(n_elite, largest=False).indices]
        mu, sigma = elite.mean(0), elite.std(0) + 1e-3
    return mu[0].numpy()                                     # execute only the first action (MPC)

plan_rng, gen = np.random.default_rng(1), torch.Generator().manual_seed(1)
start, goal = np.array([[3.0, 3.0]], np.float32), np.array([[12.0, 12.0]], np.float32)
z_goal = encode_obs(enc_vic, goal, plan_rng, n_static=16)
pos, path = start.copy(), [start[0].copy()]
for t in range(25):
    action = cem_plan(pred_vic, encode_obs(enc_vic, pos, plan_rng), z_goal, gen)
    pos = step_ball(pos, action[None].astype(np.float32), plan_rng)   # the real world still kicks
    path.append(pos[0].copy())
    if t % 5 == 4:
        print(f"step {t + 1:2d} | ball ({pos[0, 0]:4.1f}, {pos[0, 1]:4.1f}) | distance to goal {np.linalg.norm(pos[0] - goal[0]):5.2f} px")
path = np.array(path)
dist = np.linalg.norm(path - goal[0], axis=1)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
a1.imshow(render(goal, plan_rng)[1][0], cmap="gray", vmin=0, vmax=1, alpha=0.35)
a1.plot(path[:, 0], path[:, 1], "-o", c="C1", ms=3, label="ball path")
a1.scatter(*start[0], c="C2", s=80, label="start"); a1.scatter(*goal[0], marker="*", c="C3", s=200, label="goal")
a1.set(title="CEM in the VICReg latent space", xlim=(0, W), ylim=(H, 0)); a1.legend(loc="lower left", fontsize=8)
a2.plot(dist, "-o", ms=3); a2.set(title="distance to goal", xlabel="environment step", ylabel="pixels")
plt.tight_layout(); plt.show()
```
```text
step  5 | ball ( 2.0,  3.0) | distance to goal 13.44 px
step 10 | ball ( 3.0,  9.9) | distance to goal  9.20 px
step 15 | ball ( 7.3, 10.0) | distance to goal  5.05 px
step 20 | ball ( 9.1,  9.4) | distance to goal  3.90 px
step 25 | ball (13.0, 13.0) | distance to goal  1.41 px
```
![Output of cell 8]({{ '/assets/blog/jepa-representation-collapse/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the path the ball actually took (orange) from the start (green) to the goal (red star), drawn over one frame of static. Right: the distance to the goal at every step. Random kicks cause occasional setbacks, but the distance trends steadily downwards.*

The ball starts 12.7 px from the goal and finishes 1.41 px away. The path is irregular. For the first seven steps the distance stays between 11.7 and 13.4, and kicks cause setbacks at step 12 and at steps 17 to 18. The overall trend is nevertheless downward: 13.44 px at step 5, 9.20 at step 10, 5.05 at step 15, 3.90 at step 20, and about 0.5 at step 23. Every decision was made by comparing 8-dimensional vectors, in which the linear probe found no trace of the static ($$R^2 = 0.001$$).

The result shows that the VICReg latent space is a usable state space: distances in it track distances in the world well enough for a short-horizon planner to make progress despite random disturbances. It says nothing about speed, long horizons or real images. The slow start is plausibly due to the 3-step horizon, since from far away three imagined steps barely change the latent distance to the goal; this was not investigated further.

## Trade-offs and limitations

Of the two fixes, VICReg penalises collapse in the loss itself, and whether the penalty is working can be checked directly by printing eigenvalues. It adds three hyperparameters (the hinge threshold and two loss weights), and the covariance weight may need rescaling with $$d$$, as it was here. It also depends on per-batch statistics, which become noisy for small batches, and its cost grows quadratically with $$d$$. The EMA approach adds one main hyperparameter (the rate $$\tau$$), needs no batch statistics and is the recipe behind I-JEPA and V-JEPA, but it offers no guarantee, so training runs need to be monitored for collapse.

A JEPA also gives up some capabilities. Its predictions cannot be inspected directly, only probed or passed through a separately trained decoder, and on its own it cannot generate video. Squared error in latent space still predicts a *mean*. This is harmless when the average state is a sensible target, as in this example, but where outcomes must remain distinct (a car either yields or it does not), a latent-variable or sampling-based predictor is needed on top. When a task requires generated frames or fine detail that cannot be predicted from the past, a generative model remains the appropriate tool, blur included.

## Where the field stands

I-JEPA and V-JEPA ([Assran et al., 2023](https://arxiv.org/abs/2301.08243); [Bardes et al., 2024](https://arxiv.org/abs/2404.08471)) established latent prediction with an EMA target as a strong self-supervised recipe for images and video, using masking to define the "future".

V-JEPA 2 ([Assran et al., 2025](https://arxiv.org/abs/2506.09985)) extends the approach to control. An action-conditioned predictor, V-JEPA 2-AC, is post-trained on under 62 hours of unlabelled robot video and then plans zero-shot towards image goals for pick-and-place on Franka arms. It is the large-scale counterpart of cell 8 and one of the clearest published demonstrations that latent planning transfers to real cameras and robots, which the toy example cannot test.

DINO-WM ([Zhou et al., 2024](https://arxiv.org/abs/2411.04983)) freezes a pretrained DINOv2 encoder, learns only a predictor on its patch features, and plans by optimising action sequences towards goal features. Because the encoder is frozen, the prediction loss never updates it, so the encoder cannot collapse.

LeJEPA ([Balestriero and LeCun, 2025](https://arxiv.org/abs/2511.08544)) develops the idea behind VICReg further. Its SIGReg regulariser pushes the whole embedding distribution towards an isotropic Gaussian, which the authors argue is optimal for downstream prediction, with the aim, reflected in the paper's title, of self-supervised learning without the usual heuristics.

## Conclusion

Pixel prediction under squared error yields the average future, and the experiments measure it directly, from the 0.71 at the ball's most likely position to the 0.0625 noise floor set by the static. Embedding prediction avoids paying for unpredictable detail, but it makes a constant encoder a zero-loss solution, and an unregularised JEPA finds that solution. A single eigenvalue plot distinguishes a collapsed latent from a useful one: a point, a line or a full cloud. VICReg's variance term rules out the point and its covariance term rules out the line. Asymmetric training avoids collapse only through the path it takes, and in this toy setting it did not avoid it.

A practical habit follows. For any embedding model, computing the eigenvalues of the embedding covariance on a held-out batch and reading them alongside the total variance takes one line of code, and it shows whether a low training loss reflects real learning.

## Further reading

- [VICReg (Bardes, Ponce and LeCun, 2021)](https://arxiv.org/abs/2105.04906): the variance and covariance terms used here, with ablations of each.
- [Understanding Dimensional Collapse in Contrastive Self-supervised Learning (Jing et al., 2021)](https://arxiv.org/abs/2110.09348): why embedding spectra collapse even without complete collapse, and how to read them.
- [Understanding self-supervised Learning Dynamics without Contrastive Pairs (Tian, Chen and Ganguli, 2021)](https://arxiv.org/abs/2102.06810): the analysis of why predictor + stop-gradient + EMA can avoid collapse, and when it does not.
- [I-JEPA (Assran et al., 2023)](https://arxiv.org/abs/2301.08243): the JEPA recipe at scale, for images.
- [V-JEPA 2 (Assran et al., 2025)](https://arxiv.org/abs/2506.09985): latent world models used for real robot planning.
- [LeJEPA (Balestriero and LeCun, 2025)](https://arxiv.org/abs/2511.08544): SIGReg, a principled alternative to heuristic anti-collapse tricks.
- Roy and Vetterli (2007), "The effective rank: A measure of effective dimensionality", EUSIPCO: the definition of effective rank used throughout.
