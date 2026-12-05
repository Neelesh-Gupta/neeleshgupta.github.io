---
layout: post
title: "How LLMs Pack 10,000 Concepts Into 512 Dimensions: The Geometry of Superposition and Sparse Autoencoders"
date: 2026-12-05 09:00:00+0530
description: How a toy network fits five features into two dimensions, why a ReLU makes negative interference free, and how sparse autoencoders undo superposition, including the systematic shrinkage an L1 penalty adds and how TopK avoids it, with runnable code.
tags: superposition sparse-autoencoders interpretability llm relu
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

A layer with $$d$$ neurons has room for only $$d$$ mutually orthogonal directions, yet language models appear to represent far more concepts than their layers have dimensions. Interpretability research over the past few years has developed a leading explanation, known as superposition. Because any single input activates only a small fraction of the concepts a model knows, many concepts can share overlapping directions, and the network's nonlinearity removes much of the interference this creates.

This post builds that idea from first principles and then reverses it. The first half trains Anthropic's toy model of superposition and follows five features as they settle into a pentagon in two dimensions. The second half builds the tool researchers use to undo superposition, the sparse autoencoder, and tests it on synthetic data where the true features are known in advance. That test exposes a systematic flaw in the classic L1 training objective, which shrinks every recovered feature (by $$\lambda/2$$ in the idealized case), and shows how a TopK sparsity rule avoids it.

The material assumes working knowledge of linear algebra, MLPs and ReLU, PyTorch training loops and L1/L2 regularization; no background in interpretability is required. All results come from eight short code cells, tested with Python 3.11.9, torch 2.13.0, numpy 2.3.3 and matplotlib 3.10.8, which run on a laptop CPU in about 4.5 minutes.

## More concepts than dimensions

A transformer carries each token through its layers as a single vector, the residual stream, which holds 512 numbers in a small model and 12,288 in GPT-3. If every concept the model tracks, such as "inside a Python string" or "the subject is plural", needed a direction of its own at right angles to all the others, a $$d$$-dimensional stream could hold at most $$d$$ of them.

The evidence says otherwise. A sparse autoencoder with about 34 million latents, trained on one layer of Claude 3 Sonnet, recovered millions of distinct and often human-readable features from the residual stream at a single layer, a vector with far fewer dimensions than that ([Templeton et al., 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)). Individual neurons show the same thing from the other direction: a single neuron in a small one-layer transformer responds to a mixture of academic citations, English dialogue, HTTP requests and Korean text ([Bricken et al., 2023](https://transformer-circuits.pub/2023/monosemantic-features/index.html)). Such *polysemantic* neurons are what one would expect if features are stored as directions spread across many neurons rather than as one neuron each. This arrangement is known as superposition, and [Elhage et al. (2022)](https://arxiv.org/abs/2209.10652) studied it systematically in toy models.

The argument developed here has two parts. Superposition works because features are sparse, and because a ReLU with a negative bias absorbs *negative* interference at no cost, so the network pays only for positive overlap. A sparse autoencoder (SAE) reverses the compression by exploiting the same sparsity, and the way it enforces sparsity determines whether the magnitudes it reports can be trusted: an L1 penalty shrinks every one of them, while a TopK rule leaves them intact.

![Five feature arrows of the toy model in 2D as sparsity S rises from 0 to 0.99: two orthogonal features at S = 0, two antipodal pairs at S = 0.5-0.8, then a regular pentagon from S = 0.9, with neighbours at cos 72° ≈ +0.31 and non-neighbours at cos 144° ≈ -0.81]({{ '/assets/blog/superposition-sparse-autoencoders/phase-transition.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 1. Each arrow is the direction one feature is given inside a two-dimensional hidden space. The number at the top right is the sparsity S, the chance that a feature is switched off on a given input. When features are always on (S = 0), only two fit, at right angles. As they become rarer, the model fits four, as two pairs pointing in opposite directions, and finally all five, spread out as a pentagon. The seven sparsity values were each trained separately; the motion between them is interpolated for display, and the numbers at the top right always show the nearest trained model.*

Readers who work through the post will be able to:

- expand the toy model's output into a self term plus interference, and explain why a ReLU makes five features in two dimensions affordable;
- implement L1 and TopK SAEs in about 30 lines each and evaluate them against known ground truth for feature recovery, magnitude bias and dead latents.

## Why nearly orthogonal directions are cheap

Requiring exactly zero dot products limits $$\mathbb{R}^d$$ to $$d$$ vectors. Relaxing the requirement to $$\vert v_i^\top v_j\vert  \le \epsilon$$ makes the count grow exponentially in $$d$$. The cosine between two random unit vectors in $$\mathbb{R}^d$$ is approximately Gaussian with mean 0 and variance $$1/d$$. In 512 dimensions that is a standard deviation of 0.044, so two random directions typically lie within about 2.5° of a right angle. The same concentration of measure that underlies the Johnson-Lindenstrauss lemma (for which [Dasgupta & Gupta, 2003](https://doi.org/10.1002/rsa.10073) give an elementary proof) shows that there exist $$\exp(c\,\epsilon^2 d)$$ unit vectors with every pairwise $$\vert \cos\vert  \le \epsilon$$.

There is also a limit on how small the worst overlap can be made. For $$N > d$$ unit vectors, the Welch bound ([Welch, 1974](https://doi.org/10.1109/TIT.1974.1055219)) states that the worst pair overlaps by at least

$$\max_{i \neq j} \vert v_i^\top v_j\vert  \;\ge\; \sqrt{\frac{N - d}{d\,(N - 1)}}.$$

At $$N = d$$ the bound is 0, which an orthonormal basis attains, and as $$N \to \infty$$ it approaches $$1/\sqrt{d}$$. It holds because the Gram matrix $$V^\top V$$ has $$N$$ ones on its diagonal but rank at most $$d$$, which forces some off-diagonal entries to be large. The bound charges for *absolute* overlap, so a cosine of $$-0.8$$ counts as heavily as $$+0.8$$. This detail matters later, because the toy model treats the two signs very differently.

The first cell pins package versions, seeds the random number generators and runs single-threaded on the CPU, which proved fastest for tensors this small.

```python
%pip install -q "torch==2.13.0" "numpy==2.3.3" "matplotlib==3.10.8"
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cpu")  # every experiment here is CPU-sized, so outputs match on any machine
torch.set_num_threads(1)  # our tensors are tiny; one thread avoids threading overhead
torch.set_printoptions(precision=3, sci_mode=False)
DATA_DIR = Path(".blog")
DATA_DIR.mkdir(exist_ok=True)  # arrays saved here drive the animations
print(f"torch {torch.__version__.split('+')[0]} | numpy {np.__version__} | device={device}")
```
```text
torch 2.13.0 | numpy 2.3.3 | device=cpu
```

Cell 2 tests the headline number directly. It draws $$N = 10{,}000$$ random unit vectors in $$d = 512$$ dimensions (the rows of `V`), computes all 49,995,000 pairwise cosines in blocks of 1,000 rows, and compares their spread with $$1/\sqrt{d}$$ and with the Welch bound (`welch`).

```python
N, d = 10_000, 512
V = F.normalize(torch.randn(N, d), dim=1)  # N random unit vectors

bins = np.linspace(-0.3, 0.3, 121)
counts = np.zeros(len(bins) - 1)
sum_sq, worst, n_pairs = 0.0, 0.0, 0
for start in range(0, N, 1_000):  # 1,000 rows at a time keeps memory around 40 MB
    block = V[start:start + 1_000] @ V.T  # cosines of these rows with every vector
    upper = torch.ones_like(block, dtype=torch.bool).triu(diagonal=start + 1)
    cos = block[upper]  # each pair counted once, no self-pairs
    counts += np.histogram(cos.numpy(), bins)[0]
    sum_sq += (cos**2).sum().item()
    worst = max(worst, cos.abs().max().item())
    n_pairs += cos.numel()

welch = math.sqrt((N - d) / (d * (N - 1)))  # no packing of N unit vectors can beat this
print(f"vectors stored      : {N:,} in {d} dims ({N / d:.1f}x more than orthogonal slots)")
print(f"pairs checked       : {n_pairs:,}")
print(f"std of cosine       : {math.sqrt(sum_sq / n_pairs):.4f}  (theory 1/sqrt(d) = {1 / math.sqrt(d):.4f})")
print(f"worst pair |cos|    : {worst:.3f}")
print(f"Welch floor         : {welch:.4f}  (lower bound on the worst pair)")

centers, width = (bins[:-1] + bins[1:]) / 2, bins[1] - bins[0]
sigma = 1 / math.sqrt(d)
plt.figure(figsize=(7, 3.5))
plt.bar(centers, counts / (counts.sum() * width), width=width, color="tab:blue", alpha=0.6, label="pairwise cosines")
plt.plot(centers, np.exp(-centers**2 / (2 * sigma**2)) / (sigma * math.sqrt(2 * math.pi)), "k--", lw=1, label=r"$\mathcal{N}(0,\,1/d)$")
for sign in (-1, 1):
    plt.axvline(sign * worst, color="tab:red", lw=1, label="worst pair" if sign > 0 else None)
    plt.axvline(sign * welch, color="tab:green", lw=1, label="Welch floor" if sign > 0 else None)
plt.yscale("log"); plt.ylim(1e-3, 20)
plt.xlabel("cosine similarity between two random directions"); plt.ylabel("density (log)")
plt.title("10,000 random directions in 512 dimensions"); plt.legend(fontsize=8)
plt.tight_layout(); plt.show()
```
```text
vectors stored      : 10,000 in 512 dims (19.5x more than orthogonal slots)
pairs checked       : 49,995,000
std of cosine       : 0.0442  (theory 1/sqrt(d) = 0.0442)
worst pair |cos|    : 0.258
Welch floor         : 0.0431  (lower bound on the worst pair)
```
![Output of cell 2]({{ '/assets/blog/superposition-sparse-autoencoders/cell-02-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 2. The blue bars show how similar every pair of the 10,000 random directions is; most pairs sit very close to zero, meaning almost perpendicular. The dashed curve is the bell shape theory predicts, and it matches the bars closely. The red lines mark the single most similar pair found, and the green lines mark the Welch bound, a lower limit on the worst pair that no arrangement of 10,000 directions can beat. The vertical axis is logarithmic, which makes the rare extreme pairs visible.*

The measured standard deviation is 0.0442, matching $$1/\sqrt{512}$$ to four decimal places. The worst of almost 50 million pairs overlaps by 0.258. Without any optimization, the space therefore holds 19.5 times more directions than it has orthogonal slots, at a typical overlap of 4% and a worst case of 26%. A carefully designed packing could in principle push the worst case down towards the Welch bound of 0.0431.

Space, in other words, is not the binding constraint. Interference is. Reading feature $$i$$ through a dot product with $$v_i$$ also picks up every other active feature, scaled by its cosine with $$v_i$$. With three features active, that amounts to three stray terms of about 0.04 each, which is tolerable. If all 10,000 were active at once, the leakage would have a standard deviation of about $$\sqrt{10{,}000} \times 0.044 \approx 4.4$$ and overwhelm the signal. Superposition is viable only when features are sparse.

## A toy model that has to choose

[Elhage et al. (2022)](https://arxiv.org/abs/2209.10652) designed the smallest model that is forced to decide how to pack features. Each of $$n$$ input features $$x_i$$ is exactly 0 with probability $$S$$, the sparsity, and otherwise uniform on $$[0, 1]$$. The model compresses $$x$$ into $$m < n$$ dimensions and then reconstructs it:

$$\hat{x} = \mathrm{ReLU}\!\left(W^\top W x + b\right),$$

$$\mathcal{L} = \mathbb{E}_x \sum_{i=1}^{n} I_i\,(x_i - \hat{x}_i)^2 .$$

Column $$w_i$$ of $$W \in \mathbb{R}^{m \times n}$$ is the direction assigned to feature $$i$$ in the hidden space, and $$\Vert w_i\Vert  \approx 0$$ means the model has dropped that feature. $$b$$ is a per-feature bias, and the importance $$I_i$$ weights each feature's reconstruction error. The experiments here use $$n = 5$$, $$m = 2$$ and $$I_i = 0.9^i$$. Expanding a single output before the ReLU gives

$$(W^\top W x)_i \;=\; \underbrace{\Vert w_i\Vert ^2\, x_i}_{\text{self term}} \;+\; \underbrace{\sum_{j \neq i} (w_i^\top w_j)\, x_j}_{\text{interference}}.$$

Without the ReLU, interference passes straight into the output. The best a linear model can then do is store the $$m$$ most important features on orthogonal directions and discard the rest, which is the PCA solution. The ReLU changes this. Suppose only feature $$j$$ is active. An inactive output $$i$$ then has pre-activation $$(w_i^\top w_j)\,x_j + b_i$$. When the overlap is negative and the bias is not positive, the pre-activation is negative, and the ReLU returns exactly the correct value, 0, at no cost. A small positive overlap can be cancelled by a negative bias. Only a positive term $$(w_i^\top w_j)\,x_j$$ larger than $$\vert b_i\vert $$ leaks into the output.

In the code, `W`, `b` and `importance` correspond to $$W$$, $$b$$ and $$I_i$$; `sample_features` draws $$x$$ at sparsity $$S$$, and `train_toy` trains one model per sparsity value in parallel. Cell 3 trains a linear model and a ReLU model at $$S = 0.9$$ and prints the norms $$\Vert w_i\Vert $$. It then activates feature 0 alone and splits each ReLU output into self term, interference and bias, using an `assert` to confirm that the decomposition is exact.

```python
n_features, m_hidden = 5, 2
importance = 0.9 ** torch.arange(n_features)  # feature 0 matters most

def sample_features(sparsity: torch.Tensor, batch: int) -> torch.Tensor:
    """x_i ~ U[0, 1] with probability 1 - S, else exactly 0. One row of sparsity per model."""
    x = torch.rand(len(sparsity), batch, n_features)
    return x * (torch.rand_like(x) >= sparsity[:, None, None])

def train_toy(sparsity: torch.Tensor, relu: bool = True, steps: int = 3_000, batch: int = 512):
    """Train one toy model per entry of `sparsity`, all in parallel. Returns W (K, m, n), b (K, n), loss (K,)."""
    W = nn.Parameter(nn.init.xavier_normal_(torch.empty(len(sparsity), m_hidden, n_features)))
    b = nn.Parameter(torch.zeros(len(sparsity), n_features))
    opt = torch.optim.Adam([W, b], lr=1e-2)

    def loss_fn(x: torch.Tensor) -> torch.Tensor:
        h = torch.einsum("kmn,kbn->kbm", W, x)  # compress:   h = W x
        out = torch.einsum("kmn,kbm->kbn", W, h) + b[:, None]  # decompress: W^T h + b
        x_hat = F.relu(out) if relu else out
        return (importance * (x - x_hat) ** 2).sum(-1).mean(-1)  # importance-weighted MSE, per model

    for _ in range(steps):
        loss = loss_fn(sample_features(sparsity, batch))
        opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad():
        return W.detach(), b.detach(), loss_fn(sample_features(sparsity, 20_000))

S = torch.tensor([0.9])
W_lin, _, _ = train_toy(S, relu=False)
W_relu, b_relu, _ = train_toy(S, relu=True)
print("S = 0.9, feature norms ||w_i||")
print("  linear model:", W_lin[0].norm(dim=0))
print("  ReLU model  :", W_relu[0].norm(dim=0))

W, b = W_relu[0], b_relu[0]
x = torch.zeros(n_features); x[0] = 1.0  # only feature 0 is on
gram = W.T @ W
self_term = gram.diagonal() * x  # ||w_i||^2 x_i
interference = gram @ x - self_term  # sum_{j != i} (w_i . w_j) x_j
pre_act = self_term + interference + b
assert torch.allclose(pre_act, W.T @ (W @ x) + b)  # the split is exact
print("\ninput: feature 0 = 1.0, all others off")
print(" i | self   | interference | bias   | pre-ReLU | output")
for i in range(n_features):
    print(f" {i} | {self_term[i]:+.3f} | {interference[i]:+.3f}       | {b[i]:+.3f} | {pre_act[i]:+.3f}   | {F.relu(pre_act[i]):.3f}")
np.savez(DATA_DIR / "toy_decomposition.npz", W=W.numpy(), b=b.numpy(), x=x.numpy(),
         self_term=self_term.numpy(), interference=interference.numpy(), pre_act=pre_act.numpy())
```
```text
S = 0.9, feature norms ||w_i||
  linear model: tensor([0.999, 0.998, 0.040, 0.039, 0.018])
  ReLU model  : tensor([1.104, 1.118, 1.089, 1.099, 1.076])

input: feature 0 = 1.0, all others off
 i | self   | interference | bias   | pre-ReLU | output
 0 | +1.219 | +0.000       | -0.207 | +1.013   | 1.013
 1 | +0.000 | -0.985       | -0.215 | -1.201   | 0.000
 2 | +0.000 | +0.353       | -0.200 | +0.153   | 0.153
 3 | +0.000 | -0.984       | -0.193 | -1.177   | 0.000
 4 | +0.000 | +0.377       | -0.199 | +0.178   | 0.178
```

The two models reach opposite solutions on identical data. The linear model keeps two features (norms 0.999 and 0.998) and suppresses the remaining three to 0.040, 0.039 and 0.018. The ReLU model keeps all five, with norms between 1.076 and 1.118.

In the table, feature 0 reconstructs itself as $$1.219 - 0.207 = 1.013$$, close to its true value of 1.0; the model has grown its norms slightly above 1 so that the self term compensates for the bias. Outputs 1 and 3 receive interference of $$-0.985$$ and $$-0.984$$, and the ReLU maps both to exactly 0.000. Outputs 2 and 4 receive $$+0.353$$ and $$+0.377$$. The bias cancels part of this, and 0.153 and 0.178 leak through. That leakage, confined to the two neighbours with *positive* overlap, is all the interference that survives when a single feature is active; the bias carries a separate cost, discussed in the next section. Two positive and two negative overlaps per feature is the pattern of a regular pentagon.

![Bar chart of the toy model's five outputs when only feature 0 is on: self term plus interference (+1.22, -0.99, +0.35, -0.98, +0.38), then the bias of about -0.2 shifts every bar down, then a ReLU line rising to zero erases both negative-interference outputs completely while the two positive-interference outputs leak 0.15 and 0.18]({{ '/assets/blog/superposition-sparse-autoencoders/relu-erasure.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 3. Each bar is one of the model's five outputs when only feature 0 is switched on, so the correct answer is a tall bar at position 0 and zero everywhere else. First, the bars show the feature itself plus the "crosstalk" from overlapping directions. Next, the bias lowers every bar slightly. Finally, the ReLU, drawn as a red line rising to zero, removes everything below zero. The two large negative bars vanish completely, while two small positive leaks of 0.15 and 0.18 remain.*

## How five features fit in two dimensions

In a regular pentagon, each vector has two neighbours 72° away and two non-neighbours 144° away:

$$\cos 72^\circ \approx +0.309, \qquad \cos 144^\circ \approx -0.809.$$

Judged by absolute overlap, as the Welch bound does, the pentagon looks poor. For 5 vectors in 2 dimensions the bound is $$\sqrt{3/8} \approx 0.612$$, and the pentagon's worst absolute overlap is 0.809. That gap does not mean a better arrangement exists. The Welch bound is a floor that five directions in a plane cannot reach: the smallest achievable worst-case overlap is cos 36° ≈ 0.809, and the pentagon attains it. (In the plane, among sets of more than two vectors, only three vectors at 120° meet the Welch bound exactly.) Under the absolute measure, then, five directions in two dimensions are unavoidably expensive, since some pair must overlap by at least 0.81. Claims that the pentagon "beats" the Welch bound are mistaken; the pentagon is simply judged by a different criterion.

That criterion comes from the ReLU, together with inputs that are non-negative and rarely active at the same time. Negative interference is clipped at no cost. Positive interference has to be cancelled by the bias, and the bias carries its own cost, because it also reduces output $$i$$ whenever that feature is genuinely active. The quantity that determines what a packing costs is therefore its worst *positive* overlap:

$$\text{cost} \;\approx\; \max_{i \neq j}\, \max\!\big(0,\; w_i^\top w_j\big).$$

On this measure the pentagon scores 0.309. The $$-0.809$$ pairs that dominate its absolute overlap are exactly the pairs the ReLU makes free. The ReLU converts a two-sided budget into a one-sided one, and five features fit where linear algebra alone would allow two.

![The regular pentagon judged two ways: the ReLU only charges the +0.31 overlap between neighbours (the -0.81 pairs are clipped for free), while the Welch bound charges absolute overlap, where the pentagon's 0.81 sits above the 0.612 floor for 5 vectors in 2D]({{ '/assets/blog/superposition-sparse-autoencoders/one-sided-interference.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 4. Both panels show the same five feature directions. The left panel scores them the way the toy model experiences them: neighbouring directions overlap a little (+0.31), which costs something, while directions pointing well apart overlap negatively (−0.81), which the ReLU removes for free. The right panel scores them by size of overlap alone, ignoring the sign. On that scale, 0.81 is the lowest worst-case value any five directions in a plane can reach, and the Welch bound of 0.612 cannot be met at all.*

## Sparsity decides how many features fit

Storing feature $$i$$ pays off whenever it is active, which happens with probability $$1 - S$$. The costly failure, two overlapping features active on the same input, requires both to be on, which happens with probability of roughly $$(1 - S)^2$$. The ratio of cost to benefit therefore scales roughly like $$1 - S$$. For dense features, superposition is a poor trade. For very sparse features, it is almost free.

Cell 4 sweeps seven sparsity values from 0 to 0.99. At each value it trains three independently initialized copies, keeps the one with the lowest loss, and rotates it (mirroring it if needed) with `canonical` so that feature 0 points upward; neither operation changes the angles between features, and they only align the panels. It then counts the features with $$\Vert w_i\Vert  > 0.5$$ and reports the largest positive and largest absolute overlap among them.

```python
sparsities = torch.tensor([0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99])
seeds = 3  # train a few copies per sparsity and keep the lowest-loss one
W_all, b_all, loss_all = train_toy(sparsities.repeat_interleave(seeds))
best = loss_all.view(len(sparsities), seeds).argmin(1) + torch.arange(len(sparsities)) * seeds
Ws, bs, losses = W_all[best], b_all[best], loss_all[best]

def canonical(W: torch.Tensor) -> torch.Tensor:
    """Rotate so feature 0 points up, reflect so feature 1 sits on the right (plots line up)."""
    angle = math.pi / 2 - torch.atan2(W[1, 0], W[0, 0])
    R = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    W = R @ W
    return W * torch.tensor([[-1.0], [1.0]]) if W[0, 1] < 0 else W

Ws = torch.stack([canonical(W) for W in Ws])
print(" S    | features | max +overlap | max |overlap| | loss")
for s, W, loss in zip(sparsities, Ws, losses):
    norms = W.norm(dim=0)
    kept = norms > 0.5
    dirs = W[:, kept] / norms[kept]
    cos = (dirs.T @ dirs)[~torch.eye(int(kept.sum()), dtype=torch.bool)]
    print(f" {s:.2f} | {int(kept.sum())}        | {cos.max().clamp(min=0):.3f}        | {cos.abs().max():.3f}         | {loss:.4f}")
print(f"Welch floor for 5 vectors in 2D: {math.sqrt(3 / 8):.3f}")
np.savez(DATA_DIR / "phase_transition.npz", sparsities=sparsities.numpy(), W=Ws.numpy(), b=bs.numpy(), importance=importance.numpy())

fig, axes = plt.subplots(1, len(sparsities), figsize=(15, 2.6))
colors = plt.cm.viridis(np.linspace(0, 0.85, n_features))
for ax, s, W in zip(axes, sparsities, Ws):
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.8", lw=0.8))
    for i in range(n_features):
        ax.annotate("", xy=W[:, i].tolist(), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=colors[i], lw=2))
    ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal", xticks=[], yticks=[], title=f"S = {s:.2f}")
fig.suptitle("Columns of W (one arrow per feature, darker = more important)")
plt.tight_layout(rect=(0, 0, 1, 0.92)); plt.show()
```
```text
 S    | features | max +overlap | max |overlap| | loss
 0.00 | 2        | 0.000        | 0.000         | 0.1825
 0.50 | 4        | 0.034        | 1.000         | 0.2016
 0.70 | 4        | 0.008        | 1.000         | 0.1104
 0.80 | 4        | 0.012        | 1.000         | 0.0602
 0.90 | 5        | 0.321        | 0.821         | 0.0221
 0.95 | 5        | 0.346        | 0.832         | 0.0072
 0.99 | 5        | 0.321        | 0.815         | 0.0007
Welch floor for 5 vectors in 2D: 0.612
```
![Output of cell 4]({{ '/assets/blog/superposition-sparse-autoencoders/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 5. Each circle shows the trained model at one sparsity value, with one arrow per feature; darker arrows belong to more important features, and an arrow shrunk to the centre is a feature the model chose not to store. Reading from left to right, features become rarer, and the model stores more of them: two at right angles, then two opposite-pointing pairs, then a five-pointed pentagon.*

The model passes through three regimes:

- At $$S = 0$$ it stores 2 features at right angles to each other, the PCA solution once again.
- From $$S = 0.5$$ to $$0.8$$ it stores 4, arranged as two *antipodal pairs*. The largest absolute overlap is exactly 1.000 while the largest positive overlap is at most 0.034. Each pair shares a line with its members pointing in opposite directions, so their overlap of $$-1$$ is removed entirely by the ReLU.
- From $$S \ge 0.9$$ it stores all 5 as a pentagon. The largest positive overlap lies between 0.321 and 0.346 (an ideal pentagon has 0.309), and the largest absolute overlap between 0.815 and 0.832 (ideal 0.809).

At the sampled sparsity values, the count moves from 2 to 4 to 5 and never stops at 3. Elhage et al. map these sharp boundaries across sparsity and importance and observe the same abrupt transitions in higher dimensions, where features organize into digons, triangles and tetrahedra. The shapes that appear depend on the importance weights: with $$I_i = 0.9^i$$, the sweep produces antipodal pairs and no intermediate triangle or square. The loss values are not comparable across rows, because each sparsity defines a different data distribution. The animation at the top of the post (Figure 1) presents this sweep as continuous motion.

## Reversing the compression with sparse autoencoders

The interpretability problem runs in the opposite direction. A researcher is given activations $$x \in \mathbb{R}^d$$ and suspects that they are sparse, non-negative combinations of more directions than there are dimensions:

$$x \;\approx\; \sum_{j=1}^{n} a_j\, f_j, \qquad n > d, \qquad \text{most } a_j = 0.$$

Recovering both the $$f_j$$ and the $$a_j$$ is a sparse dictionary learning problem, and the standard tool for it in interpretability is the sparse autoencoder ([Cunningham et al., 2023](https://arxiv.org/abs/2309.08600); [Bricken et al., 2023](https://transformer-circuits.pub/2023/monosemantic-features/index.html)):

$$z = \sigma\!\big(W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}}\big),$$

$$\hat{x} = W_{\text{dec}}\, z + b_{\text{dec}}.$$

Term by term:

- $$b_{\text{dec}}$$ centres the input.
- $$W_{\text{enc}} \in \mathbb{R}^{M \times d}$$ and $$b_{\text{enc}}$$ score each candidate feature, with $$b_{\text{enc}}$$ acting as a threshold.
- $$\sigma$$ enforces sparsity, either as a ReLU combined with a penalty or as a TopK rule.
- $$z \in \mathbb{R}^M$$ is the sparse code, whose entries are called *latents*.
- Column $$i$$ of the dictionary $$W_{\text{dec}} \in \mathbb{R}^{d \times M}$$ is the direction that latent $$i$$ writes back, that is, the SAE's estimate of some $$f_j$$.

The width $$M$$ is much larger than $$d$$ and reaches millions in production systems. The relationship to the toy model is direct: the toy model compressed $$n$$ sparse features into $$m$$ dimensions, and the SAE expands $$d$$ dense dimensions back into $$M \ge n$$ sparse ones. Without a sparsity constraint, the wide layer could settle on any rotated mixture of the features. Sparsity is what separates its slots into individual features.

![The toy model compresses n = 5 sparse features into m = 2 dimensions; a sparse autoencoder takes d = 32 dimensional activations, subtracts b_dec, encodes them into an M = 64 wide sparse code with about 4 nonzero latents, and decodes back to a reconstruction]({{ '/assets/blog/superposition-sparse-autoencoders/compress-decompress.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 6. The top row is the toy model: five sparse features are squeezed into two numbers and then unpacked again. The bottom row is a sparse autoencoder doing the reverse job: it takes a dense 32-number activation, spreads it out into 64 slots of which only about four are active at a time, and rebuilds the original activation from those few. The orange borders mark the sparse representations.*

On a real model the true $$f_j$$ are unknown, so recovery cannot be checked directly; practitioners instead measure reconstruction quality, sparsity and how interpretable the latents appear. Testing recovery itself requires planting the answer. In cell 5, `F_true` holds 64 unit feature directions in 32 dimensions. `sample_world` switches each feature on with probability $$3/64$$ at a magnitude drawn uniformly from $$[0.5, 1.5]$$, then adds noise ($$\sigma = 0.01$$). `recovery` computes a common score, the mean max cosine similarity (MMCS):

$$\text{MMCS} = \frac{1}{n}\sum_{j=1}^{n}\; \max_{i}\; \frac{f_j^\top W_{\text{dec}}[:, i]}{\Vert W_{\text{dec}}[:, i]\Vert }.$$

```python
n_true, d_act = 64, 32  # 2x more features than dimensions
p_active = 3 / n_true  # about 3 features on per sample
F_true = F.normalize(torch.randn(d_act, n_true), dim=0)  # ground-truth directions, one per column

def sample_world(batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Activations x = F_true a + noise, where a is sparse, non-negative and known."""
    on = torch.rand(batch, n_true) < p_active
    a = on * (0.5 + torch.rand(batch, n_true))  # magnitude U[0.5, 1.5] when a feature is on
    return a @ F_true.T + 0.01 * torch.randn(batch, d_act), a

def recovery(W_dec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For each true feature, the cosine with its best-matching decoder column and that column's index."""
    return (F_true.T @ F.normalize(W_dec, dim=0)).max(dim=1)

x_train, a_train = sample_world(50_000)
x_test, a_test = sample_world(10_000)
overlap = (F_true.T @ F_true)[~torch.eye(n_true, dtype=torch.bool)].abs()
print(f"train / test activations : {tuple(x_train.shape)} / {tuple(x_test.shape)}")
print(f"true features on / sample: {(a_train > 0).sum(1).float().mean():.2f} on average, max {(a_train > 0).sum(1).max()}")
print(f"overlap of true features : mean |cos| {overlap.mean():.3f}, max |cos| {overlap.max():.3f}")
print(f"Welch floor (64 in 32)   : {math.sqrt((n_true - d_act) / (d_act * (n_true - 1))):.3f}")
```
```text
train / test activations : (50000, 32) / (10000, 32)
true features on / sample: 2.99 on average, max 12
overlap of true features : mean |cos| 0.141, max |cos| 0.631
Welch floor (64 in 32)   : 0.126
```

A typical input contains 2.99 active features, with a tail reaching 12, and the planted features are themselves in superposition: their mean absolute overlap is 0.141 and their worst pair overlaps by 0.631, five times the Welch bound of 0.126 for this size.

## Why an L1 penalty under-reports every feature

The classic SAE objective adds an L1 penalty on the latents:

$$\mathcal{L}_{\text{L1}} = \Vert x - \hat{x}\Vert _2^2 + \lambda\,\Vert z\Vert _1 .$$

Without a constraint, this objective can be satisfied trivially. Scaling decoder column $$i$$ up by a factor of 10 and $$z_i$$ down by the same factor leaves the reconstruction unchanged and cuts the penalty tenfold. The decoder columns are therefore renormalized to unit length after every optimization step.

Even with that constraint, L1 is biased, and a one-dimensional case shows why. Consider a single active feature of magnitude $$a$$ along a unit direction $$f$$, and assume the decoder has learned that direction exactly. For a latent value $$z \ge 0$$, the loss is

$$\ell(z) = \Vert a f - z f\Vert ^2 + \lambda z = (a - z)^2 + \lambda z.$$

Setting the derivative $$-2(a - z) + \lambda$$ to zero and clipping at zero gives

$$z^\star = \max\!\left(0,\; a - \tfrac{\lambda}{2}\right).$$

This is soft-thresholding, and it has two effects. Features weaker than $$\lambda/2$$ are switched off, which is the intended sparsity. Every feature that survives is reported $$\lambda/2$$ *too small*, which is an unintended side effect. The penalty cannot distinguish a latent being active from a latent being large, so it penalizes both, and because the resulting shrinkage is a systematic bias rather than noise, additional data does not remove it.

TopK ([Gao et al., 2024](https://arxiv.org/abs/2406.04093)) separates the two questions. It keeps the $$k$$ largest pre-activations, sets the rest to zero, and trains on reconstruction alone:

$$z = \mathrm{ReLU}\big(\mathrm{TopK}_k(W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}})\big),$$

$$\mathcal{L}_{\text{TopK}} = \Vert x - \hat{x}\Vert _2^2 .$$

At most $$k$$ latents can be active (the number of active latents is written $$L_0$$ below), and no term pulls the surviving values toward zero. The price is a hard cap: an input that contains more than $$k$$ real features must drop some of them.

In addition to MMCS, `evaluate` measures $$L_0$$, reconstruction MSE, *missed* features (active features whose latent stayed at zero), *dead* latents (latents that never fire on any of the 10,000 test inputs) and magnitude bias. For the bias, it considers only features with a clear decoder match (cosine above 0.9), and only inputs on which such a feature is active and its matched latent fired, and fits recovered $$\approx$$ slope $$\times$$ true $$+\,b$$. Soft-thresholding predicts a slope of 1 and $$b = -\lambda/2$$; an unbiased SAE gives $$b = 0$$.

Cell 6 contains the implementation. `SparseAutoencoder` uses a ReLU (the L1 SAE) when `k=None` and TopK otherwise, and initializes the encoder as the transpose of the decoder. `train_sae` trains with Adam and renormalizes the decoder columns after each step; since $$z \ge 0$$, the L1 term reduces to `z.sum()`. `run` caches results for reuse in cell 8. The SAEs use $$M = 64$$ latents, one per true feature, so that each feature can have a latent of its own. Before any training, the cell checks how many latents each SAE activates.

```python
class SparseAutoencoder(nn.Module):
    """z = act(W_enc (x - b_dec) + b_enc),  x_hat = W_dec z + b_dec.  act = ReLU (L1 SAE) or TopK."""

    def __init__(self, d: int, M: int, k: int | None = None):
        super().__init__()
        self.k = k
        W = F.normalize(torch.randn(d, M), dim=0)
        self.W_dec, self.W_enc = nn.Parameter(W.clone()), nn.Parameter(W.T.clone())  # tied init
        self.b_enc, self.b_dec = nn.Parameter(torch.zeros(M)), nn.Parameter(torch.zeros(d))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = (x - self.b_dec) @ self.W_enc.T + self.b_enc
        if self.k is None:
            return F.relu(pre)
        vals, idx = pre.topk(self.k, dim=-1)  # keep the k largest, zero the rest
        return torch.zeros_like(pre).scatter(-1, idx, F.relu(vals))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return z, z @ self.W_dec.T + self.b_dec

def train_sae(k: int | None = None, l1: float = 0.0, M: int = 64, steps: int = 3_000, batch: int = 512) -> SparseAutoencoder:
    """M = 64 gives one latent per true feature; wider SAEs start splitting features across latents."""
    torch.manual_seed(SEED)
    sae = SparseAutoencoder(d_act, M, k)
    sae.b_dec.data = x_train.mean(0)  # start the decoder bias at the data mean
    opt = torch.optim.Adam(sae.parameters(), lr=1e-2)
    for _ in range(steps):
        x = x_train[torch.randint(len(x_train), (batch,))]
        z, x_hat = sae(x)
        loss = ((x - x_hat) ** 2).sum(-1).mean() + l1 * z.sum(-1).mean()  # z >= 0, so ||z||_1 = sum(z)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            sae.W_dec /= sae.W_dec.norm(dim=0, keepdim=True)  # unit columns: L1 can't cheat by rescaling
    return sae

@torch.no_grad()
def evaluate(sae: SparseAutoencoder) -> dict:
    z, x_hat = sae(x_test)
    best_cos, match = recovery(sae.W_dec)
    good = best_cos > 0.9  # true features with a clear decoder match
    a_good, z_good = a_test[:, good], z[:, match[good]]
    on = a_good > 0
    fired = on & (z_good > 0)  # feature present AND its latent fired: compare magnitudes here
    true_mag, rec_mag = a_good[fired], z_good[fired]
    slope, intercept = np.polyfit(true_mag.numpy(), rec_mag.numpy(), 1)  # soft threshold predicts 1, -lambda/2
    return dict(mmcs=best_cos.mean().item(), recovered=int(good.sum()), L0=(z > 0).float().sum(-1).mean().item(),
                mse=((x_test - x_hat) ** 2).sum(-1).mean().item(), bias=(rec_mag - true_mag).mean().item(),
                slope=float(slope), intercept=float(intercept), missed=1 - fired.sum().item() / on.sum().item(),
                dead=int(((z > 0).sum(0) == 0).sum()), true_mag=true_mag, rec_mag=rec_mag)

runs: dict[tuple, dict] = {}  # (k, lambda) -> metrics, reused by the sweep in the next cell

def run(k: int | None = None, l1: float = 0.0) -> dict:
    if (k, l1) not in runs:
        runs[(k, l1)] = evaluate(train_sae(k=k, l1=l1))
    return runs[(k, l1)]

untrained = {"L1 (ReLU)": SparseAutoencoder(d_act, 64), "TopK, k=4": SparseAutoencoder(d_act, 64, k=4)}
with torch.no_grad():
    for name, sae in untrained.items():
        active = (sae(x_test[:1_000])[0] > 0).sum(-1).float()
        print(f"{name:10} before training: {active.mean():4.1f} active latents per input (max {int(active.max())})")
print(f"parameters per SAE: {sum(p.numel() for p in untrained['L1 (ReLU)'].parameters()):,}")
```
```text
L1 (ReLU)  before training: 31.6 active latents per input (max 45)
TopK, k=4  before training:  4.0 active latents per input (max 4)
parameters per SAE: 4,192
```

Before training, the ReLU encoder activates 31.6 of its 64 latents on average (up to 45). All of the sparsity an L1 SAE eventually achieves must therefore be learned, with $$\lambda$$ steadily pushing pre-activations below zero. TopK activates 4.0 latents on average, and never more than 4, from the first step. Each SAE has 4,192 parameters.

Cell 7 trains one SAE of each kind at matched sparsity. The value $$\lambda = 0.6$$ was chosen because it makes the L1 SAE use about as many latents as TopK with $$k = 4$$; for that value, the derivation predicts an intercept of $$-0.30$$. The scatter plot compares recovered and true magnitudes, with the reference lines $$y = x$$ and $$y = x - \lambda/2$$.

```python
LAMBDA, K = 0.6, 4  # lambda chosen so both SAEs use about 4 latents per input
results = {"L1": run(l1=LAMBDA), "TopK": run(k=K)}
print(f"{'':30}| L1 (lambda={LAMBDA}) | TopK (k={K})")
for key, label in [("mmcs", "mean max cosine sim"), ("recovered", "features with cos > 0.9 / 64"), ("L0", "avg active latents (L0)"),
                   ("mse", "reconstruction MSE"), ("bias", "magnitude bias (rec - true)"), ("slope", "fitted slope (ideal 1)"),
                   ("intercept", "fitted intercept b (ideal 0)"), ("missed", "active features not fired"), ("dead", "dead latents / 64")]:
    l1_val, tk_val = results["L1"][key], results["TopK"][key]
    fmt = "{:>16}" if isinstance(l1_val, int) else "{:>16.4f}"
    print(f"{label:30}|" + fmt.format(l1_val) + " | " + fmt.format(tk_val))
print(f"soft-threshold prediction for L1: slope 1, b = -lambda/2 = {-LAMBDA / 2:+.4f}")

plt.figure(figsize=(5.5, 5))
for name, color in [("L1", "tab:red"), ("TopK", "tab:blue")]:
    r = results[name]
    plt.scatter(r["true_mag"][:2000], r["rec_mag"][:2000], s=4, alpha=0.4, color=color, label=name)
grid = np.array([0.5, 1.5])
plt.plot(grid, grid, "k-", lw=1, label="perfect (y = x)")
plt.plot(grid, grid - LAMBDA / 2, "k--", lw=1, label=r"soft threshold (y = x - $\lambda$/2)")
plt.xlabel("true feature magnitude"); plt.ylabel("recovered latent magnitude")
plt.title("L1 shrinks every magnitude; TopK does not"); plt.legend(fontsize=8)
plt.tight_layout(); plt.show()
np.savez(DATA_DIR / "shrinkage.npz", lam=LAMBDA, k=K, **{f"{n}_{q}": results[n][q].numpy() for n in results for q in ("true_mag", "rec_mag")})
```
```text
                              | L1 (lambda=0.6) | TopK (k=4)
mean max cosine sim           |          0.9743 |           0.9754
features with cos > 0.9 / 64  |              64 |               58
avg active latents (L0)       |          3.9590 |           3.8184
reconstruction MSE            |          0.6401 |           0.4219
magnitude bias (rec - true)   |         -0.4471 |          -0.1181
fitted slope (ideal 1)        |          0.8336 |           0.8887
fitted intercept b (ideal 0)  |         -0.2758 |          -0.0026
active features not fired     |          0.0904 |           0.1527
dead latents / 64             |               0 |                3
soft-threshold prediction for L1: slope 1, b = -lambda/2 = -0.3000
```
![Output of cell 7]({{ '/assets/blog/superposition-sparse-autoencoders/cell-07-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 7. Each dot compares how strong a feature really was (horizontal axis) with how strong the SAE reported it to be (vertical axis). Dots on the solid diagonal would mean perfectly accurate reporting. The blue TopK dots cluster around that diagonal, while the red L1 dots sit consistently lower, close to the dashed line that the soft-threshold calculation predicts (and somewhat below it for the largest features).*

Both SAEs reach the target sparsity ($$L_0$$ of 3.96 and 3.82), and both recover the directions: MMCS is 0.9743 against 0.9754, and the L1 SAE in fact recovers all 64 features above cosine 0.9 compared with 58 for TopK. The difference lies in magnitude. The L1 SAE's fitted intercept is $$-0.2758$$ against the predicted $$-0.3000$$, so a one-dimensional derivation for a single idealized feature comes within 0.03 of a trained SAE on overlapping data. The TopK intercept is $$-0.0026$$.

TopK has limitations of its own. Both fitted slopes fall below 1 (0.834 and 0.889). This shared under-reading most likely reflects the overlap among the planted features, which reaches 0.63 and is more than a single linear encoder can fully cancel. The hard cap is also visible: TopK misses 15.3% of active features against 9.0% for L1, and 3 of its latents never fire. L1 also reconstructs markedly worse, as its shrinkage would lead one to expect: its MSE is 0.640 against 0.422 for TopK, 34% lower for TopK at about the same sparsity.

![Scatter of recovered vs true feature magnitude: as the L1 penalty λ steps from 0.15 to 1.2, the red L1 point cloud slides further below the diagonal, though more slowly than the dashed soft-threshold line y = x - λ/2 moves, while the blue TopK (k = 4) cloud stays near the diagonal with fitted intercept -0.003]({{ '/assets/blog/superposition-sparse-autoencoders/shrinkage-scatter.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 8. The same comparison as Figure 7, animated. As the strength of the L1 penalty (λ) increases from 0.15 to 1.2, the red L1 dots slide further below the diagonal. The dashed line is the idealized prediction, a downward shift of λ/2. The measured shift grows more slowly than that, from about 0.19 to 0.29, for reasons discussed in the next section. The blue TopK dots, which have no such penalty, stay near the diagonal throughout. The numbers on the right show the measured shift next to the predicted one. Only the four marked λ values were trained; the motion between them is interpolated.*

## Comparing the two across every sparsity level

Because a single comparison can favour either SAE depending on the setting chosen, SAE papers compare complete curves of reconstruction error against $$L_0$$, where lower and further left is better. Cell 8 follows the same practice, sweeping $$\lambda \in \{0.15, 0.3, 0.6, 1.2\}$$ and $$k \in \{2, 4, 8, 16\}$$ and reusing the two runs from cell 7.

```python
sweep = [("L1", lam, run(l1=lam)) for lam in (0.15, 0.3, 0.6, 1.2)]
sweep += [("TopK", k, run(k=k)) for k in (2, 4, 8, 16)]
print("family | setting | L0     | MSE    | MMCS  | intercept b | dead")
for family, setting, r in sweep:
    print(f"{family:6} | {setting:<7} | {r['L0']:5.2f}  | {r['mse']:.4f} | {r['mmcs']:.3f} | {r['intercept']:+.3f}      | {r['dead']}")

plt.figure(figsize=(6, 4))
for family, color in [("L1", "tab:red"), ("TopK", "tab:blue")]:
    pts = sorted((r["L0"], r["mse"]) for f, _, r in sweep if f == family)
    plt.plot(*zip(*pts), "o-", color=color, label=f"{family} SAE")
plt.yscale("log"); plt.xlabel("average active latents per input (L0)"); plt.ylabel("reconstruction MSE (log)")
plt.title("Sparsity vs reconstruction: lower-left is better"); plt.legend()
plt.tight_layout(); plt.show()
np.savez(DATA_DIR / "frontier.npz", **{f"{f}_{s}_{q}": np.asarray(r[q] if q in ("L0", "mse", "intercept") else r[q].numpy())
                                       for f, s, r in sweep for q in ("L0", "mse", "intercept", "true_mag", "rec_mag")})
```
```text
family | setting | L0     | MSE    | MMCS  | intercept b | dead
L1     | 0.15    |  8.48  | 0.2460 | 0.984 | -0.186      | 0
L1     | 0.3     |  5.60  | 0.3534 | 0.990 | -0.244      | 0
L1     | 0.6     |  3.96  | 0.6401 | 0.974 | -0.276      | 0
L1     | 1.2     |  2.53  | 1.4361 | 0.937 | -0.292      | 0
TopK   | 2       |  2.00  | 0.9465 | 0.953 | +0.112      | 6
TopK   | 4       |  3.82  | 0.4219 | 0.975 | -0.003      | 3
TopK   | 8       |  7.53  | 0.2460 | 0.975 | -0.082      | 2
TopK   | 16      | 16.00  | 0.0954 | 0.660 | +0.066      | 4
```
![Output of cell 8]({{ '/assets/blog/superposition-sparse-autoencoders/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 9. Each point is one trained SAE. The horizontal axis shows how many latents it uses per input (fewer means sparser), and the vertical axis shows how much reconstruction error remains (lower is better). Wherever both curves have points, the blue TopK curve sits on or below the red L1 curve, which means TopK reconstructs at least as well for the same level of sparsity.*

TopK lies on or below L1 wherever the two curves overlap, and the gap in absolute terms is widest where the code is sparsest. Near 2 active latents, TopK with $$k = 2$$ reaches an MSE of 0.947 using 2.00 latents, whereas L1 with $$\lambda = 1.2$$ needs 2.53 latents and still finishes at 1.436. Near 4 latents the figures are 0.422 and 0.640. Near 8 the two curves meet at 0.246, with TopK using 7.53 latents and L1 using 8.48.

Strong sparsity requires a large $$\lambda$$, and a large $$\lambda$$ produces stronger shrinkage. The fitted intercepts grow with $$\lambda$$ ($$-0.186$$, $$-0.244$$, $$-0.276$$, $$-0.292$$), but much more slowly than $$\lambda/2$$. At $$\lambda = 0.15$$ the measured shift is already larger than the predicted $$-0.075$$, and at $$\lambda = 1.2$$ it stops well short of $$-0.6$$; the one-dimensional derivation fits best near $$\lambda = 0.6$$. Part of the shortfall at large $$\lambda$$ comes from the metric itself. It counts only latents that fired, and at that penalty the smallest features are precisely the ones being silenced, so they drop out of the fit. The TopK intercepts remain between $$-0.082$$ and $$+0.112$$.

Two further rows merit attention. TopK at $$k = 16$$ achieves the lowest MSE in the table (0.095), yet its MMCS falls to 0.660, most likely because forcing 16 active latents onto inputs that contain about 3 features spreads each feature across several latents. A favourable frontier, in other words, says little about whether the latents correspond to meaningful features. The dead-latent column is the second: every L1 SAE kept all 64 latents alive, while the TopK SAEs lost between 2 and 6.

TopK is not the only remedy for shrinkage. JumpReLU SAEs ([Rajamanoharan et al., 2024](https://arxiv.org/abs/2407.14435)) give each latent a learned threshold $$\theta$$:

$$\mathrm{JumpReLU}_\theta(u) = u \cdot H(u - \theta).$$

Here $$H$$ is the Heaviside step function. A latent outputs zero below $$\theta$$ and passes through unshrunk above it, and the number of active latents can vary from one input to the next. The $$L_0$$ penalty is a sum of step functions whose gradient is zero almost everywhere, so $$\theta$$ is trained with a straight-through estimator. Gated SAEs ([Rajamanoharan et al., 2024](https://arxiv.org/abs/2404.16014)) take a related approach, with one pathway deciding *whether* a latent fires and another deciding *how strongly*.

## Where sparse autoencoders still fall short

The synthetic setting used here is favourable to SAEs: its features are independent and equally frequent, and the dictionary has exactly one slot per feature. Real activations introduce at least three problems that this setting conceals.

*Dead latents.* A latent that never fires receives no gradient and therefore remains inactive. The TopK SAEs above lost between 2 and 6 in this way. With large dictionaries and no countermeasures, dead latents can account for a large share of the dictionary; Gao et al. report up to 90% in their ablations. [Gao et al. (2024)](https://arxiv.org/abs/2406.04093) address this with an auxiliary loss, AuxK, which reconstructs the error $$x - \hat{x}$$ using the top $$k_{\text{aux}}$$ dead latents. This gives the dead latents a gradient directed at whatever the active latents fail to explain.

*Feature splitting.* As $$M$$ grows, a single latent tends to divide into several, each covering a narrower part of the original concept ([Bricken et al., 2023](https://transformer-circuits.pub/2023/monosemantic-features/index.html)). The feature set extracted from a model therefore depends on $$M$$. A simple version of this appeared during development of this post: with $$M = 128$$ latents for 64 features, some features acquired duplicate latents that divided the feature's magnitude between them, which is why the final cells use $$M = 64$$.

*Feature absorption.* Hierarchical features create an incentive for the sparsity penalty to cut corners. Consider one latent that tracks "starts with S" and another that tracks the token "short". On "short", activating one latent is cheaper than activating two, so the more specific latent absorbs the general latent's direction, and the general latent stops firing on exactly that token ([Chanin et al., 2024](https://arxiv.org/abs/2409.14507)). The general latent still appears interpretable but fails as a reliable classifier. The independent features used here cannot produce absorption, which reflects a limitation of the toy setup rather than any evidence about how common the problem is.

## From a toy model to production systems

A trained SAE provides labelled handles on the residual stream. A latent can be monitored for auditing, or used to *steer* the model by clamping it during the forward pass: the activation is encoded, $$z_i$$ is overwritten, and the result is decoded and passed on. Clamping Anthropic's Golden Gate Bridge feature to a high value caused Claude 3 Sonnet to redirect conversations toward the bridge and even describe itself as the bridge ([Templeton et al., 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)), without any retraining.

This result should be interpreted with care. Clamping strongly enough to change behaviour often reduces fluency or introduces off-target effects, and replacing activations with an SAE's reconstruction changes the model's behaviour on its own, because the reconstruction is imperfect. Proposed applications such as suppressing hallucinations or sycophancy rest on considerably weaker evidence than the bridge demonstration. At present, steering with SAE latents is better regarded as an experimental instrument than as a substitute for fine-tuning.

Production SAEs also pose a substantial engineering problem. A rough estimate for a hypothetical model, not drawn from any specific paper, illustrates the scale: with $$d = 4{,}096$$ and $$M = 16$$ million latents, $$W_{\text{dec}}$$ has about 69 billion entries, or 275 GB in fp32, and $$W_{\text{enc}}$$ has as many again. A batch of 4,096 tokens produces a $$B \times M$$ pre-activation matrix of a further 275 GB. Figures of this size shape the design of such a system, which typically includes:

- sharding both matrices across devices along the latent dimension;
- a TopK step designed so that no single device ever holds the full $$B \times M$$ matrix, for example a fused kernel that keeps a running top-$$k$$;
- a sparse decoder that uses only the $$k$$ selected columns, requiring $$B \cdot k \cdot d$$ work instead of $$B \cdot M \cdot d$$;
- tracking dead latents and reviving them with AuxK.

[Gao et al. (2024)](https://arxiv.org/abs/2406.04093) describe engineering of this kind, including kernels that exploit the sparsity of the latents, for their 16M-latent SAE on GPT-4 activations. A fixed $$k$$ also helps here, because it makes the cost per token predictable.

![A production TopK SAE pipeline: cached d = 4,096 residual activations feed a sharded encoder (about 69B parameters at M = 16M), a fused TopK kernel that never stores the ~275 GB B x M matrix, a sparse gather from the decoder shards, and a loss that adds AuxK on the top dead latents]({{ '/assets/blog/superposition-sparse-autoencoders/production-sae-pipeline.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 10. An illustrative design, not a description of any one published system, for training a sparse autoencoder at production scale, using the hypothetical sizes from the estimate above. Activations are first recorded from the model and stored on disk. During training, the encoder is split across many GPUs, a specialised kernel picks the few active latents per token without ever building the full table of scores, and only the chosen decoder columns are used to rebuild the input. A side loop finds latents that have stopped firing and gives them a training signal so that they are not wasted.*

## What recent work says about SAEs

SAEs have turned polysemantic activations into millions of largely interpretable features, in Claude 3 Sonnet (up to 34M latents), in GPT-4, and in the openly released [Gemma Scope](https://arxiv.org/abs/2408.05147) suite of JumpReLU SAEs trained across the layers of Gemma 2 models. Whether those features are *useful* for downstream tasks remains an open question.

The downstream evidence so far is mixed at best. Google DeepMind's interpretability team found that probes built on SAE latents performed worse than dense linear probes at detecting harmful intent out of distribution, and deprioritised SAE research as a result ([Smith et al., 2025](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks)). [Kantamneni et al. (2025)](https://arxiv.org/abs/2502.16681) reached similar conclusions across a broad set of probing tasks, and [SAEBench](https://arxiv.org/abs/2503.09532) found that reconstruction-versus-sparsity metrics are a weak predictor of practical performance, the same pattern as the $$k = 16$$ row of cell 8, at scale. Recovery also appears harder than reconstruction. A 2026 synthetic ground-truth study of the same kind as cell 5 found SAEs recovering only 9% of the true features while explaining 71% of the variance ([Korznikov et al., 2026](https://arxiv.org/abs/2602.14111)), and [Michaud et al. (2025)](https://arxiv.org/abs/2509.02565) argue that multi-dimensional feature manifolds can each absorb many latents.

[Peng et al. (2025)](https://arxiv.org/abs/2506.23845) propose a narrower role for SAEs: they are weak tools for acting on concepts that are already known and strong tools for discovering concepts that nobody thought to look for. Research has meanwhile moved toward transcoders ([Dunefsky et al., 2024](https://arxiv.org/abs/2406.11944)), attribution graphs built from them ([Ameisen et al., 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)), and improved SAE variants such as [BatchTopK](https://arxiv.org/abs/2412.06410) and [Matryoshka SAEs](https://arxiv.org/abs/2503.17547).

The underlying geometry is unaffected by these developments. Sparsity is what makes superposition possible, because only rarely active features can share directions cheaply and the ReLU lets them overlap negatively at no cost. Sparsity is also what makes superposition reversible. The way it is imposed determines what can be trusted afterwards: an L1 penalty shrinks every reported magnitude, by $$\lambda/2$$ in the idealized case (measured here as $$-0.276$$ against a predicted $$-0.30$$ at $$\lambda = 0.6$$), and a rule that decides *which* latents fire without penalizing *how strongly* they fire removes that bias.

## Further reading

**Superposition**
- [Elhage et al., 2022, "Toy Models of Superposition"](https://transformer-circuits.pub/2022/toy_model/index.html): the toy model from cells 3 and 4, with the full phase diagrams and the geometry in higher dimensions.

**Sparse autoencoders**
- [Bricken et al., 2023, "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning"](https://transformer-circuits.pub/2023/monosemantic-features/index.html): SAEs on a one-layer transformer, including feature splitting.
- [Cunningham et al., 2023, "Sparse Autoencoders Find Highly Interpretable Features in Language Models"](https://arxiv.org/abs/2309.08600): the parallel early case for SAEs.
- [Templeton et al., 2024, "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet"](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html): up to 34M features on a production model, and the Golden Gate Bridge steering demonstration.
- [Gao et al., 2024, "Scaling and evaluating sparse autoencoders"](https://arxiv.org/abs/2406.04093): TopK, AuxK and the 16M-latent SAE on GPT-4.

**Variants**
- [Rajamanoharan et al., 2024, "Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders"](https://arxiv.org/abs/2407.14435)
- [Rajamanoharan et al., 2024, "Improving Dictionary Learning with Gated Sparse Autoencoders"](https://arxiv.org/abs/2404.16014)
- [Bussmann et al., 2024, "BatchTopK Sparse Autoencoders"](https://arxiv.org/abs/2412.06410) and [Bussmann et al., 2025, "Learning Multi-Level Features with Matryoshka Sparse Autoencoders"](https://arxiv.org/abs/2503.17547)

**Failure modes and critiques**
- [Chanin et al., 2024, "A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders"](https://arxiv.org/abs/2409.14507)
- [Smith et al., 2025, "Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research"](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks)
- [Korznikov et al., 2026, "Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?"](https://arxiv.org/abs/2602.14111): the synthetic ground-truth test of cell 5 at a larger scale, with sobering results.

**Background mathematics**
- [Welch, 1974, "Lower bounds on the maximum cross correlation of signals"](https://doi.org/10.1109/TIT.1974.1055219) and [Dasgupta & Gupta, 2003, "An elementary proof of a theorem of Johnson and Lindenstrauss"](https://doi.org/10.1002/rsa.10073)
