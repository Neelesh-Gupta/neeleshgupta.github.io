---
layout: post
title: "Why Averaging Two Neural Networks Fails, and How Git Re-Basin and REPAIR Fix It"
date: 2026-12-06 09:00:00+0530
description: Why averaging the weights of two independently trained networks fails, how permutation symmetry and variance collapse explain it, and how Git Re-Basin weight matching and REPAIR close the gap, with runnable PyTorch code.
tags: model-merging permutation-symmetry mode-connectivity git-rebasin repair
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
  @media (max-width: 575px) {
    .post-content mjx-container[display] { font-size: 90% !important; }
  }
</style>

Weight averaging has become one of the cheapest tools in modern deep learning. Fine-tuned checkpoints of the same language model are routinely merged by averaging their parameters, with no further training, and the merged model often keeps what each parent learned. Apply the same operation to two networks trained independently from scratch, however, and the result is usually far worse than either of them.

This article examines why. It does so with a small, fully reproducible experiment in which two identical multilayer perceptrons, trained on MNIST from different random seeds, are averaged, diagnosed and then repaired. Along the way it introduces the loss barrier, the permutation symmetry of hidden units, weight matching from Git Re-Basin, and the variance correction known as REPAIR. Each idea is developed from intuition to geometry, then to the mathematics, and finally to the code that tests it.

*Prerequisites: PyTorch, MLPs and ReLU, cross-entropy, variance and correlation, and matrix products. The code was tested with Python 3.11.9, torch 2.13.0, torchvision 0.28.0 and scipy 1.16.2. All eight cells run on a laptop CPU in under four minutes, and the only download is MNIST.*

## Two good networks, one bad average

The experiment starts with two copies of the same MLP with five hidden layers, trained on MNIST in exactly the same way except for the random seed, which sets both the initial weights and the order of the mini-batches. Both reach about 97% test accuracy. A third network, built by averaging their weights, scores 67.9%.

On its face, that result is unremarkable. A neural network is a composition of matrix multiplications and nonlinearities, and nothing guarantees that the average of two solutions to a nonconvex problem is itself a solution. The interesting question is why the same operation works so well for fine-tuned checkpoints and fails here.

The argument developed below is that the two MNIST networks are largely the same solution, wired differently. Hidden neurons carry no fixed identity. Reordering the neurons of a layer, and rewiring the next layer to match, leaves the function unchanged, and independent training runs end up storing their neurons in different orders. Averaging them therefore combines unrelated neurons. The sections that follow measure the damage, prove the symmetry behind it, remove it by matching neurons (Git Re-Basin), correct a second effect called variance collapse (REPAIR), and finally show that runs sharing a starting point never needed either correction.

## Measuring the damage: the loss barrier

A useful picture is the loss as a surface over weight space, with each trained network resting at the bottom of a valley. Averaging two networks with mixing weight $$\alpha$$ means moving along the straight line

$$\theta(\alpha) = (1-\alpha)\,\theta_A + \alpha\,\theta_B,\qquad \alpha\in[0,1],$$

from A ($$\alpha=0$$) to B ($$\alpha=1$$), where $$\alpha=0.5$$ is the plain average. If both endpoints lie in the same valley, the path stays low. If they lie in different valleys, it must cross whatever ridge separates them, and the *loss barrier* ([Frankle et al., 2020](https://arxiv.org/abs/1912.05671)) measures the height of that crossing:

$$\begin{aligned} \mathcal{B}(\theta_A,\theta_B)=\max_{\alpha\in[0,1]}\Big[\,& \underbrace{\mathcal{L}\big(\theta(\alpha)\big)}_{\text{loss on the path}} \\ & -\underbrace{\big((1-\alpha)\,\mathcal{L}(\theta_A)+\alpha\,\mathcal{L}(\theta_B)\big)}_{\text{chord between the endpoint losses}}\Big]. \end{aligned}$$

Here $$\mathcal{L}$$ is the test cross-entropy. The second term is the chord joining the two endpoint losses, so $$\mathcal{B}$$ is the largest vertical gap between the loss curve and that chord. Because the gap is zero at both ends, $$\mathcal{B}\ge 0$$ always holds, and networks with $$\mathcal{B}\approx 0$$ are called *linearly mode connected*. Frankle et al. define the barrier with test error rather than loss; this article reports both, evaluated at 21 values of $$\alpha$$ (`barrier()` in cell 3).

Independently trained networks are usually joined by *curved* low-loss paths ([Garipov et al., 2018](https://arxiv.org/abs/1802.10026); [Draxler et al., 2018](https://arxiv.org/abs/1803.00885)). Weight averaging only ever follows the straight line, however, so the straight line is the path that matters here.

![Illustrative loss landscape with two mirror-image valleys: the straight line from network A to network B climbs over the ridge (barrier 2.03), but after permuting B into A's valley the line stays low (barrier 0.21)]({{ '/assets/blog/model-merging-rebasin-repair/loss-mountain-vs-valley.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This animation explains why averaging can fail, using a two-dimensional cartoon of the real loss surface in which darker regions mean lower loss. The yellow line is what averaging does: it walks from network A to network B. In the first half, B sits in a different copy of the valley, so the walk climbs a hill (the curve on the right). In the second half, B's neurons are reordered so that it lands in A's copy of the valley, and the same walk stays low. The barrier values 2.03 and 0.21 are the ones measured in cells 3 and 5.*

```python
%pip install -q "torch==2.13.0" "torchvision==0.28.0" "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
import copy
import math
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision import datasets

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(2)  # small matmuls: more threads only add overhead on a laptop CPU
device = "cpu"  # everything runs on CPU so every reader sees the same numbers
torch.set_printoptions(precision=4, sci_mode=False)

def load_mnist(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Whole MNIST split as one normalised (N, 784) float tensor plus its labels."""
    ds = datasets.MNIST(root="./data", train=train, download=True)
    x = ds.data.float().div(255.0).view(-1, 784)
    return (x - 0.1307) / 0.3081, ds.targets.clone()

X_train, y_train = load_mnist(train=True)
X_test, y_test = load_mnist(train=False)
print(f"torch {torch.__version__} | device={device}")
print(f"train {tuple(X_train.shape)} | test {tuple(X_test.shape)}")
```
```text
torch 2.13.0+cpu | device=cpu
train (60000, 784) | test (10000, 784)
```

Cell 1 pins package versions, seeds every random generator and loads MNIST into memory as two normalised tensors. It runs on two CPU threads, which proved faster than more threads for these small matrix multiplications on the test machine.

Cell 2 defines the network: 784 inputs, five hidden layers of 256 ReLU units and 10 outputs. There is deliberately no BatchNorm or LayerNorm. Without normalisation layers, the only symmetry in play is the one this article studies. `forward` can also return the pre-activations $$z_\ell = W_\ell h_{\ell-1} + b_\ell$$, which cells 6 and 7 rely on, and because `init_seed` fixes the initial weights while `data_seed` fixes the batch order, cell 8 can vary the two independently.

```python
WIDTH, DEPTH = 256, 5  # 5 hidden ReLU layers of 256 units, no normalisation layers

class MLP(nn.Module):
    """784 -> 256 x 5 (ReLU) -> 10, built from plain Linear layers so permutations are easy."""

    def __init__(self, width: int = WIDTH, depth: int = DEPTH) -> None:
        super().__init__()
        dims = [784] + [width] * depth + [10]
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:]))

    def forward(self, x: torch.Tensor, return_preacts: bool = False):
        preacts = []
        for layer in self.layers[:-1]:
            x = layer(x)
            preacts.append(x)  # pre-activations: what REPAIR will measure later
            x = F.relu(x)
        logits = self.layers[-1](x)
        return (logits, preacts) if return_preacts else logits

def make_model(init_seed: int) -> MLP:
    torch.manual_seed(init_seed)  # the seed fixes the random initialisation
    return MLP()

def train(model: MLP, data_seed: int, epochs: int = 3, lr: float = 1e-3, batch_size: int = 256) -> MLP:
    """Plain Adam on cross-entropy; data_seed controls the order the batches arrive in."""
    gen = torch.Generator().manual_seed(data_seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(X_train), generator=gen).split(batch_size):
            loss = F.cross_entropy(model(X_train[idx]), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()

@torch.no_grad()
def evaluate(model: MLP) -> tuple[float, float]:
    """Test cross-entropy and test accuracy."""
    logits = model(X_test)
    return F.cross_entropy(logits, y_test).item(), (logits.argmax(1) == y_test).float().mean().item()

def flat(model: MLP) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters()])

model_a = train(make_model(init_seed=1), data_seed=1)
model_b = train(make_model(init_seed=2), data_seed=2)
for name, m in [("model A", model_a), ("model B", model_b)]:
    loss, acc = evaluate(m)
    print(f"{name}: test loss {loss:.4f} | test acc {acc:.2%}")
print(f"parameters per model: {flat(model_a).numel():,}")
print(f"cosine(theta_A, theta_B) = {F.cosine_similarity(flat(model_a), flat(model_b), dim=0):.4f}")
```
```text
model A: test loss 0.1030 | test acc 96.87%
model B: test loss 0.0935 | test acc 97.19%
parameters per model: 466,698
cosine(theta_A, theta_B) = 0.0039
```

Both networks perform well, at 96.87% and 97.19%. Yet when their 466,698 parameters are flattened into vectors, the cosine similarity between them is only 0.0039, so the two solutions point in essentially unrelated directions. Either training found genuinely different solutions, or it found the same solution expressed in different coordinates. Cell 3 walks the straight line between them.

```python
ALPHAS = np.linspace(0.0, 1.0, 21)

def interpolate(sd_a: dict, sd_b: dict, alpha: float) -> MLP:
    """theta(alpha) = (1 - alpha) theta_A + alpha theta_B, so alpha=0 is A and alpha=1 is B."""
    model = MLP()
    model.load_state_dict({k: (1 - alpha) * sd_a[k] + alpha * sd_b[k] for k in sd_a})
    return model.eval()

def interp_curve(model_1: MLP, model_2: MLP, fix=None) -> tuple[np.ndarray, np.ndarray]:
    """Test loss and accuracy along the straight line; `fix` optionally post-processes each midpoint."""
    sd_1, sd_2 = model_1.state_dict(), model_2.state_dict()
    losses, accs = [], []
    for alpha in ALPHAS:
        model = interpolate(sd_1, sd_2, alpha)
        if fix is not None:
            model = fix(model, alpha)
        loss, acc = evaluate(model)
        losses.append(loss)
        accs.append(acc)
    return np.array(losses), np.array(accs)

def barrier(values: np.ndarray) -> float:
    """Largest height of the curve above the straight chord joining its two endpoints."""
    chord = (1 - ALPHAS) * values[0] + ALPHAS * values[-1]
    return float(np.max(values - chord))

naive_loss, naive_acc = interp_curve(model_a, model_b)
mid = len(ALPHAS) // 2
print(f"midpoint (alpha=0.5): test loss {naive_loss[mid]:.4f} | test acc {naive_acc[mid]:.2%}")
print(f"loss barrier  B = {barrier(naive_loss):.4f}")
print(f"error barrier   = {barrier(1 - naive_acc):.2%} (accuracy points lost above the chord)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
ax1.plot(ALPHAS, naive_loss, "o-", label="interpolated model")
ax1.plot(ALPHAS, (1 - ALPHAS) * naive_loss[0] + ALPHAS * naive_loss[-1], "k--", label="chord")
ax1.set(xlabel=r"$\alpha$  (0 = model A, 1 = model B)", ylabel="test loss", title="Loss along the straight line")
ax1.legend()
ax2.plot(ALPHAS, 100 * naive_acc, "o-", color="C3")
ax2.set(xlabel=r"$\alpha$", ylabel="test accuracy (%)", title="Accuracy along the straight line")
plt.tight_layout()
plt.show()
```
```text
midpoint (alpha=0.5): test loss 2.1260 | test acc 67.92%
loss barrier  B = 2.0277
error barrier   = 29.11% (accuracy points lost above the chord)
```
![Output of cell 3]({{ '/assets/blog/model-merging-rebasin-repair/cell-03-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This plot shows what happens between the two trained networks. The left panel traces test loss along the straight line from model A (α = 0) to model B (α = 1), with the dashed line joining the two endpoint losses. The right panel shows test accuracy along the same line. Both endpoints are good, but every network in between is worse, and the worst one is the exact average at α = 0.5.*

The loss rises from about 0.10 at the endpoints to 2.1260 at the midpoint, where accuracy is 67.92%. That corresponds to a loss barrier of $$\mathcal{B} = 2.03$$ and an error barrier of 29.11 percentage points. A loss of 2.13 is close to $$\ln 10 \approx 2.30$$, the loss of a classifier that assigns equal probability to all ten digits, and yet the averaged network's top prediction is still correct about two times in three. Its predictions are nearly uniform but still tilted toward the right class, which points to outputs that have shrunk toward zero; cell 6 identifies the cause. The rest of the article is about driving this barrier of 2.03 down.

## Same function, different wiring

Nothing in the architecture makes neuron 7 of a hidden layer special. Swapping neurons 7 and 8 (their incoming weights and biases), and then swapping the matching columns of the next layer's weight matrix so that every downstream neuron still reads the same features, leaves the output exactly as it was. A training run started from another seed is therefore free to place any feature detector in any slot.

Formally, the MLP can be written as

$$\begin{aligned} h_0 &= x, \\ h_\ell &= \sigma(W_\ell h_{\ell-1} + b_\ell)\quad(\ell = 1,\dots,L), \\ f(x) &= W_{L+1}h_L + b_{L+1}, \end{aligned}$$

where $$\sigma$$ is the ReLU applied element-wise and $$L = 5$$. A *permutation matrix* $$P$$ is the identity matrix with its rows reordered, so $$P^\top P = I$$, and because ReLU acts on each entry separately, $$\sigma(Pz) = P\,\sigma(z)$$. Choosing a permutation $$P_\ell$$ for every hidden layer, with $$P_0 = P_{L+1} = I$$ (input pixels and output classes cannot be reordered), the weights are transformed as

$$W_\ell \;\mapsto\; P_\ell W_\ell P_{\ell-1}^\top,\qquad b_\ell \;\mapsto\; P_\ell b_\ell .$$

If $$h'_{\ell-1} = P_{\ell-1}h_{\ell-1}$$, then

$$\begin{aligned} h'_\ell &= \sigma\big(P_\ell W_\ell P_{\ell-1}^\top P_{\ell-1} h_{\ell-1} + P_\ell b_\ell\big) \\ &= \sigma\big(P_\ell(W_\ell h_{\ell-1} + b_\ell)\big) = P_\ell h_\ell , \end{aligned}$$

By induction, every hidden state is merely reordered, and at the output $$P_{L+1}=I$$ gives $$f'(x) = W_{L+1}P_L^\top P_L h_L + b_{L+1} = f(x)$$ exactly.

A hidden layer of width $$n$$ can be ordered in $$n!$$ ways, so a network has $$(n!)^L$$ orderings of its hidden units that all compute the same function, and the loss surface contains a correspondingly vast number of mirror-image copies of each valley. Two independent runs have no reason to settle in the same copy. The straight line between two different copies leaves the valley, which is exactly the hill measured in cell 3.

![Two small networks with the same four colour-coded hidden neurons stored in different orders; each neuron keeps all its connections, so both compute the same f(x), related by W1 to P W1, b1 to P b1 and W2 to W2 P transposed]({{ '/assets/blog/model-merging-rebasin-repair/same-function-two-wirings.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This diagram illustrates the permutation symmetry. The two networks contain the same four hidden neurons, identified by colour, and only their vertical order differs. Each neuron keeps exactly the same incoming and outgoing connections, so both networks produce the same output for every input. The orange equations in the middle show how the weight matrices change when the neurons are reordered.*

In code, a permutation is an index array: `W[perm]` corresponds to $$P_\ell W_\ell$$ and `W[:, perm]` to $$W_{\ell+1}P_\ell^\top$$. Cell 4 applies five random permutations, one per hidden layer, to model B.

```python
def permute(model: MLP, perms: list[torch.Tensor]) -> MLP:
    """Apply W_l -> P_l W_l P_{l-1}^T and b_l -> P_l b_l; perms[l] reorders hidden layer l."""
    out = copy.deepcopy(model)
    with torch.no_grad():
        for l, perm in enumerate(perms):
            out.layers[l].weight.copy_(out.layers[l].weight[perm])  # rows: P_l W_l
            out.layers[l].bias.copy_(out.layers[l].bias[perm])
            out.layers[l + 1].weight.copy_(out.layers[l + 1].weight[:, perm])  # next layer's columns: P_l^T
    return out

gen = torch.Generator().manual_seed(0)
random_perms = [torch.randperm(WIDTH, generator=gen) for _ in range(DEPTH)]
model_b_shuffled = permute(model_b, random_perms)

with torch.no_grad():
    max_diff = (model_b(X_test) - model_b_shuffled(X_test)).abs().max().item()
moved = torch.cat([p != torch.arange(WIDTH) for p in random_perms]).float().mean().item()
print(f"hidden units moved to a new slot:   {moved:.1%}")
print(f"cosine(theta_B, shuffled theta_B):  {F.cosine_similarity(flat(model_b), flat(model_b_shuffled), dim=0):.4f}")
print(f"max |logit difference| on test set: {max_diff:.2e}")
print(f"test acc original / shuffled:       {evaluate(model_b)[1]:.2%} / {evaluate(model_b_shuffled)[1]:.2%}")
log10_copies = DEPTH * math.lgamma(WIDTH + 1) / math.log(10)
print(f"functionally identical copies of one net: ({WIDTH}!)^{DEPTH} ~ 10^{log10_copies:.0f}")
```
```text
hidden units moved to a new slot:   99.7%
cosine(theta_B, shuffled theta_B):  0.0069
max |logit difference| on test set: 1.34e-05
test acc original / shuffled:       97.19% / 97.19%
functionally identical copies of one net: (256!)^5 ~ 10^2535
```

The shuffle moved 99.7% of the hidden units, and the cosine similarity between B and its shuffled copy is 0.0069, as low as between two independently trained networks. Yet no logit changed by more than $$1.34\times10^{-5}$$, a difference explained by float32 rounding under a different summation order, and accuracy is identical at 97.19%. With $$(256!)^5 \approx 10^{2535}$$ equivalent orderings of a single function, distance in weight space says very little about whether two networks compute different things. The more useful question is which reordering of B lies closest to A.

## Re-basin: matching neurons as an assignment problem

Permutations do not change the length of a weight vector. Minimising $$\lVert\theta_A - \pi(\theta_B)\rVert^2$$ over permutations $$\pi = (P_1,\dots,P_L)$$ is therefore equivalent to maximising the inner product, which is the *weight matching* objective of Git Re-Basin ([Ainsworth et al., 2022](https://arxiv.org/abs/2209.04836)):

$$\begin{aligned} \max_{P_1,\dots,P_L}\ & \sum_{\ell=1}^{L+1}\Big\langle W^A_\ell,\ P_\ell W^B_\ell P_{\ell-1}^\top\Big\rangle_F \\ & +\; \sum_{\ell=1}^{L}\big\langle b^A_\ell,\ P_\ell b^B_\ell\big\rangle, \end{aligned}$$

where $$\langle X, Y\rangle_F = \sum_{ij} X_{ij}Y_{ij}$$ multiplies two matrices entry by entry and sums the result.

Each $$P_\ell$$ appears in two layers, reordering the rows of $$W_\ell$$ and the columns of $$W_{\ell+1}$$, so the choices are coupled, and Ainsworth et al. show that the joint problem is NP-hard. Their approach, followed here, holds every other permutation fixed and optimises one layer at a time. Collecting the terms that contain $$P_\ell$$ (using $$\langle X, PY\rangle_F = \langle P, XY^\top\rangle_F$$ and $$\langle X, YP^\top\rangle_F = \langle P, X^\top Y\rangle_F$$) leaves

$$\begin{aligned} & \big\langle P_\ell,\ S_\ell\big\rangle_F, \\ S_\ell &= \underbrace{W^A_\ell\big(W^B_\ell P_{\ell-1}^\top\big)^{\!\top}}_{\text{incoming weights}} + \underbrace{b^A_\ell\, {b^B_\ell}^{\!\top}}_{\text{biases}} \\ &\quad + \underbrace{ (W^A_{\ell+1})^{\!\top}\big(P_{\ell+1}W^B_{\ell+1}\big)}_{\text{outgoing weights}} . \end{aligned}$$

Entry $$S_\ell[i,j]$$ scores neuron $$i$$ of A against neuron $$j$$ of B through their incoming weights, biases and outgoing weights. Because $$P_\ell$$ contains exactly one 1 in each row and column, $$\langle P_\ell, S_\ell\rangle_F$$ selects one entry from every row and every column and adds them. This is a *linear assignment problem*: pair each neuron of A with exactly one neuron of B so that the total similarity is as large as possible. Enumerating all $$O(n^3)$$ pairings is infeasible, but the problem has exact polynomial-time solutions. The classic Hungarian algorithm runs in $$n!$$. It relies on the fact that shifting an entire row or column of scores by a constant changes every pairing's total by the same amount, and it keeps shifting until an optimal pairing can be read off directly. The code calls `scipy.optimize.linear_sum_assignment`, which implements a closely related exact method (a modified Jonker-Volgenant algorithm) and solves a 256 × 256 instance in milliseconds.

The layers are swept in random order, one assignment problem per layer, until no permutation changes. This is coordinate ascent. The objective can never decrease, because the current $$P_\ell$$ is always among the candidates, and the procedure must terminate. It reaches a local optimum, with no guarantee of finding the global one.

![Weight matching: an exact assignment solver picks one cell per row and column of the similarity matrix, model B's neurons slide into model A's order so the connecting lines uncross, and the loss along the line shrinks from a barrier of 2.03 to 0.21]({{ '/assets/blog/model-merging-rebasin-repair/rebasin-neuron-swap.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This visualization walks through one step of weight matching in miniature, with six neurons per network coloured by the feature each one detects. The grid in the middle is the similarity matrix. The solver picks one bright cell in every row and column, which pairs each neuron of A with its counterpart in B. B's neurons then slide into A's order, the crossing lines straighten out, and the loss curve between the two networks shrinks from a tall hill to a small bump.*

In cell 5, `similarity` is $$S_\ell$$ term for term, with `w_in_b` $$= W^B_\ell P_{\ell-1}^\top$$ and `w_out_b` $$= P_{\ell+1}W^B_{\ell+1}$$. Each sweep prints the cosine similarity between $$\theta_A$$ and $$\pi(\theta_B)$$, which is the same objective divided by norms that permutations leave unchanged.

```python
def weight_matching(model_a: MLP, model_b: MLP, max_sweeps: int = 30, seed: int = 0):
    """Coordinate ascent: solve one layer's linear assignment problem at a time (exact LAP solver)."""
    wa = [l.weight.detach() for l in model_a.layers]
    wb = [l.weight.detach() for l in model_b.layers]
    ba = [l.bias.detach() for l in model_a.layers]
    bb = [l.bias.detach() for l in model_b.layers]
    perms = [torch.arange(WIDTH) for _ in range(DEPTH)]
    gen = torch.Generator().manual_seed(seed)
    history = [F.cosine_similarity(flat(model_a), flat(model_b), dim=0).item()]
    for _ in range(max_sweeps):
        changed = False
        for l in torch.randperm(DEPTH, generator=gen).tolist():
            w_in_b = wb[l] if l == 0 else wb[l][:, perms[l - 1]]  # B's incoming weights, previous layer already aligned
            w_out_b = wb[l + 1] if l == DEPTH - 1 else wb[l + 1][perms[l + 1]]  # B's outgoing weights, next layer aligned
            # similarity[i, j]: how well A's unit i matches B's unit j (incoming + bias + outgoing weights)
            similarity = wa[l] @ w_in_b.T + torch.outer(ba[l], bb[l]) + wa[l + 1].T @ w_out_b
            _, cols = linear_sum_assignment(similarity.numpy(), maximize=True)
            cols = torch.as_tensor(cols)
            if not torch.equal(cols, perms[l]):
                perms[l], changed = cols, True
        history.append(F.cosine_similarity(flat(model_a), flat(permute(model_b, perms)), dim=0).item())
        if not changed:
            break
    return perms, history

matched_perms, cos_history = weight_matching(model_a, model_b)
model_b_aligned = permute(model_b, matched_perms)
print("cosine(theta_A, P theta_B) per sweep:", " -> ".join(f"{c:.3f}" for c in cos_history))
print(f"aligned B still computes the same function: test acc {evaluate(model_b_aligned)[1]:.2%}")

aligned_loss, aligned_acc = interp_curve(model_a, model_b_aligned)
print(f"midpoint test acc: naive {naive_acc[mid]:.2%} -> aligned {aligned_acc[mid]:.2%}")
print(f"loss barrier:      naive {barrier(naive_loss):.4f} -> aligned {barrier(aligned_loss):.4f}")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(ALPHAS, naive_loss, "o-", label="naive (A, B)")
ax.plot(ALPHAS, aligned_loss, "s-", label="weight-matched (A, P·B)")
ax.set(xlabel=r"$\alpha$", ylabel="test loss", title="Aligning neurons before averaging")
ax.legend()
plt.tight_layout()
plt.show()
```
```text
cosine(theta_A, P theta_B) per sweep: 0.004 -> 0.202 -> 0.225 -> 0.229 -> 0.234 -> 0.238 -> 0.241 -> 0.242 -> 0.243 -> 0.243 -> 0.244 -> 0.244 -> 0.244 -> 0.245 -> 0.245 -> 0.245 -> 0.245 -> 0.246 -> 0.246 -> 0.246
aligned B still computes the same function: test acc 97.19%
midpoint test acc: naive 67.92% -> aligned 95.80%
loss barrier:      naive 2.0277 -> aligned 0.2145
```
![Output of cell 5]({{ '/assets/blog/model-merging-rebasin-repair/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This plot compares test loss along the straight-line path between the two networks before matching (blue circles) and after matching (orange squares). Matching leaves both endpoints untouched but removes most of the hill in the middle.*

The cosine similarity jumps from 0.004 to 0.202 in the first sweep and settles at 0.246 after 19. The aligned B still scores 97.19%, since it computes the same function. Its midpoint with A, however, now reaches 95.80% instead of 67.92%, and the barrier falls from 2.0277 to 0.2145. A cosine of 0.25 is far from identical weights. Corresponding neurons in corresponding slots are enough.

The barrier is still not zero. If A and the aligned B share a valley, why is their midpoint worse than both? The main reason is a second effect of averaging itself.

## The hidden bug: averaging shrinks activations

Averaging two noisy thermometer readings partly cancels their noise. Matched neurons of A and B behave similarly: they respond to the same images in correlated but not identical ways, so averaging them also cancels part of the response.

At layer 1 the effect is exact. The merged network receives the same input as both endpoints, and pre-activations are linear in the weights, so at $$\alpha=0.5$$, $$z^{\text{merged}}_1 = \tfrac12(z^A_1 + z^B_1)$$. For a single neuron whose responses across images have variances $$\sigma_A^2$$ and $$\sigma_B^2$$ and correlation $$\rho$$,

$$\begin{aligned} \operatorname{Var}\!\Big(\frac{z^A + z^B}{2}\Big) &= \frac{\sigma_A^2 + \sigma_B^2 + 2\rho\,\sigma_A\sigma_B}{4} \\ &\overset{\sigma_A=\sigma_B=\sigma}{=}\ \frac{1+\rho}{2}\,\sigma^2 . \end{aligned}$$

Only $$\rho = 1$$ preserves the variance. At $$\rho = 0.5$$ the neuron retains 75% of it, while unaligned neurons, with $$\rho\approx 0$$, lose half.

Deeper layers fare worse. Each receives an already shrunken input and shrinks it again, so activations drift toward constants and the outputs toward zero, consistent with the near-uniform predictions seen in cell 3. [Jordan et al. (2022)](https://arxiv.org/abs/2211.08403) call this *variance collapse*.

![Pre-activation distributions of the merged network at alpha = 0.5 narrowing layer by layer, with standard-deviation ratios 0.900, 0.766, 0.680, 0.580 and 0.486 from layer 1 to layer 5, then REPAIR restoring every layer to the endpoints' width]({{ '/assets/blog/model-merging-rebasin-repair/variance-collapse-depth.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This animation explains variance collapse layer by layer. Each panel shows how widely one layer's pre-activations spread across input images. The grey curve is the spread in the original networks and the blue curve is the merged network. From layer 1 to layer 5 the blue curves become narrower (and taller, because each curve encloses the same area), and the number under each panel is the measured ratio from cell 6. REPAIR then restores every layer to its original width. The bell shapes are illustrative; the ratios are measured.*

Cell 6 measures the effect at $$\alpha = 0.5$$ on 5,000 training images. For each layer it reports the mean $$\rho$$, the one-layer prediction $$\sqrt{\sigma_A^2+\sigma_B^2+2\rho\,\sigma_A\sigma_B}\,/\,(\sigma_A+\sigma_B)$$ (which reduces to $$\sqrt{(1+\rho)/2}$$ when the two variances match), and the measured ratio of merged to endpoint standard deviation, for both the aligned and the naive midpoint.

```python
X_stats = X_train[:5000]  # a few thousand training images are enough for per-neuron statistics

@torch.no_grad()
def preacts(model: MLP, x: torch.Tensor = X_stats) -> list[torch.Tensor]:
    return model(x, return_preacts=True)[1]

def std_ratio(merged: MLP, model_1: MLP, model_2: MLP) -> list[float]:
    """Per layer: mean over neurons of std(merged) / average std of the two endpoints."""
    ratios = []
    for zm, z1, z2 in zip(preacts(merged), preacts(model_1), preacts(model_2)):
        endpoint_std = (z1.std(0) + z2.std(0)) / 2
        alive = endpoint_std > 1e-6  # skip neurons that never vary
        ratios.append((zm.std(0)[alive] / endpoint_std[alive]).mean().item())
    return ratios

merged_naive = interpolate(model_a.state_dict(), model_b.state_dict(), 0.5)
merged_aligned = interpolate(model_a.state_dict(), model_b_aligned.state_dict(), 0.5)
naive_ratio = std_ratio(merged_naive, model_a, model_b)
aligned_ratio = std_ratio(merged_aligned, model_a, model_b_aligned)

print("layer | mean rho (A vs P·B) | one-layer prediction | measured (aligned) | measured (naive)")
for l, (za, zb) in enumerate(zip(preacts(model_a), preacts(model_b_aligned))):
    sa, sb = za.std(0), zb.std(0)
    alive = (sa > 1e-6) & (sb > 1e-6)
    za_c, zb_c = za - za.mean(0), zb - zb.mean(0)
    rho = (za_c * zb_c).mean(0) / (za_c.pow(2).mean(0).sqrt() * zb_c.pow(2).mean(0).sqrt() + 1e-12)
    # std of (z_A + z_B)/2 if the inputs were the endpoints' own inputs: sqrt(sa^2 + sb^2 + 2 rho sa sb) / 2
    predicted = (torch.sqrt(sa**2 + sb**2 + 2 * rho * sa * sb) / 2 / ((sa + sb) / 2))[alive].mean().item()
    print(f"  {l + 1}   |       {rho[alive].mean():.3f}         |        {predicted:.3f}         |"
          f"       {aligned_ratio[l]:.3f}        |      {naive_ratio[l]:.3f}")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
layers = np.arange(1, DEPTH + 1)
ax.bar(layers - 0.18, naive_ratio, width=0.36, label="naive midpoint")
ax.bar(layers + 0.18, aligned_ratio, width=0.36, label="aligned midpoint")
ax.axhline(1.0, color="k", ls="--", lw=1, label="no collapse")
ax.set(xlabel="hidden layer", ylabel="std(merged) / std(endpoints)", title="Activation std shrinks with depth", ylim=(0, 1.1))
ax.legend()
plt.tight_layout()
plt.show()
```
```text
layer | mean rho (A vs P·B) | one-layer prediction | measured (aligned) | measured (naive)
  1   |       0.619         |        0.900         |       0.900        |      0.735
  2   |       0.503         |        0.868         |       0.766        |      0.355
  3   |       0.511         |        0.871         |       0.680        |      0.169
  4   |       0.441         |        0.852         |       0.580        |      0.085
  5   |       0.457         |        0.857         |       0.486        |      0.043
```
![Output of cell 6]({{ '/assets/blog/model-merging-rebasin-repair/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This chart measures variance collapse directly. For each hidden layer, the bar shows how much spread the merged network's pre-activations keep relative to the original networks. A value of 1 (the dashed line) means no shrinkage. Blue bars are the plain average and orange bars the average after neuron matching. Both shrink with depth, but matching slows the decline considerably.*

At layer 1, prediction and measurement agree exactly, at 0.900 each, with $$\rho = 0.619$$. Deeper in the network the one-layer prediction stays between 0.85 and 0.87, while the measured ratio keeps falling: 0.766, 0.680, 0.580, 0.486. The losses compound from one layer to the next. The naive midpoint starts at 0.735 (an implied $$\rho \approx 0.08$$) and falls to 0.043 by layer 5, which accounts for the shrunken outputs seen in cell 3. Alignment slows the collapse but does not stop it.

## REPAIR: restoring the variance

REPAIR ([Jordan et al., 2022](https://arxiv.org/abs/2211.08403)) starts from the observation that the desired statistics of each neuron are known. A natural target is the interpolation of the endpoints' statistics:

$$\begin{aligned} \mu^{\text{goal}}_k &= (1-\alpha)\,\mu^A_k + \alpha\,\mu^B_k, \\ \sigma^{\text{goal}}_k &= (1-\alpha)\,\sigma^A_k + \alpha\,\sigma^B_k . \end{aligned}$$

After measuring the merged neuron's actual mean $$\mu^m_k$$ and standard deviation $$\sigma^m_k$$, the pre-activation is standardised and rescaled: $$z_k \mapsto (z_k - \mu^m_k)\,\sigma^{\text{goal}}_k/\sigma^m_k + \mu^{\text{goal}}_k$$. Because $$z_k = w_k^\top h + b_k$$ is affine, the correction folds directly into the weights. With $$s_k = \sigma^{\text{goal}}_k/\sigma^m_k$$,

$$w_k \leftarrow s_k\, w_k,\qquad b_k \leftarrow s_k\,(b_k - \mu^m_k) + \mu^{\text{goal}}_k ,$$

so the repaired network costs nothing extra at inference time. The order of operations matters. Repairing layer 1 changes the input to layer 2, so the layers are corrected one at a time starting from the input side, and each layer's statistics are measured with forward passes over a few thousand unlabelled inputs after the preceding layers have been repaired. In networks with BatchNorm, the corresponding step is to re-estimate the merged network's BatchNorm statistics.

In cell 7, `scale` is $$s_k$$, and the two in-place updates implement the folded correction. The correction is applied at every $$\alpha$$, both to the aligned pair and, as an ablation, to the unaligned pair.

```python
@torch.no_grad()
def repair(merged: MLP, model_1: MLP, model_2: MLP, alpha: float, x: torch.Tensor = X_stats) -> MLP:
    """Per neuron, rescale and shift pre-activations so mean/std match the interpolated endpoint statistics."""
    z1, z2 = preacts(model_1, x), preacts(model_2, x)
    fixed = copy.deepcopy(merged)
    for l in range(DEPTH):
        zm = preacts(fixed, x)[l]  # re-measure: fixing earlier layers changes this layer's input
        mu_goal = (1 - alpha) * z1[l].mean(0) + alpha * z2[l].mean(0)
        std_goal = (1 - alpha) * z1[l].std(0) + alpha * z2[l].std(0)
        scale = std_goal / (zm.std(0) + 1e-8)
        layer = fixed.layers[l]
        layer.weight.mul_(scale[:, None])  # folded into W and b: no extra cost at inference
        layer.bias.copy_((layer.bias - zm.mean(0)) * scale + mu_goal)
    return fixed

merged_repaired = repair(merged_aligned, model_a, model_b_aligned, 0.5)
print("std ratio per layer after REPAIR:", " ".join(f"{r:.3f}" for r in std_ratio(merged_repaired, model_a, model_b_aligned)))

repaired_loss, repaired_acc = interp_curve(model_a, model_b_aligned, fix=lambda m, a: repair(m, model_a, model_b_aligned, a))
naive_rep_loss, naive_rep_acc = interp_curve(model_a, model_b, fix=lambda m, a: repair(m, model_a, model_b, a))

rows = [("naive", naive_loss, naive_acc), ("naive + REPAIR", naive_rep_loss, naive_rep_acc),
        ("aligned", aligned_loss, aligned_acc), ("aligned + REPAIR", repaired_loss, repaired_acc)]
print(f"\n{'method':<18}| loss barrier | midpoint acc")
for name, loss, acc in rows:
    print(f"{name:<18}|    {barrier(loss):.4f}    |   {acc[mid]:.2%}")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
for (name, loss, _), marker in zip(rows, "o^sD"):
    ax.plot(ALPHAS, loss, marker + "-", label=name, ms=4)
ax.set(xlabel=r"$\alpha$", ylabel="test loss", title="Alignment + REPAIR flattens the path", yscale="log")
ax.legend()
plt.tight_layout()
plt.show()
```
```text
std ratio per layer after REPAIR: 1.000 1.000 1.000 1.000 1.000

method            | loss barrier | midpoint acc
naive             |    2.0277    |   67.92%
naive + REPAIR    |    0.4008    |   90.28%
aligned           |    0.2145    |   95.80%
aligned + REPAIR  |    0.0168    |   96.60%
```
![Output of cell 7]({{ '/assets/blog/model-merging-rebasin-repair/cell-07-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This plot puts the four ways of averaging side by side, showing test loss along the straight line on a logarithmic scale. Blue is the plain average, orange is REPAIR without matching, green is matching alone, and red is matching followed by REPAIR. Only the combination keeps the path essentially flat.*

With alignment and REPAIR combined, the barrier drops to 0.0168 and the midpoint reaches 96.60%, within one percentage point of both endpoints. That is 92% less barrier than alignment alone achieves. Jordan et al. report relative reductions of 60% to 100% across architectures (90% for ResNet18 on CIFAR-10), so this MLP falls within their range.

The ablation is the most surprising result. REPAIR applied without any alignment reduces the barrier from 2.03 to 0.40 and lifts the midpoint to 90.28%. Variance collapse therefore accounts for a large share of the naive failure, well beyond the residual gap that remains after alignment. REPAIR cannot close the gap on its own, since rescaling cannot make unrelated neurons related. Alignment makes the averaged neurons correspond, REPAIR restores the spread that averaging removes, and only the combination reaches a near-zero barrier. These numbers come from a single pair of seeds and should be read as indicative.

## The shortcut: start from the same checkpoint

If permutation symmetry is the main obstacle, two runs that start from the *same* weights should remain in the same copy of the valley. Frankle et al.'s *instability analysis* tests exactly this. A network is trained for $$k$$ steps and copied, both copies continue training with different SGD noise (here, different batch orders), and the barrier between the two results is measured. They find that standard vision networks become stable, with a barrier near zero, early in training.

Cell 8 runs two versions of this test: $$k=0$$ (same `init_seed`, different `data_seed`), and a parent trained for one epoch whose two children each train for two further epochs. Neither pair receives any alignment or repair.

```python
parent = train(make_model(init_seed=3), data_seed=3, epochs=1)  # one shared epoch, then split
child_1 = train(copy.deepcopy(parent), data_seed=10, epochs=2)
child_2 = train(copy.deepcopy(parent), data_seed=11, epochs=2)
twin_1 = train(make_model(init_seed=4), data_seed=20)  # same initialisation, different data order
twin_2 = train(make_model(init_seed=4), data_seed=21)

pairs = [("independent (cell 3)", model_a, model_b), ("same init, different data order", twin_1, twin_2),
         ("spawned after 1 shared epoch", child_1, child_2)]
print(f"{'pair':<33}| acc 1 / acc 2   | cosine | loss barrier | midpoint acc")
curves = []
for name, m1, m2 in pairs:
    loss, acc = (naive_loss, naive_acc) if m1 is model_a else interp_curve(m1, m2)
    curves.append((name, loss))
    cos = F.cosine_similarity(flat(m1), flat(m2), dim=0)
    print(f"{name:<33}| {acc[0]:.2%} / {acc[-1]:.2%} | {cos:.3f}  |    {barrier(loss):.4f}    |   {acc[mid]:.2%}")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
for (name, loss), marker in zip(curves, "o^s"):
    ax.plot(ALPHAS, loss, marker + "-", label=name, ms=4)
ax.set(xlabel=r"$\alpha$", ylabel="test loss", title="A shared start needs no alignment", yscale="log")
ax.legend()
plt.tight_layout()
plt.show()
```
```text
pair                             | acc 1 / acc 2   | cosine | loss barrier | midpoint acc
independent (cell 3)             | 96.87% / 97.19% | 0.004  |    2.0277    |   67.92%
same init, different data order  | 97.02% / 96.79% | 0.847  |    0.0143    |   96.93%
spawned after 1 shared epoch     | 97.67% / 97.37% | 0.962  |    0.0000    |   97.76%
```
![Output of cell 8]({{ '/assets/blog/model-merging-rebasin-repair/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This plot shows how much a shared starting point helps, tracing test loss along the straight line for three pairs of networks on a logarithmic scale. Blue is two independently trained networks, orange is two networks that shared only their initialisation, and green is two networks split after one shared epoch of training. Sharing a starting point removes almost all of the hill, and splitting after one shared epoch removes it completely.*

A shared starting point is sufficient. The same-initialisation pair has a barrier of 0.0143 and a cosine similarity of 0.847, compared with 0.004 for the independent pair. The pair spawned after one epoch has a barrier of 0.0000 and a cosine similarity of 0.962. Its entire curve lies below the chord, and its midpoint (97.76%) outperforms both children (97.67% and 97.37%), much like a small ensemble. Frankle et al. likewise found their MNIST network (LeNet) stable from initialisation, whereas their larger vision networks required a short period of shared training first. A shared start provides the common basin automatically, which is why averaging fine-tunes of one pretrained model works without any of the machinery above.

## Why this matters, and where it doesn't (yet)

Aligning *independent* networks matters whenever no shared checkpoint exists. Teams or sites that train on data they cannot pool, as in federated learning across hospitals or factories, may still want a single model at the end. Merging has also become a design space in its own right: [Akiba et al. (2024)](https://arxiv.org/abs/2403.13187) used evolutionary search over merge recipes to build new models from existing open ones (*Nature Machine Intelligence*, 2025). Separately trained robot policies and models adapted at different sites are natural next targets, although none of these settings is tested here. Part 2 returns to their shared-checkpoint counterparts.

The experiment also has clear limits. It uses one architecture, one dataset and one pair of seeds, and the MLP is narrow, whereas Ainsworth et al. find that wider models show better linear mode connectivity after matching. Real architectures add constraints that a plain MLP does not have. Residual connections require the same permutation across every layer attached to the residual stream, multi-head attention requires permutations that respect head boundaries, and normalisation layers must be permuted together with the layers they normalise. Git Re-Basin also offers activation matching, which uses data, and a straight-through estimator that optimises the permutations against the loss directly and can find better alignments at additional cost. Finally, REPAIR requires forward passes over data, so it is training-free but not data-free.

## Where the field is now

[Entezari et al. (2021)](https://arxiv.org/abs/2110.06296) conjectured that, once permutation symmetry is accounted for, solutions found by SGD typically have no barrier between them. Git Re-Basin and REPAIR provide strong support for this on image classifiers, but it remains a conjecture.

One line of subsequent work moves beyond permutations, since one-to-one matching is a restrictive form of alignment. CCA Merge ([Horoi et al., 2024](https://arxiv.org/abs/2407.05385), ICML) aligns linear combinations of neurons using canonical correlation analysis and outperforms earlier methods, with especially large gains when more than two models are merged. [Theus et al. (2025)](https://arxiv.org/abs/2506.22712) (NeurIPS) unify permutations, semi-permutations, orthogonal transformations and general invertible maps in a single framework, and report the first low- and zero-barrier linear paths between independently trained Vision Transformers and between GPT-2 models.

A second line targets Transformers and scale. [Verma and Elbayad (2024)](https://arxiv.org/abs/2403.00986) (TMLR) merge Transformer language models trained from different initialisations, handling multi-head attention and residual connections explicitly. [Li and Shen (2026)](https://arxiv.org/abs/2606.23607) report near-zero barriers for medium-sized language models and small barriers at billion-parameter scale; the work is a June 2026 preprint and has not yet been peer reviewed.

A third line asks why merges fail in the first place. [Qu and Horváth (2025)](https://arxiv.org/abs/2402.05966) (CPAL) trace variance collapse to a broader "vanishing feature" effect and propose a merging rule that preserves those features.

The survey by [Yang et al. (2024)](https://arxiv.org/abs/2408.07666) maps the wider area, including the methods covered in Part 2.

## Conclusion, and what Part 2 builds on

Two independently trained networks fail to average for two reasons: they order the same neurons differently, and averaging shrinks activations layer by layer. Matching the neurons and restoring the statistics essentially removes the barrier. Starting both networks from one checkpoint prevents it from appearing at all.

[Part 2](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/task-arithmetic-ties-dare/) builds on that last result. If every fine-tune of a pretrained model shares the base model's basin, the difference $$\tau_i = \theta_i - \theta_0$$ is a direction within one valley, and such directions can be added, scaled and subtracted. Part 2 covers *task vectors*, *task negation*, and TIES-Merging and DARE for cases where several task vectors disagree, using one base MLP trained mainly on plain MNIST and four fine-tunes on rotated, inverted, blurred and shifted digits.

## Further reading

- [Frankle et al., 2020, "Linear Mode Connectivity and the Lottery Ticket Hypothesis"](https://arxiv.org/abs/1912.05671) (ICML 2020): the barrier definition and the instability analysis behind cells 3 and 8.
- [Ainsworth, Hayase and Srinivasa, 2022, "Git Re-Basin: Merging Models modulo Permutation Symmetries"](https://arxiv.org/abs/2209.04836): weight matching, activation matching and the straight-through estimator, with zero-barrier ResNets on CIFAR-10.
- [Jordan et al., 2022, "REPAIR: REnormalizing Permuted Activations for Interpolation Repair"](https://arxiv.org/abs/2211.08403): variance collapse and the fix in cells 6 and 7.
- [Entezari et al., 2021, "The Role of Permutation Invariance in Linear Mode Connectivity of Neural Networks"](https://arxiv.org/abs/2110.06296): the conjecture that permutations explain the barrier.
- [Theus et al., 2025, "Generalized Linear Mode Connectivity for Transformers"](https://arxiv.org/abs/2506.22712): alignment beyond permutations and beyond MLPs.
- [Yang et al., 2024, "Model Merging in LLMs, MLLMs, and Beyond"](https://arxiv.org/abs/2408.07666): a survey of the whole area, including Part 2's methods.
