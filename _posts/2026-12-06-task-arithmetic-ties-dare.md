---
layout: post
title: "When Fine-Tuned Networks Add Up, and When They Collide: Task Arithmetic, TIES and DARE"
date: 2026-12-06 09:00:00+0530
description: "Part 2 of the model-merging series: when the task vectors of fine-tuned networks can be added and subtracted, why near-orthogonal vectors are not enough, and what TIES-Merging and DARE change, with runnable PyTorch code."
tags: model-merging task-arithmetic ties-merging dare fine-tuning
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

[Part 1](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/model-merging-rebasin-repair/) of this series showed why averaging two independently trained networks fails: their hidden neurons are ordered differently, and averaging shrinks activations. It also showed that two networks started from the same checkpoint average cleanly. That last result underpins one of the most practical ideas in recent deep learning. When several fine-tunes share one pretrained base, the change each fine-tune made to the weights can be treated as a vector: added to combine skills, scaled, or subtracted to remove one. The idea is called task arithmetic, and variants of it are widely used to merge fine-tuned language models without any retraining.

This article tests how far the idea goes on a small, fully reproducible example. One base network is fine-tuned on four different versions of MNIST, and the resulting task vectors are added and subtracted. Two refinements designed for merging many models, TIES-Merging and DARE, are then compared against a model trained on all four tasks at once. The results are mixed, which is what makes them useful. The fine-tunes share one basin and their task vectors are nearly perpendicular, yet whether they add up depends mostly on what the base network already knows.

*Prerequisites: Part 1's loss barrier (recapped below), PyTorch training loops, fine-tuning, vectors and cosine similarity. The code was tested with Python 3.11.9, torch 2.13.0 and torchvision 0.28.0. All ten cells run on a laptop CPU in roughly two to five minutes, and the only download is MNIST.*

## From one basin to many skills

Part 1 measured the *loss barrier* between two networks: walk the straight line $$\theta(\alpha) = (1-\alpha)\,\theta_A + \alpha\,\theta_B$$ between them and record how far the test loss rises above the straight chord joining the two endpoint losses. Two MLPs trained from different random seeds had a barrier of 2.03, and their average scored 67.9%. Two MLPs that shared only their initialisation had a barrier of 0.0143, and two split from a parent after one epoch of shared training had a barrier of zero. Both pairs sat in the same valley of the loss surface, and the second pair's average (97.76%) even beat both of the networks it came from.

Fine-tuning is the extreme case of a shared start. Every fine-tune begins from the same base weights $$\theta_0$$ and moves a comparatively short distance. If all of them stay in the base model's valley, the difference $$\tau_i = \theta_i - \theta_0$$ between a fine-tune and its base is a direction inside one valley, and directions can be combined. In the best case, adding two of them produces one network with both skills, and subtracting one removes a skill.

The sections below test that promise on four tasks built from MNIST, with one yardstick throughout: a single model trained on all four tasks together, the obvious alternative to merging.

## The setup: one base, four skills

Each task is a fixed transformation of the MNIST digits: rotated by 90 degrees, colour-inverted (light background, dark strokes), blurred with a Gaussian filter, or shifted four pixels down and to the right. All four keep the same ten labels, so every model shares one 10-way output layer and accuracy is directly comparable across tasks.

The base network plays the role of a pretrained model. It is Part 1's MLP (784 inputs, five hidden layers of 256 ReLU units, 10 outputs), trained for three epochs on plain MNIST plus 2,000 examples of each transformed version. That small extra slice gives the base some feature for every task without making it an expert on any, roughly the position of a pretrained model that has seen a little of almost everything. A later section repeats the whole recipe from a base trained on plain digits only, and that comparison turns out to be the most informative one in the article.

Three references frame the results. The first is the base itself. The second is the four specialists, one fine-tune per task, each scored on its own task. The third is a multi-task model fine-tuned from the base on all four tasks at once, with the same data and the same number of steps as the four fine-tunes combined. Cell 1 loads MNIST, builds the transformations and splits the data.

```python
%pip install -q "torch==2.13.0" "torchvision==0.28.0" "numpy==2.3.3" "matplotlib==3.10.8"
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torchvision import datasets

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(2)  # small matmuls: more threads only add overhead on a laptop CPU
device = "cpu"  # everything runs on CPU so every reader sees the same numbers

def load_images(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    ds = datasets.MNIST(root="./data", train=train, download=True)
    return ds.data.float().div(255.0).unsqueeze(1), ds.targets.clone()  # (N, 1, 28, 28) in [0, 1]

def gaussian_blur(x: torch.Tensor, sigma: float = 2.0, size: int = 9) -> torch.Tensor:
    r = torch.arange(size) - size // 2
    k = torch.exp(-r.float() ** 2 / (2 * sigma**2)); k = k / k.sum()
    return F.conv2d(x, (k[:, None] * k[None, :])[None, None], padding=size // 2)

def shift(x: torch.Tensor, pixels: int = 4) -> torch.Tensor:
    out = torch.zeros_like(x)
    out[..., pixels:, pixels:] = x[..., :-pixels, :-pixels]  # move down-right, fill with background
    return out

TRANSFORMS = {
    "plain": lambda x: x,
    "rotated": lambda x: torch.rot90(x, 1, dims=(-2, -1)),
    "inverted": lambda x: 1.0 - x,
    "blurred": gaussian_blur,
    "shifted": shift,
}
TASKS = ["rotated", "inverted", "blurred", "shifted"]  # the four skills the base model lacks
to_input = lambda x: ((x - 0.1307) / 0.3081).flatten(1)

train_img, train_lbl = load_images(train=True)
test_img, test_lbl = load_images(train=False)
TRAIN = {k: (to_input(f(train_img[:55000])), train_lbl[:55000]) for k, f in TRANSFORMS.items()}
VAL = {k: (to_input(f(train_img[55000:])), train_lbl[55000:]) for k, f in TRANSFORMS.items()}  # for choosing lambda
TEST = {k: (to_input(f(test_img)), test_lbl) for k, f in TRANSFORMS.items()}
print(f"torch {torch.__version__} | device={device}")
print(f"per set: train {tuple(TRAIN['plain'][0].shape)} | val {tuple(VAL['plain'][0].shape)} | test {tuple(TEST['plain'][0].shape)}")

fig, axes = plt.subplots(1, 5, figsize=(9, 2))
for ax, (name, f) in zip(axes, TRANSFORMS.items()):
    ax.imshow(f(test_img[:1])[0, 0], cmap="gray"); ax.set_title(name); ax.axis("off")
plt.tight_layout()
plt.show()
```
```text
torch 2.13.0+cpu | device=cpu
per set: train (55000, 784) | val (5000, 784) | test (10000, 784)
```
![Output of cell 1]({{ '/assets/blog/task-arithmetic-ties-dare/cell-01-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This figure shows one test digit, a 7, in each of the five versions used throughout the article: plain, rotated by 90 degrees, colour-inverted, blurred and shifted. The label is the same in every case; only the input changes.*

The rotation uses `torch.rot90` and inversion maps each pixel intensity $$x \in [0, 1]$$ to $$1 - x$$. The blur is a 9 × 9 Gaussian kernel with a standard deviation of 2 pixels, and the shift moves the image four pixels down and right, filling the gap with background. Every version has 55,000 training images, 5,000 validation images (held out from all training and used only to choose merge coefficients) and 10,000 test images.

Cell 2 trains everything the rest of the article needs. It builds the base (`train_base`), the multi-task model, and one fine-tune per task (`finetune_all`), each trained for one epoch on its task only at a learning rate of $$3\times10^{-4}$$, all from the same base weights.

```python
WIDTH, DEPTH = 256, 5  # the same MLP as Part 1

class MLP(nn.Module):
    """784 -> 256 x 5 (ReLU) -> 10, as in Part 1."""

    def __init__(self) -> None:
        super().__init__()
        dims = [784] + [WIDTH] * DEPTH + [10]
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)

def train(model: MLP, X: torch.Tensor, y: torch.Tensor, epochs: int, lr: float, data_seed: int) -> MLP:
    gen = torch.Generator().manual_seed(data_seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=gen).split(256):
            loss = F.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()

@torch.no_grad()
def accuracy(model: MLP, data: dict) -> dict[str, float]:
    return {k: (model(X).argmax(1) == y).float().mean().item() for k, (X, y) in data.items()}

def from_vector(vec: torch.Tensor) -> MLP:
    """Build an MLP whose flattened parameters are `vec`."""
    model = MLP().eval()
    vector_to_parameters(vec, model.parameters())
    return model

def show(name: str, acc: dict[str, float]) -> None:
    cells = " ".join(f"{100 * acc[k]:6.1f}" for k in TRANSFORMS)
    print(f"{name:<22}{cells} | {100 * np.mean(list(acc.values())):5.1f}")

def train_base(extra_per_task: int) -> MLP:
    """Plain MNIST plus `extra_per_task` examples of each variant: a small stand-in for broad pretraining."""
    gen = torch.Generator().manual_seed(0)
    picks = {t: torch.randperm(55000, generator=gen)[:extra_per_task] for t in TASKS}
    X = torch.cat([TRAIN["plain"][0]] + [TRAIN[t][0][picks[t]] for t in TASKS])
    y = torch.cat([TRAIN["plain"][1]] + [TRAIN[t][1][picks[t]] for t in TASKS])
    torch.manual_seed(0)
    return train(MLP(), X, y, epochs=3, lr=1e-3, data_seed=0)

def finetune_all(start: torch.Tensor) -> dict[str, MLP]:
    """One fine-tune per task: 1 epoch at lr 3e-4 on that variant only, all from the same start."""
    return {t: train(from_vector(start.clone()), *TRAIN[t], epochs=1, lr=3e-4, data_seed=i + 1)
            for i, t in enumerate(TASKS)}

base = train_base(extra_per_task=2000)
theta_0 = parameters_to_vector(base.parameters()).detach()
finetuned = finetune_all(theta_0)
X_all = torch.cat([TRAIN[t][0] for t in TASKS]); y_all = torch.cat([TRAIN[t][1] for t in TASKS])
multitask = train(from_vector(theta_0.clone()), X_all, y_all, epochs=1, lr=3e-4, data_seed=9)  # same data and steps as all four fine-tunes together

print(f"{'test accuracy (%)':<22}" + " ".join(f"{k:>6}" for k in TRANSFORMS) + " |  mean")
show("base", accuracy(base, TEST))
for t, m in finetuned.items():
    show(f"fine-tuned: {t}", accuracy(m, TEST))
show("multi-task (all four)", accuracy(multitask, TEST))
```
```text
test accuracy (%)      plain rotated inverted blurred shifted |  mean
base                    97.3   80.0   83.0   93.7   87.1 |  88.2
fine-tuned: rotated     65.0   95.7   70.2   47.0   77.0 |  71.0
fine-tuned: inverted    93.3   70.9   95.6   83.3   84.0 |  85.4
fine-tuned: blurred     95.8   65.0   75.9   97.0   87.4 |  84.2
fine-tuned: shifted     95.4   67.7   43.3   89.2   96.2 |  78.4
multi-task (all four)   95.0   95.4   95.7   96.3   95.3 |  95.5
```

The base reaches 97.3% on plain digits and between 80.0% and 93.7% on the transformed versions, for a mean of 88.2% over the five test sets. Each fine-tune lifts its own task to between 95.6% and 97.0% and pays for it elsewhere: the rotation specialist falls to 47.0% on blurred digits, and the shift specialist to 43.3% on inverted ones. This is ordinary catastrophic forgetting, and it is what a merge has to work around. The multi-task model reaches 95.5% on average and at least 95.0% on every set, so a single network of this size can clearly hold all five skills at once. That is the level a merged model would like to reach.

## Still one valley

Before adding anything, it is worth checking the premise. Cell 3 reuses Part 1's barrier,

$$\begin{aligned} \mathcal{B}(\theta_A,\theta_B)=\max_{\alpha\in[0,1]}\Big[\,& \mathcal{L}\big((1-\alpha)\,\theta_A+\alpha\,\theta_B\big) \\ & -\big((1-\alpha)\,\mathcal{L}(\theta_A)+\alpha\,\mathcal{L}(\theta_B)\big)\Big], \end{aligned}$$

with two changes: $$\mathcal{L}$$ is now the test loss averaged over all five test sets (the first 2,000 images of each, to save time), and $$\alpha$$ takes 11 values instead of 21. The cell measures the barrier between the base and each fine-tune, and between every pair of fine-tunes.

```python
ALPHAS = np.linspace(0.0, 1.0, 11)

@torch.no_grad()
def mean_loss(model: MLP) -> float:
    """Test cross-entropy averaged over the five test sets (first 2,000 images of each, to save time)."""
    return float(np.mean([F.cross_entropy(model(X[:2000]), y[:2000]).item() for X, y in TEST.values()]))

def barrier(vec_1: torch.Tensor, vec_2: torch.Tensor) -> float:
    """Part 1's loss barrier: the largest rise of the loss above the chord along the straight line."""
    losses = np.array([mean_loss(from_vector((1 - a) * vec_1 + a * vec_2)) for a in ALPHAS])
    chord = (1 - ALPHAS) * losses[0] + ALPHAS * losses[-1]
    return float(np.max(losses - chord))

theta = {t: parameters_to_vector(m.parameters()).detach() for t, m in finetuned.items()}
print("loss barrier (mean test loss over the five sets)")
for t in TASKS:
    print(f"  base       <-> {t:<9}: {barrier(theta_0, theta[t]):.4f}")
for i, a in enumerate(TASKS):
    for b in TASKS[i + 1:]:
        print(f"  {a:<10} <-> {b:<9}: {barrier(theta[a], theta[b]):.4f}")
print("  Part 1, two independently trained networks: 2.0277")
```
```text
loss barrier (mean test loss over the five sets)
  base       <-> rotated  : 0.0000
  base       <-> inverted : 0.0000
  base       <-> blurred  : 0.0000
  base       <-> shifted  : 0.0000
  rotated    <-> inverted : 0.0000
  rotated    <-> blurred  : 0.0000
  rotated    <-> shifted  : 0.0000
  inverted   <-> blurred  : 0.0000
  inverted   <-> shifted  : 0.0000
  blurred    <-> shifted  : 0.0000
  Part 1, two independently trained networks: 2.0277
```

Every barrier is 0.0000. For the two independently trained networks of Part 1, it was 2.0277. A barrier of exactly zero means the loss never rises above the chord at any of the 11 points checked. Averaged over the five tasks, every network checked along the line is at least as good as a linear blend of the endpoints' losses.

That settles the premise: the base and all four fine-tunes sit in one basin. It does not yet show that the basin contains a point that is good at every task. In Part 1's terms, all five networks are linearly mode connected. A zero barrier compares the path only with its endpoints, and here each endpoint is a specialist that is weak on some of the other sets. The next sections ask the stronger question.

## Task vectors: fine-tuning as a direction

A *task vector* ([Ilharco et al., 2022](https://arxiv.org/abs/2212.04089)) is the change fine-tuning made to the weights:

$$\tau_i = \theta_i - \theta_0 .$$

Geometrically, it is an arrow inside the shared valley, from the base to the fine-tune. Two arrows can be compared by their lengths and by the angle between them, which comes from the cosine similarity

$$\cos(\tau_i, \tau_j) = \frac{\tau_i^\top \tau_j}{\lVert\tau_i\rVert\,\lVert\tau_j\rVert} ,$$

equal to 1 for arrows pointing the same way, 0 for perpendicular arrows and −1 for opposite ones. Perpendicular task vectors are independent in a precise sense: moving along one does not move the weights at all along the other. Intuitively, they should add without interfering.

One caution applies before reading the numbers. In a space with 466,698 dimensions, almost any two directions are nearly perpendicular: the cosine between two random directions has a standard deviation of about $$1/\sqrt{466{,}698} \approx 0.0015$$. Near-zero cosines are the default here rather than a special property.

![Four task-vector arrows grow from the base model theta_0 inside one illustrative valley; placed tip to tail at full length their sum leaves the valley, scaled down to lambda = 0.2 it stays inside and moves partway toward every task, and a dashed arrow shows negation stepping away from the inverted-digit task]({{ '/assets/blog/task-arithmetic-ties-dare/task-vector-arithmetic.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This animation pictures task vectors as arrows from the base model θ_0 inside one valley of the loss surface. Added at full length, the four arrows carry the model out of the valley; scaled down by λ = 0.2, their sum stays inside and moves partway toward every task. The dashed arrow shows negation, a step away from one task. It is a two-dimensional cartoon: the real vectors live in 466,698 dimensions, where they are almost perpendicular.*

Cell 4 flattens every network's weights into a single vector (`parameters_to_vector`) and subtracts the base.

```python
tau = {t: theta[t] - theta_0 for t in TASKS}  # task vector: where fine-tuning moved the weights
print(f"parameters: {theta_0.numel():,} | ||theta_0|| = {theta_0.norm():.2f}")
for t in TASKS:
    print(f"  ||tau_{t:<8}|| = {tau[t].norm():.3f}  ({100 * tau[t].norm() / theta_0.norm():.1f}% of ||theta_0||)")

cos = torch.tensor([[F.cosine_similarity(tau[a], tau[b], dim=0).item() for b in TASKS] for a in TASKS])
print("\ncosine similarity between task vectors")
print(" " * 10 + "".join(f"{t:>10}" for t in TASKS))
for t, row in zip(TASKS, cos):
    print(f"{t:<10}" + "".join(f"{v:>10.3f}" for v in row))
off = cos[~torch.eye(len(TASKS), dtype=bool)]
print(f"off-diagonal: mean {off.mean():.3f}, max {off.max():.3f}")
```
```text
parameters: 466,698 | ||theta_0|| = 27.05
  ||tau_rotated || = 3.467  (12.8% of ||theta_0||)
  ||tau_inverted|| = 2.805  (10.4% of ||theta_0||)
  ||tau_blurred || = 2.313  (8.5% of ||theta_0||)
  ||tau_shifted || = 3.316  (12.3% of ||theta_0||)

cosine similarity between task vectors
             rotated  inverted   blurred   shifted
rotated        1.000     0.047     0.013     0.034
inverted       0.047     1.000     0.099     0.075
blurred        0.013     0.099     1.000     0.069
shifted        0.034     0.075     0.069     1.000
off-diagonal: mean 0.056, max 0.099
```

Each fine-tune moved the weights by between 8.5% and 12.8% of the base weights' length, so the fine-tunes stay close to the base, consistent with the zero barriers. The cosines between task vectors lie between 0.013 and 0.099, with a mean of 0.056. That is more than 30 times the random baseline of 0.0015, so the four fine-tunes do share some directions, but the angles between them are still within about 6 degrees of a right angle. By this measure, the four skills barely overlap.

## Adding skills: task arithmetic

Task arithmetic adds the vectors back to the base with one shared scale $$\lambda$$:

$$\theta_{\text{merged}} = \theta_0 + \lambda \sum_{i=1}^{4} \tau_i .$$

With $$\lambda = 1$$, the merged model takes every fine-tune's full step at once. For four tasks that usually overshoots, since each step was sized for one task alone. With $$\lambda = 1/4$$, the merged weights are exactly the average of the four fine-tunes, the uniform "model soup" of [Wortsman et al. (2022)](https://arxiv.org/abs/2203.05482). The scale plays the role that the mixing weight played in Part 1: with only two fine-tunes and a scale of one half, the merge is exactly the midpoint of Part 1's straight line between them. Following Ilharco et al., the code picks $$\lambda$$ from the grid 0.1, 0.2, …, 1.0 by mean accuracy on the held-out validation images and only then evaluates on the test sets (`best_lambda`).

Why should addition work at all? [Ortiz-Jimenez et al. (2023)](https://arxiv.org/abs/2305.12827) give the most precise answer. They call the property *weight disentanglement*: on inputs from task $$t$$, the merged model should behave as if only that task's vector had been added,

$$\begin{aligned} & f\Big(x;\ \theta_0 + \sum_s \alpha_s \tau_s\Big) \approx f\big(x;\ \theta_0 + \alpha_t \tau_t\big) \\ & \text{for } x \text{ from task } t, \end{aligned}$$

where the $$\alpha_s$$ are the scaling coefficients and $$f(x; \theta)$$ is the network's output: each task vector changes the network's behaviour on its own task's inputs and leaves other inputs alone. Ortiz-Jimenez et al. show that this property, rather than the orthogonality of the vectors, is what makes task arithmetic work, and that it arises during pre-training. A full measurement needs linearised fine-tuning, but a cheap probe is possible: score task $$t$$ with its own vector alone, then with one other task's vector added, then with all three others. If the vectors were disentangled, the three numbers would match. The function `interference` prints exactly that table, and `gain_kept` reports what share of each specialist's improvement over the base the merged model retains.

```python
LAMBDAS = np.round(np.arange(0.1, 1.01, 0.1), 2)

def val_score(vec: torch.Tensor) -> float:
    return float(np.mean(list(accuracy(from_vector(vec), VAL).values())))

def best_lambda(direction: torch.Tensor, grid=LAMBDAS, start: torch.Tensor | None = None) -> float:
    """Pick the scale lambda for start + lambda * direction on held-out training images."""
    start = theta_0 if start is None else start
    return float(max(grid, key=lambda lam: val_score(start + lam * direction)))

@torch.no_grad()
def interference(start: torch.Tensor, vectors: dict[str, torch.Tensor]) -> None:
    """Accuracy on task t with its own vector alone, plus one other task's vector, plus all others."""
    print(f"{'task':<10}{'tau_t alone':>12}{'+ one other':>13}{'+ all others':>14}")
    for t in TASKS:
        X, y = TEST[t]
        acc_t = lambda vec: 100 * (from_vector(vec)(X).argmax(1) == y).float().mean().item()
        alone = acc_t(start + vectors[t])
        one = np.mean([acc_t(start + vectors[t] + vectors[o]) for o in TASKS if o != t])
        everything = acc_t(start + sum(vectors.values()))
        print(f"{t:<10}{alone:>12.1f}{one:>13.1f}{everything:>14.1f}")

def gain_kept(start: torch.Tensor, vectors: dict[str, torch.Tensor], merged_vec: torch.Tensor) -> None:
    """Share of each specialist's accuracy gain over the base that the merged model keeps."""
    base_acc, merged_acc = accuracy(from_vector(start), TEST), accuracy(from_vector(merged_vec), TEST)
    parts = []
    for t in TASKS:
        spec = accuracy(from_vector(start + vectors[t]), {t: TEST[t]})[t]
        parts.append(f"{t} {100 * (merged_acc[t] - base_acc[t]) / (spec - base_acc[t]):.0f}%")
    print("share of each specialist's gain kept by the merge: " + ", ".join(parts))

tau_sum = sum(tau.values())
lam_ta = best_lambda(tau_sum)
task_arith = from_vector(theta_0 + lam_ta * tau_sum)
print(f"lambda chosen on validation: {lam_ta}")
print(f"{'test accuracy (%)':<22}" + " ".join(f"{k:>6}" for k in TRANSFORMS) + " |  mean")
show("base", accuracy(base, TEST))
show("task arithmetic", accuracy(task_arith, TEST))
show("naive average", accuracy(from_vector(theta_0 + 0.25 * tau_sum), TEST))  # = mean of the four fine-tunes
show("multi-task model", accuracy(multitask, TEST))
gain_kept(theta_0, tau, theta_0 + lam_ta * tau_sum)

print("\ninterference check: accuracy on task t (%)")
interference(theta_0, tau)
```
```text
lambda chosen on validation: 0.2
test accuracy (%)      plain rotated inverted blurred shifted |  mean
base                    97.3   80.0   83.0   93.7   87.1 |  88.2
task arithmetic         97.2   84.9   87.4   94.4   90.9 |  91.0
naive average           96.9   85.4   87.5   94.0   91.3 |  91.0
multi-task model        95.0   95.4   95.7   96.3   95.3 |  95.5
share of each specialist's gain kept by the merge: rotated 31%, inverted 35%, blurred 22%, shifted 41%

interference check: accuracy on task t (%)
task       tau_t alone  + one other  + all others
rotated           95.7         87.8          45.9
inverted          95.6         53.0          30.5
blurred           97.0         77.7          23.6
shifted           96.2         91.6          59.7
```

The validation images pick $$\lambda = 0.2$$, close to the plain average's $$1/4$$, and the two models score the same 91.0% on average. The merge improves every transformed task over the base (rotated 80.0% → 84.9%, inverted 83.0% → 87.4%, blurred 93.7% → 94.4%, shifted 87.1% → 90.9%) and keeps plain digits at 97.2% (97.3% for the base). No task gets meaningfully worse. It still sits well below the multi-task model's 95.5%, and the gain line shows by how much. The merged model keeps 31%, 35%, 22% and 41% of the improvement each specialist made over the base, where the share kept is (merged − base) / (specialist − base) on that specialist's task.

The interference table explains the small $$\lambda$$. Each task vector alone brings its task to between 95.6% and 97.0%. Adding one other task's full vector costs, on average over the three possible partners, between 4.6 points (shifted, 91.6%) and 42.6 points (inverted, 53.0%), and adding all three others leaves the four tasks at 45.9%, 30.5%, 23.6% and 59.7%. The vectors are nearly perpendicular, yet each one strongly disturbs the others' tasks: these fine-tunes are not weight-disentangled. Scaling everything by 0.2 is the compromise the validation set finds, small enough that the disturbances stay tolerable and large enough to keep about a third of each gain.

## Orthogonal is not enough

If near-perpendicular task vectors do not prevent interference, what decides how well they add? The cleanest test changes one thing. Cell 6 repeats the exact recipe (same fine-tuning schedule, same $$\lambda$$ grid, same probes) from a base trained on plain digits only. That network has no prior feature for rotated, inverted or shifted digits.

```python
plain_base = train_base(extra_per_task=0)  # plain digits only: no feature yet for rotated, inverted or shifted
plain_theta_0 = parameters_to_vector(plain_base.parameters()).detach()
plain_tau = {t: parameters_to_vector(m.parameters()).detach() - plain_theta_0 for t, m in finetune_all(plain_theta_0).items()}
plain_sum = sum(plain_tau.values())
lam_plain = best_lambda(plain_sum, start=plain_theta_0)
plain_cos = [F.cosine_similarity(plain_tau[a], plain_tau[b], dim=0).item() for i, a in enumerate(TASKS) for b in TASKS[i + 1:]]

print(f"mean cosine between task vectors: plain-only base {np.mean(plain_cos):.3f} | broad base {off.mean():.3f}")
print(f"{'test accuracy (%)':<22}" + " ".join(f"{k:>6}" for k in TRANSFORMS) + " |  mean")
show("plain-only base", accuracy(plain_base, TEST))
show(f"task arithmetic", accuracy(from_vector(plain_theta_0 + lam_plain * plain_sum), TEST))
print(f"(lambda = {lam_plain}; broad-base task arithmetic for comparison: "
      f"{100 * np.mean(list(accuracy(task_arith, TEST).values())):.1f} mean)")
gain_kept(plain_theta_0, plain_tau, plain_theta_0 + lam_plain * plain_sum)
print("\ninterference check from the plain-only base: accuracy on task t (%)")
interference(plain_theta_0, plain_tau)
```
```text
mean cosine between task vectors: plain-only base 0.022 | broad base 0.056
test accuracy (%)      plain rotated inverted blurred shifted |  mean
plain-only base         97.2   11.7    4.7   76.3    7.2 |  39.4
task arithmetic         81.1   42.3    8.3   69.7   42.4 |  48.8
(lambda = 0.4; broad-base task arithmetic for comparison: 91.0 mean)
share of each specialist's gain kept by the merge: rotated 37%, inverted 4%, blurred -32%, shifted 40%

interference check from the plain-only base: accuracy on task t (%)
task       tau_t alone  + one other  + all others
rotated           94.3         67.2          25.2
inverted          91.6         27.4          12.0
blurred           97.0         44.6           3.7
shifted           94.3         64.7          29.8
```

The plain-only base scores 97.2% on plain digits but only 11.7%, 4.7% and 7.2% on rotated, inverted and shifted ones, around or below the 10% of random guessing. Its task vectors are, if anything, more perpendicular than before, with a mean cosine of 0.022 against 0.056. Yet task arithmetic now goes badly. With its validated $$\lambda = 0.4$$, the merged model reaches 48.8% on average, and it damages what the base already knew. Plain digits fall from 97.2% to 81.1%, and blurred digits from 76.3% to 69.7%, a negative share of the specialist's gain (−32%). Inverted digits barely move, keeping 4% of the specialist's gain. The interference table is worse across the board: with all three other vectors added, the four tasks are left at 25.2%, 12.0%, 3.7% and 29.8%.

The difference between the two bases is what Ortiz-Jimenez et al. would predict. A base that already has some feature for every task lets each fine-tune adjust features that exist, and such adjustments overlap less in their effect on other tasks' inputs. A base without those features forces each fine-tune to build new ones in the same shared weights, where they overwrite one another. Ortiz-Jimenez et al. report that task arithmetic does not work from randomly initialised models. At much larger scale, [Yadav et al. (2024)](https://arxiv.org/abs/2410.03617) find that merging is easier with bigger models and with strong base models that already perform well zero-shot. The MNIST contrast is a miniature of both findings: merging works best between fine-tunes of a strong, broad base, and near-perpendicular task vectors are no evidence that a merge will succeed.

## Removing a skill: task negation

If adding $$\tau_i$$ moves a model toward a skill, subtracting it should move the model away. Ilharco et al. use this to remove unwanted behaviour: negating a task vector fine-tuned on toxic text reduced a language model's toxic generations from 4.8% to 0.8%, with little change on control tasks. Here the demo removes the inverted-digit skill from the merged model of cell 5,

$$\theta = \theta_{\text{merged}} - \mu\,\tau_{\text{inverted}} ,$$

for $$\mu$$ from 0 up to $$5\lambda$$. Subtracting from the merged model rather than from the base is deliberate, because the merged model has the skill to lose. At $$\mu = \lambda$$ the subtraction exactly cancels what the merge added for that task, and larger values of $$\mu$$ push past the base.

```python
lam_neg = [m * lam_ta for m in (0, 1, 2, 3, 5)]  # mu = lam_ta exactly removes what the merge added
merged = theta_0 + lam_ta * tau_sum
print(f"start: task-arithmetic model (lambda = {lam_ta}); subtract mu * tau_inverted")
print(f"{'mu':<8}" + " ".join(f"{k:>9}" for k in TRANSFORMS))
for mu in lam_neg:
    acc = accuracy(from_vector(merged - mu * tau["inverted"]), TEST)
    print(f"{mu:<8.2f}" + " ".join(f"{100 * acc[k]:>9.1f}" for k in TRANSFORMS))
print(f"base model, for reference: inverted {100 * accuracy(base, TEST)['inverted']:.1f}%")
```
```text
start: task-arithmetic model (lambda = 0.2); subtract mu * tau_inverted
mu          plain   rotated  inverted   blurred   shifted
0.00         97.2      84.9      87.4      94.4      90.9
0.20         97.4      85.2      85.3      94.6      90.6
0.40         97.2      85.5      82.0      94.3      90.1
0.60         97.0      84.7      77.5      93.6      89.2
1.00         95.7      81.1      60.5      90.3      85.0
base model, for reference: inverted 83.0%
```

Inverted accuracy falls steadily, from 87.4% before negation to 85.3% at $$\mu = \lambda = 0.2$$. That point is just the merge of the other three tasks, still slightly above the base's 83.0%. It then drops to 82.0% at $$\mu = 0.4$$, below the base, and to 60.5% at $$\mu = 1.0$$. The other sets barely react at first, with plain digits between 97.0% and 97.4% up to $$\mu = 0.6$$. At $$\mu = 1.0$$ side effects become visible: plain digits drop 1.5 points and the other three variants between 3.8 and 5.9 points, against a 26.9-point drop on inverted digits. Negation is targeted, but not perfectly.

## When skills collide: interference and TIES

[Yadav et al. (2023)](https://arxiv.org/abs/2306.01708) identify two sources of interference when several task vectors are added. The first is redundant parameters: most entries of a task vector are small, and summing many small, unrelated changes adds noise that dilutes the few entries that matter. The second is sign disagreement: if one task wants an entry to grow and another wants it to shrink, the sum can cancel both. TIES-Merging addresses both in three steps:

1. Trim: in each task vector, keep the 20% of entries with the largest magnitude and set the rest to zero.
2. Elect a sign: for every entry, add the trimmed values across tasks and take the sign of the total, so the direction with more total mass wins.
3. Disjoint merge: for every entry, average only the trimmed values that agree with the elected sign, ignoring zeros and dissenting tasks.

A single entry shows the effect. Suppose three tasks propose +0.03, +0.02 and +0.01 and a fourth proposes −0.05. The plain average is +0.0025, almost nothing. TIES elects "+" (the total is +0.01), drops the dissenting −0.05 and averages the rest to +0.02, close to what the majority asked for. The merged vector is then added to the base as $$\theta = \theta_0 + \lambda\,\tau_{\text{TIES}}$$; since $$\tau_{\text{TIES}}$$ is an average rather than a sum, the code validates $$\lambda$$ over a wider range, 0.25 to 3.0.

![Twenty entries of four task vectors as blue (positive) and red (negative) bars: the plain mean leaves contested entries small, then TIES trims each row to its four largest values, elects a sign per entry, greys out dissenting values and averages the agreeing ones, so the merged bars stay at full size]({{ '/assets/blog/task-arithmetic-ties-dare/ties-sign-election.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This animation walks through TIES-Merging on twenty entries of four task vectors, with positive changes in blue and negative ones in red. A plain average lets opposite signs cancel and leaves short bars. TIES first keeps only each task's largest changes, then picks the majority sign for every entry, and finally averages only the changes that agree with it, so the merged values stay at full size. The bar heights are illustrative.*

![Flowchart of three merging recipes: the four task vectors go either to a plain sum (task arithmetic) or through TIES-Merging's trim, sign-election and averaging steps, optionally after DARE's random drop and rescaling, and every path ends with one scale lambda chosen on validation data, giving theta_merged = theta_0 + lambda times tau_merged]({{ '/assets/blog/task-arithmetic-ties-dare/merge-recipes.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This diagram shows how the three merging recipes turn the four task vectors into one set of merged weights. Task arithmetic adds them; TIES trims each vector, elects a sign for every entry and averages the agreeing entries; DARE can be applied first to either recipe, randomly dropping entries and rescaling the rest. Every path ends with one scale λ chosen on held-out data.*

Cell 8 counts how often the trimmed vectors overlap and disagree, prints the four most contested entries, and then validates $$\lambda$$ for TIES.

```python
def trim(vec: torch.Tensor, keep: float = 0.2) -> torch.Tensor:
    """TIES step 1: keep the largest `keep` fraction of entries by magnitude, zero the rest."""
    k = int(keep * vec.numel())
    cutoff = vec.abs().kthvalue(vec.numel() - k).values
    return torch.where(vec.abs() > cutoff, vec, torch.zeros_like(vec))

def ties_merge(vectors: list[torch.Tensor], keep: float = 0.2) -> torch.Tensor:
    T = torch.stack([trim(v, keep) for v in vectors])               # (tasks, params)
    elected = torch.sign(T.sum(0))                                  # step 2: sign with the most total mass
    agree = (torch.sign(T) == elected) & (T != 0)                   # step 3: only entries that agree
    return (T * agree).sum(0) / agree.sum(0).clamp(min=1)           # disjoint mean

T = torch.stack([trim(tau[t]) for t in TASKS])
active = (T != 0).sum(0)
conflict = ((T > 0).any(0) & (T < 0).any(0))
print(f"entries kept per task: 20% | entries kept by 2+ tasks: {100 * (active >= 2).float().mean():.1f}% of all")
print(f"of those, tasks disagree in sign: {100 * conflict[active >= 2].float().mean():.1f}%")

tau_ties = ties_merge([tau[t] for t in TASKS])
idx = torch.nonzero(conflict).flatten()
idx = idx[T[:, idx].abs().sum(0).argsort(descending=True)[:4]]  # the four most contested entries
print("\nexample entries  " + " ".join(f"{t:>9}" for t in TASKS) + "    mean      TIES")
for j in idx:
    print(f"  #{j.item():<14}" + " ".join(f"{T[i, j]:>9.4f}" for i in range(len(TASKS)))
          + f" {T[:, j].mean():>8.4f}  {tau_ties[j]:>8.4f}")

LAMBDAS_TIES = np.round(np.arange(0.25, 3.01, 0.25), 2)  # TIES averages, so it needs a larger scale than a sum
lam_ties = best_lambda(tau_ties, LAMBDAS_TIES)
ties = from_vector(theta_0 + lam_ties * tau_ties)
print(f"\nlambda chosen on validation: {lam_ties}")
print(f"{'test accuracy (%)':<22}" + " ".join(f"{k:>6}" for k in TRANSFORMS) + " |  mean")
show("task arithmetic", accuracy(task_arith, TEST))
show("TIES", accuracy(ties, TEST))
```
```text
entries kept per task: 20% | entries kept by 2+ tasks: 20.4% of all
of those, tasks disagree in sign: 49.1%

example entries    rotated  inverted   blurred   shifted    mean      TIES
  #11405           -0.0189   -0.0049    0.0248    0.0162   0.0043    0.0205
  #11433           -0.0158   -0.0058    0.0230    0.0145   0.0040    0.0187
  #264588          -0.0202   -0.0189   -0.0071    0.0125  -0.0084   -0.0154
  #237218           0.0145    0.0161   -0.0131    0.0124   0.0075    0.0143

lambda chosen on validation: 0.5
test accuracy (%)      plain rotated inverted blurred shifted |  mean
task arithmetic         97.2   84.9   87.4   94.4   90.9 |  91.0
TIES                    96.6   84.1   85.7   93.4   91.6 |  90.3
```

After trimming, 20.4% of all entries are kept by two or more tasks, and the tasks disagree in sign on 49.1% of those. Both numbers are close to chance. If each task kept its top 20% independently of the others, about 18% of entries would be kept by at least two tasks. If the kept signs were then independent coin flips, about 54% of those overlapping entries would show a disagreement. The four task vectors conflict roughly as often as unrelated vectors would.

The example entries show TIES working as designed. For entry #11405 the four tasks propose −0.0189, −0.0049, +0.0248 and +0.0162; the plain mean is +0.0043, while TIES elects "+" and returns +0.0205. On accuracy, however, TIES does not help. With its validated $$\lambda = 0.5$$ it scores 90.3% on average against 91.0% for task arithmetic, lower on four of the five sets and higher only on shifted digits (91.6% against 90.9%). Resolving sign conflicts entry by entry does not touch the interference seen in cell 5, which appears to come from how each fine-tune's changes to shared features affect other tasks' inputs.

## Dropping most of the change: DARE

DARE ([Yu et al., 2023](https://arxiv.org/abs/2311.03099)) attacks redundancy differently. Instead of keeping the largest entries, it drops entries at random: each entry of $$\tau$$ is set to zero with probability $$p$$, and the survivors are multiplied by $$1/(1-p)$$,

$$\tilde\tau_j = \frac{m_j}{1-p}\,\tau_j, \qquad m_j \sim \text{Bernoulli}(1-p).$$

The rescaling keeps the vector right on average, since $$\mathbb{E}[\tilde\tau_j] = \tau_j$$. What grows is the noise. Each entry has variance $$\operatorname{Var}(\tilde\tau_j) = \frac{p}{1-p}\,\tau_j^2$$, so the expected squared length of $$\tilde\tau$$ is $$\lVert\tau\rVert^2/(1-p)$$. A single draw is therefore about $$1/\sqrt{1-p}$$ times longer than the original, and the average of $$K$$ independent draws misses $$\tau$$ by a relative error of about $$\sqrt{p/((1-p)K)}$$. Yu et al. found that 90% or even 99% of a large language model's fine-tuning changes can be dropped this way with little loss, leaving sparse vectors that collide less when merged. They also note that DARE stops working when the changes are large, as after continued pre-training. A full fine-tune of a small MLP is closer to that second case, so the sweep in cell 9 is a genuine test.

```python
def dare(vec: torch.Tensor, p: float, gen: torch.Generator) -> torch.Tensor:
    """Drop each entry with probability p and rescale survivors by 1 / (1 - p), so E[result] = vec."""
    keep = torch.rand(vec.shape, generator=gen) >= p
    return vec * keep / (1 - p)

gen = torch.Generator().manual_seed(0)
t0 = tau["rotated"]
print("unbiasedness, on tau_rotated (50 random masks per p)")
print(f"{'p':<6}{'||dare|| / ||tau||':>20}{'theory':>9}{'rel. error of mean':>20}{'theory':>9}")
for p in [0.5, 0.9, 0.99]:
    draws = torch.stack([dare(t0, p, gen) for _ in range(50)])
    ratio = (draws.norm(dim=1) / t0.norm()).mean()
    err = (draws.mean(0) - t0).norm() / t0.norm()
    print(f"{p:<6}{ratio:>20.2f}{1 / np.sqrt(1 - p):>9.2f}{err:>20.3f}{np.sqrt(p / ((1 - p) * 50)):>9.3f}")

print("\nmean test accuracy over the five sets (%)")
print(f"{'p':<6}{'DARE + task arith.':>20}{'DARE + TIES':>14}")
dare_results = {}
for p in [0.0, 0.5, 0.9, 0.99]:
    gen = torch.Generator().manual_seed(1)
    dropped = [dare(tau[t], p, gen) for t in TASKS]
    s = sum(dropped); v = ties_merge(dropped)
    m_ta = from_vector(theta_0 + best_lambda(s) * s)
    m_ties = from_vector(theta_0 + best_lambda(v, LAMBDAS_TIES) * v)
    dare_results[p] = (accuracy(m_ta, TEST), accuracy(m_ties, TEST))
    print(f"{p:<6}{100 * np.mean(list(dare_results[p][0].values())):>20.1f}{100 * np.mean(list(dare_results[p][1].values())):>14.1f}")
```
```text
unbiasedness, on tau_rotated (50 random masks per p)
p       ||dare|| / ||tau||   theory  rel. error of mean   theory
0.5                   1.41     1.41               0.141    0.141
0.9                   3.16     3.16               0.424    0.424
0.99                  9.97    10.00               1.406    1.407

mean test accuracy over the five sets (%)
p       DARE + task arith.   DARE + TIES
0.0                   91.0          90.3
0.5                   90.9          90.6
0.9                   90.9          90.9
0.99                  89.8          86.5
```

The theory matches the measurements to two or three decimals. For $$p$$ = 0.5, 0.9 and 0.99, the length ratio is 1.41, 3.16 and 9.97 (theory: 1.41, 3.16 and 10.00). The error of the mean over 50 masks is 0.141, 0.424 and 1.406 (theory: 0.141, 0.424 and 1.407). At $$p = 0.99$$ a single DARE vector is ten times longer than the original and mostly noise, yet still correct on average.

On accuracy, DARE is remarkably harmless up to a 90% drop rate. Followed by task arithmetic it scores 91.0%, 90.9% and 90.9% at $$p$$ = 0, 0.5 and 0.9; followed by TIES, 90.3%, 90.6% and 90.9%. The cost appears at $$p = 0.99$$, with 89.8% after task arithmetic and 86.5% after TIES. Even for this small MLP, nine out of ten entries of every task vector can be discarded at no measurable cost, so the vectors are highly redundant. Removing that redundancy still does not beat plain task arithmetic, for the same reason TIES did not.

## The scoreboard

Cell 10 collects every model on the five test sets. The specialists row combines each fine-tune scored on its own task with the base scored on plain digits, which is the best any single-task model in this experiment reaches on each set.

```python
specialists = {"plain": accuracy(base, TEST)["plain"]} | {t: accuracy(finetuned[t], TEST)[t] for t in TASKS}
rows = {
    "base": accuracy(base, TEST),
    "specialists*": specialists,
    "multi-task model": accuracy(multitask, TEST),
    "naive average": accuracy(from_vector(theta_0 + 0.25 * tau_sum), TEST),
    "task arithmetic": accuracy(task_arith, TEST),
    "TIES": accuracy(ties, TEST),
    "DARE(0.9) + TA": dare_results[0.9][0],
    "DARE(0.9) + TIES": dare_results[0.9][1],
}
print(f"{'test accuracy (%)':<22}" + " ".join(f"{k:>6}" for k in TRANSFORMS) + " |  mean")
for name, acc in rows.items():
    show(name, acc)
print("* each fine-tune on its own task; the base model on plain digits")

means = [100 * np.mean(list(a.values())) for a in rows.values()]
worst = [100 * min(a.values()) for a in rows.values()]
fig, ax = plt.subplots(figsize=(9, 3.8))
y = np.arange(len(rows))[::-1]
ax.barh(y, means, color=["#9e9e9e", "#4c72b0", "#4c72b0"] + ["#dd8452"] * 5, label="mean over five test sets")
ax.scatter(worst, y, color="black", zorder=3, s=18, label="worst test set")
for yi, m in zip(y, means):
    ax.text(m + 0.3, yi, f"{m:.1f}", va="center", fontsize=8)
ax.set_yticks(y, list(rows)); ax.set_xlim(75, 100); ax.set_xlabel("test accuracy (%)")
ax.set_title("Merged models (orange) against the references (grey, blue)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
plt.tight_layout()
plt.show()
```
```text
test accuracy (%)      plain rotated inverted blurred shifted |  mean
base                    97.3   80.0   83.0   93.7   87.1 |  88.2
specialists*            97.3   95.7   95.6   97.0   96.2 |  96.3
multi-task model        95.0   95.4   95.7   96.3   95.3 |  95.5
naive average           96.9   85.4   87.5   94.0   91.3 |  91.0
task arithmetic         97.2   84.9   87.4   94.4   90.9 |  91.0
TIES                    96.6   84.1   85.7   93.4   91.6 |  90.3
DARE(0.9) + TA          97.0   84.7   87.9   94.1   91.0 |  90.9
DARE(0.9) + TIES        96.8   85.0   87.5   93.6   91.4 |  90.9
* each fine-tune on its own task; the base model on plain digits
```
![Output of cell 10]({{ '/assets/blog/task-arithmetic-ties-dare/cell-10-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*This chart compares every model's mean accuracy over the five test sets (bars) with its accuracy on its weakest set (black dots). Grey is the starting base, blue the two references (the specialists and the multi-task model), and orange the five merged models. The axis starts at 75% so that the differences are visible.*

All five merges land within 0.7 points of each other, between 90.3% and 91.0% on average. That is 2.1 to 2.8 points above the base and 4.5 to 5.2 points below the multi-task model. Their weakest set is rotated digits, at 84.1% to 85.4%; the multi-task model's weakest set is still at 95.0%. Merging improves on the base without meaningfully hurting any task. On this problem, though, training one model on all four tasks is clearly better whenever the data can be pooled.

That condition is the case for merging. A merge needs no access to the other tasks' data and no further training, and a skill can be added later or removed with negation. When those constraints matter, keeping a third of each specialist's gain at essentially no cost to the others is worth having; when they do not, multi-task training is the stronger option. All results come from one seed per training run, so differences below about a point, such as TIES against task arithmetic, should not be over-read.

## Limits and where the field is

The experiment is deliberately small. Its four tasks are transformations of one dataset with one shared label set, and the model is a single 5 × 256 MLP whose fine-tunes change every weight. The broad base is a crude stand-in for pretraining, built from 2,000 examples per task. Part 1's REPAIR rescaling could in principle be applied to these merges as well, since averaging still mixes imperfectly correlated neurons; this article does not test it. Large pretrained models fine-tuned with small learning rates or low-rank adapters produce much smaller and more redundant task vectors, which is the regime in which TIES and DARE were developed and reported to help.

Current work mostly targets the interference measured here. AdaMerging ([Yang et al., 2023](https://arxiv.org/abs/2310.02575), ICLR 2024) learns merging coefficients per task and per layer by minimising prediction entropy on unlabelled test inputs. Task Singular Vectors ([Gargiulo et al., 2024](https://arxiv.org/abs/2412.00081), CVPR 2025) and isotropic merging ([Marczak et al., 2025](https://arxiv.org/abs/2502.04959), ICML 2025) treat each layer's update as a matrix. Both work on its singular value decomposition to reduce interference. EMR-Merging ([Huang et al., 2024](https://arxiv.org/abs/2405.17461), NeurIPS 2024) keeps one merged model plus lightweight per-task masks and rescaling factors. Evolutionary search over merge recipes ([Akiba et al., 2024](https://arxiv.org/abs/2403.13187)) has produced merged language models that combine skills from different parents. For just two models, interpolating along the arc between the weight vectors (SLERP) rather than the chord is a common choice, since it keeps the weights from shrinking in norm. Merging separately trained robot policies or site-adapted models follows the same logic but remains largely untested.

## Conclusion: the two halves of model merging

Together, the two parts give a simple map of when averaging weights works. Independently trained networks sit in different copies of the same basin, so they must be aligned (and their activation statistics repaired) before averaging, as [Part 1](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/model-merging-rebasin-repair/) showed. Fine-tunes of one base are already aligned and share a basin, so their task vectors can be added and subtracted directly. Sharing a basin and having nearly perpendicular task vectors is not enough, though. Whether the vectors add up depends on whether the base already has features for every task. From a broad base, a merge is safe and keeps about a third of each specialist's gain. From a narrow one, it damages what the base knew. TIES and DARE remove sign conflicts and redundancy, which on this small MLP were not the limiting factor.

## Further reading

- [Ilharco et al., 2022, "Editing Models with Task Arithmetic"](https://arxiv.org/abs/2212.04089): task vectors, addition and negation.
- [Ortiz-Jimenez et al., 2023, "Task Arithmetic in the Tangent Space: Improved Editing of Pre-Trained Models"](https://arxiv.org/abs/2305.12827): weight disentanglement and why pre-training matters.
- [Yadav et al., 2023, "Ties-Merging: Resolving Interference When Merging Models"](https://arxiv.org/abs/2306.01708): trim, elect sign, disjoint merge.
- [Yu et al., 2023, "Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch"](https://arxiv.org/abs/2311.03099): DARE.
- [Wortsman et al., 2022, "Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time"](https://arxiv.org/abs/2203.05482): averaging fine-tunes of one pre-trained model.
- [Yadav et al., 2024, "What Matters for Model Merging at Scale?"](https://arxiv.org/abs/2410.03617): how model size and base-model strength affect merging.
- [Part 1: Why Averaging Two Neural Networks Fails, and How Git Re-Basin and REPAIR Fix It](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/model-merging-rebasin-repair/): the loss barrier and the shared-start result.
