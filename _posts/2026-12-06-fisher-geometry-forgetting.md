---
layout: post
title: "Forgetting Is a Geometry Problem: Fisher Information, Null Spaces and the Price of Remembering"
date: 2026-12-06 11:00:00+0530
description: Why a network forgets an old task when it learns a new one, how the Fisher information shows that the old task depends on very few weight directions, and how EWC, Fisher projection and null-space projection protect it at a measurable cost, with runnable code on MNIST.
tags: continual-learning catastrophic-forgetting fisher-information ewc null-space-projection
categories: machine-learning
related_posts: false
toc:
  sidebar: left
---

A model that has learned one task and is then trained on another usually loses part of the first. The effect is called catastrophic forgetting, and it is a large part of the reason deployed models are rarely updated in place. Teaching them something new tends to mean retraining on everything they have ever seen.

The common explanation is limited capacity, as if new knowledge physically pushes old knowledge out. This post argues for a different reading. Forgetting is mostly a question of how the size of a weight update is measured. Gradient descent treats every direction in weight space as equally safe, while the old task is sensitive to only a small number of them. The Fisher information matrix makes that sensitivity precise, and once it is in view, three consequences follow: a soft way to protect the old task (elastic weight consolidation, EWC), an exact way (projecting updates into the old task's null space, the mechanism behind the LLM editing method AlphaEdit), and a cost that neither approach avoids, because every protected direction is one that later tasks can no longer use.

The argument is built up through eleven small PyTorch experiments, from a two-dimensional toy problem to a stream of eight tasks. The material assumes familiarity with MLPs and cross-entropy in PyTorch, gradients and Hessians, second-order Taylor expansions, eigendecomposition and SVD, and KL divergence. No background in Fisher information or continual learning is needed. All eleven cells were tested with Python 3.11 and torch 2.13.0 and run on a laptop CPU in roughly five to ten minutes, depending on the machine.

## When a second task erases the first

Capacity is a poor explanation for the network studied here. It has 268,800 weights, and its first task turns out to depend on a few hundred directions in that space. There is ample room for a second task. Plain SGD simply has no information about where that room is.

The central idea of this post is that SGD and the old task measure the same step with different rulers. SGD uses the Euclidean norm, so all directions look alike. The old task effectively uses the Fisher information matrix, which is very large along a handful of stiff directions and close to zero everywhere else. That difference leads to three ideas, each of which is implemented below:

1. Soft protection: penalise movement along the stiff directions (elastic weight consolidation, EWC).
2. Hard protection: project every update into the old task's null space (Gradient Projection Memory, and AlphaEdit for LLM editing).
3. The cost: each protected direction is unavailable to the next task.

### Setting up the experiments

The first cell pins package versions, sets the random seeds and loads 10,000 MNIST training images together with the test set. It also sets `torch.set_num_threads(1)` deliberately: for matrices this small a single thread is the fastest option, and it makes every printed number reproducible.

```python
%pip install -q "torch==2.13.0" "torchvision==0.28.0" "numpy==2.3.3" "matplotlib==3.10.8"
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.func import functional_call, jvp
from torchvision.datasets import MNIST

SEED = 0
np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_printoptions(precision=4, sci_mode=False)
device = "cpu"  # every experiment here is laptop-sized
torch.set_num_threads(1)  # tiny matmuls: one thread is fastest and keeps outputs reproducible

def load_mnist(train: bool, n: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Flattened MNIST with pixels in [0, 1] (downloads ~11 MB to ./data on first run)."""
    ds = MNIST("./data", train=train, download=True)
    x, y = ds.data.reshape(-1, 784).float() / 255.0, ds.targets
    return (x[:n], y[:n]) if n else (x, y)

X_train, y_train = load_mnist(train=True, n=10_000)   # 10k images per task keeps CPU runs short
X_test, y_test = load_mnist(train=False)
perm_B = torch.randperm(784)                         # Task B: the same digits, pixels shuffled
print(f"torch {torch.__version__} | train {tuple(X_train.shape)} | test {tuple(X_test.shape)}")
```
```text
torch 2.13.0+cpu | train (10000, 784) | test (10000, 784)
```

### Watching a network forget

Task A is standard MNIST digit classification. Task B uses the same digits with the 784 pixels shuffled by one fixed permutation (`perm_B`). The labels are unchanged and only the inputs differ, which makes this a *domain-incremental* problem in the terminology of [van de Ven & Tolias (2019)](https://arxiv.org/abs/1904.07734). The model is a 784 → 256 → 256 → 10 ReLU MLP without bias terms, so each layer computes a pure $$y = Wx$$; this keeps the projection algebra later in the post exact. The training function `train` runs momentum SGD with a linearly decaying learning rate, so that each task ends close to a genuine minimum, and it exposes three optional hooks (`penalty`, `grad_hook`, `replay`) used by later experiments.

```python
class MLP(nn.Module):
    """784 -> 256 -> 256 -> 10 ReLU MLP without biases, so every layer is a pure y = W x."""

    def __init__(self, sizes: tuple[int, ...] = (784, 256, 256, 10), seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList(nn.Linear(i, o, bias=False) for i, o in zip(sizes[:-1], sizes[1:]))

    def forward(self, x: torch.Tensor, return_acts: bool = False):
        acts = []                                        # acts[l] = input to layer l
        for l, layer in enumerate(self.layers):
            acts.append(x)
            x = layer(x)
            if l < len(self.layers) - 1:
                x = F.relu(x)
        return (x, acts) if return_acts else x

def train(model: MLP, X: torch.Tensor, y: torch.Tensor, epochs: int = 5, lr: float = 0.1,
          penalty=None, grad_hook=None, replay=None, seed: int = 0) -> MLP:
    """Momentum SGD (lr decays linearly to 0) with optional extra loss, gradient surgery, or replay."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    total_steps = epochs * -(-len(X) // 64)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1 - step / total_steps)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=gen).split(64):
            xb, yb = X[idx], y[idx]
            if replay is not None:                      # mix 32 stored old examples into each batch
                r = torch.randint(len(replay[0]), (32,), generator=gen)
                xb, yb = torch.cat([xb, replay[0][r]]), torch.cat([yb, replay[1][r]])
            loss = F.cross_entropy(model(xb), yb) + (penalty(model) if penalty else 0.0)
            opt.zero_grad(); loss.backward()
            if grad_hook:
                grad_hook(model)
            opt.step(); sched.step()
    return model

@torch.no_grad()
def accuracy(model: MLP, X: torch.Tensor, y: torch.Tensor) -> float:
    return (model(X).argmax(-1) == y).float().mean().item()

XA_tr, XB_tr, XA_te, XB_te = X_train, X_train[:, perm_B], X_test, X_test[:, perm_B]
model_A = train(MLP(), XA_tr, y_train)
model_SGD = train(copy.deepcopy(model_A), XB_tr, y_train)
theta_A = torch.cat([p.flatten() for p in model_A.parameters()])
theta_B = torch.cat([p.flatten() for p in model_SGD.parameters()])
print(f"parameters: {theta_A.numel():,}")
print(f"after Task A : Task A acc {accuracy(model_A, XA_te, y_test):.3f}")
print(f"after Task B : Task A acc {accuracy(model_SGD, XA_te, y_test):.3f} | Task B acc {accuracy(model_SGD, XB_te, y_test):.3f}")
print(f"relative step ||dtheta|| / ||theta_A|| = {(theta_B - theta_A).norm() / theta_A.norm():.3f}")
```
```text
parameters: 268,800
after Task A : Task A acc 0.958
after Task B : Task A acc 0.778 | Task B acc 0.957
relative step ||dtheta|| / ||theta_A|| = 0.769
```

Task A accuracy falls from 0.958 to 0.778 while Task B reaches 0.957. The last line of the output is the more revealing one. The weights moved by 77% of their own norm (0.769), yet Task A kept most of its accuracy, which means most of that movement was harmless and only part of it caused the damage. Separating the two requires a measure of step size that reflects what Task A actually computes.

## Why forgetting is a quadratic form

A useful picture is a valley in the Task A loss surface, with the trained weights $$\theta_A^*$$ at its lowest point. Moving along the valley floor costs almost nothing, while moving up a wall raises the loss quickly. To make this precise, let $$\theta$$ denote all $$P = 268{,}800$$ weights, $$\mathcal{L}_A$$ the mean Task A cross-entropy, and $$\Delta\theta = \theta - \theta_A^*$$ the change produced by Task B training. A second-order Taylor expansion gives

$$
\mathcal{L}_A(\theta_A^* + \Delta\theta) \approx \mathcal{L}_A(\theta_A^*) + g_A^\top \Delta\theta + \tfrac{1}{2}\,\Delta\theta^\top H_A\, \Delta\theta ,
$$

where $$g_A$$ is the gradient and $$H_A$$ the Hessian. At a minimum $$g_A \approx 0$$, so the forgetting is $$\tfrac12\Delta\theta^\top H_A\Delta\theta$$. The eigenvectors of the Hessian are the axes of the valley, and its eigenvalues measure how steep each wall is.

For softmax cross-entropy, the Hessian can be replaced by a better-behaved matrix. Let $$z = f_\theta(x)$$ be the logits, $$p = \mathrm{softmax}(z)$$, and $$J = \partial z/\partial\theta$$ the Jacobian. The Hessian then splits into two terms ([Martens, 2014](https://arxiv.org/abs/1412.1193)):

$$
H_A = \mathbb{E}_x\!\left[J^\top \big(\operatorname{diag}(p) - pp^\top\big) J\right] + \mathbb{E}_x\!\left[\textstyle\sum_c (p_c - y_c)\, \nabla_\theta^2 z_c\right].
$$

The second term is weighted by the residuals $$p_c - y_c$$, which become small once the model fits its training data. The first term is the **Fisher information matrix**

$$
F = \mathbb{E}_{x}\,\mathbb{E}_{y \sim p_\theta(\cdot\mid x)}\!\left[\nabla_\theta \log p_\theta(y\mid x)\, \nabla_\theta \log p_\theta(y\mid x)^\top\right] = \mathbb{E}_x\!\left[J^\top \big(\operatorname{diag}(p) - pp^\top\big) J\right]
$$

(the equality uses $$\nabla_z\log p_y = e_y - p$$, where $$e_y$$ is the one-hot vector), so near a well-fitted optimum $$H_A \approx F$$. The same matrix also governs how far the model's *predictions* move:

$$
D_{\mathrm{KL}}\!\big(p_{\theta_A^*} \,\Vert\, p_{\theta_A^* + \Delta\theta}\big) \approx \tfrac{1}{2}\,\Delta\theta^\top F\,\Delta\theta .
$$

In this sense $$F$$ translates a step in weight space into a change in the model's behaviour. A step can be large in Euclidean norm and still small in the Fisher norm, which is exactly what the previous experiment suggested.

The matrix itself never has to be formed, which matters because $$F$$ has $$P^2 \approx 7\times10^{10}$$ entries. A single forward-mode Jacobian-vector product (JVP) gives the change in the logits, $$\Delta z = J\Delta\theta$$, and then

$$
\Delta\theta^\top F \Delta\theta = \mathbb{E}_x\!\left[\Delta z^\top \big(\operatorname{diag}(p) - pp^\top\big)\Delta z\right] = \mathbb{E}_x\!\left[\operatorname{Var}_{c\sim p}(\Delta z_c)\right].
$$

The right-hand side has a clear interpretation. A weight change harms Task A only to the extent that it moves the logits *differently for different classes*, weighted by the probabilities the model assigns to those classes. Adding the same constant to every logit costs nothing. Locally, so does raising the logit of a class to which the model assigns zero probability, a loophole that becomes important in the class-incremental experiment further on.

### Checking the quadratic on the real network

The third cell evaluates three quantities for the actual Task B step: the first-order term $$g_A^\top\Delta\theta$$, the exact Hessian form $$\Delta\theta^\top H_A\Delta\theta$$ (computed with a forward-over-forward `torch.func.jvp`), and the Fisher form `fisher_form` $$= \Delta\theta^\top F\Delta\theta$$. It then moves along the line $$\theta_A^* + t\,\Delta\theta$$ and compares the measured loss increase and KL divergence with the prediction $$\tfrac12 t^2\,\Delta\theta^\top F\Delta\theta$$.

```python
params_A = {k: v.detach() for k, v in model_A.named_parameters()}
delta = {k: v.detach() - params_A[k] for k, v in model_SGD.named_parameters()}
Xa, ya = XA_tr[:2000], y_train[:2000]

def loss_at(p: dict) -> torch.Tensor:
    return F.cross_entropy(functional_call(model_A, p, (Xa,)), ya)

# Fisher quadratic form without ever building F: push dtheta through the network (a JVP) to get
# the logit change dz, then dtheta^T F dtheta = E_x[ dz^T (diag p - p p^T) dz ].
z, dz = jvp(lambda p: functional_call(model_A, p, (Xa,)), (params_A,), (delta,))
p_A = z.softmax(-1)
fisher_form = ((p_A * dz**2).sum(-1) - (p_A * dz).sum(-1) ** 2).mean().item()
grad_term = jvp(loss_at, (params_A,), (delta,))[1].item()                      # g^T dtheta
hess_form = jvp(lambda p: jvp(loss_at, (p,), (delta,))[1], (params_A,), (delta,))[1].item()
print(f"g.dtheta = {grad_term:.4f} | dtheta^T H dtheta = {hess_form:.2f} | dtheta^T F dtheta = {fisher_form:.2f}")

print(f"{'t':>5} {'measured dL_A':>14} {'measured KL':>12} {'1/2 t^2 F-form':>15}")
for t in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
    p_t = {k: params_A[k] + t * delta[k] for k in params_A}
    with torch.no_grad():
        dL = (loss_at(p_t) - loss_at(params_A)).item()
        kl = F.kl_div(functional_call(model_A, p_t, (Xa,)).log_softmax(-1), p_A, reduction="batchmean").item()
    print(f"{t:5.2f} {dL:14.5f} {kl:12.5f} {0.5 * t**2 * fisher_form:15.5f}")
```
```text
g.dtheta = -0.0178 | dtheta^T H dtheta = 0.85 | dtheta^T F dtheta = 0.82
    t  measured dL_A  measured KL  1/2 t^2 F-form
 0.02       -0.00010      0.00016         0.00016
 0.05        0.00056      0.00096         0.00103
 0.10        0.00354      0.00380         0.00412
 0.20        0.01641      0.01549         0.01649
 0.50        0.10900      0.10456         0.10306
 1.00        0.50088      0.49256         0.41224
```

The first-order term is small ($$-0.0178$$), confirming that the starting point is close to a minimum. The Hessian and Fisher forms agree well, $$\Delta\theta^\top H\Delta\theta = 0.85$$ against $$\Delta\theta^\top F\Delta\theta = 0.82$$, so on this network the Fisher is a good substitute for the Hessian. The quadratic prediction tracks the measured loss up to $$t = 0.5$$ (0.103 predicted, 0.109 measured) and underestimates it at the full step (0.412 against 0.501). The approximation is local. That is why every protection method discussed below works through many small, constrained steps rather than one large one. The KL column closely follows the loss column, because for a well-fitted model the increase in loss and the change in predictions are nearly the same quantity.

## The true Fisher and the empirical Fisher

The Fisher defined above averages over labels sampled from the model itself. Many EWC implementations substitute the true labels from the dataset, because each term then becomes the squared training gradient that is already available:

$$
F_{\text{true}} = \mathbb{E}_x \sum_{c} p_\theta(c\mid x)\, \nabla\log p_\theta(c\mid x)\nabla\log p_\theta(c\mid x)^\top, \qquad
F_{\text{emp}} = \mathbb{E}_{(x,y)\sim\text{data}}\, \nabla\log p_\theta(y\mid x)\nabla\log p_\theta(y\mid x)^\top .
$$

The two coincide only when the dataset labels behave like samples from the model. [Kunstner, Balles & Hennig (2019)](https://arxiv.org/abs/1905.12558) construct simple problems in which preconditioning with the empirical Fisher produces update directions very different from those of the true Fisher. In logit space the difference is easy to quantify. For a correct prediction made with confidence $$p_y = 1-\varepsilon$$, the true Fisher contributes a term with trace of about $$2\varepsilon$$, whereas the empirical Fisher contributes a term of order $$\varepsilon^2$$. The empirical Fisher therefore measures the residual, how wrong the model still is, while the true Fisher measures sensitivity, how far the predictions would move. As training fits the data, the ratio between them tends to zero.

### Comparing the two across training

For a layer without bias, $$z = Wa$$, every per-example gradient is an outer product $$g\,a^\top$$, where $$a$$ is the layer's input and $$g$$ the signal propagated back to its output. The function `fisher_factors` returns these two factors for every layer (`acts[l]` holds $$a$$ and `sigs[l]` holds $$g$$). For the true Fisher it backpropagates one row $$\sqrt{p_c}(e_c - p)$$ per class; for the empirical Fisher it backpropagates the single row $$e_y - p$$. The diagonal then reduces to one `einsum`, $$\mathbb{E}[g^{\odot2}(a^{\odot2})^\top]$$. Both versions are computed on the same 960 images at three checkpoints: after 15 steps, at the Task A optimum, and after 100 epochs of training to memorisation.

```python
@torch.no_grad()
def fisher_factors(model: MLP, x: torch.Tensor, y: torch.Tensor | None = None):
    """Per-layer factors with grad_W = g a^T. True Fisher (y=None): one weighted row per class,
    sqrt(p_c)(e_c - p). Empirical Fisher: one row per example, (e_y - p) at the real label."""
    logits, acts = model(x, return_acts=True)
    p = logits.softmax(-1)
    if y is None:
        g = p.sqrt().unsqueeze(-1) * (torch.eye(10) - p.unsqueeze(1))       # (N, 10, 10)
    else:
        g = (F.one_hot(y, 10).float() - p).unsqueeze(1)                     # (N, 1, 10)
    sigs = [None] * len(model.layers)
    for l in reversed(range(len(model.layers))):                            # manual backprop of g
        sigs[l] = g
        if l > 0:
            g = (g @ model.layers[l].weight) * (acts[l] > 0).unsqueeze(1)
    return acts, sigs

def diag_fisher(model: MLP, x: torch.Tensor, y: torch.Tensor | None = None) -> list[torch.Tensor]:
    """diag F for every weight matrix: E[(g a^T)^2] = E[g^2 (a^2)^T], no per-sample gradients stored."""
    acts, sigs = fisher_factors(model, x, y)
    return [torch.einsum("nro,ni->oi", s**2, a**2) / len(x) for a, s in zip(acts, sigs)]

x_fit, y_fit = XA_tr[:960], y_train[:960]                                  # data all three models trained on
checkpoints = {"early (15 steps)": train(MLP(), x_fit, y_fit, epochs=1), "Task A optimum": model_A,
               "memorised (100 epochs)": train(MLP(), x_fit, y_fit, epochs=100)}
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
print(f"{'checkpoint':>22} {'train acc':>9} {'tr(F_emp)/tr(F_true)':>21} {'corr(log diag)':>15}")
for ax, (name, m) in zip(axes, checkpoints.items()):
    Ft = torch.cat([f.flatten() for f in diag_fisher(m, x_fit)])
    Fe = torch.cat([f.flatten() for f in diag_fisher(m, x_fit, y_fit)])
    keep = (Ft > 0) & (Fe > 0)                     # drop weights on always-black border pixels
    lt, le = Ft[keep].log10(), Fe[keep].log10()
    corr = torch.corrcoef(torch.stack([lt, le]))[0, 1].item()
    print(f"{name:>22} {accuracy(m, x_fit, y_fit):9.3f} {(Fe.sum() / Ft.sum()).item():21.3f} {corr:15.3f}")
    sub = torch.randperm(len(lt))[:4000]
    ax.scatter(lt[sub], le[sub], s=2, alpha=0.3)
    lim = [min(lt.min(), le.min()).item(), max(lt.max(), le.max()).item()]
    ax.plot(lim, lim, "k--", lw=1, label="F_emp = F_true")
    ax.set(title=name, xlabel="log10 diag F_true", ylabel="log10 diag F_emp")
    ax.legend(loc="upper left")
plt.tight_layout(); plt.show()
```
```text
            checkpoint train acc  tr(F_emp)/tr(F_true)  corr(log diag)
      early (15 steps)     0.582                 0.953           0.961
        Task A optimum     0.986                 0.488           0.963
memorised (100 epochs)     1.000                 0.001           0.971
```
![Output of cell 4]({{ '/assets/blog/fisher-geometry-forgetting/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each panel compares the two Fisher estimates weight by weight, on a log scale. Points on the dashed line would mean the two estimates agree exactly. The clouds stay narrow, so both estimates rank the weights in a similar order, but they sink further below the line as the model fits its data: the empirical Fisher shrinks while the true Fisher does not.*

The shape of the diagonal is preserved: the log-diagonals correlate at 0.961, 0.963 and 0.971. The scale is not. The ratio $$\operatorname{tr}F_{\text{emp}}/\operatorname{tr}F_{\text{true}}$$ falls from 0.953 to 0.488 to 0.001 across the three checkpoints. EWC's $$\lambda$$ can absorb a uniform rescaling, as the EWC experiment below confirms, but the rescaling depends on how well each task has been fitted. When empirical Fishers from several tasks are summed, the task that was learned best can end up the least protected. The true Fisher avoids this at the cost of one backward pass per class, or of one sampled label per example.

## A few stiff walls and a wide, flat floor

Write $$F = \sum_i \lambda_i u_iu_i^\top$$. A step $$\Delta\theta = \sum_i c_iu_i$$ then costs $$\tfrac12\sum_i\lambda_ic_i^2$$, so directions with $$\lambda_i \approx 0$$ are effectively free. The question of capacity becomes a question of counting: how many large eigenvalues does the Fisher have?

### Measuring the spectrum

The weighted per-example gradients are stacked as the rows of $$G$$ (400 images × 10 classes = 4,000 rows). The matrix $$F = G^\top G/N$$ shares its nonzero eigenvalues with the 4,000 × 4,000 Gram matrix $$GG^\top/N$$, and the outer-product structure makes that Gram matrix inexpensive, because $$\langle ga^\top, g'a'^\top\rangle_F = (g^\top g')(a^\top a')$$ for each layer (`(S @ S.T) * AA` in the code). The second panel shows the singular values of each layer's Task A *inputs*, since a layer can only register a weight change through the directions its inputs actually occupy. A single threshold, `ENERGY = 0.99`, defines every subspace from this point on: the smallest set of singular directions that holds 99% of the squared activation norm.

```python
@torch.no_grad()
def fisher_eigenvalues(model: MLP, x: torch.Tensor) -> torch.Tensor:
    """Nonzero eigenvalues of the true Fisher via the small Gram matrix K = G G^T / N.
    Per-sample gradients are outer products g a^T, so <g a^T, g' a'^T> = (g.g')(a.a')."""
    acts, sigs = fisher_factors(model, x)
    n, r = sigs[0].shape[:2]
    K = torch.zeros(n * r, n * r, dtype=torch.float64)
    for a, s in zip(acts, sigs):
        S = s.reshape(n * r, -1).double()
        AA = (a.double() @ a.double().T).repeat_interleave(r, 0).repeat_interleave(r, 1)
        K += (S @ S.T) * AA
    return torch.linalg.eigvalsh(K / n).flip(0).clamp_min(0)

ENERGY = 0.99                                   # one energy threshold for every subspace in this post
eig = fisher_eigenvalues(model_A, XA_tr[:400])
cum = eig.cumsum(0) / eig.sum()
print(f"Fisher: {theta_A.numel():,} parameters; top-k eigen-directions holding x% of trace(F)")
for frac in [0.5, 0.9, 0.99]:
    print(f"  {frac:.0%} of trace in top {int((cum < frac).sum()) + 1} directions")

with torch.no_grad():
    _, acts_A = model_A(XA_tr[:2000], return_acts=True)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].semilogy(eig[:300].numpy(), ".", ms=3)
axes[0].set(title="True Fisher eigenvalues (Task A)", xlabel="rank", ylabel="eigenvalue")
for l, a in enumerate(acts_A):
    sv = torch.linalg.svdvals(a)
    energy = (sv**2).cumsum(0) / (sv**2).sum()
    k = int((energy < ENERGY).sum()) + 1
    print(f"  layer {l + 1} input: {k:3d} of {a.shape[1]} directions hold {ENERGY:.0%} of Task A activation energy")
    axes[1].semilogy((sv / sv[0]).numpy(), label=f"layer {l + 1} input (k={k} of {a.shape[1]})")
axes[1].set(title="Singular values of Task A activations", xlabel="rank", ylabel="sigma / sigma_max")
axes[1].legend(); plt.tight_layout(); plt.show()
```
```text
Fisher: 268,800 parameters; top-k eigen-directions holding x% of trace(F)
  50% of trace in top 12 directions
  90% of trace in top 73 directions
  99% of trace in top 251 directions
  layer 1 input: 254 of 784 directions hold 99% of Task A activation energy
  layer 2 input: 118 of 256 directions hold 99% of Task A activation energy
  layer 3 input:  61 of 256 directions hold 99% of Task A activation energy
```
![Output of cell 5]({{ '/assets/blog/fisher-geometry-forgetting/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the Fisher's eigenvalues, sorted from largest to smallest. A handful of directions are very sensitive and the rest fade quickly toward zero. Right: how each layer's Task A inputs spread across the available directions. Every curve drops sharply well before the layer's full width, so each layer has many directions that Task A barely uses.*

Half of the Fisher's trace lies in 12 directions out of 268,800, 90% lies in 73, and 99% in 251. The eigenvalues fall by three orders of magnitude over the first 300 ranks. With 400 images the estimate has rank at most 4,000, so its tail is truncated, but the steep head of the spectrum is a real property of the network. The activations show the same pattern. Task A's inputs occupy 254 of the 784 pixel directions (the sharp drop near rank 620 corresponds to pixels that are black in all 2,000 images, mostly around the border), 118 of 256 directions at layer 2, and 61 of 256 at layer 3. Each layer is left with a large subspace that Task A hardly touches.

## Soft protection with elastic weight consolidation

The most direct remedy is to add the forgetting estimate to Task B's loss: $$\mathcal{L}_B(\theta) + \frac{\lambda}{2}(\theta - \theta_A^*)^\top F_A(\theta - \theta_A^*)$$. [Kirkpatrick et al. (2017)](https://arxiv.org/abs/1612.00796) arrive at the same objective through a Laplace approximation, in which the posterior after Task A is approximated by a Gaussian centred at $$\theta_A^*$$ with precision $$F_A$$, and that Gaussian serves as the prior for Task B. Elastic weight consolidation (EWC) keeps only the diagonal of the Fisher, which amounts to one spring per weight:

$$
\frac{\lambda}{2}\sum_i F_{ii}\,(\theta_i - \theta^*_{A,i})^2 .
$$

A diagonal quadratic form has ellipses aligned with the coordinate axes, so it cannot represent a valley that runs diagonally. Consider eigenvalues of 1 (flat) and 100 (stiff), rotated by 45°: the resulting $$F = R\operatorname{diag}(1,100)R^\top$$ has diagonal entries $$\cos^2 45°\cdot 1 + \sin^2 45°\cdot 100 = 50.5$$, both equal. Seen through its diagonal, the valley looks like a round bowl. The diagonal penalty charges the flat direction about 50 times too much and the stiff direction about half of what it should, because the valley's orientation is stored in the off-diagonal entry ($$-49.5$$), which the diagonal discards.

![A 45-degree Task A valley next to Task B's bowl: diagonal EWC sees the valley as a round bowl and heads straight for Task B's optimum, while full-Fisher EWC and null-space projection slide along the valley floor; the live table ends at L_A = 27.25 (SGD), 5.09 (diagonal EWC), 0.56 (full Fisher), 2.25 (projection)]({{ '/assets/blog/fisher-geometry-forgetting/tilted-valley.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The red ellipses outline Task A's narrow, tilted valley and the blue circles show Task B's bowl. Four optimisers start at Task A's best point. Plain SGD heads straight for Task B. Diagonal EWC sees the valley as a round bowl (the dashed circle) and cuts across its walls. Full-Fisher EWC and projection follow the valley floor instead. The table on the right records how much Task A is damaged along the way.*

### A tilted valley in two dimensions

The sixth cell builds this valley, with its minimum at the origin, next to an isotropic Task B bowl centred at $$b = (2,1)$$. It then runs gradient descent in four ways: plain SGD, diagonal EWC, full-Fisher EWC, and a projected update that keeps only the gradient's component along `u_flat`. The strength of the diagonal penalty, $$\lambda = 0.026$$, was chosen so that both EWC variants reach the same Task B loss, which makes their damage to Task A directly comparable.

```python
c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
R = np.array([[c, -s], [s, c]])
H_A = R @ np.diag([1.0, 100.0]) @ R.T          # flat along (1,1), stiff along (-1,1); Task A optimum at 0
b = np.array([2.0, 1.0])                       # Task B: isotropic bowl centred at b
L_A = lambda th: 0.5 * th @ H_A @ th
L_B = lambda th: 0.5 * np.sum((th - b) ** 2)
print("full Fisher H_A =\n", H_A.round(2), "\ndiag(H_A) =", np.diag(H_A).round(2), "<- the diagonal looks perfectly round")

u_flat = R[:, 0]
methods = {                                     # gradient of each method's Task-B objective
    "plain SGD": lambda th: th - b,
    "diagonal EWC (lam=0.026)": lambda th: th - b + 0.026 * np.diag(H_A) * th,
    "full-Fisher EWC (lam=1)": lambda th: th - b + 1.0 * H_A @ th,
    "null-space projection": lambda th: u_flat * (u_flat @ (th - b)),   # keep only the flat component
}
gx, gy = np.meshgrid(np.linspace(-0.5, 2.5, 200), np.linspace(-0.75, 1.75, 200))
pts = np.stack([gx, gy], -1)
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.contour(gx, gy, 0.5 * np.einsum("...i,ij,...j->...", pts, H_A, pts), levels=[0.1, 0.5, 2, 8], colors="tab:red", alpha=0.6)
ax.contour(gx, gy, 0.5 * ((pts - b) ** 2).sum(-1), levels=[0.1, 0.5, 1.5, 3], colors="tab:blue", alpha=0.4)
print(f"{'method':>26} {'L_A (forgetting)':>17} {'L_B':>7}")
for name, grad in methods.items():
    th, path = np.zeros(2), [np.zeros(2)]
    for _ in range(3000):
        th = th - 0.009 * grad(th); path.append(th)
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], lw=2, label=name)
    print(f"{name:>26} {L_A(th):17.3f} {L_B(th):7.3f}")
ax.plot(*b, "b*", ms=12); ax.plot(0, 0, "r*", ms=12)
ax.set(title="Task A valley (red) vs Task B bowl (blue)", xlabel="theta_1", ylabel="theta_2", aspect="equal")
ax.legend(loc="lower right", fontsize=8); plt.show()
```
```text
full Fisher H_A =
 [[ 50.5 -49.5]
 [-49.5  50.5]] 
diag(H_A) = [50.5 50.5] <- the diagonal looks perfectly round
                    method  L_A (forgetting)     L_B
                 plain SGD            27.250   0.000
  diagonal EWC (lam=0.026)             5.093   0.806
   full-Fisher EWC (lam=1)             0.565   0.808
     null-space projection             2.250   0.250
```
![Output of cell 6]({{ '/assets/blog/fisher-geometry-forgetting/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The same experiment as a still image. The orange path (diagonal EWC) is a straight line that crosses the red contours, while the green and red paths stay inside Task A's valley.*

At equal Task B loss (0.806 and 0.808), diagonal EWC forgets about nine times more than full-Fisher EWC: $$\mathcal{L}_A = 5.093$$ against 0.565. The diagonal penalty is round, so the orange path heads straight toward $$b$$ across the red contours, while the green full-Fisher path bends to follow the valley floor. The projected update reaches the lowest Task B loss among the protected runs (0.250) but still leaves $$\mathcal{L}_A = 2.25$$, because the "flat" direction has an eigenvalue of 1 rather than 0. The same caveat applies to the network, where a null space defined at 99% of the energy is only approximately flat.

### Diagonal EWC on the full network

The function `ewc_penalty` builds the diagonal penalty from either the true or the empirical Fisher, estimated on 1,000 images with `diag_fisher` from the earlier comparison, using $$\lambda = 1000$$. Values between 100 and 3000 were also tried outside the post and gave essentially the same table.

```python
def ewc_penalty(fisher: list[torch.Tensor], anchor: MLP, lam: float):
    """lam/2 * sum_i F_ii (theta_i - theta_A,i)^2 : a diagonal quadratic model of Task A's loss."""
    anchors = [p.detach().clone() for p in anchor.parameters()]
    return lambda m: 0.5 * lam * sum((f * (p - a) ** 2).sum() for f, p, a in zip(fisher, m.parameters(), anchors))

F_true = diag_fisher(model_A, XA_tr[:1000])
F_emp = diag_fisher(model_A, XA_tr[:1000], y_train[:1000])
LAM = 1_000.0
results = {"plain SGD": model_SGD}
results["EWC, true Fisher"] = train(copy.deepcopy(model_A), XB_tr, y_train, penalty=ewc_penalty(F_true, model_A, LAM))
results["EWC, empirical Fisher"] = train(copy.deepcopy(model_A), XB_tr, y_train, penalty=ewc_penalty(F_emp, model_A, LAM))
print(f"lambda = {LAM:,.0f} | sum diag F_true = {sum(f.sum() for f in F_true):.3f} | sum diag F_emp = {sum(f.sum() for f in F_emp):.3f}")
print(f"{'method':>22} {'Task A acc':>11} {'Task B acc':>11}")
for name, m in results.items():
    print(f"{name:>22} {accuracy(m, XA_te, y_test):11.3f} {accuracy(m, XB_te, y_test):11.3f}")
```
```text
lambda = 1,000 | sum diag F_true = 15.765 | sum diag F_emp = 7.823
                method  Task A acc  Task B acc
             plain SGD       0.778       0.957
      EWC, true Fisher       0.957       0.953
 EWC, empirical Fisher       0.956       0.957
```

Diagonal EWC raises Task A accuracy from 0.778 to 0.957 while Task B stays at 0.953. The empirical Fisher performs just as well (0.956 and 0.957) even though its total is half that of the true Fisher (7.823 against 15.765). Its shape is right, and $$\lambda$$ absorbs the difference in scale, as the earlier comparison predicted. With only two tasks and this much flat space, the tilt problem has no visible cost. Its errors accumulate over longer sequences, however: [Ritter, Botev & Barber (2018)](https://arxiv.org/abs/1805.07810) report that a Kronecker-factored penalty keeps over 90% accuracy across 50 permuted-MNIST tasks, ahead of related methods.

K-FAC ([Martens & Grosse, 2015](https://arxiv.org/abs/1503.05671)) is the Kronecker factorisation behind that result. It keeps one block of the Fisher per layer at modest cost. For $$z = Wa$$, $$\operatorname{vec}(ga^\top) = a\otimes g$$, so

$$
F_\ell = \mathbb{E}\big[(a\otimes g)(a\otimes g)^\top\big] = \mathbb{E}\big[(aa^\top)\otimes(gg^\top)\big] \approx \underbrace{\mathbb{E}[aa^\top]}_{A_\ell} \otimes \underbrace{\mathbb{E}[gg^\top]}_{G_\ell},
$$

where the only approximation is to treat $$a$$ and $$g$$ as independent. The 200,704 × 200,704 block for the first layer is replaced by a 784 × 784 matrix and a 256 × 256 matrix, and inverses factorise in the same way: $$(A\otimes G)^{-1} = A^{-1}\otimes G^{-1}$$. The factor $$A_\ell = \mathbb{E}[aa^\top]$$ deserves attention. It is the second-moment matrix of the layer's inputs, the same object whose spectrum appeared above. If the inputs never point along some direction $$v$$, then $$A_\ell v = 0$$, and a change of the form $$\Delta W = wv^\top$$ does not register in the Fisher at all. Hard projection is built on exactly this observation.

## Hard protection by projecting into the null space

A penalty only discourages movement along the stiff directions, and a strong enough Task B gradient can still push through it. A constraint instead removes those directions from every update before the update is applied.

### Projecting out the stiffest Fisher directions

The most literal way to act on the spectrum is to remove the stiff directions from every update. Write the eigendecomposition of Task A's Fisher as $$F = \sum_i \lambda_i u_i u_i^\top$$ with $$\lambda_1 \ge \lambda_2 \ge \dots$$, and collect the $$k$$ stiffest eigenvectors in $$U_k = [u_1, \dots, u_k]$$. Fisher projection replaces each Task B gradient $$g$$ with

$$
g_{\text{proj}} = \big(I - U_k U_k^\top\big)\, g .
$$

Since $$U_k^\top g_{\text{proj}} = 0$$, a step along $$g_{\text{proj}}$$ has no component along the $$k$$ stiffest directions. The same holds for the total change $$\Delta\theta$$, because a sum of projected steps is itself projected (momentum included). Writing $$c_i = u_i^\top \Delta\theta$$, the quadratic forgetting estimate keeps only the remaining terms:

$$
\tfrac12\,\Delta\theta^\top F\,\Delta\theta = \tfrac12 \sum_{i>k} \lambda_i c_i^2 \;\le\; \tfrac12\,\lambda_{k+1}\,\lVert\Delta\theta\rVert^2 .
$$

The bound states the trade-off precisely. Removing more directions lowers $$\lambda_{k+1}$$, so a step of any given length can do less harm to Task A, but it also leaves fewer directions for Task B to use.

![The tilted Task A valley with its two Fisher eigen-directions drawn as dashed lines: an update splits into a stiff component along u_1 and a flat component along u_2, the stiff component is removed, and the predicted forgetting falls from 20.81 to 0.56]({{ '/assets/blog/fisher-geometry-forgetting/fisher-projection.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The tilted valley again, now with the Fisher's two eigen-directions drawn as dashed lines. The yellow update splits into a part along the stiff direction (red) and a part along the flat direction (green). Fisher projection deletes the red part, and the predicted forgetting on the right drops from 20.81 to 0.56, because only the inexpensive flat part is left.*

The eigenvectors can be computed without ever forming $$F$$. If the Gram matrix $$K = GG^\top/N$$ from the spectrum experiment has eigenpairs $$(\lambda_i, v_i)$$, then $$u_i = G^\top v_i / \sqrt{N\lambda_i}$$ is a unit eigenvector of $$F$$ with the same eigenvalue, since $$F u_i = G^\top (K v_i)/\sqrt{N\lambda_i} = \lambda_i u_i$$. For each layer, the slice of $$G^\top v_i$$ is a weighted sum of the outer products $$g\,a^\top$$ that appeared earlier, so it costs one matrix product per layer.

The cell below implements this. `fisher_eigenbasis` estimates the Fisher from 300 Task A images and returns the eigenvectors that hold 99% of its trace, and `fisher_projection_hook` applies $$(I - U_kU_k^\top)$$ to the full 268,800-dimensional gradient after every backward pass. Two runs are compared with plain SGD: one that removes the directions holding 90% of the trace and one that removes those holding 99%. For each final update the cell reports the exact Fisher form $$\Delta\theta^\top F\Delta\theta$$, computed with a JVP on 2,000 images as in the Taylor check, together with both accuracies.

```python
@torch.no_grad()
def fisher_eigenbasis(model: MLP, x: torch.Tensor, energy: float = 0.99) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Top eigenvectors of the true Fisher, without ever forming the P x P matrix.
    Eigendecompose the small Gram matrix K = G G^T / N, then map back with u_i = G^T v_i / sqrt(N lambda_i)."""
    acts, sigs = fisher_factors(model, x)
    n, r = sigs[0].shape[:2]
    S = [s.reshape(n * r, -1) for s in sigs]
    A = [a.repeat_interleave(r, 0) for a in acts]
    K = sum((s.double() @ s.double().T) * (a.double() @ a.double().T) for s, a in zip(S, A)) / n
    lam, V = torch.linalg.eigh(K)
    lam, V = lam.flip(0).clamp_min(0), V.flip(1)
    k = int((lam.cumsum(0) / lam.sum() < energy).sum()) + 1       # directions holding `energy` of tr(F)
    Vk = V[:, :k].float()
    # one layer's slice of G^T v is sum_r v_r s_r a_r^T, i.e. (S * v)^T A
    blocks = [torch.einsum("rk,ro,ri->koi", Vk, s, a).reshape(k, -1) for s, a in zip(S, A)]
    U = torch.cat(blocks, 1) / (n * lam[:k]).sqrt().float()[:, None]
    return lam[:k].float(), U, lam.sum().item()

def fisher_projection_hook(U: torch.Tensor):
    """g <- (I - U U^T) g on the full parameter vector: remove the stiffest Fisher directions."""
    def hook(model: MLP) -> None:
        params = list(model.parameters())
        g = torch.cat([p.grad.flatten() for p in params])
        g -= U.T @ (U @ g)
        torch.nn.utils.vector_to_parameters(g, [p.grad for p in params])
    return hook

def fisher_form(model_from: MLP, model_to: MLP, x: torch.Tensor) -> float:
    """dtheta^T F dtheta for the step model_from -> model_to, with one JVP (as in the Taylor check)."""
    p0 = {k: v.detach() for k, v in model_from.named_parameters()}
    d = {k: v.detach() - p0[k] for k, v in model_to.named_parameters()}
    z, dz = jvp(lambda p: functional_call(model_from, p, (x,)), (p0,), (d,))
    p = z.softmax(-1)
    return ((p * dz**2).sum(-1) - (p * dz).sum(-1) ** 2).mean().item()

lam, U, trace = fisher_eigenbasis(model_A, XA_tr[:300])
k90 = int((lam.cumsum(0) / trace < 0.90).sum()) + 1
print(f"Fisher from 300 images: k = {k90} directions hold 90% of tr(F), {len(lam)} hold 99% | "
      f"max |U U^T - I| = {(U @ U.T - torch.eye(len(lam))).abs().max():.1e}")
runs = {"plain SGD": model_SGD}
for k in (k90, len(lam)):
    runs[f"Fisher projection, k={k}"] = train(copy.deepcopy(model_A), XB_tr, y_train, grad_hook=fisher_projection_hook(U[:k]))
print(f"{'method':>28} {'dtheta^T F dtheta':>18} {'Task A acc':>11} {'Task B acc':>11}")
fig, ax = plt.subplots(figsize=(7, 4))
for name, m in runs.items():
    print(f"{name:>28} {fisher_form(model_A, m, Xa):18.3f} {accuracy(m, XA_te, y_test):11.3f} {accuracy(m, XB_te, y_test):11.3f}")
    delta = torch.cat([q.detach().flatten() for q in m.parameters()]) - theta_A.detach()
    ax.plot(np.arange(1, len(lam) + 1), (0.5 * lam * (U @ delta) ** 2).cumsum(0).numpy(), label=name)
ax.set(xlabel="Fisher eigen-direction (stiffest first)", ylabel="cumulative 1/2 lambda_i c_i^2",
       title="Where each update's predicted forgetting comes from")
ax.legend(); plt.tight_layout(); plt.show()
```
```text
Fisher from 300 images: k = 65 directions hold 90% of tr(F), 211 hold 99% | max |U U^T - I| = 1.4e-06
                      method  dtheta^T F dtheta  Task A acc  Task B acc
                   plain SGD              0.824       0.778       0.957
     Fisher projection, k=65              0.159       0.872       0.956
    Fisher projection, k=211              0.073       0.915       0.957
```
![Output of cell 8]({{ '/assets/blog/fisher-geometry-forgetting/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each curve adds up an update's predicted forgetting one Fisher direction at a time, starting with the stiffest. Plain SGD collects almost all of its damage within the first fifty or so directions. The projected updates stay at zero over the directions they protect and pick up only a little damage beyond them.*

The 211 eigenvectors are orthonormal to within $$1.4\times10^{-6}$$. Removing the 65 stiffest directions reduces the update's Fisher form from 0.824 to 0.159, and removing 211 reduces it to 0.073, a cut of about 91%, while Task B accuracy is unchanged (0.956 and 0.957). Task A recovers from 0.778 to 0.872 and 0.915 respectively. The plot shows why a few dozen directions already help so much: nearly all of plain SGD's predicted forgetting is concentrated in the stiffest part of the spectrum.

Task A does not, however, return to about 0.957 as it did with diagonal EWC. Two limitations account for the gap. The eigenvectors come from 300 images, so the estimated Fisher has rank at most 3,000 and any sensitivity outside that span goes unprotected; the residual Fisher form of 0.073 is measured on 2,000 different images, and part of it lies in exactly such directions. In addition, the basis is fixed at $$\theta_A^*$$ while the true Fisher changes as the weights move, and the Taylor check showed that the quadratic estimate is only accurate locally. Protecting 211 directions out of 268,800 is a small amount of protection, however well chosen.

Orthogonal Gradient Descent ([Farajtabar et al., 2019](https://arxiv.org/abs/1910.07104)) is a practical relative of this method. Instead of eigenvectors, it stores orthonormalised gradients of Task A's outputs, $$V_A\in\mathbb{R}^{P\times k}$$, and applies $$g \leftarrow (I - V_AV_A^\top)g$$ to each new gradient. Because $$F = \mathbb{E}_x[J^\top(\operatorname{diag}(p) - pp^\top)J]$$, the Fisher computed on the stored samples has its range inside the span of those output gradients, so OGD removes every direction the stored samples are sensitive to, including the weak ones. Like exact Fisher projection, it stores $$k$$ vectors of length $$P$$, which becomes expensive for large models.

### From the full Fisher to layer-wise projection

K-FAC points to a much cheaper alternative. Under $$F_\ell \approx A_\ell \otimes G_\ell$$, the eigenvectors of a layer's Fisher block are Kronecker products $$a_i \otimes g_j$$ of eigenvectors of the two factors, with eigenvalues $$\alpha_i\gamma_j$$. Protecting every input direction $$a_i$$ with a large eigenvalue $$\alpha_i$$, for all output directions $$g_j$$ at once, needs only a $$d_{\text{in}} \times k$$ matrix per layer, yet it covers $$d_{\text{out}} \times k$$ parameter directions. With the subspaces measured in the spectrum experiment (254, 118 and 61 input directions), that amounts to $$254 \times 256 + 118 \times 256 + 61 \times 10 = 95{,}842$$ protected directions, compared with 211 for the explicit Fisher projection. This conservative, layer-wise form of Fisher projection is Gradient Projection Memory.

![Flowchart relating exact Fisher projection (top-k Fisher eigenvectors, 211 directions, Task A 0.915) to OGD (stored output gradients), the K-FAC factorisation, and GPM / AlphaEdit (layer-wise input subspaces protecting 95,842 directions, Task A 0.958)]({{ '/assets/blog/fisher-geometry-forgetting/fisher-projection-family.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*How the projection methods relate. Exact Fisher projection keeps a small number of eigenvectors of the whole Fisher. OGD keeps every gradient direction it has stored. The K-FAC view splits each layer's Fisher into an input part and an output part, and GPM protects every important input direction for all outputs at once, which is why it covers far more directions while storing far less.*

Gradient Projection Memory (GPM; [Saha, Garg & Roy, 2021](https://arxiv.org/abs/2103.09762)) applies the same idea in activation space, one layer at a time. For a layer $$y = Wx$$, let $$U_A$$ contain the top-$$k$$ left singular vectors of Task A's inputs $$X_A$$ (enough to hold 99% of the energy), and project every update from the right:

$$
\Delta W_{\text{proj}} = \Delta W\,(I - U_AU_A^\top), \qquad \Delta W_{\text{proj}}\,U_A = \Delta W\,U_A - \Delta W\,U_A\underbrace{U_A^\top U_A}_{I} = 0 .
$$

Writing a Task A input as $$x_A = U_Ac + r$$, where $$r$$ is a small residual, gives $$(W + \Delta W_{\text{proj}})x_A = Wx_A + \Delta W_{\text{proj}}r$$. The layer's outputs on old data can change only through the discarded 1% of the energy. Because the first layer's outputs on Task A barely change, the second layer's inputs barely change either, and the same argument carries up the network. The memory cost is $$d_{\text{in}}\times k$$ per layer. In K-FAC terms, every permitted update lies where $$A_\ell$$ has near-zero eigenvalues, so it carries near-zero curvature.

![A plane of Task A inputs in a 3D input space, with one row of a Task B weight update as an arrow leaving the plane; the arrow splits into an in-plane part, which would change Task A's outputs and is removed, and an orthogonal part, which is kept because it is invisible to Task A]({{ '/assets/blog/fisher-geometry-forgetting/nullspace-projection.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The red plane contains the inputs that Task A sends into one layer. The yellow arrow is one row of the update that Task B training wants to apply. It splits into two parts: the red part lies inside the plane and would change Task A's outputs, so the projection deletes it, while the green part points straight out of the plane, cannot affect any Task A input, and is kept. The animation is the projection formula above, drawn in three dimensions.*

### Null-space projection on the full network

The function `activation_bases` computes $$U_A$$ for each layer from 2,000 Task A images. The hook `null_space_hook` replaces every gradient with `grad - (grad @ U) @ U.T`, which equals $$\nabla_W(I - U_AU_A^\top)$$. The multiplication is on the right because PyTorch stores $$W$$ with shape (out, in). Momentum also remains in the null space, since the momentum buffer is a sum of projected gradients. The cell then measures how much of each update lies inside $$U_A$$ and how far each layer's output moves on held-out Task A test images.

```python
@torch.no_grad()
def activation_bases(model: MLP, x: torch.Tensor, threshold: float = ENERGY) -> list[torch.Tensor]:
    """Per layer: top-k left singular vectors of the Task A inputs holding `threshold` of the energy."""
    _, acts = model(x, return_acts=True)
    bases = []
    for a in acts:
        U, sv, _ = torch.linalg.svd(a.T, full_matrices=False)      # a.T: (in_dim, n_samples)
        k = int(((sv**2).cumsum(0) / (sv**2).sum() < threshold).sum()) + 1
        bases.append(U[:, :k])
    return bases

def null_space_hook(bases: list[torch.Tensor]):
    """grad_W <- grad_W (I - U U^T): updates can no longer touch Task A's input subspace."""
    def hook(model: MLP) -> None:
        for layer, U in zip(model.layers, bases):
            layer.weight.grad -= (layer.weight.grad @ U) @ U.T
    return hook

bases_A = activation_bases(model_A, XA_tr[:2000])
results["null-space projection"] = train(copy.deepcopy(model_A), XB_tr, y_train, grad_hook=null_space_hook(bases_A))
with torch.no_grad():
    _, acts_te = model_A(XA_te, return_acts=True)
    for l, U in enumerate(bases_A):
        W0 = model_A.layers[l].weight
        dW_sgd, dW_proj = (m.layers[l].weight - W0 for m in (model_SGD, results["null-space projection"]))
        out_change = (acts_te[l] @ dW_proj.T).norm() / (acts_te[l] @ W0.T).norm()
        print(f"layer {l + 1}: k={U.shape[1]:3d}/{U.shape[0]} | ||dW U||/||dW||  SGD {(dW_sgd @ U).norm() / dW_sgd.norm():.3f}"
              f"  projected {(dW_proj @ U).norm() / dW_proj.norm():.1e} | Task A output change {out_change:.3f}")
print(f"\n{'method':>22} {'Task A acc':>11} {'Task B acc':>11} {'average':>8}")
for name, m in results.items():
    a, b_ = accuracy(m, XA_te, y_test), accuracy(m, XB_te, y_test)
    print(f"{name:>22} {a:11.3f} {b_:11.3f} {(a + b_) / 2:8.3f}")
```
```text
layer 1: k=254/784 | ||dW U||/||dW||  SGD 0.573  projected 1.0e-06 | Task A output change 0.034
layer 2: k=118/256 | ||dW U||/||dW||  SGD 0.808  projected 1.9e-06 | Task A output change 0.034
layer 3: k= 61/256 | ||dW U||/||dW||  SGD 0.751  projected 2.1e-06 | Task A output change 0.010

                method  Task A acc  Task B acc  average
             plain SGD       0.778       0.957    0.868
      EWC, true Fisher       0.957       0.953    0.955
 EWC, empirical Fisher       0.956       0.957    0.956
 null-space projection       0.958       0.956    0.957
```

These numbers answer the question raised by the first experiment. Under plain SGD, 57%, 81% and 75% of each layer's update norm lies inside Task A's input subspace, and that component is what causes the forgetting. Under projection the same ratio is $$10^{-6}$$. Outputs on held-out Task A images still move by 3.4%, 3.4% and 1.0%; this drift is the residual term $$\Delta W_{\text{proj}}r$$, the network's counterpart of the 2.25 left over in the toy problem. Projection keeps Task A at 0.958, exactly its accuracy before Task B, and learns Task B to 0.956, with diagonal EWC within a point of both. On a two-task problem of this kind, soft and hard protection perform equally well. The next experiment separates them.

## When new classes arrive, soft penalties break down

[Van de Ven & Tolias (2019)](https://arxiv.org/abs/1904.07734) distinguish three continual-learning scenarios. In *task-incremental* learning, the model is told which task each input belongs to. In *domain-incremental* learning, the label set stays fixed while the inputs shift, as in Permuted MNIST. In *class-incremental* learning, new classes are added to a single shared output layer. The last scenario is the realistic one for a deployed classifier, and it is where they found regularisation methods such as EWC breaking down.

Split-MNIST makes the scenario concrete. Task A covers digits 0 to 4, Task B covers digits 5 to 9, and both share one 10-way output layer. Training on Task B pushes the logits of classes 5 to 9 upward for every input, and nothing in the Task B loss prevents them from overtaking classes 0 to 4 on old images.

The Fisher analysis predicts which method will notice this. At the Task A optimum, classes 5 to 9 receive near-zero probability on Task A images, so their entries in $$\operatorname{diag}(p) - pp^\top$$ are approximately $$p_c\approx 0$$. This is the loophole identified earlier: EWC sees little reason to protect the weights that drive those logits, and the damage appears only once the logits overtake, well outside the region where the quadratic approximation holds. Projection does not rely on that approximation. It enforces $$\Delta W x_A \approx 0$$ for every output row, so all ten logits on Task A inputs stay close to their original values.

### Split-MNIST with a single shared head

A fresh model learns digits 0 to 4 and then digits 5 to 9 under four update rules: plain SGD, diagonal EWC (true Fisher, same $$\lambda$$), null-space projection, and experience replay ([Rolnick et al., 2018](https://arxiv.org/abs/1811.11682)). The replay buffer holds 102 Task A images (2% of Task A's training data), and 32 of them are mixed into every training batch. The histograms show what each model predicts on the test images of digits 0 to 4.

```python
a_tr, b_tr, a_te, b_te = y_train < 5, y_train >= 5, y_test < 5, y_test >= 5
ci_A = train(MLP(seed=1), X_train[a_tr], y_train[a_tr])
XA_ci, yA_ci = X_train[a_tr], y_train[a_tr]
n_buf = int(0.02 * len(XA_ci))                                 # 2% replay budget
ci = {
    "plain SGD": {},
    "EWC, true Fisher": {"penalty": ewc_penalty(diag_fisher(ci_A, XA_ci[:1000]), ci_A, LAM)},
    "null-space projection": {"grad_hook": null_space_hook(activation_bases(ci_A, XA_ci[:2000]))},
    f"replay ({n_buf} stored)": {"replay": (XA_ci[:n_buf], yA_ci[:n_buf])},
}
fig, axes = plt.subplots(1, 4, figsize=(13, 3), sharey=True)
print(f"after Task A: digits 0-4 acc {accuracy(ci_A, X_test[a_te], y_test[a_te]):.3f}")
print(f"{'method':>22} {'0-4 acc':>8} {'5-9 acc':>8} {'all 10':>7}")
for ax, (name, kw) in zip(axes, ci.items()):
    m = train(copy.deepcopy(ci_A), X_train[b_tr], y_train[b_tr], **kw)
    print(f"{name:>22} {accuracy(m, X_test[a_te], y_test[a_te]):8.3f} "
          f"{accuracy(m, X_test[b_te], y_test[b_te]):8.3f} {accuracy(m, X_test, y_test):7.3f}")
    with torch.no_grad():
        pred = m(X_test[a_te]).argmax(-1)
    ax.bar(range(10), torch.bincount(pred, minlength=10).numpy(), color=["tab:green"] * 5 + ["tab:red"] * 5)
    ax.set(title=name, xlabel="predicted class", xticks=range(10))
axes[0].set_ylabel("count on digit 0-4 test images")
plt.tight_layout(); plt.show()
```
```text
after Task A: digits 0-4 acc 0.985
                method  0-4 acc  5-9 acc  all 10
             plain SGD    0.000    0.948   0.461
      EWC, true Fisher    0.241    0.964   0.592
 null-space projection    0.857    0.896   0.876
   replay (102 stored)    0.646    0.955   0.796
```
![Output of cell 10]({{ '/assets/blog/fisher-geometry-forgetting/cell-10-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Every panel uses the same test images, all showing digits 0 to 4. Green bars count predictions of an old class and red bars count predictions of a new class, so a model that still remembers Task A should have mostly green bars. Plain SGD has none, EWC has only a few, and projection keeps most of them.*

Plain SGD scores 0.000 on the old digits, and its histogram contains no green bars at all. EWC recovers 0.241, but new classes still dominate its predictions, and digits 3 and 4 are almost never predicted. Replay reaches 0.646 on the old digits and 0.955 on the new ones. Projection performs best on the old digits, at 0.857, and pays for it on the new ones, with 0.896 against 0.948 to 0.964 for the other three methods, because the new classes must be learned in whatever subspace remains. The class-incremental setting is often presented as the case that defeats geometric protection. Here it defeats the soft version, while the hard version holds up because it never depends on the local quadratic. The result should be read with care, since it comes from a single task pair and a single threshold. With more classes, the directions Task B needs are more likely to overlap with protected ones.

## The cost of remembering

The other side of the stability-plasticity dilemma is the ability to keep learning, and in Fisher terms it is the same quantity viewed from the opposite direction. Each layer has a fixed input dimension, and every direction reserved for one task is unavailable to the next. A method that never forgets must therefore eventually stop learning, unless it releases protected directions or adds capacity.

### Eight tasks in a row

After each task, `grow_bases` measures how much of the new task's activation energy the existing basis $$U$$ already captures, adds just enough singular directions of the residual $$R - UU^\top R$$ to reach 99%, and re-orthonormalises the result with a QR decomposition. Eight permuted-MNIST tasks are run in sequence, once with GPM and once with plain SGD, and after each task the cell records the free dimensions in every layer, the accuracy on the newest task and the accuracy on task 1.

```python
@torch.no_grad()
def grow_bases(model: MLP, x: torch.Tensor, bases: list[torch.Tensor], threshold: float = ENERGY) -> list[torch.Tensor]:
    """GPM update: add just enough new directions that old + new bases capture `threshold` of this task's energy."""
    _, acts = model(x, return_acts=True)
    new_bases = []
    for a, U in zip(acts, bases):
        R = a.T
        total, captured = (R**2).sum(), ((U.T @ R) ** 2).sum()
        Ur, sv, _ = torch.linalg.svd(R - U @ (U.T @ R), full_matrices=False)
        k = int(((captured + (sv**2).cumsum(0)) / total < threshold).sum()) + 1 if captured / total < threshold else 0
        new_bases.append(torch.linalg.qr(torch.cat([U, Ur[:, :k]], 1))[0] if k else U)
    return new_bases

perms = [torch.arange(784)] + [torch.randperm(784) for _ in range(7)]
gpm, sgd = MLP(seed=2), MLP(seed=2)
bases = [torch.zeros(d, 0) for d in (784, 256, 256)]
rows = []
for t, pm in enumerate(perms):
    hook = null_space_hook(bases) if t > 0 else None
    gpm = train(gpm, X_train[:, pm], y_train, grad_hook=hook)
    sgd = train(sgd, X_train[:, pm], y_train)
    bases = grow_bases(gpm, X_train[:2000, pm], bases)
    free = [U.shape[0] - U.shape[1] for U in bases]
    acc = lambda m, i: accuracy(m, X_test[:, perms[i]], y_test)
    rows.append((t + 1, *free, acc(gpm, t), acc(gpm, 0), acc(sgd, t), acc(sgd, 0)))
print(f"{'task':>4} {'free L1':>7} {'free L2':>7} {'free L3':>7} | {'GPM new':>7} {'GPM task1':>9} | {'SGD new':>7} {'SGD task1':>9}")
for r in rows:
    print(f"{r[0]:4d} {r[1]:7d} {r[2]:7d} {r[3]:7d} | {r[4]:7.3f} {r[5]:9.3f} | {r[6]:7.3f} {r[7]:9.3f}")
rows = np.array(rows)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for j, name in enumerate(["layer 1 (784)", "layer 2 (256)", "layer 3 (256)"]):
    axes[0].plot(rows[:, 0], rows[:, 1 + j] / [784, 256, 256][j], "o-", label=name)
axes[0].set(title="Free (unprotected) fraction of each layer's input space", xlabel="after task", ylabel="free fraction", ylim=(0, 1.05))
axes[1].plot(rows[:, 0], rows[:, 4], "o-", label="GPM: newest task"); axes[1].plot(rows[:, 0], rows[:, 5], "s--", label="GPM: task 1")
axes[1].plot(rows[:, 0], rows[:, 6], "o-", label="SGD: newest task"); axes[1].plot(rows[:, 0], rows[:, 7], "s--", label="SGD: task 1")
axes[1].set(title="Stability bought with plasticity", xlabel="after task", ylabel="test accuracy")
axes[0].legend(); axes[1].legend(); plt.tight_layout(); plt.show()
```
```text
task free L1 free L2 free L3 | GPM new GPM task1 | SGD new SGD task1
   1     530     143     196 |   0.956     0.956 |   0.956     0.956
   2     347     112     161 |   0.954     0.956 |   0.953     0.859
   3     226      90     138 |   0.951     0.955 |   0.953     0.658
   4     147      73     120 |   0.942     0.955 |   0.951     0.517
   5      93      58     105 |   0.933     0.954 |   0.947     0.498
   6      62      45      91 |   0.920     0.953 |   0.952     0.400
   7      44      35      77 |   0.903     0.951 |   0.952     0.341
   8      32      28      61 |   0.888     0.953 |   0.949     0.296
```
![Output of cell 11]({{ '/assets/blog/fisher-geometry-forgetting/cell-11-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the share of each layer's input space that is still free for learning, which shrinks with every task GPM protects. Right: accuracy on the newest task (solid lines) and on the first task (dashed lines). Plain SGD keeps learning new tasks but steadily forgets task 1. GPM never forgets task 1, but it gradually gets worse at learning new tasks as its free space runs out.*

The two methods trade places. Plain SGD learns every task to about 0.95 but forgets task 1, whose accuracy falls from 0.956 to 0.859, 0.658 and eventually 0.296. GPM holds task 1 at 0.953 throughout, while its accuracy on the newest task declines from 0.956 to 0.888 as the free dimensions are used up. Layer 1 goes from 530 free directions to 32 of 784, layer 2 from 143 to 28 of 256, and layer 3 from 196 to 61 of 256.

Layer 1 also adds fewer new directions with each task (254, 183, 121, 79, 54, 31, 18 and 12). The later tasks do not need less room. The protected basis already covers most of any new input, so most of each new task's activation energy falls in directions it is not allowed to change. By the time task 8 arrives, only 44 free pixel directions remain.

The same geometry that explains forgetting therefore also sets the price of preventing it. The price is paid in directions, and a network has a finite number of them. Protecting less, releasing directions that matter little, adding capacity and mixing in replay are all different positions on the same trade-off.

## From MNIST to editing language models

The projection used above is close to what current knowledge-editing methods do inside large language models. Locate-then-edit methods such as MEMIT ([Meng et al., 2022](https://arxiv.org/abs/2210.07229)) treat the output matrix of a transformer's feed-forward block as a key-value memory. The activation after the nonlinearity acts as a key $$k$$, $$v = W_{\text{out}}k$$ is the corresponding value, and a fact is stored as one key-value pair, edited by solving $$(W_{\text{out}} + \Delta W)k_{\text{new}} \approx v_{\text{new}}$$. AlphaEdit ([Fang et al., 2024](https://arxiv.org/abs/2410.02355), ICLR 2025) projects $$\Delta W$$ onto the null space of the keys $$K_0$$ of the knowledge to be preserved, so that $$(W_{\text{out}} + \Delta W_{\text{proj}})K_0 = W_{\text{out}}K_0$$. In the notation of this post, $$K_0$$ plays the role of $$X_A$$ and an edit plays the role of a Task B update. The paper reports that the projection substantially reduces the damage caused by long sequences of edits.

Why the method works is still debated, and the positions map onto the experiments above:

- BetaEdit ([Liu et al., 2026](https://arxiv.org/abs/2605.09285)) attributes the remaining degradation to leakage through an approximate null space, comparable to the 1-3% output drift measured here.
- FisherEdit ([Yang et al., 2026](https://arxiv.org/abs/2610.25914)) attributes AlphaEdit's robustness mainly to regularisation of the update rather than to the projection, and replaces the projection with a Fisher-weighted penalty.
- [Wang et al. (2026, ICML)](https://arxiv.org/abs/2605.26670) attribute stability to correct accounting for the constraints that accumulate across edits.

Each position is, at bottom, a claim about how a weight change should be measured against the knowledge that has to be preserved.

![Side-by-side mapping: this post's null-space projection of a layer update against Task A inputs (left) is the same algebra as AlphaEdit projecting an FFN edit against the keys K_0 of preserved facts (right)]({{ '/assets/blog/fisher-geometry-forgetting/alphaedit-mapping.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The left side is the projection from this post: the inputs Task A uses define a subspace, and updates are kept out of it. The right side is AlphaEdit inside a language model: the keys of facts that must survive define the subspace, and edits are kept out of it. The dashed arrows connect the parts that play the same role.*

Similar considerations apply to an agent that must learn a new internal API, or to a controller whose sensors drift with wear. Both face the choice between retraining on all past data and constraining updates so that existing behaviour survives. These cases are offered as motivation only and are not tested here.

## Summary of the results

- Forgetting is well described by a quadratic form in the Fisher: $$\Delta\theta^\top H\Delta\theta = 0.85$$ against $$\Delta\theta^\top F\Delta\theta = 0.82$$ (Taylor check).
- The empirical Fisher preserves the shape of the true Fisher but not its scale; its trace falls to 0.953 → 0.488 → 0.001 of the true one (three-checkpoint comparison).
- The Fisher is highly concentrated, with 73 of 268,800 directions holding 90% of its trace (spectrum).
- A diagonal approximation misses tilted curvature (nine times more forgetting in two dimensions), although on two-task Permuted MNIST both EWC and projection recover Task A to about 0.957.
- Projecting out the 211 stiffest Fisher directions removes about 91% of the predicted forgetting but recovers Task A only to 0.915, while GPM's layer-wise projection protects 95,842 directions and keeps Task A at 0.958 (Fisher projection).
- Hard constraints survive damage that a local approximation cannot see: 0.857 on old classes against 0.241 for EWC (Split-MNIST).
- Protection costs plasticity: GPM keeps task 1 at 0.953 while accuracy on new tasks falls to 0.888 (eight-task stream).

## Choosing between the methods

| Method | Stores | Extra compute per step | Guarantee | Breaks when |
|---|---|---|---|---|
| Diagonal EWC | one Fisher value + anchor per weight ($$2P$$) | one elementwise term | none, soft | curvature is tilted; damage is non-local (class-incremental); Fisher scale changes across tasks |
| K-FAC Laplace | $$d_{\text{in}}^2 + d_{\text{out}}^2$$ per layer | small matmuls; occasional inverse or eigendecomposition | none, soft but correlation-aware | $$a$$ and $$g$$ are strongly dependent; cross-layer coupling matters |
| OGD | $$k$$ full gradient vectors ($$kP$$) | one projection in $$\mathbb{R}^P$$ | first-order, on stored directions | memory grows with tasks and model size |
| Exact Fisher projection | $$k$$ Fisher eigenvectors of length $$P$$ | two $$k\times P$$ matrix-vector products | predicted forgetting at most $$\tfrac12\lambda_{k+1}\lVert\Delta\theta\rVert^2$$ (local) | eigenvectors estimated from few samples; the Fisher changes as the weights move |
| GPM / AlphaEdit | $$d_{\text{in}}\times k$$ basis per layer | one $$d_{\text{in}}\times k$$ matmul per layer | outputs on old inputs fixed, up to the discarded energy | the free subspace runs out (eight-task stream); the approximate null space leaks |
| Experience replay | raw old examples | extra forward/backward on the buffer | none, rehearses the boundary directly | old data cannot be kept (privacy, licensing); a tiny buffer overfits |

![Map of continual-learning methods: soft penalties (diagonal EWC, K-FAC Laplace) change the loss, hard projection (OGD, GPM/AlphaEdit) changes the update, replay changes the data, each with what it stores and where it fails]({{ '/assets/blog/fisher-geometry-forgetting/method-map.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The three families of methods side by side. Soft penalties change the loss, hard projection changes the update, and replay changes the training data. Each box lists what the method has to store, and the red boxes show where each approach runs into trouble.*

When old data can be kept, replay is the simplest baseline and combines well with the other methods. In the Split-MNIST experiment, projection outperformed a 102-image buffer on the old digits, but replay cost nothing on the new ones. When old data cannot be kept, hard projection is the better fit if existing behaviour must be preserved exactly (model editing, safety-critical operating regimes) and the remaining subspace can be monitored. A penalty based on the true Fisher is preferable when the model must remain plastic over a long stream of tasks and some drift is acceptable.

## Recent work

Curvature penalties have become more structured. Kronecker-factored Laplace penalties ([Ritter et al., 2018](https://arxiv.org/abs/1805.07810)) replace EWC's diagonal with per-layer K-FAC blocks. At the opposite extreme, [Wang et al. (2025, ICLR 2026)](https://arxiv.org/abs/2509.23593) observe that the per-sample gradients of diffusion models become nearly collinear at low signal-to-noise ratios, which makes the empirical Fisher effectively rank-1. They use this to build a very inexpensive rank-1 version of EWC, combined with replay.

In LLM editing, AlphaEdit has made null-space projection a standard component of sequential editing, and the 2026 follow-up work discussed above is now trying to separate how much of the benefit comes from the projection itself, from regularisation and from the bookkeeping of constraints.

For a broader view, [Guo et al. (2025)](https://arxiv.org/abs/2506.13045) survey continual learning for LLMs, multimodal models and diffusion models, and group methods into architecture-based, regularisation-based and replay-based families.

## Conclusion

Networks forget because gradient descent measures its steps with a ruler that does not match the old task. The old task responds through its Fisher information, which is close to zero in most directions, so there is usually room to learn something new without disturbing what is already known, provided the update is steered into that room. EWC builds the Fisher into the loss, and null-space projection removes the damaging component of each update outright. Both approaches spend a finite budget, since every protected direction is one that later tasks cannot use. Readers who want to explore further can change `ENERGY` in the spectrum cell and observe how the projection experiments respond, or replace the diagonal EWC penalty with a K-FAC penalty built from the `acts` and `sigs` that `fisher_factors` already returns.

## Further reading

- [Kirkpatrick et al., 2017](https://arxiv.org/abs/1612.00796): the EWC paper and its Laplace argument, best read together with [Huszár, 2017](https://arxiv.org/abs/1712.03847) on how the penalties should be combined across tasks.
- [Kunstner, Balles & Hennig, 2019](https://arxiv.org/abs/1905.12558): why squared gradients are not a measure of curvature.
- [Martens & Grosse, 2015](https://arxiv.org/abs/1503.05671) and [Martens, 2014](https://arxiv.org/abs/1412.1193): K-FAC, and why the Fisher equals the Gauss-Newton matrix for softmax outputs.
- [Saha, Garg & Roy, 2021](https://arxiv.org/abs/2103.09762): the activation-space projection and basis growth used in the projection experiments.
- [Fang et al., 2024](https://arxiv.org/abs/2410.02355): the same projection applied to editing facts in LLMs.
- [van de Ven & Tolias, 2019](https://arxiv.org/abs/1904.07734): why class-incremental results differ so much from the other scenarios.
