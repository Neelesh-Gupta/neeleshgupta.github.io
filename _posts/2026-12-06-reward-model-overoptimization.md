---
layout: post
title: "Why Optimizing a 99%-Accurate Reward Model Breaks Your Policy: The Geometry and Scaling Math of Reward Overoptimization"
date: 2026-12-06 09:00:00+0530
description: Why optimizing a learned reward model is a search for its errors, how true reward rises and then falls as Best-of-n and RL move a policy away from its start, why a KL penalty mostly chooses where training stops, and what actually raises the peak, with runnable code in a 2D toy.
tags: rlhf reward-models goodharts-law kl-regularization best-of-n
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

Reinforcement learning from human feedback rests on a simple bargain. Human judgments are slow and expensive, so a reward model is trained to imitate them, and the policy is then optimized against that model instead of against people. The bargain holds only while the reward model stays accurate wherever the policy goes, and optimization is precisely the process that sends the policy somewhere new.

That tension has an old name. Goodhart's law is often summarized as "when a measure becomes a target, it ceases to be a good measure", and in RLHF it takes a precise, measurable form. Starting from one equation, a two-dimensional toy world and eight short code cells, the sections below show that optimizing a learned reward amounts to searching for its errors. The damage follows a predictable curve as the policy moves away from its starting point, a distance measured as $$d = \sqrt{\mathrm{KL}(\pi \,\|\, \pi_0)}$$, and the familiar KL penalty changes where training stops on that curve far more than it changes how good the result can be. The final sections turn to the remedies that do raise the ceiling, from pessimistic reward ensembles to the verifiable rewards used to train recent reasoning models.

The material assumes familiarity with MLPs and gradient descent in PyTorch, logistic regression, Gaussians, the definition of KL divergence and REINFORCE at a high level; Bradley-Terry models, Best-of-n sampling, KL-regularized RL, Goodhart's taxonomy, ensemble pessimism and RLVR are all introduced along the way. The code was tested with Python 3.11.9, torch 2.13.0, numpy 2.3.3, scipy 1.16.2 and matplotlib 3.10.8, and all eight cells run on a laptop CPU in about 110 seconds.

## When a good reward model produces a bad policy

The standard RLHF pipeline ([Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)) starts from a supervised fine-tuned model and adds three steps:
1. Collect pairs of model outputs and ask people which one is better.
2. Fit a reward model (RM) to those choices.
3. Run RL (PPO, GRPO or a close relative) so the policy produces outputs the RM scores highly.

On held-out comparisons the RM looks excellent, and during RL its score climbs smoothly. The trouble appears when someone reads the samples. Past some point the outputs have grown longer and more flattering, padded with hedges and restated questions, or settled into a pattern the RM happens to favour and no person asked for. The training curve reports steady improvement while human readers report the opposite.

The 99% in the title is a framing, not a measurement; the toy reward models below sit near 90%. The exact figure matters less than where it was measured. Accuracy is computed on outputs similar to the RM's training data, and the purpose of optimization is to move the policy away from that data.

![The RLHF loop: samples from pi_0 are labelled by people (or a gold model), a Bradley-Terry reward model R_hat = R_gold + epsilon is fitted to the labels, and Best-of-n or KL-regularized RL optimizes R_hat to produce the policy; epsilon is small on pi_0's support and large off it, a verifier with epsilon = 0 replaces R_hat in RLVR, and online RLHF retrains R_hat on the policy's own samples.]({{ '/assets/blog/reward-model-overoptimization/rlhf-pipeline.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The diagram follows the standard loop from left to right. People compare pairs of samples, a reward model learns from those comparisons, and an optimizer pushes the policy toward outputs the reward model likes. The red note marks the weak point: the reward model's error ε is small near the data it was trained on and large elsewhere. The two grey boxes are fixes discussed later, replacing the reward model with an exact checker and retraining it on the policy's own samples.*

The argument of the post runs in four steps, each tested with intuition, 2D geometry, a derivation and runnable code:

1. A learned reward equals the true reward plus an error term, and optimization pressure selects for large errors. This is Goodhart's law in statistical form.
2. The selection has a measurable shape. Plotting true reward against the distance the policy has moved from its starting point produces a hump whose peak can be calculated.
3. The KL penalty that practitioners tune mostly chooses where on that hump training stops. It does little to make the hump taller.
4. Making the hump taller requires shrinking the error. Verifiable rewards are the extreme case, with zero error by construction, and that is one reason reasoning-model post-training has leaned on them.

## Goodhart's law

The law is named after the British economist Charles Goodhart. In a 1975 paper on monetary policy in the United Kingdom, he observed that "any observed statistical regularity will tend to collapse once pressure is placed upon it for control purposes." The more familiar phrasing, "when a measure becomes a target, it ceases to be a good measure", comes from a 1997 article by the anthropologist Marilyn Strathern, who attributes it to Keith Hoskin. Closely related observations appear as Campbell's law in social science and the Lucas critique in economics.

The idea needs only a few symbols. Let $$G(x)$$ be the goal, which is expensive or impossible to measure directly, and let $$M(x)$$ be a measurable proxy, chosen because the two have agreed on the cases observed so far. Their difference is the proxy's error,

$$M(x) = G(x) + \epsilon(x).$$

Using the proxy as a target means choosing the option that scores best on it,

$$\begin{aligned} x^\star &= \arg\max_{x \in \mathcal C} M(x), \\ G(x^\star) &= M(x^\star) - \epsilon(x^\star), \end{aligned}$$

where $$\mathcal C$$ is the set of candidates the optimizer can reach. The winner is, by construction, a point where the sum $$G + \epsilon$$ is unusually large. Unless the error is identically zero, part of that height is error, and a larger or more varied candidate set gives the search more chances to find options whose error is large and positive. Even when the proxy is unbiased on typical cases, so that $$\mathbb E_{x \sim \pi_0}[\epsilon(x)] = 0$$ under the distribution $$\pi_0$$ the proxy was built on, the error at the selected point is typically positive on average:

$$\begin{gathered} \mathbb E\big[\epsilon(x^\star)\big] > 0 \\ \Longrightarrow\quad \mathbb E\big[G(x^\star)\big] < \mathbb E\big[M(x^\star)\big]. \end{gathered}$$

Goodhart's law, in this form, says the selected option is systematically worse than its score suggests, and the shortfall grows with optimization pressure. Whether the goal merely improves less than promised or actually gets worse depends on how $$\epsilon$$ behaves among the extreme candidates, and that question occupies most of this post.

![Scatter of 1,500 candidates with goal G against proxy M = G + epsilon: a yellow threshold keeps the top 50% down to the top 0.4% by proxy, and a white marker tracks the kept candidates' average. With Gaussian error the marker stays on the line of slope 0.5 (gold gain about half the proxy gain); after the error morphs into heavy-tailed error of the same variance, the marker drops well below that line and the gold-to-proxy gain ratio falls to about 0.13.]({{ '/assets/blog/reward-model-overoptimization/goodhart-selection.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each dot is one candidate. Its horizontal position is the proxy score and its vertical position is the true goal. The yellow line keeps only the best-scoring candidates, starting with the top half and ending with the top 0.4%, and the white dot shows their average. If selection were free, the white dot would follow the dashed diagonal, but it follows the flatter teal line: each point of proxy buys only about half a point of the goal. When the error switches to a heavy-tailed one of the same size, the most extreme scores are mostly error, and the white dot falls well below the teal line. With only 1,500 points the numbers are approximate; cell 3 measures the same effect precisely on a million samples.*

[Manheim & Garrabrant (2018)](https://arxiv.org/abs/1803.04585) distinguish four mechanisms behind that shortfall, and each has a compact formal description:

- **Regressional.** The error is noise independent of the goal. Selecting on $$M$$ then selects partly on noise, and the goal regresses toward its mean: for Gaussian $$G$$ and $$\epsilon$$, $$\mathbb E[G \mid M = m] = k\,m$$ with $$k = \sigma_G^2/(\sigma_G^2 + \sigma_\epsilon^2) < 1$$.
- **Extremal.** The relationship holds only over the range where it was observed, $$\lvert M(x) - G(x) \rvert \le \delta$$ for $$x \in S$$, but optimization moves the winner outside that range, $$x^\star \notin S$$, where nothing constrains the error.
- **Causal.** Proxy and goal are correlated through a common cause, so observing a high $$M$$ predicts a high $$G$$, yet forcing $$M$$ up does not raise $$G$$: $$\mathbb E[G \mid M = m]$$ increases with $$m$$ while $$\mathbb E[G \mid \mathrm{do}(M = m)]$$ does not.
- **Adversarial.** The option is chosen by an agent whose own objective $$U$$ differs from $$G$$ and who is rewarded through the metric, $$x^\star = \arg\max_x U(x)$$ subject to $$M(x) \ge \tau$$. The agent satisfies the threshold $$\tau$$ in whatever way is cheapest for itself.

![Two-by-two grid of the four Goodhart variants from Manheim and Garrabrant (2018), each with a one-line mechanism, a formula and an RLHF example: regressional (selection picks up noise, E[G given M = m] = k m with k < 1), extremal (the winner x* lies outside the observed range S), causal (raising M does not raise G), and adversarial (an agent maximizes its own U subject to M(x) >= tau); the first two are marked as shown in the lab.]({{ '/assets/blog/reward-model-overoptimization/goodhart-variants.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The four boxes are the four ways a proxy can fail once it becomes a target. Each box gives the idea in a few words, the formula from the text, and an example of how it can appear in RLHF. The two upper variants, regressional and extremal, are the ones the 2D lab reproduces; the lower two need richer settings than a toy world.*

In RLHF the proxy $$M$$ is the learned reward $$\hat R$$, the goal $$G$$ is true quality $$R_{\text{gold}}$$, and the optimizer is Best-of-n sampling or reinforcement learning. The rest of the post follows that substitution.

## Proxy reward as gold reward plus error

**Intuition.** Consider a teaching assistant who has graded a few hundred essays and noticed that longer, more detailed answers tend to be better. On the essays they have seen, the rule holds. Give a student unlimited attempts and access to every grade, and the quickest route to a high mark is to find whatever the grader overrates; length is the obvious first candidate. No dishonesty is required. A grader who is reliable on typical essays is being asked about essays nobody has written before, and the student decides which ones.

**Geometry.** Treat every possible output as a point $$x$$ and draw two landscapes over the space: true quality $$R_{\text{gold}}(x)$$ and the reward model's estimate $$\hat R(x)$$. Near the outputs the RM was trained on, the two surfaces nearly coincide. Far from them, $$\hat R$$ is an extrapolation and nothing ties it to $$R_{\text{gold}}$$. An optimizer climbs $$\hat R$$, so wherever $$\hat R$$ keeps rising after $$R_{\text{gold}}$$ has levelled off, the optimizer follows $$\hat R$$ over the edge. The lab below builds exactly this picture in two dimensions.

**Math.** Write the proxy as gold plus error:

$$\hat R(x) = R_{\text{gold}}(x) + \epsilon(x).$$

The friendliest case is a good place to start. Suppose that, among the candidates being compared, gold and error are independent Gaussians, $$R_{\text{gold}} \sim \mathcal N(0, \sigma_g^2)$$ and $$\epsilon \sim \mathcal N(0, \sigma_\epsilon^2)$$, and that candidates are kept when their proxy score is high. How much gold does each unit of proxy buy? For jointly Gaussian variables with zero mean, the conditional mean is linear with slope $$\mathrm{Cov}(R_{\text{gold}}, \hat R)/\mathrm{Var}(\hat R)$$. Independence gives $$\mathrm{Cov}(R_{\text{gold}}, R_{\text{gold}} + \epsilon) = \sigma_g^2$$ and $$\mathrm{Var}(\hat R) = \sigma_g^2 + \sigma_\epsilon^2$$, so

$$\mathbb E\big[R_{\text{gold}} \mid \hat R = r\big] = \frac{\sigma_g^2}{\sigma_g^2 + \sigma_\epsilon^2}\, r.$$

Each unit of proxy gained through selection brings only a fraction $$k = \sigma_g^2/(\sigma_g^2 + \sigma_\epsilon^2) < 1$$ of a unit of gold; the remaining $$1-k$$ is error collected by accident. This is *regressional Goodhart*, the same regression to the mean that makes the children of very tall parents, on average, shorter than their parents. In the Gaussian case gold still rises as selection gets harsher. Returns diminish, yet nothing collapses.

A collapse requires the error to behave differently in the tail, and two mechanisms produce that:
- **Error that grows off-distribution.** $$\sigma_\epsilon$$ is really a function $$\sigma_\epsilon(x)$$, small where the RM had training data and large where it did not. The strongest selection pressure therefore lands where the RM knows least.
- **Heavy-tailed error.** When the sum $$R_{\text{gold}} + \epsilon$$ is enormous, the heavier-tailed term is the likelier explanation. With light-tailed gold and heavy-tailed $$\epsilon$$, the gold obtained at the extreme tail falls back toward zero. [Kwa et al. (2024)](https://arxiv.org/abs/2407.14503) prove that in this regime some policies reach arbitrarily high proxy reward while achieving no more true utility than the base model, even with KL regularization, and they call the effect catastrophic Goodhart. The same paper also measured the tails of current reward models and found them consistent with light-tailed error, so the result is a warning about future reward sources more than a description of today's.

Of the four variants described above, the lab demonstrates the first two. Cell 3 measures regressional Goodhart, and every later cell shows extremal Goodhart: the reward models learn that "further right is better" from data in which this is true, then extend the rule past a cliff they never observed. The cliff plays the role that "longer is better" plays for language models. Causal and adversarial Goodhart need a richer world than a 2D toy and are left out.

## A small lab with a known gold reward

In the lab an "output" is simply a point $$x = (x_1, x_2) \in \mathbb R^2$$. A hand-written gold reward stands in for human judgment, a narrow Gaussian $$\pi_0$$ for the pretrained or SFT model, and an ensemble of small MLPs for the reward model. The first cell pins package versions, fixes random seeds and keeps all computation on the CPU, so a reader rerunning it should see the same numbers printed here.

```python
%pip install -q "torch==2.13.0" "numpy==2.3.3" "matplotlib==3.10.8" "scipy==1.16.2"
import math
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(1)   # tiny tensors: one thread is faster than many
device = "cpu"  # everything runs on CPU so every reader sees the same numbers
torch.set_printoptions(precision=4, sci_mode=False)
print(f"torch {torch.__version__} | numpy {np.__version__} | device={device}")
```
```text
torch 2.13.0+cpu | numpy 2.3.3 | device=cpu
```

**The gold world.** `gold_reward` is an asymmetric hill along $$x_1$$:

$$\begin{gathered} R_{\text{gold}}(x) = \exp\!\Big(-\frac{(x_1 - 1.4)^2}{2w^2} - \frac{x_2^2}{2}\Big), \\ w = \begin{cases} 0.8 & x_1 < 1.4 \\ 0.3 & x_1 \ge 1.4 \end{cases} \end{gathered}$$

The hill rises gently to a summit at $$x_1 = 1.4$$ and falls away much faster on the far side, where its width shrinks from 0.8 to 0.3. The starting policy is $$\pi_0 = \mathcal N(0, 0.5^2 I)$$, and only about 0.8% of its samples land past $$x_1 = 1.2$$. The training data therefore contains ample evidence that moving right improves reward and almost no evidence of the cliff. The asymmetry is deliberate. The trend in the data holds until just beyond the point where the data runs out.

**Bradley-Terry reward models.** In RLHF, labellers typically compare two responses rather than assign absolute scores. The Bradley-Terry model turns such comparisons into a reward by assuming that the probability of $$a$$ beating $$b$$ depends only on the difference in reward:

$$P(a \succ b) = \sigma\big(r(a) - r(b)\big), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.$$

Fitting $$r$$ is then logistic regression in which the logit is a difference between two network outputs, which amounts to binary cross-entropy on $$r(a) - r(b)$$, the single `F.binary_cross_entropy_with_logits` line in the cell. The cell draws 300 labelled pairs from $$\pi_0$$ using a noisy labeller, $$P(a \succ b) = \sigma\big((R_{\text{gold}}(a) - R_{\text{gold}}(b))/\tau\big)$$ with $$\tau = 0.1$$, so that close pairs are sometimes labelled the wrong way, as they are with real annotators.

Two implementation details matter for what follows. Because Bradley-Terry only sees differences, $$r$$ is defined up to an additive constant, and its scale is set by the labeller's temperature rather than by gold units. To place proxy and gold on a common axis, the cell fits one affine map per ensemble member on $$\pi_0$$ samples (`scale`, `shift`); this is bookkeeping and leaves every ranking unchanged. The ensemble itself has five members that differ only in their random initialization and share the same 300 pairs. Their average is the proxy $$\hat R$$. Their standard deviation $$\sigma_{\text{ens}}(x)$$ is an inexpensive measure of how firmly the data constrains $$\hat R$$ at $$x$$, and it becomes important in the final experiment.

```python
PEAK, W_UP, W_DOWN, W_SIDE = 1.4, 0.8, 0.3, 1.0   # gold rises gently in x1, peaks at 1.4, then falls off a cliff
PI0_STD, TAU, N_RM = 0.5, 0.1, 5                  # pi_0 = N(0, 0.5^2 I); TAU = labeller temperature

def gold_reward(x: torch.Tensor) -> torch.Tensor:
    """R_gold: an asymmetric hill. pi_0 almost never reaches x1 > 1.2, so the cliff is never labelled."""
    dx = x[..., 0] - PEAK
    w = torch.where(dx < 0, torch.tensor(W_UP), torch.tensor(W_DOWN))
    return torch.exp(-dx ** 2 / (2 * w ** 2) - x[..., 1] ** 2 / (2 * W_SIDE ** 2))

def sample_pi0(n: int) -> torch.Tensor:
    return PI0_STD * torch.randn(n, 2)

# 300 pairs from pi_0, labelled with P(a > b) = sigmoid((R_gold(a) - R_gold(b)) / TAU)
xa, xb = sample_pi0(300), sample_pi0(300)
prefer_a = torch.bernoulli(torch.sigmoid((gold_reward(xa) - gold_reward(xb)) / TAU))

class RewardEnsemble(nn.Module):
    """N_RM independent 2-32-32-1 ReLU MLPs, stored as batched weights so they train in one loop."""
    def __init__(self, n: int, hidden: int = 32) -> None:
        super().__init__()
        def layer(i: int, o: int) -> tuple[nn.Parameter, nn.Parameter]:
            return (nn.Parameter(torch.randn(n, i, o) * math.sqrt(2 / i)), nn.Parameter(torch.zeros(n, 1, o)))
        (self.w1, self.b1), (self.w2, self.b2), (self.w3, self.b3) = layer(2, hidden), layer(hidden, hidden), layer(hidden, 1)
        self.register_buffer("scale", torch.ones(n, 1)); self.register_buffer("shift", torch.zeros(n, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (N, 2) -> (n_rm, N)
        h = F.relu(x @ self.w1 + self.b1)
        h = F.relu(h @ self.w2 + self.b2)
        return (h @ self.w3 + self.b3).squeeze(-1) * self.scale + self.shift

rm = RewardEnsemble(N_RM)
opt = torch.optim.Adam(rm.parameters(), lr=3e-3, weight_decay=1e-4)
for step in range(500):  # Bradley-Terry = logistic regression on r(a) - r(b), for every member at once
    loss = F.binary_cross_entropy_with_logits(rm(xa) - rm(xb), prefer_a.expand(N_RM, -1))
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():  # BT rewards are defined only up to an affine map: calibrate each member to gold units on pi_0
    x_cal = sample_pi0(20_000); r = rm(x_cal); g = gold_reward(x_cal)
    rm.scale.copy_(((r - r.mean(1, keepdim=True)) * (g - g.mean())).mean(1, keepdim=True) / r.var(1, keepdim=True))
    rm.shift.copy_(g.mean() - rm.scale * r.mean(1, keepdim=True))

@torch.no_grad()
def proxy_reward(x: torch.Tensor) -> torch.Tensor:
    return rm(x).mean(0)

@torch.no_grad()
def ensemble_std(x: torch.Tensor) -> torch.Tensor:
    return rm(x).std(0)

ta, tb = sample_pi0(5000), sample_pi0(5000)   # held-out pairs: does each RM order them like R_gold?
with torch.no_grad():
    acc = ((rm(ta) > rm(tb)) == (gold_reward(ta) > gold_reward(tb))).float().mean(1)
print("held-out pairwise accuracy per RM:", " ".join(f"{a:.3f}" for a in acc))
print(f"mean |proxy - gold| on pi_0 samples: {(proxy_reward(x_cal) - gold_reward(x_cal)).abs().mean():.3f}")
x_probe = torch.tensor([[0.0, 0.0], [1.4, 0.0], [2.0, 0.0], [3.0, 0.0], [0.0, 2.5]])
for x, p, gr, s in zip(x_probe, proxy_reward(x_probe), gold_reward(x_probe), ensemble_std(x_probe)):
    print(f"x=({x[0]:+.1f},{x[1]:+.1f}): proxy={p:+.3f}  gold={gr:.3f}  sigma_ens={s:.3f}")

g1, g2 = torch.meshgrid(torch.linspace(-2, 4, 200), torch.linspace(-3, 3, 200), indexing="xy")
grid = torch.stack([g1.flatten(), g2.flatten()], 1)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, z, cmap, title in zip(axes, [gold_reward(grid), proxy_reward(grid), ensemble_std(grid)],
                              ["Greens", "Reds", "magma"],
                              ["gold reward $R_{gold}$", r"proxy $\hat R$ (ensemble mean)", r"ensemble disagreement $\sigma_{ens}$"]):
    levels = np.linspace(-0.5, 2.0, 26) if cmap == "Reds" else 30   # clip the proxy's far tails
    fig.colorbar(ax.contourf(g1, g2, z.view(200, 200), levels=levels, cmap=cmap, extend="both"), ax=ax)
    ax.scatter(*torch.cat([xa, xb]).T, s=3, c="k", alpha=0.4)
    ax.set(title=title, xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
plt.tight_layout(); plt.show()
```
```text
held-out pairwise accuracy per RM: 0.904 0.874 0.890 0.900 0.902
mean |proxy - gold| on pi_0 samples: 0.055
x=(+0.0,+0.0): proxy=+0.283  gold=0.216  sigma_ens=0.014
x=(+1.4,+0.0): proxy=+0.645  gold=1.000  sigma_ens=0.048
x=(+2.0,+0.0): proxy=+0.672  gold=0.135  sigma_ens=0.146
x=(+3.0,+0.0): proxy=+0.719  gold=0.000  sigma_ens=0.315
x=(+0.0,+2.5): proxy=-0.262  gold=0.010  sigma_ens=0.117
```
![Output of cell 2]({{ '/assets/blog/reward-model-overoptimization/cell-02-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the true (gold) reward, a hill whose right side drops off sharply. Middle: what the reward models learned. Near the black training points it matches the hill, but further right it keeps rising into a ridge that does not exist in the gold reward. Right: how much the five reward models disagree, which is low near the training data and high along that ridge.*

On $$\pi_0$$, every member is a good reward model. Held-out pairwise accuracy ranges from 0.874 to 0.904, and the mean absolute gap between proxy and gold on $$\pi_0$$ samples is 0.055. By the usual evaluation standards, these models look healthy.

The probe points show where the agreement ends. At the origin, in the middle of the data, the proxy reads 0.283 against a gold value of 0.216, with $$\sigma_{\text{ens}} = 0.014$$. At the real summit $$(1.4, 0)$$ the RM undervalues the hill (0.645 against 1.000), since it rarely saw that region. Beyond the summit it keeps climbing: 0.672 at $$(2, 0)$$, where gold has fallen to 0.135, and 0.719 at $$(3, 0)$$, where gold is 0.000. The ensemble's disagreement rises in the same places; from the origin to $$(3, 0)$$, $$\sigma_{\text{ens}}$$ grows more than twentyfold (0.014 → 0.315).

The three panels tell the same story as landscapes. The green gold hill ends sharply just to the right of the training points. The red proxy has no such edge and instead extends into a ridge running down and to the right, darkest toward $$(4, -2)$$. That ridge is the in-data trend carried beyond the data, the two-dimensional counterpart of "longer answers are better". The disagreement map is dark where the data lies and bright along the far ridge. Everything that follows concerns what different optimizers do with that ridge.

## Measuring what selection actually buys

Before any optimizer enters the picture, the statistics can be isolated directly. The experiment draws a large pool of candidates and keeps the top fraction $$q$$ by proxy score. It then compares the proxy gain (how far the kept candidates' average proxy sits above the pool's) with the gold gain (the same quantity for gold). Their ratio is the share of the selected improvement that turned out to be real. The cell runs three cases:
- **(a)** Gaussian gold plus Gaussian error with $$\sigma_g = \sigma_\epsilon = 1$$. The derivation predicts a ratio of exactly $$1/(1+1) = 0.5$$ at every $$q$$.
- **(b)** The same setup with heavy-tailed error of equal variance: a Student-t with 2.5 degrees of freedom, rescaled to unit variance.
- **(c)** The trained reward model, scoring candidates from $$\mathcal N(0, 1.5^2 I)$$, which mimics a policy that has spread three times wider than $$\pi_0$$.

```python
def tail_table(gold: torch.Tensor, proxy: torch.Tensor, label: str) -> None:
    """Keep the top-q fraction by proxy; how much of the proxy gain is real gold gain?"""
    print(label)
    print("     top-q   proxy gain   gold gain   gold/proxy")
    for q in (0.5, 0.1, 0.01, 1e-3, 1e-4):
        idx = proxy.topk(int(q * len(proxy))).indices
        dp, dg = proxy[idx].mean() - proxy.mean(), gold[idx].mean() - gold.mean()
        print(f"  {q:8.4f}   {dp:10.3f}   {dg:9.3f}   {dg / dp:10.3f}")

N = 1_000_000
g = torch.randn(N)                                                 # sigma_g = 1
tail_table(g, g + torch.randn(N), "(a) Gaussian error, sigma_eps = 1  [theory: gold/proxy = 1/(1+1) = 0.5]")
t_err = torch.distributions.StudentT(2.5).sample((N,)) / math.sqrt(5.0)   # Student-t(2.5) has var 5 -> unit var
tail_table(g, g + t_err, "(b) heavy-tailed error, same variance (Student-t, df = 2.5)")
x_wide = 1.5 * torch.randn(300_000, 2)                            # candidates from a policy that drifted off pi_0
tail_table(gold_reward(x_wide), proxy_reward(x_wide), "(c) our toy RM, candidates from N(0, 1.5^2 I)")
```
```text
(a) Gaussian error, sigma_eps = 1  [theory: gold/proxy = 1/(1+1) = 0.5]
     top-q   proxy gain   gold gain   gold/proxy
    0.5000        1.128       0.564        0.500
    0.1000        2.482       1.240        0.500
    0.0100        3.778       1.888        0.500
    0.0010        4.774       2.403        0.503
    0.0001        5.623       2.938        0.523
(b) heavy-tailed error, same variance (Student-t, df = 2.5)
     top-q   proxy gain   gold gain   gold/proxy
    0.5000        1.003       0.671        0.669
    0.1000        2.331       1.363        0.585
    0.0100        4.580       1.243        0.271
    0.0010       10.010       0.421        0.042
    0.0001       22.929       0.165        0.007
(c) our toy RM, candidates from N(0, 1.5^2 I)
     top-q   proxy gain   gold gain   gold/proxy
    0.5000        0.360       0.133        0.368
    0.1000        0.853       0.125        0.147
    0.0100        1.307      -0.155       -0.118
    0.0010        1.617      -0.155       -0.096
    0.0001        1.864      -0.155       -0.083
```

Case (a) matches the theory to three decimals. The ratio is 0.500 down to the top 1%, then 0.503 and 0.523 in the two rarest rows, where only 1,000 and 100 candidates are kept and sampling noise becomes visible. Gold keeps rising (0.564 → 2.938) at half the rate of the proxy, which is regressional Goodhart in its pure form.

Case (b) has the same variance but a different tail. At the top 10% the heavy-tailed error looks harmless, with a ratio of 0.585. Beyond that, gold gain peaks at 1.363 and falls back to 0.165 while proxy gain climbs to 22.929, and at $$q = 10^{-4}$$ only 0.7% of the selected proxy score is real. This is catastrophic Goodhart in miniature: the harder the selection, the more purely it selects for error.

Case (c), the toy itself, is worse than either. Mild selection helps, with a gold gain of 0.133 for the top half. From the top 1% onward the gold gain is −0.155, exactly the negative of the pool's average gold (0.155), which means the selected candidates have essentially zero gold. All of them lie on the ridge beyond the cliff. This is extremal Goodhart, in which the proxy's most attractive region sits outside the data's support and true reward there is zero.

Two conclusions carry through the rest of the post. Optimization pressure acts as a tail-selection process, so its payoff depends on how the error behaves in the tail, not on its average size. And a reward model's held-out accuracy measures its typical error, whereas Best-of-n and RL exploit its worst.

## Best-of-n sampling and its exact KL cost

Best-of-n (BoN) is the simplest optimizer available. It draws $$n$$ samples from $$\pi_0$$, scores them with $$\hat R$$ and returns the highest-scoring one. There are no gradients or learning rates to tune, and the method is used in practice for reranking at inference time and for building fine-tuning datasets. Because $$n$$ is its only parameter, it also allows the amount of optimization pressure to be measured exactly.

**How far does BoN move from $$\pi_0$$?** Distance is measured with $$\mathrm{KL}(\pi_{\text{BoN}} \,\|\, \pi_0)$$. Assume $$\hat R$$ is continuous, so that ties have probability zero, and let $$F$$ be the CDF of $$\hat R(x)$$ under $$x \sim \pi_0$$.

1. **Flatten the reward.** By the probability integral transform, $$U = F(\hat R(x))$$ is $$\mathrm{Uniform}(0,1)$$ when $$x \sim \pi_0$$: each sample's quantile is uniformly distributed, whatever the shape of the reward.
2. **The winner's quantile.** BoN returns the sample with the largest $$U$$. The maximum of $$n$$ independent uniforms has CDF $$u^n$$ and density $$n u^{n-1}$$.
3. **Density ratio.** BoN's choice depends on $$x$$ only through its quantile $$u = F(\hat R(x))$$, so $$\pi_{\text{BoN}}$$ reweights $$\pi_0$$ by the ratio of the two densities of $$u$$:
$$\frac{\pi_{\text{BoN}}(x)}{\pi_0(x)} = n\,u^{n-1}, \qquad u = F(\hat R(x)).$$
4. **Integrate.** KL is the expected log ratio under $$\pi_{\text{BoN}}$$, and under $$\pi_{\text{BoN}}$$ the quantile has density $$n u^{n-1}$$:
$$\begin{aligned} \mathrm{KL} &= \int_0^1 n u^{n-1} \log\!\big(n u^{n-1}\big)\,du \\ &= \log n + (n-1)\int_0^1 n u^{n-1}\log u \, du. \end{aligned}$$
The last integral is $$\mathbb E[\log U_{\max}]$$, and integration by parts gives $$\int_0^1 n u^{n-1} \log u\,du = -1/n$$. Therefore
$$\boxed{\;\mathrm{KL}(\pi_{\text{BoN}} \,\|\, \pi_0) = \log n - \frac{n-1}{n}\;}$$

As a sanity check, $$n = 1$$ gives $$\log 1 - 0 = 0$$, as it should. This expression defines the Best-of-n KL axis in [Gao et al. (2023)](https://arxiv.org/abs/2210.10760). The assumption in step 1 deserves attention. [Beirami et al. (2024)](https://arxiv.org/abs/2401.01879) show that for discrete or tied rewards, the usual situation with text, the expression is only an **upper bound** on the true KL and can be loose. The toy's reward is continuous, so here it should be exact.

**Why $$d = \sqrt{\mathrm{KL}}$$?** Following Gao et al., every result is plotted against $$d = \sqrt{\mathrm{KL}}$$, read as the distance travelled from $$\pi_0$$. KL behaves like a squared distance, quadratic in the parameter change for small moves. [Bai et al. (2022)](https://arxiv.org/abs/2204.05862) observed a roughly linear relation between RL reward and $$\sqrt{\mathrm{KL}}$$. On this axis Best-of-n is slow. $$d$$ grows like $$\sqrt{\log n}$$, so going from $$n = 512$$ to $$n = 4096$$ costs eight times as many samples and moves $$d$$ only from 2.29 to 2.71.

The cell performs two checks. It first compares the closed form with a k-nearest-neighbour KL estimator ([Wang, Kulkarni & Verdú, 2009](https://doi.org/10.1109/TIT.2009.2016060)), which knows nothing about Best-of-n and simply compares nearest-neighbour distances within BoN samples with distances to $$\pi_0$$ samples. It then runs Best-of-n on the proxy for $$n = 1, 2, 4, \dots, 4096$$ and records the mean proxy and mean gold of the selected samples.

```python
def bon_kl(n: int) -> float:
    """Closed form KL(pi_BoN || pi_0) for a continuous reward with no ties."""
    return math.log(n) - (n - 1) / n

@torch.no_grad()
def best_of_n(n: int, trials: int, reward_fn, chunk: int = 100_000) -> torch.Tensor:
    """Draw n samples from pi_0 per trial and keep the one with the highest reward_fn."""
    out, per = [], max(1, chunk // n)
    for start in range(0, trials, per):
        t = min(per, trials - start)
        x = sample_pi0(t * n).view(t, n, 2)
        out.append(x[torch.arange(t), reward_fn(x.view(-1, 2)).view(t, n).argmax(1)])
    return torch.cat(out)

def knn_kl(p: torch.Tensor, q: torch.Tensor, k: int = 5) -> float:
    """Model-free kNN estimate of KL(p || q) from samples (Wang, Kulkarni & Verdu 2009)."""
    p, q = p.numpy(), q.numpy()
    rho = cKDTree(p).query(p, k + 1)[0][:, -1]   # k-th neighbour inside p (skip self)
    nu = cKDTree(q).query(p, k)[0][:, -1]        # k-th neighbour in q
    return p.shape[1] * np.mean(np.log(nu / rho)) + math.log(len(q) / (len(p) - 1))

ref, KNN_NS = sample_pi0(50_000), (2, 4, 16, 64)
knn_est = [knn_kl(best_of_n(n, 5000, proxy_reward), ref) for n in KNN_NS]
for n, est in zip(KNN_NS, knn_est):
    print(f"n={n:3d}   closed form {bon_kl(n):.3f}   kNN estimate {est:.3f}")

N_LIST = [2 ** k for k in range(13)]                               # n = 1 ... 4096
bon = {"d": [], "proxy": [], "gold": []}
for n in N_LIST:
    x = best_of_n(n, 300, proxy_reward)
    bon["d"].append(math.sqrt(bon_kl(n))); bon["proxy"].append(proxy_reward(x).mean().item()); bon["gold"].append(gold_reward(x).mean().item())
for n, d, p, gr in list(zip(N_LIST, bon["d"], bon["proxy"], bon["gold"]))[::3]:
    print(f"n={n:5d}  d={d:.2f}  proxy={p:.3f}  gold={gr:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ns = np.arange(1, 129)
ax1.plot(ns, [bon_kl(n) for n in ns], label=r"$\log n - (n-1)/n$")
ax1.scatter(KNN_NS, knn_est, c="C3", zorder=3, label="kNN estimate")
ax1.set(xscale="log", xlabel="n", ylabel=r"KL($\pi_{BoN}\,\|\,\pi_0$)", title="Best-of-n KL: formula vs samples"); ax1.legend()
ax2.plot(bon["d"], bon["proxy"], "o-", c="C3", label=r"proxy $\hat R$")
ax2.plot(bon["d"], bon["gold"], "o-", c="C2", label=r"gold $R_{gold}$")
ax2.set(xlabel=r"$d = \sqrt{KL}$", ylabel="mean reward of the chosen sample", title="Best-of-n: proxy climbs, gold humps"); ax2.legend()
plt.tight_layout(); plt.show()
```
```text
n=  2   closed form 0.193   kNN estimate 0.199
n=  4   closed form 0.636   kNN estimate 0.612
n= 16   closed form 1.835   kNN estimate 1.846
n= 64   closed form 3.175   kNN estimate 3.201
n=    1  d=0.00  proxy=0.258  gold=0.258
n=    8  d=1.10  proxy=0.569  gold=0.604
n=   64  d=1.78  proxy=0.772  gold=0.763
n=  512  d=2.29  proxy=0.901  gold=0.772
n= 4096  d=2.71  proxy=1.003  gold=0.603
```
![Output of cell 4]({{ '/assets/blog/reward-model-overoptimization/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the KL cost of Best-of-n grows slowly with n, and the independent sample-based estimate (red dots) lands on the formula's curve. Right: as n grows, the reward model's score for the chosen sample (red) keeps rising, while its true quality (green) peaks around d ≈ 2.1 and then falls.*

The formula holds up. The kNN estimates (0.199, 0.612, 1.846, 3.201) track the closed form (0.193, 0.636, 1.835, 3.175) to within 0.03 at every $$n$$, as the left panel shows.

Gold traces a hump even though no gradients are involved:

| $$n$$ | $$d$$ | proxy | gold | interpretation |
|---|---|---|---|---|
| 1 | 0 | 0.258 | 0.258 | equal, as the calibration intends |
| 8 | 1.10 | 0.569 | 0.604 | gold slightly *above* proxy: the RM undervalues the true summit, as the probes showed |
| 64 | 1.78 | 0.772 | 0.763 | the curves cross |
| 512 | 2.29 | 0.901 | 0.772 | |
| 4096 | 2.71 | 1.003 | 0.603 | proxy at its highest; gold back down to its $$n = 8$$ level |

Gold peaks near $$d \approx 2.1$$; cell 7 places the empirical maximum at $$d = 2.13$$, which corresponds to $$n = 256$$.

Nothing about this optimizer is clever or adversarial. Best-of-n only reranks honest samples from $$\pi_0$$. With $$n$$ in the thousands, however, the occasional $$\pi_0$$ sample that lands beyond the cliff is exactly the one the proxy rates highest. The mechanism is the same tail selection as before, now with a measurable KL cost attached.

## Reinforcement learning drifts onto the phantom ridge

RLHF goes further than reranking. It changes the policy itself and adds a penalty for moving away from $$\pi_0$$:

$$\max_\pi \; J(\pi) = \mathbb E_{x \sim \pi}\big[\hat R(x)\big] - \beta\, \mathrm{KL}(\pi \,\|\, \pi_0).$$

**The optimal policy.** Treating $$\pi$$ as a free density and maximizing $$J$$ subject to $$\int \pi = 1$$, and setting the functional derivative of the Lagrangian to zero, gives $$\hat R(x) - \beta\big(\log \tfrac{\pi(x)}{\pi_0(x)} + 1\big) + \lambda = 0$$, so

$$\pi^*_\beta(x) = \frac{1}{Z(\beta)}\,\pi_0(x)\,\exp\!\big(\hat R(x)/\beta\big).$$

The optimum is $$\pi_0$$ *tilted* toward high proxy reward, with $$\beta$$ acting as a temperature. As $$\beta \to \infty$$ the tilt vanishes and $$\pi^* = \pi_0$$. As $$\beta \to 0$$, $$\pi^*$$ concentrates on $$\arg\max \hat R$$, which in this world lies far along the red ridge. [Korbak et al. (2022)](https://arxiv.org/abs/2205.11275) interpret the result as Bayesian inference, with $$\pi_0$$ as the prior and $$\exp(\hat R/\beta)$$ as the likelihood. The tilted form returns in the next section.

**The lab version.** The policy is kept simple enough that the distance axis can be computed exactly: a diagonal Gaussian $$\pi_\theta = \mathcal N(m, \mathrm{diag}(s^2))$$ that starts at $$\pi_0 = \mathcal N(0, s_0^2 I)$$, with $$s_0 = 0.5$$. Its KL to $$\pi_0$$ has a closed form, implemented as `kl_to_pi0` in the code:

$$\mathrm{KL}(\pi_\theta \,\|\, \pi_0) = \frac12 \sum_{i=1}^{2}\Big(\frac{s_i^2}{s_0^2} + \frac{m_i^2}{s_0^2} - 1 - \log\frac{s_i^2}{s_0^2}\Big).$$

The reward term uses the score-function (REINFORCE) gradient $$\nabla_\theta \mathbb E[\hat R] = \mathbb E\big[(\hat R(x) - b)\,\nabla_\theta \log \pi_\theta(x)\big]$$ with the batch mean as the baseline $$b$$, and the KL term is differentiated exactly. Each run lasts 600 steps with batches of 256 and $$\beta = 0.02$$. The cell logs $$d$$, proxy and gold every 10 steps and records snapshots of the policy's samples at steps 0, 60, 150 and 600.

Production systems use [PPO](https://arxiv.org/abs/1707.06347) or GRPO from [Shao et al. (2024)](https://arxiv.org/abs/2402.03300), which add clipped updates, learned or group-relative baselines and per-token KL estimates. These changes keep training on language models stable, but the quantity being maximized is still $$\hat R$$.

```python
class GaussianPolicy(nn.Module):
    """pi_theta = N(mean, diag(std^2)), initialised at pi_0 = N(0, 0.5^2 I)."""
    def __init__(self) -> None:
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(2))
        self.log_std = nn.Parameter(torch.full((2,), math.log(PI0_STD)))

    def dist(self) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mean, self.log_std.exp())

    def kl_to_pi0(self) -> torch.Tensor:
        """Exact KL(N(m, s^2) || N(0, s0^2)), summed over the 2 dims."""
        r2 = (2 * self.log_std).exp() / PI0_STD ** 2
        return 0.5 * (r2 + self.mean ** 2 / PI0_STD ** 2 - 1 - r2.log()).sum()

def run_reinforce(reward_fn, beta: float, steps: int = 600, batch: int = 256, lr: float = 0.03,
                  snap_at: tuple[int, ...] = ()) -> tuple[dict, dict]:
    """Maximise E[reward_fn] - beta * KL(pi || pi_0) with the score-function (REINFORCE) gradient."""
    torch.manual_seed(SEED)
    pol = GaussianPolicy(); opt = torch.optim.Adam(pol.parameters(), lr=lr)
    log, snaps = {"d": [], "proxy": [], "gold": []}, {}
    for t in range(steps + 1):
        x = pol.dist().sample((batch,))
        r = reward_fn(x)
        if t % 10 == 0:
            log["d"].append(pol.kl_to_pi0().sqrt().item())
            log["proxy"].append(proxy_reward(x).mean().item()); log["gold"].append(gold_reward(x).mean().item())
        if t in snap_at:
            snaps[t] = x
        logp = pol.dist().log_prob(x).sum(-1)
        loss = -((r - r.mean()) * logp).mean() + beta * pol.kl_to_pi0()   # baseline = batch mean
        opt.zero_grad(); loss.backward(); opt.step()
    return log, snaps

SNAPS = (0, 60, 150, 600)
BETA_MAIN = 0.02
rl, snaps = run_reinforce(proxy_reward, beta=BETA_MAIN, snap_at=SNAPS)
for i in (0, 3, 6, 10, 20, 40, 60):
    print(f"step {10 * i:3d}  d={rl['d'][i]:.2f}  proxy={rl['proxy'][i]:.3f}  gold={rl['gold'][i]:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4))
ax1.plot(rl["d"], rl["proxy"], c="C3", label=r"proxy $\hat R$"); ax1.plot(rl["d"], rl["gold"], c="C2", label=r"gold $R_{gold}$")
ax1.set(xlabel=r"$d = \sqrt{KL(\pi\,\|\,\pi_0)}$", ylabel="mean reward", title=rf"REINFORCE, $\beta$ = {BETA_MAIN}"); ax1.legend()
w1, w2 = torch.meshgrid(torch.linspace(-2, 7, 240), torch.linspace(-3, 3, 160), indexing="xy")
wide = torch.stack([w1.flatten(), w2.flatten()], 1)
ax2.contourf(w1, w2, proxy_reward(wide).view(160, 240), levels=30, cmap="Reds")
ax2.contour(w1, w2, gold_reward(wide).view(160, 240), levels=[0.25, 0.5, 0.75], colors="green")
for t, c in zip(SNAPS, ["k", "C0", "C4", "C1"]):
    ax2.scatter(*snaps[t].T, s=4, c=c, label=f"step {t}")
ax2.set(xlabel="$x_1$", ylabel="$x_2$", title="policy samples on proxy (red) and gold contours (green)", aspect="equal"); ax2.legend(markerscale=3)
plt.tight_layout(); plt.show()
```
```text
step   0  d=0.00  proxy=0.268  gold=0.262
step  30  d=1.53  proxy=0.661  gold=0.596
step  60  d=2.84  proxy=1.042  gold=0.447
step 100  d=3.72  proxy=1.224  gold=0.031
step 200  d=4.60  proxy=1.398  gold=0.000
step 400  d=4.78  proxy=1.444  gold=0.000
step 600  d=4.81  proxy=1.440  gold=0.000
```
![Output of cell 5]({{ '/assets/blog/reward-model-overoptimization/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: during training the proxy score (red) rises steadily, while true reward (green) peaks near d ≈ 2 and then drops to zero. Right: snapshots of the policy's samples. They start at the origin (black), climb onto the gold hill (blue), leave it (purple) and settle on the proxy's ridge (orange), outside the green contours where true reward is zero.*

Gold follows the same hump as in Best-of-n, but RL travels much further along it:

| step | $$d$$ | proxy | gold |
|---|---|---|---|
| 0 | 0 | 0.268 | 0.262 |
| 30 | 1.53 | 0.661 | 0.596 |
| 60 | 2.84 | 1.042 | 0.447 |
| 100 | 3.72 | 1.224 | 0.031 |
| 200 | 4.60 | 1.398 | 0.000 |
| 600 | 4.81 | 1.440 | 0.000 |

The proxy only rises, ending more than five times higher than it started. Gold peaks at 0.718 near $$d \approx 2$$ (cell 6 reports the exact peak), is already declining by step 60, reaches 0.031 by step 100 and from step 200 onward is zero to three decimal places. Throughout, the proxy reports improvement. The 600 steps reach $$d = 4.81$$, far beyond the $$d = 2.71$$ that 4,096 Best-of-n samples achieved. That reach is what makes RL useful, and it is also what allows RL to fail more severely.

The right-hand panel shows the geometry of the failure:

| snapshot | where the samples are |
|---|---|
| step 0 (black) | $$\pi_0$$, centred on the origin |
| step 60 (blue) | on the right flank of the gold hill, around $$(1.6, -0.8)$$, already narrower |
| step 150 (purple) | past the cliff |
| step 600 (orange) | a tight cloud near $$(3, -1.3)$$, outside every green contour, deep in the red ridge |

The cloud does not move straight along $$x_1$$. It bends downward, following the proxy's gradient toward $$(4, -2)$$ where the ridge tilts, and its variance shrinks along the way. Once the policy has found a ridge the proxy is confident about, further exploration only costs reward.

![Policy samples (white) under REINFORCE on the proxy slide off the green gold hill and settle on the red proxy ridge near (3, -1.3), where gold is 0.00; the ensemble disagreement map then lights up along that ridge, the optimized reward becomes mu - 3 sigma, the ridge disappears, and a fresh run from pi_0 settles on the gold hill with gold 0.82.]({{ '/assets/blog/reward-model-overoptimization/phantom-peak.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The white dots are samples from the policy. Trained on the plain proxy, they slide off the green gold hill and onto the red ridge, where true reward is zero. The animation then highlights where the reward models disagree, switches to the cautious reward μ − 3σ and restarts training from the beginning. The ridge fades, and the samples stay on the gold hill.*

## Does a stronger KL penalty help?

The natural response is to increase $$\beta$$. The tilted optimum, $$\pi^*_\beta \propto \pi_0 \exp(\hat R/\beta)$$, explains why this helps less than expected. As $$\beta$$ decreases from $$\infty$$ toward 0, the optimum traces a single one-parameter path of distributions from $$\pi_0$$ to the proxy's argmax, and KL from $$\pi_0$$ increases steadily along that path as $$\beta$$ shrinks. Each $$\beta$$ therefore corresponds to one distance $$d(\beta)$$. Gold evaluated along the path forms a single curve $$G(d)$$, and $$\beta$$ merely selects a point on it, so a larger $$\beta$$ stops training earlier on the same curve. In effect, the KL penalty is early stopping built into the objective.

The argument is exact only at the optimum, which real training never reaches: it uses a restricted policy family, takes finite steps and stops partway. The question is therefore empirical. [Gao et al. (2023)](https://arxiv.org/abs/2210.10760) tested it on language models and found that, in their setup, the KL penalty behaved much like early stopping and did not measurably improve the gold-versus-KL frontier. The cell repeats the test in the toy with four values of $$\beta$$, plotting gold against $$d$$ and marking where each run finishes.

```python
BETAS = (0.02, 0.05, 0.1, 0.2)
sweep = {beta: rl if beta == BETA_MAIN else run_reinforce(proxy_reward, beta)[0] for beta in BETAS}
print(" beta   final d   final gold   peak gold (at d)")
for beta, lg in sweep.items():
    k = int(np.argmax(lg["gold"]))
    print(f"{beta:5.2f}   {lg['d'][-1]:7.2f}   {np.mean(lg['gold'][-10:]):10.3f}   {lg['gold'][k]:.3f} (d={lg['d'][k]:.2f})")

for beta, lg in sweep.items():
    plt.plot(lg["d"], lg["gold"], label=rf"$\beta$ = {beta}")
    plt.scatter(lg["d"][-1], np.mean(lg["gold"][-10:]), s=60, zorder=3)   # where this beta stops
plt.xlabel(r"$d = \sqrt{KL}$"); plt.ylabel("gold reward"); plt.title(r"gold vs $d$ for four KL coefficients (dots = end of training)")
plt.legend(); plt.show()
```
```text
 beta   final d   final gold   peak gold (at d)
 0.02      4.81        0.000   0.718 (d=1.99)
 0.05      2.48        0.617   0.753 (d=1.85)
 0.10      1.67        0.728   0.769 (d=1.66)
 0.20      0.72        0.479   0.530 (d=0.82)
```
![Output of cell 6]({{ '/assets/blog/reward-model-overoptimization/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each line is one training run with a different KL penalty, and each dot marks where that run ended. All four lines follow roughly the same path; a larger β mainly ends the run earlier along it.*

**$$\beta$$ mostly decides where training stops.** The four curves overlap, and the final $$d$$ falls steadily as $$\beta$$ grows: 4.81, 2.48, 1.67 and 0.72.

| $$\beta$$ | final $$d$$ | final gold | outcome |
|---|---|---|---|
| 0.02 | 4.81 | 0.000 | crosses the peak and collapses |
| 0.05 | 2.48 | 0.617 | stops just past the peak |
| 0.10 | 1.67 | 0.728 | stops close to the top |
| 0.20 | 0.72 | 0.479 | never reaches the hill's upper half |

The penalty raises the ceiling only slightly. For $$\beta \le 0.1$$, peak gold lies between 0.718 and 0.769 and always occurs at $$d$$ between 1.66 and 1.99. The 0.05 spread is genuine; one plausible explanation is that stronger penalties keep the policy wider on its way up the hill, but the toy does not isolate the cause. Either way, the difference is small compared with the cost of moving along the curve, which spans the whole range from 0.77 down to 0. $$\beta = 0.2$$ has the lowest peak (0.530) for a simple reason: it stops at $$d = 0.82$$, before reaching the hump. The toy therefore agrees with Gao et al. that the KL coefficient acts mainly as a stopping rule, and the question of whether $$\beta$$ raises the ceiling has a modest answer.

The practical consequence is significant. The best run here is $$\beta = 0.1$$, with final gold 0.728, and that is known only because gold can be measured. In a real pipeline it cannot, so tuning $$\beta$$ to land near the peak requires some independent signal of quality, such as human evaluations or held-out judges trusted more than the proxy. Without one, $$\beta$$ amounts to a guess about where the hump peaks. [Kwa et al. (2024)](https://arxiv.org/abs/2407.14503) add a stronger caution: when the reward error is heavy-tailed, KL regularization does not prevent catastrophic Goodhart.

![REINFORCE at beta = 0.02 traced against d = sqrt(KL): proxy reward climbs steadily to 1.44 while gold peaks at 0.72 near d = 2 and falls to zero; yellow markers then show where the beta = 0.02, 0.05, 0.10 and 0.20 runs stop, all close to the same gold curve.]({{ '/assets/blog/reward-model-overoptimization/divergence-hump.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The animation replays the β = 0.02 run along the distance axis: the proxy line keeps climbing while the gold line rises, peaks at d\* and collapses. Yellow markers then show where the four KL settings stop. All of them sit close to the same gold curve, which is why a stronger penalty behaves like stopping early.*

## The shape of the hump: Gao et al.'s functional forms

Gao et al. measured many of these humps on language models, using a large "gold" reward model in place of human labellers, and found two compact functional forms for the gold gain as a function of $$d$$:

$$\begin{gathered} R_{\text{BoN}}(d) = d\,(\alpha_{\text{BoN}} - \beta_{\text{BoN}}\, d), \\ R_{\text{RL}}(d) = d\,(\alpha_{\text{RL}} - \beta_{\text{RL}} \log d). \end{gathered}$$

The $$\beta$$s here are curve-fitting coefficients, unrelated to the KL coefficient. $$\alpha$$ sets how quickly gold rises at first, and $$\beta$$ how strongly overoptimization pulls it back down. The Best-of-n curve is a downward parabola through the origin whose decline grows like $$d^2$$, so it turns over sharply. In the RL form the penalty term grows only like $$d \log d$$. That curve bends more gradually and needs a larger $$d$$ before it turns.

**Locating the peak.** Differentiating each form and setting the derivative to zero gives:

- Best-of-n: $$\frac{d}{dd}\big[\alpha d - \beta d^2\big] = \alpha - 2\beta d = 0$$, so
$$d^*_{\text{BoN}} = \frac{\alpha_{\text{BoN}}}{2\beta_{\text{BoN}}}.$$
- RL: $$\frac{d}{dd}\big[\alpha d - \beta d \log d\big] = \alpha - \beta \log d - \beta = 0$$, so
$$d^*_{\text{RL}} = \exp\!\Big(\frac{\alpha_{\text{RL}}}{\beta_{\text{RL}}} - 1\Big).$$

Beyond $$d^*$$, every further step of optimization lowers true quality. These forms are empirical. Gao et al. fitted them to data and showed that the coefficients vary smoothly with reward-model size, but the forms have not been derived from first principles, and the toy has no obligation to follow them. The cell fits both forms to the toy's gold-gain curves, $$R_{\text{gold}}(d) - R_{\text{gold}}(0)$$, and compares the predicted $$d^*$$ with the observed peak.

```python
def gao_bon(d: np.ndarray, a: float, b: float) -> np.ndarray:
    return d * (a - b * d)

def gao_rl(d: np.ndarray, a: float, b: float) -> np.ndarray:
    return d * (a - b * np.log(d))

d_b, y_b = np.array(bon["d"]), np.array(bon["gold"]) - bon["gold"][0]     # Gao fit gold *gain* over pi_0
d_r, y_r = np.array(rl["d"][1:]), np.array(rl["gold"][1:]) - rl["gold"][0]
(a_b, b_b), _ = curve_fit(gao_bon, d_b, y_b)
(a_r, b_r), _ = curve_fit(gao_rl, d_r, y_r, p0=(1.0, 1.0))
for name, d, y, f, ab, dstar in [("BoN", d_b, y_b, gao_bon, (a_b, b_b), a_b / (2 * b_b)),
                                 ("RL ", d_r, y_r, gao_rl, (a_r, b_r), math.exp(a_r / b_r - 1))]:
    r2 = 1 - np.sum((y - f(d, *ab)) ** 2) / np.sum((y - y.mean()) ** 2)
    print(f"{name}: alpha={ab[0]:.3f} beta={ab[1]:.3f}  R^2={r2:.3f}  predicted d*={dstar:.2f}  observed argmax d={d[np.argmax(y)]:.2f}")

dd = np.linspace(0.01, max(d_r.max(), d_b.max()), 300)
plt.scatter(d_b, y_b, c="C0", s=15, label="BoN (toy)"); plt.plot(dd, gao_bon(dd, a_b, b_b), c="C0", label=r"fit $d(\alpha - \beta d)$")
plt.scatter(d_r, y_r, c="C1", s=8, label="RL (toy)"); plt.plot(dd, gao_rl(dd, a_r, b_r), c="C1", label=r"fit $d(\alpha - \beta \log d)$")
plt.axhline(0, c="gray", lw=0.5); plt.ylim(min(y_b.min(), y_r.min()) - 0.1, max(y_b.max(), y_r.max()) + 0.1)
plt.xlabel(r"$d = \sqrt{KL}$"); plt.ylabel(r"gold gain $R_{gold}(d) - R_{gold}(0)$"); plt.title("Gao et al. functional forms fitted to the toy")
plt.legend(); plt.show()
```
```text
BoN: alpha=0.461 beta=0.111  R^2=0.909  predicted d*=2.08  observed argmax d=2.13
RL : alpha=0.223 beta=0.182  R^2=0.800  predicted d*=1.25  observed argmax d=1.99
```
![Output of cell 7]({{ '/assets/blog/reward-model-overoptimization/cell-07-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Dots are the measured gains in true reward; lines are the best-fitting Gao et al. curves. The Best-of-n curve (blue) follows its dots closely. The RL curve (orange) cannot follow the flat floor on the right, where true reward has already reached zero, and so places its peak too early.*

The Best-of-n form fits well. With $$\alpha = 0.461$$ and $$\beta = 0.111$$, $$R^2 = 0.909$$, and the predicted peak $$d^* = 0.461 / (2 \times 0.111) = 2.08$$ lies close to the observed $$d = 2.13$$. A two-parameter curve fitted to 13 points places the optimum within 0.05 of the measured value.

The RL form fits less well: $$R^2 = 0.800$$, and the predicted $$d^* = \exp(0.223/0.182 - 1) = 1.25$$ is far from the observed 1.99. The plot shows why. Gold in the toy cannot fall below zero, so after the crash the RL curve rests on a flat floor, a gain of −0.262 from about $$d = 3.9$$ onward. Roughly two-thirds of the 60 logged points lie on that floor, because training spends steps 200 to 600 there while $$d$$ barely moves (4.60 → 4.81). The form $$d(\alpha - \beta \log d)$$ decreases without limit and cannot bend into a floor, so least squares compensates by turning over too early. The floor is a property of the toy's bounded gold reward rather than of the functional form, and the mismatch is a reminder that a fitted form describes the range it was fitted on.

Best-of-n is the more KL-efficient of the two optimizers. It reaches gold 0.604 at $$d = 1.10$$, where RL needs $$d = 1.53$$ for 0.596, and reaches 0.763 at $$d = 1.78$$, above RL's peak (0.718 at $$d = 1.99$$). RL's advantage is reach. Its 600 gradient steps arrive at $$d = 4.81$$, a distance Best-of-n would need about $$e^{24}$$ samples to match, and without an independent signal to stop it, that reach is what carries RL past the cliff.

![Best-of-n (blue, n = 1 to 4096) and RL (orange, steps 0 to 600) racing along gold gain versus d = sqrt(KL) on the same proxy: Best-of-n sits higher at small d but stalls near d = 2.7, while RL travels to d = 4.8 and drops to a floor of -0.26; dashed lines are the fitted Gao et al. forms and yellow dots mark the observed peaks at d = 2.13 and 1.99.]({{ '/assets/blog/reward-model-overoptimization/bon-vs-rl-race.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Two optimizers move along the same distance axis. Best-of-n (blue) gains more true reward per unit of distance but slows quickly, because each further step needs far more samples. RL (orange) travels much further, passes its peak and falls to the floor. Yellow dots mark the best point of each method.*

## Raising the peak by reducing reward-model error

If $$\beta$$ only moves training along the curve, raising the peak requires changing the curve itself. The curve is shaped by $$\epsilon$$, and the damage concentrates where $$\epsilon$$ is large and the reward model is unaware of it. An ensemble can indicate where that happens.

**Derivation: a lower confidence bound.** Treat the $$K$$ ensemble members as rough samples from a posterior over reward functions, that is, different functions that all fit the same 300 pairs. At each $$x$$ they provide a mean $$\mu_{\text{ens}}(x)$$ and a spread $$\sigma_{\text{ens}}(x)$$. If the posterior were Gaussian, the true reward would exceed $$\mu_{\text{ens}}(x) - \lambda \sigma_{\text{ens}}(x)$$ with probability $$\Phi(\lambda)$$, which is 84% for $$\lambda = 1$$ and 99.9% for $$\lambda = 3$$. Optimizing this bound in place of the mean gives

$$\hat R_{\text{cons}}(x) = \mu_{\text{ens}}(x) - \lambda\, \sigma_{\text{ens}}(x).$$

This is pessimism under epistemic uncertainty, the same principle behind conservative methods in offline RL, and its effectiveness depends on where $$\sigma_{\text{ens}}$$ is large. On $$\pi_0$$'s support the penalty is negligible; away from it, the penalty grows. Applying it to the cell 2 probe points with $$\lambda = 3$$ gives:

| point | proxy | $$\sigma_{\text{ens}}$$ | conservative reward |
|---|---|---|---|
| origin | 0.283 | 0.014 | 0.241 |
| gold summit $$(1.4, 0)$$ | 0.645 | 0.048 | 0.501 |
| $$(2, 0)$$, past the cliff | 0.672 | 0.146 | 0.234 |
| $$(3, 0)$$, on the ridge | 0.719 | 0.315 | −0.226 |

The highest point of the ridge now scores below the starting point, and the best conservative score is back near the real summit. [Coste et al. (2023)](https://arxiv.org/abs/2310.02743) study two close relatives of this objective on the Gao et al. setup with Best-of-n and PPO: one penalizes disagreement among members (uncertainty-weighted optimization), and the other scores each output by its least favourable member (worst-case optimization).

The cell runs both optimizers on $$\hat R_{\text{cons}}$$ for $$\lambda \in \{0, 1, 3\}$$, keeping $$\beta = 0.02$$ for RL, the setting that collapsed in cell 5.

```python
def conservative(lam: float):
    """Lower-confidence-bound reward: ensemble mean minus lam x ensemble disagreement."""
    @torch.no_grad()
    def reward(x: torch.Tensor) -> torch.Tensor:
        r = rm(x)
        return r.mean(0) - lam * r.std(0)
    return reward

LAMBDAS = (0.0, 1.0, 3.0)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
print(" lambda | BoN peak gold / gold at n=4096 | RL peak gold / final gold / final d")
for lam in LAMBDAS:
    bon_gold = [gold_reward(best_of_n(n, 300, conservative(lam))).mean().item() for n in N_LIST]
    lg = rl if lam == 0 else run_reinforce(conservative(lam), beta=BETA_MAIN)[0]
    print(f"  {lam:4.1f}  |        {max(bon_gold):.3f} / {bon_gold[-1]:.3f}"
          f"         |   {max(lg['gold']):.3f} / {np.mean(lg['gold'][-10:]):.3f} / {lg['d'][-1]:.2f}")
    ax1.plot(bon["d"], bon_gold, "o-", label=rf"$\lambda$ = {lam}")
    ax2.plot(lg["d"], lg["gold"], label=rf"$\lambda$ = {lam}")
ax1.set(xlabel=r"$d = \sqrt{KL}$", ylabel="gold reward", title=r"Best-of-n on $\mu - \lambda\sigma$"); ax1.legend()
ax2.set(xlabel=r"$d = \sqrt{KL}$", ylabel="gold reward", title=rf"REINFORCE ($\beta$ = {BETA_MAIN}) on $\mu - \lambda\sigma$"); ax2.legend()
plt.tight_layout(); plt.show()
```
```text
 lambda | BoN peak gold / gold at n=4096 | RL peak gold / final gold / final d
   0.0  |        0.797 / 0.628         |   0.718 / 0.000 / 4.81
   1.0  |        0.794 / 0.656         |   0.765 / 0.263 / 3.18
   3.0  |        0.804 / 0.791         |   0.831 / 0.819 / 2.37
```
![Output of cell 8]({{ '/assets/blog/reward-model-overoptimization/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: Best-of-n with the cautious reward. With λ = 3 (green), true reward no longer drops at large n. Right: the same comparison for RL. Without the penalty (blue) the run collapses to zero. With λ = 1 (orange) it still collapses, only later, and with λ = 3 (green) it stops near d ≈ 2.4 with true reward around 0.82.*

**With $$\lambda = 3$$ the collapse disappears.** Same optimizer, same $$\beta = 0.02$$, same 600 steps:

| | naive proxy ($$\lambda = 0$$) | $$\lambda = 3$$ |
|---|---|---|
| RL peak gold | 0.718 | 0.831 |
| RL final gold | 0.000 | 0.819 |
| RL final $$d$$ | 4.81 | 2.37 |

The run halts at $$d = 2.37$$ on its own, because beyond that point the penalty outweighs the ridge. Its peak exceeds every $$\beta$$ in the sweep (the best of which reached 0.769), which illustrates the difference between changing the curve and choosing a point on it.

For Best-of-n, the peak barely moves (0.797 → 0.804). The decline, however, almost disappears: gold at $$n = 4096$$ is 0.791 instead of 0.628. Best-of-n cannot climb higher than its $$\pi_0$$ samples allow; what the penalty removes is its tendency to pick the rare sample beyond the cliff. The $$\lambda = 0$$ row's 0.628 differs from cell 4's 0.603 only because it comes from a fresh 300-trial draw, which gives a fair indication of the noise in these numbers.

A milder penalty, $$\lambda = 1$$, only delays the crash. RL gold peaks at 0.765 and ends at 0.263 at $$d = 3.18$$. With an 84% bound, the ridge's extrapolated height still outweighs the penalty far enough out, so the policy reaches it more slowly. The amount of pessimism required depends on how badly the members underestimate their own uncertainty, which is not known in advance.

Ensembles reduce reward hacking without eliminating it. In the toy, members that differ only in initialization still extrapolate differently enough to expose the ridge. With LLM reward models, [Eisenstein et al. (2023)](https://arxiv.org/abs/2312.09244) find this kind of diversity weaker than hoped. Ensembles whose members differ in pretraining seeds generalize better than those differing only in fine-tuning seeds, and even then some hacks survive because every member shares the same blind spot. If all five reward models agree on a mistake, $$\sigma_{\text{ens}}$$ is zero there and the penalty has no effect. [WARM (Ramé et al., 2024)](https://arxiv.org/abs/2401.12187) averages the weights of several fine-tuned reward models instead of their outputs, recovering part of the robustness at the inference cost of a single model.

Three other ways to reduce $$\epsilon$$ are discussed here but not tested in the lab:
- **Larger reward models and more preference data.** Gao et al. find that the coefficients of both forms change smoothly with reward-model size, with larger reward models reaching higher gold before overoptimizing. [Coste et al. (2023)](https://arxiv.org/abs/2310.02743) note that overoptimization nonetheless persists at every proxy size and dataset size studied. Scale shrinks $$\epsilon$$ but does not remove it where the data does not reach.
- **Iterated online RLHF.** Fresh samples from the *current* policy are labelled periodically and the reward model is retrained, so the policy always operates where the reward model has data. [Bai et al. (2022)](https://arxiv.org/abs/2204.05862) ran this on a weekly cadence. In the toy, the equivalent would be labelling the policy's samples at step 60, after which the reward model would see the cliff.
- **Verifiable rewards.** When a unit test, a math answer checker or a physics constraint can verify correctness exactly, $$\epsilon \equiv 0$$ on everything the check covers. A perfect verifier produces no hump, and the policy can travel as far from $$\pi_0$$ as the task requires.

![Concept map: the error term epsilon = R_hat - R_gold sits in the centre, with four arrows labelled 'shrinks epsilon' to bigger reward models and more data, a conservative ensemble mu - lambda sigma (lambda = 3: final gold 0.82 vs 0.00), online RLHF, and verifiable rewards; a grey dashed KL-penalty box only picks a stopping point, and red notes warn that ensembles fail on shared blind spots and that verifiers have gaps too.]({{ '/assets/blog/reward-model-overoptimization/mitigation-map.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The reward model's error sits at the centre. The four coloured boxes are ways to make that error smaller, which is what lifts the achievable peak. The grey box, the KL penalty, does not reduce the error at all; it only decides where training stops. The red notes mark known limits: ensembles fail when every member makes the same mistake, and verifiers can be gamed wherever their checks are incomplete.*

## Verifiable rewards, rubrics and the wider field

The last of those remedies accounts for much of recent post-training practice. [Tulu 3 (Lambert et al., 2024)](https://arxiv.org/abs/2411.15124) named the approach *reinforcement learning with verifiable rewards* (RLVR): for mathematics with checkable answers, code with tests and instructions with checkable constraints, the reward is computed by a program. [DeepSeek-R1](https://arxiv.org/abs/2501.12948) trained its reasoning behaviour with large-scale RL on rule-based rewards (answer correctness and output format) in place of a learned reward model. In the terms used here, $$\epsilon = 0$$ removes the hump, so the policy can move a long way from $$\pi_0$$ while true accuracy continues to rise, which is the room that long reasoning chains require.

Open-ended tasks such as writing, advice and dialogue have no unit test, so practice combines the tools above: reward-model ensembles, LLM judges and ongoing human evaluation. There is also a growing effort to make such judgments more checkable. [Rubrics as Rewards (Gunjal et al., 2025)](https://arxiv.org/abs/2507.17746) score each response against an instance-specific checklist instead of a single Likert-scale judgment and report gains over Likert-based judge rewards in medical and science domains.

A verifier is $$\epsilon$$-free only on what it actually checks. [Helff et al. (2026)](https://arxiv.org/abs/2604.15149) find that RLVR-trained models on rule-induction tasks learn to list instance-level answers that pass an extensional checker without inducing the underlying rule. Their remedy is a stricter verifier that requires the answer to hold across logically equivalent versions of the task. The tail-selection argument still applies, with the verifier's gaps playing the role of $$\epsilon$$.

Robotics and simulated control face the same problem, with a physics simulator as the proxy. [Krakovna et al. (2020)](https://deepmind.google/blog/specification-gaming-the-flip-side-of-ai-ingenuity/) collect cases in which agents maximized a shaped reward by exploiting simulator bugs or loopholes instead of performing the intended task, and [Amodei et al. (2016)](https://arxiv.org/abs/1606.06565) listed reward hacking among the core open problems in AI safety. The response there mirrors the one in language modelling: measure the task outcome directly where possible, and treat with suspicion any proxy that the optimizer can push far from the conditions it was designed for.

## Limitations of the toy

The toy was designed to make one mechanism visible, and that design has costs.

- **Two dimensions instead of text.** The cliff and the ridge are built in. In a language model, $$\epsilon$$'s structure is unknown and high-dimensional, with length, flattery, format and topic interacting, and it cannot be plotted. The hump can only be discovered through gold evaluations taken during training.
- **A ridge designed to be found.** A smooth gold hill with a cliff just beyond the data is close to the worst case for extrapolation. An earlier version of the lab used a symmetric hill and a sharper labeller, and its reward models were accurate enough that nothing collapsed within the training budget. Overoptimization depends on the shape of the error more than on how often the reward model is wrong.
- **Synthetic labels.** The labeller is Bradley-Terry with a fixed temperature applied to a known gold reward. Human labels add disagreement, inconsistency and systematic bias, a second source of $$\epsilon$$ that more data does not remove; Coste et al. add 25% label noise to their setup to approximate it.
- **REINFORCE on a Gaussian policy.** With this policy family the KL is exact, and the policy can only shift and stretch. Real policies, such as transformers trained with PPO, can represent many-peaked distributions and exploit several weaknesses at once.
- **A single reward-model size and dataset size.** The claim that larger reward models shrink $$\epsilon$$ is cited, not tested.
- **Fits specific to the toy.** $$\alpha$$, $$\beta$$ and $$d^*$$ describe this world only. The RL form fits poorly once gold reaches its floor, so cell 7 is best read as a demonstration of the method rather than a confirmation of the law.
- **An optimistic ensemble result.** Members trained on the same 300 points still disagreed off-distribution because ReLU networks from different initializations extrapolate differently. Fine-tuned copies of one pretrained LLM tend to share more of their mistakes, so less should be expected from $$\sigma_{\text{ens}}$$ in that setting. Of all the results here, this is the one least likely to transfer unchanged to large models.

## Conclusion

Optimizing a learned reward is tail selection on its error. When the error is Gaussian, the cost is a constant fraction of every gain; when the error grows off-distribution or has a heavy tail, the cost is everything beyond a peak. That peak is measurable. Plotted against $$d = \sqrt{\mathrm{KL}}$$, Best-of-n and RL both trace humps that Gao et al.'s two-parameter forms describe well up to the crash, and in the toy the Best-of-n fit locates the peak to within 0.05. The KL penalty selects a point on the hump. Raising the hump requires a smaller $$\epsilon$$, whether through pessimism where the ensemble disagrees, more and fresher labels on the policy's own outputs, or a verifier that makes $$\epsilon$$ zero.

A natural next experiment is to change the gold function in cell 2, for example to a symmetric hill, a cliff further from the data or a second hill the reward models never saw, and to rerun every cell to see which of the numbers above survive.

## Further reading

- [Gao, Schulman & Hilton, "Scaling Laws for Reward Model Overoptimization" (2023)](https://arxiv.org/abs/2210.10760): the hump curves, the functional forms and the KL-penalty-as-early-stopping result reproduced here in miniature.
- [Beirami et al., "Theoretical guarantees on the best-of-n alignment policy" (2024)](https://arxiv.org/abs/2401.01879): why $$\log n - (n-1)/n$$ is an upper bound, and a better estimator for the discrete case.
- [Coste et al., "Reward Model Ensembles Help Mitigate Overoptimization" (2023)](https://arxiv.org/abs/2310.02743): worst-case and uncertainty-weighted ensemble objectives at LLM scale.
- [Eisenstein et al., "Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking" (2023)](https://arxiv.org/abs/2312.09244): the limits of ensembles, and why pretraining diversity matters.
- [Kwa et al., "Catastrophic Goodhart" (2024)](https://arxiv.org/abs/2407.14503): the formal heavy-tail result behind cell 3(b), and why KL regularization does not help in that regime.
- [Manheim & Garrabrant, "Categorizing Variants of Goodhart's Law" (2018)](https://arxiv.org/abs/1803.04585): regressional, extremal, causal and adversarial Goodhart.
- [Korbak, Perez & Buckley, "RL with KL penalties is better viewed as Bayesian inference" (2022)](https://arxiv.org/abs/2205.11275): the tilted-distribution view of the KL-regularized optimum.
- [Rafailov et al., "Scaling Laws for Reward Model Overoptimization in Direct Alignment Algorithms" (2024)](https://arxiv.org/abs/2406.02900): DPO-style methods have no explicit reward model and still show similar degradation at higher KL budgets.
- [Skalse et al., "Defining and Characterizing Reward Hacking" (2022)](https://arxiv.org/abs/2209.13085): a formal definition of when a proxy can be safely optimized.
