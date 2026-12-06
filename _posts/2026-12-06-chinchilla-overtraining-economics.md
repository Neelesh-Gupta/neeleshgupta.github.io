---
layout: post
title: "Why frontier labs deliberately violate Chinchilla: the lifecycle economics of overtraining"
date: 2026-12-06 10:00:00+0530
description: Why counting lifetime serving cost moves the optimal language model toward smaller models trained far beyond Chinchilla's 20 tokens per parameter, with the derivation, runnable code and the limits of overtraining.
tags: scaling-laws chinchilla llm inference overtraining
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

The Chinchilla paper ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)) is the source of one of the most quoted rules of thumb in language-model training: for a fixed compute budget, train on roughly 20 tokens per parameter. By that rule, an 8B-parameter model should see about 160B tokens. Two years later, Meta pretrained Llama 3 8B on about 15 trillion tokens ([Grattafiori et al., 2024](https://arxiv.org/abs/2407.21783)). That works out to 1,875 tokens per parameter, 94 times the Chinchilla ratio.

A decision of that scale is unlikely to be an oversight. Chinchilla answers a narrow question: how to reach a given loss with the least training compute. A model that is going to be deployed faces a broader one. It is trained once and then served for months, and every request it serves pays again for every parameter it has. Once that serving bill is counted, Chinchilla's optimality condition acquires a single extra term, $$1 + D_{\text{inf}}/(3D_{\text{tr}})$$, and the cheapest model for a given quality becomes smaller than Chinchilla recommends and is trained for far longer.

The sections below make this argument precise. Each idea is presented four ways: as intuition, as geometry, as a short derivation and as runnable Python. The end result is a small optimizer that converts a traffic forecast into a recommended model size, together with a way of reading a model card such as "8B, 15T tokens" backwards to infer the deployment it was built for.

*Prerequisites: university-level ML (cross-entropy, transformers at a high level), partial derivatives and basic familiarity with Lagrange multipliers. No prior knowledge of scaling laws is assumed. The code was tested with Python 3.11.9, numpy 2.3.3, scipy 1.16.2 and matplotlib 3.10.8, and all seven cells run on a laptop CPU in about 10 seconds.*

## What are Chinchilla scaling laws?

A scaling law is an empirical formula that predicts how a model's test loss falls as its size, its training data or its total compute grows. Such laws are fitted on many small training runs and then used to plan a large one before the expensive run is committed.

![Five-step flowchart of how a scaling law is used: train many small models with varied N and D, measure their test loss, fit L(N, D), extrapolate the same formula to a large budget C, and choose N and D for the big run.]({{ '/assets/blog/chinchilla-overtraining-economics/scaling-law-workflow.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 1. How scaling laws are used in practice. Many cheap training runs are used to fit a formula, and the formula is then trusted to predict what a much larger, much more expensive run will achieve.*

The typical form is a power law. Kaplan et al. used pure power laws; Chinchilla adds an irreducible floor $$E$$ that the loss approaches but never crosses. In that form, for a resource $$x$$ (parameters, tokens or compute), the remaining, reducible part of the loss shrinks as a power of $$x$$:

$$
\begin{gathered}
L(x) \approx E + \frac{k}{x^{\gamma}} \\
\Longleftrightarrow \quad \log\big(L(x) - E\big) = \log k - \gamma \log x.
\end{gathered}
$$

On a log-log plot of reducible loss against $$x$$, a power law is a straight line with slope $$-\gamma$$. That is what makes extrapolation practical: a line fitted through cheap runs can be extended by several orders of magnitude to predict an expensive one.

![Seven small training runs between 10^18 and 10^21 FLOPs appear on a log-log plot of reducible loss against compute; a straight line is fitted through them and extended to 10^24 FLOPs, where an orange star marks the predicted loss of a large run at 10^23 FLOPs.]({{ '/assets/blog/chinchilla-overtraining-economics/scaling-law-extrapolation.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 2. A scaling law in action. Each teal dot is a cheap training run. On logarithmic axes the dots fall on a straight line, so the line can be extended far to the right to predict the loss of a run a hundred times larger than any that was actually trained. The points are generated from the fitted law used later in this post, for illustration.*

The first widely used scaling laws for language models, from [Kaplan et al. (2020)](https://arxiv.org/abs/2001.08361), addressed a practical question as well: as the compute budget $$C$$ grows, how should it be split between parameters $$N$$ and tokens $$D$$? Both optimal quantities grow as powers of compute,

$$N_{\text{opt}} \propto C^{a}, \qquad D_{\text{opt}} \propto C^{b}, \qquad a + b = 1,$$

where $$a + b = 1$$ because $$C \approx 6ND$$. Kaplan et al. report $$a \approx 0.73$$, with data requirements growing only as $$C^{0.27}$$: most of any extra compute should go into a larger model, with comparatively little extra data. Models of that period followed the advice. DeepMind's Gopher, for example, had 280B parameters and was trained on 300B tokens, roughly one token per parameter.

The Chinchilla study ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)) revisited the question with more than 400 training runs, covering models from 70M to over 16B parameters trained on 5B to 500B tokens. Its three independent estimation methods all gave $$a \approx b \approx 0.5$$ (between 0.46 and 0.50 for $$a$$): model size and training data should grow at about the same rate as compute increases. By that standard, most large models of the time were undertrained. To test the claim, the authors trained Chinchilla, a 70B-parameter model, on 1.4T tokens, with roughly the same training compute as Gopher:

$$
\begin{aligned}
\text{Gopher:} \quad & 6 \times 280\text{B} \times 300\text{B} \approx 5.0 \times 10^{23} \ \text{FLOPs} \\
\text{Chinchilla:} \quad & 6 \times 70\text{B} \times 1.4\text{T} \approx 5.9 \times 10^{23} \ \text{FLOPs}
\end{aligned}
$$

The paper reports a budget of $$5.76 \times 10^{23}$$ FLOPs for both models; the simpler $$6ND$$ estimate above comes within about 15% of that for each. Although it was four times smaller, Chinchilla outperformed Gopher on a large range of downstream tasks. Its ratio of 1.4T tokens to 70B parameters is 20 tokens per parameter. The paper does not state this as a rule, but its table of compute-optimal model sizes implies roughly the same ratio at every scale, and "20 tokens per parameter" became the field's shorthand for it.

![Hand-drawn comparison: Gopher has a large 280B-parameter box and a short 300B-token bar, Chinchilla a box one quarter the size (70B parameters) and a 1.4T-token bar about 4.7 times longer; both used about the same training compute, and Chinchilla performed better on most benchmarks.]({{ '/assets/blog/chinchilla-overtraining-economics/gopher-vs-chinchilla.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 3. The experiment that made Chinchilla famous. Box area shows model size and bar length shows training data, both to scale. With roughly the same compute, the smaller model trained on far more data came out ahead.*

The same comparison can be made with the fitted loss law developed in the next sections. Holding compute fixed at Chinchilla's budget and sliding along the possible splits traces a U-shaped curve, which Hoffmann et al. call an IsoFLOP profile: models that are too large are starved of data, models that are too small cannot use it, and the minimum sits near 70B parameters.

![At Chinchilla's fixed budget of about 5.9 x 10^23 FLOPs, a dot slides along the iso-compute line from 10B to 400B parameters while the Epoch-fit loss traces a U-shaped curve; the minimum is near 70B (Chinchilla, loss 1.977), and a 280B model at the same budget reaches only 1.995.]({{ '/assets/blog/chinchilla-overtraining-economics/isoflop-profile.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 4. Every point on the left-hand line costs the same to train; it only changes how the budget is split between model size and data. The right-hand panel shows the resulting loss. Very large models (right) see too little data and very small ones (left) are too small to use it, so the loss is lowest in between, close to Chinchilla's 70B parameters.*

"Compute-optimal" has a precise meaning here: the lowest loss achievable with a fixed training budget, or equivalently, the cheapest training run that reaches a given loss. Nothing in that definition refers to what the model costs to run once training is finished. Chinchilla says how to spend training compute. Which model is best to deploy is a separate question.

## Training cost is only part of the bill

The rest of the post derives the Chinchilla optimum and then extends it in four stages. Counting lifetime inference adds one term to the optimality condition, and that term moves the optimum toward smaller models. Dollars move it further. Measured in money instead of FLOPs, inference is the more expensive phase, so its weight in the objective grows. GPU memory then comes into play. Because it is sold in discrete sizes, practical optima sit just below memory limits instead of at the smooth analytical point. Finally, repeated data and sensitivity to quantization limit how far overtraining can usefully go.

## How the Chinchilla optimum is derived

This section derives the 20-tokens-per-parameter rule from the Chinchilla loss law. The serving-aware version later in the post repeats the same steps with one extra cost term, so each step is worth following closely here.

The starting point is a model of where a language model's loss comes from. Chinchilla splits the test loss into three parts. The first is a floor, $$E$$, that no model can go below; the authors interpret it as the entropy of natural text itself. The second is the error caused by the model being too small: a network with too few parameters cannot represent all the patterns in the data, however long it trains. The third is the error caused by too little training: a model that has seen too few tokens has not yet learned to make good use of the parameters it has. Adding parameters shrinks the second term and adding tokens shrinks the third, but both cost compute. With a fixed budget, the question is how to divide it between them.

![Test loss as a stack of three parts: the irreducible floor E, the A/N^alpha error from a model that is too small, and the B/D^beta error from too little data; a fixed compute budget C ~ 6ND is split between shrinking the last two.]({{ '/assets/blog/chinchilla-overtraining-economics/two-error-budgets.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 5. A model's loss has three parts. The grey floor cannot be removed by any model. The blue block shrinks as the model gets bigger, and the orange block shrinks as the model trains on more text. A fixed compute budget pays for both, so the question is how to divide it.*

[Hoffmann et al.](https://arxiv.org/abs/2203.15556) express this picture as a parametric law:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

Here $$N$$ is the number of parameters and $$D$$ the number of training tokens. The two fractions are the "model too small" and "too little data" terms, each shrinking as a power of its own resource, and the constants $$E, A, B, \alpha, \beta$$ are fitted to hundreds of training runs. Training a dense transformer takes approximately $$C \approx 6ND$$ FLOPs: about 2 per parameter per token for the forward pass and 4 for the backward pass.

To find the best split, minimize $$L$$ subject to the budget constraint $$6ND = C$$. Substituting $$D = C/(6N)$$ turns this into a problem in one variable, and setting $$dL/dN = 0$$ gives

$$
\begin{aligned}
\frac{dL}{dN} &= -\frac{\alpha A}{N^{\alpha+1}} + \frac{\beta B}{D^{\beta+1}} \cdot \frac{C}{6N^2} \\
&= \frac{1}{N}\left(-\alpha A N^{-\alpha} + \beta B D^{-\beta}\right) = 0
\end{aligned}
$$

which simplifies to the **balance condition**

$$\alpha A N^{-\alpha} = \beta B D^{-\beta}.$$

The balance condition has a simple economic reading. The term $$\alpha A N^{-\alpha}$$ measures how much a 1% increase in $$N$$ lowers the loss, and $$\beta B D^{-\beta}$$ measures the same for a 1% increase in $$D$$ (each up to the same constant factor). Under $$C = 6ND$$, both increases cost the same extra compute. At the optimum they must therefore buy the same loss reduction: if one bought more, moving compute toward it would lower the loss at no extra cost. Solving the condition together with $$6ND = C$$ gives

$$
\begin{gathered}
N^* = G\left(\frac{C}{6}\right)^{\frac{\beta}{\alpha+\beta}}, \qquad D^* = G^{-1}\left(\frac{C}{6}\right)^{\frac{\alpha}{\alpha+\beta}}, \\
G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}}.
\end{gathered}
$$

When $$\alpha \approx \beta$$, both exponents are close to $$\tfrac{1}{2}$$, so model size and data should each grow roughly as the square root of compute. Doubling the budget multiplies both by about $$\sqrt{2}$$, which keeps the ratio of tokens to parameters roughly constant. With the fitted constants, that ratio comes out at about 20.

The same result can be seen geometrically. In log coordinates, $$x = \log N$$ and $$y = \log D$$, every training run with the same budget $$6ND = C$$ lies on the straight line $$x + y = \text{const}$$, which has slope $$-1$$. Every run that reaches the same loss lies on a curved iso-loss contour that bends toward the origin, because parameters and data can stand in for each other only with diminishing returns. The cheapest way to reach a given loss is the point where its contour just touches a compute line, which is where the contour's slope equals $$-1$$. The slope of an iso-loss contour in log space is $$-\alpha A N^{-\alpha} / (\beta B D^{-\beta})$$, so the tangency requirement, slope $$= -1$$, is exactly the balance condition. As $$C$$ grows, the tangency points trace out the compute-optimal frontier: the line along which every efficiently trained model should sit.

![A fixed-compute line sweeps from 10^21 to 10^25 FLOPs across the Epoch-fit iso-loss contours; its tangency point, where alpha A N^-alpha = beta B D^-beta, runs along the D = 20N line as D/N drifts from about 21.6 to 17.1.]({{ '/assets/blog/chinchilla-overtraining-economics/chinchilla-frontier.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 6. Each coloured curve joins every combination of model size and data size that reaches the same loss. The white dashed line joins every combination that costs the same training compute. The red dot marks where the line just touches a curve, which is the cheapest way to reach that loss. As the budget grows, the dot climbs along the red dashed line of about 20 tokens per parameter.*

One caveat concerns which fitted constants to trust. Hoffmann et al. estimated the optimum in three independent ways, and the parametric fit above was the third. Its published coefficients ($$\alpha = 0.34$$, $$\beta = 0.28$$) do not reproduce the paper's own 20-tokens-per-parameter result. [Besiroglu et al. (2024)](https://arxiv.org/abs/2404.10102) reconstructed the underlying data from the paper's figures, refitted the law and obtained $$E = 1.82$$, $$A = 482.01$$, $$B = 2085.43$$, $$\alpha = 0.3478$$, $$\beta = 0.3658$$, which agree with the other two approaches. This post uses that refit throughout (called `EPOCH` in the code) and keeps the original coefficients as `HOFFMANN` for comparison.

### Setting up the code

Everything in the post is either closed-form algebra or a one-dimensional search, so the only dependencies are NumPy, SciPy and matplotlib. Nothing is random and nothing is downloaded. The seed is set only so that extensions to the code remain reproducible.

```python
%pip install -q "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
import math
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
import scipy
import matplotlib
from scipy.optimize import minimize_scalar

SEED = 0
np.random.seed(SEED)  # nothing here is random; seeded anyway so readers' extensions stay reproducible
np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
print(f"numpy {np.__version__} | scipy {scipy.__version__} | matplotlib {matplotlib.__version__}")
```
```text
numpy 2.3.3 | scipy 1.16.2 | matplotlib 3.10.8
```

### Computing the Chinchilla optimum

The `ScalingFit` dataclass stores the five constants and evaluates $$L(N, D)$$. The function `chinchilla_optimum` implements the closed form above: `G` is $$G$$, and `(C / 6) ** (b / (a + b))` is $$(C/6)^{\beta/(\alpha+\beta)}$$. The cell prints the optimal model at five budgets, from $$10^{21}$$ FLOPs (a small academic run) to $$10^{25}$$ (frontier scale), under both fits. It then plots the iso-loss contours, the iso-compute lines and the tangency points. The `D/N` column is the one to watch.

```python
@dataclass(frozen=True)
class ScalingFit:
    """Parametric loss L(N, D) = E + A N^-alpha + B D^-beta."""
    name: str
    E: float
    A: float
    B: float
    alpha: float
    beta: float

    def loss(self, N, D):
        return self.E + self.A * N ** -self.alpha + self.B * D ** -self.beta

HOFFMANN = ScalingFit("Hoffmann 2022", E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)
EPOCH = ScalingFit("Epoch 2024", E=1.82, A=482.01, B=2085.43, alpha=0.3478, beta=0.3658)

def chinchilla_optimum(fit: ScalingFit, C: float) -> tuple[float, float]:
    """Minimize L(N, D) subject to 6ND = C. Balance: alpha A N^-alpha = beta B D^-beta."""
    a, b = fit.alpha, fit.beta
    G = (a * fit.A / (b * fit.B)) ** (1 / (a + b))
    N = G * (C / 6) ** (b / (a + b))  # N* grows as C^(beta / (alpha + beta))
    return N, C / (6 * N)

print(f"{'C (FLOPs)':>10} | {'Epoch N*':>9} {'D*':>9} {'D/N':>5} | {'Hoffmann D/N':>12}")
for C in [1e21, 1e22, 1e23, 1e24, 1e25]:
    N, D = chinchilla_optimum(EPOCH, C)
    Nh, Dh = chinchilla_optimum(HOFFMANN, C)
    print(f"{C:>10.0e} | {N:>9.2e} {D:>9.2e} {D / N:>5.1f} | {Dh / Nh:>12.1f}")

# Geometry: iso-loss contours vs iso-compute lines (straight lines of slope -1 in log-log space)
logN, logD = np.meshgrid(np.linspace(8.5, 12, 300), np.linspace(10, 14, 300))
fig, ax = plt.subplots(figsize=(6.5, 5))
cs = ax.contour(logN, logD, EPOCH.loss(10 ** logN, 10 ** logD), levels=np.arange(1.95, 2.45, 0.05), cmap="viridis")
ax.clabel(cs, fmt="%.2f", fontsize=7)
for C in [1e21, 1e22, 1e23, 1e24, 1e25]:
    n = np.linspace(8.5, 12, 2)
    ax.plot(n, np.log10(C / 6) - n, "k:", lw=0.8)
    N, D = chinchilla_optimum(EPOCH, C)
    ax.plot(np.log10(N), np.log10(D), "ro", ms=5)
ax.plot([8.5, 12], [8.5 + np.log10(20), 12 + np.log10(20)], "r--", lw=1, label="D = 20 N")
ax.set(xlim=(8.5, 12), ylim=(10, 14), xlabel="log10 N (parameters)", ylabel="log10 D (training tokens)",
       title="Compute-optimal = iso-loss tangent to iso-compute (Epoch fit)")
ax.legend(loc="upper left")
plt.show()
```
```text
 C (FLOPs) |  Epoch N*        D*   D/N | Hoffmann D/N
     1e+21 |  2.78e+09  6.00e+10  21.6 |         50.1
     1e+22 |  9.05e+09  1.84e+11  20.4 |         62.6
     1e+23 |  2.94e+10  5.66e+11  19.2 |         78.2
     1e+24 |  9.59e+10  1.74e+12  18.1 |         97.7
     1e+25 |  3.12e+11  5.34e+12  17.1 |        122.1
```
![Output of cell 2]({{ '/assets/blog/chinchilla-overtraining-economics/cell-02-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 7. The same geometry computed directly from the Epoch fit. Coloured curves are loss contours, and dotted black lines are fixed compute budgets from 10²¹ to 10²⁵ FLOPs. The red dots, the cheapest model for each budget, lie almost exactly on the red dashed line of 20 tokens per parameter.*

Under the Epoch fit, the optimal ratio drifts only from 21.6 to 17.1 tokens per parameter across four orders of magnitude of compute. That near-constant ratio is the "20" rule. The closed form explains why the drift is so slow: $$D^*/N^* \propto C^{(\alpha-\beta)/(\alpha+\beta)}$$, and with $$\alpha = 0.3478 < \beta = 0.3658$$ the exponent is small and negative, $$-0.025$$. Hoffmann's original coefficients have $$\alpha > \beta$$, which flips the sign to $$+0.097$$. The ratio then climbs from 50.1 to 122.1, contradicting the paper's own headline result.

In the plot, each red dot marks where a dotted compute line just touches a loss contour, and the dots sit on the dashed $$D = 20N$$ line. Points above and to the left of that line belong to models that are small relative to their data, so parameters are the bottleneck, while points below and to the right have more parameters than their data can train well. The rest of the post changes the slope of the dotted lines and follows where the tangency point goes.

## Counting the cost of serving

Chinchilla prices a parameter at $$6D$$ FLOPs, the cost of training it on $$D$$ tokens. After deployment, that same parameter costs another 2 FLOPs for every token the model reads or generates in production. Writing $$D_{\text{inf}}$$ for the total number of tokens served over the model's life, the true price of a parameter becomes $$6D_{\text{tr}} + 2D_{\text{inf}}$$. A training token, by contrast, still costs $$6N$$, because data is paid for only once. Under heavy serving, parameters become expensive relative to tokens, and the cost-minimizing choice shifts toward fewer parameters and more training tokens. That shift is what "overtraining" refers to.

The formal version of this argument is due to [Sardana et al. (2023)](https://arxiv.org/abs/2401.00448). The problem is turned around: the required loss $$L_0$$ is fixed, and the goal is the cheapest model that reaches it over its entire life:

$$
\begin{gathered}
\min_{N,\,D_{\text{tr}}} \; 6ND_{\text{tr}} + 2ND_{\text{inf}} \\
\text{subject to} \quad L(N, D_{\text{tr}}) = L_0.
\end{gathered}
$$

The Lagrangian is

$$
\begin{aligned}
\mathcal{J} = {} & 6ND_{\text{tr}} + 2ND_{\text{inf}} \\
& + \lambda\left(E + AN^{-\alpha} + BD_{\text{tr}}^{-\beta} - L_0\right).
\end{aligned}
$$

Setting both partial derivatives to zero gives

$$
\begin{aligned}
\frac{\partial \mathcal{J}}{\partial N} &= 6D_{\text{tr}} + 2D_{\text{inf}} - \lambda\,\alpha A N^{-\alpha-1} = 0 \\
&\Rightarrow\;\; \lambda\,\alpha A N^{-\alpha} = N\,(6D_{\text{tr}} + 2D_{\text{inf}})
\end{aligned}
$$

$$
\begin{aligned}
\frac{\partial \mathcal{J}}{\partial D_{\text{tr}}} &= 6N - \lambda\,\beta B D_{\text{tr}}^{-\beta-1} = 0 \\
&\Rightarrow\;\; \lambda\,\beta B D_{\text{tr}}^{-\beta} = 6ND_{\text{tr}}
\end{aligned}
$$

Dividing the first equation by the second cancels the multiplier $$\lambda$$, and $$N$$ cancels as well:

$$\boxed{\;\frac{\alpha A N^{-\alpha}}{\beta B D_{\text{tr}}^{-\beta}} = 1 + \frac{D_{\text{inf}}}{3D_{\text{tr}}}\;}$$

With $$D_{\text{inf}} = 0$$, the right-hand side equals 1, which is Chinchilla's balance condition. The new term is the ratio of serving tokens to training tokens, divided by 3 because a training token costs three times as much as a served token (6 FLOPs per parameter against 2). If a model is expected to serve three times as many tokens as it was trained on, the right-hand side becomes 2. At the optimum, a 1% increase in model size must then buy twice the loss reduction of a 1% increase in data, because each parameter now costs twice as much. The left-hand side grows as $$N$$ falls and $$D_{\text{tr}}$$ rises, so the only way to satisfy a larger right-hand side is a smaller model trained for longer.

Geometrically, the iso-loss curve for $$L_0$$ stays where it was; what changes is the family of cost lines. A line of constant lifecycle cost $$K = 6ND_{\text{tr}} + 2ND_{\text{inf}}$$ has slope

$$
\begin{aligned}
\frac{d\log D_{\text{tr}}}{d\log N}\bigg\vert_{K} &= -\frac{6ND_{\text{tr}} + 2ND_{\text{inf}}}{6ND_{\text{tr}}} \\
&= -\left(1 + \frac{D_{\text{inf}}}{3D_{\text{tr}}}\right).
\end{aligned}
$$

With no serving, this is Chinchilla's slope of $$-1$$. As $$D_{\text{inf}}$$ grows, the cost lines become steeper. A steeper line touches a convex curve higher up and further to the left, where the curve is itself steeper. The tangency point therefore slides along the fixed iso-loss curve toward small $$N$$ and large $$D_{\text{tr}}$$, away from the $$D = 20N$$ line and into the overtrained region.

![On the fixed iso-loss curve L0 = 2.035, the lifecycle iso-cost curve steepens as lifetime served tokens grow from zero to 10^15, and the optimum slides from a 29.4B model at 19 tokens per parameter to a 5.8B model at several thousand tokens per parameter, deep in the overtrained region.]({{ '/assets/blog/chinchilla-overtraining-economics/sliding-optimum.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 8. The teal curve is fixed: every model on it reaches the same loss. The yellow curve joins combinations with the same total cost, training plus serving. As expected traffic grows, the yellow curve tilts more steeply and the cheapest point (yellow dot) slides up and to the left, toward smaller models trained on far more tokens. The shaded region marks models trained beyond the Chinchilla ratio.*

### An inference-aware optimizer

The cell fixes the target loss at the loss of the Chinchilla-optimal model for $$10^{23}$$ FLOPs. That model has 29.4B parameters and 0.57T training tokens. The cell then searches for the cheapest model that reaches that loss across a range of serving volumes, eliminating the constraint instead of carrying a Lagrange multiplier. For any $$N$$, the function `tokens_on_iso_loss` solves $$L(N, D) = L_0$$ for $$D$$ in closed form,

$$D_{\text{tr}}(N) = \left(\frac{B}{L_0 - E - AN^{-\alpha}}\right)^{1/\beta},$$

which leaves a one-dimensional minimization over $$\log N$$, handled by `minimize_scalar`. Models smaller than `N_floor`, where $$AN^{-\alpha} \ge L_0 - E$$, cannot reach $$L_0$$ even with unlimited data, so the search starts just above that size. A helper, `balance_ratio`, computes the left-hand side of the boxed equation so that the printed output can check the derivation against the numerical optimum.

```python
C_REF = 1e23
N_CH, D_CH = chinchilla_optimum(EPOCH, C_REF)  # a ~30B Chinchilla-optimal model
L0 = EPOCH.loss(N_CH, D_CH)                   # the target loss every model below must hit

def lifecycle_cost(N, D_tr, D_inf, cost_ratio=1.0):
    """Training (6 N D_tr) plus serving (2 N per token), serving FLOPs weighted by cost_ratio."""
    return 6 * N * D_tr + cost_ratio * 2 * N * D_inf

def tokens_on_iso_loss(fit: ScalingFit, N: float, L0: float) -> float:
    """Solve L(N, D) = L0 for D: the training tokens a model of size N needs (inf if it never gets there)."""
    gap = L0 - fit.E - fit.A * N ** -fit.alpha
    return (fit.B / gap) ** (1 / fit.beta) if gap > 0 else math.inf

def lifecycle_optimum(fit: ScalingFit, L0: float, D_inf: float, cost_ratio: float = 1.0) -> tuple[float, float]:
    """Minimize lifecycle cost on the iso-loss curve L(N, D_tr) = L0 (constraint eliminated by solving for D)."""
    N_floor = (fit.A / (L0 - fit.E)) ** (1 / fit.alpha)  # below this size, infinite data still misses L0
    cost_at = lambda logN: math.log(lifecycle_cost(10 ** logN, tokens_on_iso_loss(fit, 10 ** logN, L0), D_inf, cost_ratio))
    res = minimize_scalar(cost_at, bounds=(math.log10(N_floor) + 1e-6, 12.0), method="bounded", options={"xatol": 1e-10})
    N = 10 ** res.x
    return N, tokens_on_iso_loss(fit, N, L0)

def balance_ratio(fit: ScalingFit, N: float, D: float) -> float:
    """Left side of the optimality condition: alpha A N^-alpha / (beta B D^-beta)."""
    return (fit.alpha * fit.A * N ** -fit.alpha) / (fit.beta * fit.B * D ** -fit.beta)

print(f"Target loss L0 = {L0:.4f}  (Chinchilla-optimal at C=1e23: N={N_CH:.2e}, D={D_CH:.2e})\n")
print(f"{'D_inf':>8} | {'N*':>9} {'D_tr*':>9} {'D/N':>7} | {'LHS':>7} {'1+D_inf/3D':>10}")
D_INF_GRID = np.logspace(10, 15, 26)
sweep = []
for D_inf in np.concatenate([[0.0], D_INF_GRID]):
    N, D = lifecycle_optimum(EPOCH, L0, D_inf)
    sweep.append((D_inf, N, D))
    if D_inf == 0 or math.log10(D_inf) % 1 == 0:
        print(f"{D_inf:>8.0e} | {N:>9.2e} {D:>9.2e} {D / N:>7.0f} | {balance_ratio(EPOCH, N, D):>7.3f} {1 + D_inf / (3 * D):>10.3f}")
print(f"\nD_inf = 0 reproduces cell 2: N* matches closed form -> {np.isclose(sweep[0][1], N_CH, rtol=1e-3)}")

sweep = np.array(sweep[1:])
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.loglog(sweep[:, 0], sweep[:, 1], "b-", label="N* (parameters)")
ax.loglog(sweep[:, 0], sweep[:, 2] / sweep[:, 1], "r-", label="D_tr* / N* (tokens per param)")
ax.axhline(N_CH, color="b", ls=":", lw=1)
ax.set(xlabel="lifetime served tokens D_inf", title=f"Fixed loss L0 = {L0:.3f}: serving demand shrinks the model")
ax.legend()
plt.show()
```
```text
Target loss L0 = 2.0349  (Chinchilla-optimal at C=1e23: N=2.94e+10, D=5.66e+11)

   D_inf |        N*     D_tr*     D/N |     LHS 1+D_inf/3D
   0e+00 |  2.94e+10  5.66e+11      19 |   1.000      1.000
   1e+10 |  2.92e+10  5.71e+11      20 |   1.006      1.006
   1e+11 |  2.74e+10  6.10e+11      22 |   1.055      1.055
   1e+12 |  1.97e+10  9.07e+11      46 |   1.367      1.367
   1e+13 |  1.14e+10  2.43e+12     214 |   2.373      2.373
   1e+14 |  7.47e+09  9.48e+12    1269 |   4.518      4.518
   1e+15 |  5.82e+09  4.38e+13    7511 |   8.619      8.619

D_inf = 0 reproduces cell 2: N* matches closed form -> True
```
![Output of cell 3]({{ '/assets/blog/chinchilla-overtraining-economics/cell-03-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 9. As lifetime serving traffic rises from left to right, the best model size at a fixed loss (blue) falls from about 29B toward 6B. Over the same range, the number of training tokens per parameter (red) climbs from about 20 to several thousand.*

The first row is a sanity check. With no serving, the optimizer recovers the closed-form Chinchilla point (29.4B parameters, 0.57T tokens, 19 tokens per parameter), and the final line confirms the match. The `LHS` and `1+D_inf/3D` columns agree to three decimal places in every row, so the numerical optimum satisfies the boxed condition.

The table changes slowly at first and then quickly. Serving $$10^{11}$$ tokens, about a sixth of the training set, barely moves the optimum (27.4B, 22 tokens per parameter). At $$10^{12}$$ served tokens the best model is already down to 19.7B at 46 tokens per parameter. At $$10^{13}$$ it is 11.4B at 214, and at $$10^{14}$$ it is 7.47B at 1,269: an overtrained model in the Llama 3 8B range that matches the loss of the 29.4B Chinchilla model. The shift gathers pace once $$D_{\text{inf}}$$ becomes comparable to $$3D_{\text{tr}}$$, the point at which the new term stops being negligible.

The model cannot shrink indefinitely. At $$10^{15}$$ served tokens it is 5.82B and needs 43.8T training tokens. Near `N_floor`, each further reduction in parameters requires a disproportionate amount of extra data, which is where the data limits discussed later begin to bind.

## Why an inference FLOP costs more than a training FLOP

The analysis so far has priced a serving FLOP and a training FLOP identically. In practice they differ, because hardware executes the two workloads very differently.

Pretraining feeds the GPU large batches of long sequences, so every weight loaded from memory is reused for thousands of multiply-adds and the arithmetic units stay busy. The standard measure of this is **MFU (model FLOPs utilization)**: the FLOPs per second the model actually achieves, divided by the hardware's peak FLOPs per second. Well-tuned training runs achieve high MFU.

Text generation, or **decode**, produces one token per sequence per forward pass. Each step must stream every weight from GPU memory, along with the **KV cache** (the stored attention keys and values for all previous tokens), while performing only a little arithmetic per byte loaded. The GPU therefore spends most of its time waiting on memory bandwidth. [Pope et al. (2022)](https://arxiv.org/abs/2211.05102) report 76% MFU when PaLM 540B processes prompt tokens in large batches, and much lower MFU for decode, particularly at the small batch sizes that latency-sensitive serving requires. Long contexts widen the gap, since the KV cache read at every step grows with context length.

As a result, a FLOP spent on generation can cost several times as much as a training FLOP in GPU-hours and dollars. The cost model can reflect this by giving each phase its own price per FLOP, $$c_{\text{tr}}$$ and $$c_{\text{inf}}$$:

$$\text{cost} = c_{\text{tr}} \cdot 6ND_{\text{tr}} + c_{\text{inf}} \cdot 2ND_{\text{inf}}.$$

Repeating the Lagrangian derivation changes only the right-hand side:

$$\frac{\alpha A N^{-\alpha}}{\beta B D_{\text{tr}}^{-\beta}} = 1 + \frac{(c_{\text{inf}}/c_{\text{tr}})\,D_{\text{inf}}}{3D_{\text{tr}}}.$$

The cost ratio appears only as a multiplier on $$D_{\text{inf}}$$, so serving FLOPs that cost five times as much are equivalent to five times the traffic. The next cell checks this and plots the optimal size for $$c_{\text{inf}}/c_{\text{tr}} \in \{1, 5, 10\}$$. These ratios are illustrative; the right value depends on the hardware, batch sizes and latency targets of a particular deployment.

```python
COST_RATIOS = [1.0, 5.0, 10.0]  # c_inf / c_tr: how much more a serving FLOP costs than a training FLOP
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for c in COST_RATIOS:
    Ns = [lifecycle_optimum(EPOCH, L0, D_inf, cost_ratio=c)[0] for D_inf in D_INF_GRID]
    ax.loglog(D_INF_GRID, Ns, label=f"c_inf / c_tr = {c:g}")
ax.set(xlabel="lifetime served tokens D_inf", ylabel="optimal N*", title="Pricier inference = more traffic, same curve")
ax.legend()

# The condition only ever sees c * D_inf, so cost ratio 10 at D_inf equals ratio 1 at 10 * D_inf
same = [np.allclose(lifecycle_optimum(EPOCH, L0, D_inf, cost_ratio=10.0),
                    lifecycle_optimum(EPOCH, L0, 10 * D_inf, cost_ratio=1.0), rtol=1e-3)
        for D_inf in [1e11, 1e12, 1e13]]
print(f"ratio 10 @ D_inf  ==  ratio 1 @ 10*D_inf : {same}")
for c in COST_RATIOS:
    N, D = lifecycle_optimum(EPOCH, L0, 1e13, cost_ratio=c)
    print(f"D_inf = 1e13, c = {c:>4g}: N* = {N:.2e}, D_tr*/N* = {D / N:,.0f}")
plt.show()
```
```text
ratio 10 @ D_inf  ==  ratio 1 @ 10*D_inf : [True, True, True]
D_inf = 1e13, c =    1: N* = 1.14e+10, D_tr*/N* = 214
D_inf = 1e13, c =    5: N* = 8.30e+09, D_tr*/N* = 739
D_inf = 1e13, c =   10: N* = 7.47e+09, D_tr*/N* = 1,269
```
![Output of cell 4]({{ '/assets/blog/chinchilla-overtraining-economics/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 10. The optimal model size for three prices of inference relative to training. All three curves have the same shape. Making inference 5 or 10 times more expensive shifts the curve to the left, exactly as if traffic were 5 or 10 times higher.*

The three `True` values confirm the algebra: at each traffic level tested, the optimum for a cost ratio of 10 at a given $$D_{\text{inf}}$$ matches the optimum for a ratio of 1 at ten times that traffic. On the log-log plot, the three curves are a single curve shifted left by $$\log_{10} 5$$ and $$\log_{10} 10$$.

At a fixed $$10^{13}$$ served tokens, the best model shrinks from 11.4B to 8.30B when serving costs five times as much, and to 7.47B (1,269 tokens per parameter) at ten times. That is exactly the cell 3 result for $$10^{14}$$ served tokens at a ratio of 1. A modest product served on poorly utilized hardware can therefore face the same economics as a far more popular one.

## How quickly overtraining pays for itself

Overtraining behaves like an investment. A smaller model costs more to train up front and recovers that premium gradually, through cheaper serving on every token.

The next cell takes the 29.4B Chinchilla model from cell 3 and compares it with smaller models trained to the *same* loss, $$L_0 = 2.0349$$. For each, it reports the training tokens required, the training cost relative to the Chinchilla model (`train x`), and the **breakeven point**: the number of served tokens at which the two total bills are equal. The smaller model saves $$2(N_{\text{ch}} - N)$$ FLOPs on every served token, at serving price $$c_{\text{inf}}$$, so

$$D_{\text{breakeven}} = \frac{6ND_{\text{tr}} - 6N_{\text{ch}}D_{\text{ch}}}{(c_{\text{inf}}/c_{\text{tr}}) \cdot 2(N_{\text{ch}} - N)},$$

where the numerator is the additional training cost and the denominator is the saving per served token. The cell uses $$c_{\text{inf}}/c_{\text{tr}} = 5$$ and converts tokens to days at three illustrative traffic levels: $$10^9$$, $$10^{10}$$ and $$10^{11}$$ tokens per day.

```python
COST_RATIO = 5.0  # illustrative decode-vs-training cost gap
train_ch = 6 * N_CH * D_CH
print(f"Chinchilla-optimal: N = {N_CH / 1e9:.1f}B, D = {D_CH / 1e12:.2f}T, train = {train_ch:.2e} FLOPs\n")
print(f"{'N':>5} {'D_tr':>7} {'D/N':>6} {'train x':>8} | {'breakeven tokens':>16} | days @ 1e9 / 1e10 / 1e11 tok/day")
for N_ot in [6e9, 8e9, 10e9, 14e9, 20e9]:
    D_ot = tokens_on_iso_loss(EPOCH, N_ot, L0)
    premium = 6 * N_ot * D_ot - train_ch
    breakeven = premium / (COST_RATIO * 2 * (N_CH - N_ot))  # served tokens where the totals cross
    days = "  ".join(f"{breakeven / r:>7,.0f}" for r in [1e9, 1e10, 1e11])
    print(f"{N_ot / 1e9:>4.0f}B {D_ot / 1e12:>6.2f}T {D_ot / N_ot:>6.0f} {6 * N_ot * D_ot / train_ch:>8.2f} | {breakeven:>16.2e} | {days}")

N_OT = 8e9
D_OT = tokens_on_iso_loss(EPOCH, N_OT, L0)
TRAFFIC = 1e11  # served tokens per day, illustrative for a widely deployed model
days = np.linspace(0, 60, 400)
for N, D, name in [(N_CH, D_CH, f"Chinchilla {N_CH / 1e9:.1f}B"), (N_OT, D_OT, "overtrained 8B")]:
    plt.plot(days, lifecycle_cost(N, D, days * TRAFFIC, COST_RATIO) / train_ch, label=name)
day_cross = (6 * N_OT * D_OT - train_ch) / (COST_RATIO * 2 * (N_CH - N_OT)) / TRAFFIC
plt.axvline(day_cross, color="gray", ls=":", label=f"breakeven: day {day_cross:.0f}")
plt.gca().set(xlabel="days of serving at 1e11 tokens/day", ylabel="cost / Chinchilla training cost",
              title=f"Same loss, c_inf/c_tr = {COST_RATIO:g}")
plt.legend()
plt.show()
```
```text
Chinchilla-optimal: N = 29.4B, D = 0.57T, train = 1.00e+23 FLOPs

    N    D_tr    D/N  train x | breakeven tokens | days @ 1e9 / 1e10 / 1e11 tok/day
   6B  34.31T   5718    12.35 |         4.84e+12 |   4,841      484       48
   8B   7.08T    884     3.40 |         1.12e+12 |   1,117      112       11
  10B   3.37T    337     2.02 |         5.26e+11 |     526       53        5
  14B   1.56T    112     1.31 |         2.03e+11 |     203       20        2
  20B   0.89T     44     1.06 |         6.79e+10 |      68        7        1
```
![Output of cell 5]({{ '/assets/blog/chinchilla-overtraining-economics/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 11. Running total of cost for two models of identical quality. The 8B model (orange) starts higher because it needs far more training, but each day of serving adds less to its bill. The lines cross on day 11, and from then on the smaller model is the cheaper one.*

The up-front premium rises steeply as the model shrinks. Matching the 29.4B model's loss with an 8B model takes 7.08T tokens (884 per parameter) and 3.40 times the training compute. A 6B model needs 34.3T tokens and 12.35 times the compute; this is the steep left end of the iso-loss curve, expressed as cost. At the other end, a 20B model reaches the same loss for only 6% more training compute.

For a heavily used model, the payback is quick. The 8B model recovers its premium after $$1.12 \times 10^{12}$$ served tokens. At $$10^{11}$$ tokens per day, an illustrative figure for a widely deployed model, that takes 11 days. At $$10^{10}$$ tokens per day it takes 112 days, and at $$10^9$$ it takes 1,117 days, longer than most models remain in production. Overtraining is, in effect, a bet on traffic. In the plot, the 8B model's cumulative cost starts above the Chinchilla line, crosses it at day 11 and then pulls steadily away; by day 60 the gap is about ten times the original training bill.

![Cumulative cost over 60 days of serving at 10^11 tokens per day with c_inf/c_tr = 5: the overtrained 8B model starts at 3.4x the Chinchilla 29.4B training bill, crosses below it at day 11, and the green savings gap keeps widening.]({{ '/assets/blog/chinchilla-overtraining-economics/cost-crossover-race.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 12. The same comparison, animated. Once the lines cross on day 11, the green area between them is the money the smaller model saves, and it keeps growing for as long as both models stay in service.*

## How GPU memory shapes model sizes

The optimizer so far treats model size as a continuous variable. Hardware does not. To be served, a model's weights and KV cache must fit in GPU memory. Assuming bf16 weights (2 bytes per parameter) plus roughly 20% headroom for the KV cache and activations, a 24 GB GPU holds a model of about 10B parameters and an 80 GB GPU about 33B.

A model even slightly larger than that no longer fits on one GPU. Each weight matrix must then be split across several GPUs (**tensor parallelism**), and every transformer layer needs an all-reduce after its attention and MLP blocks, a collective operation that combines partial results across GPUs. The added communication lowers utilization, so serving cost per token jumps at each memory boundary instead of rising smoothly with $$N$$.

The cell represents this with an illustrative step penalty on serving cost:

| Tier | Fits up to | Serving-cost multiplier |
|---|---|---|
| 1× 24 GB | 10.0B | 0.7 (cheaper card) |
| 1× 80 GB | 33.3B | 1.0 |
| 2× 80 GB, tensor parallel | 66.7B | 1.3 |
| 4× 80 GB, tensor parallel | 133.3B | 1.6 |
| 8× 80 GB, tensor parallel | 266.7B | 1.9 |

The multipliers are assumptions, not measurements, and should be replaced with real prices where available. Because a step function defeats gradient-based solvers, `constrained_optimum` performs a dense grid search along the iso-loss curve. The left panel shows lifecycle cost at $$D_{\text{inf}} = 6 \times 10^{12}$$ as a heatmap with the $$L_0$$ curve overlaid, and the right panel tracks the optimal size across all serving volumes, with and without the memory cliffs.

```python
BYTES_PER_PARAM = 2.0 * 1.2  # bf16 weights + 20% headroom for KV cache / activations
TIERS = [(24e9, 0.7, "1x24GB"), (80e9, 1.0, "1x80GB"), (160e9, 1.3, "2x80GB TP"),
         (320e9, 1.6, "4x80GB TP"), (640e9, 1.9, "8x80GB TP")]  # (VRAM, serving-cost multiplier, label)

def serving_multiplier(N):
    """Step penalty: cheaper single small GPU, extra all-reduce overhead for each tensor-parallel tier."""
    mem = np.asarray(N, dtype=float) * BYTES_PER_PARAM
    return np.select([mem <= v for v, _, _ in TIERS], [m for _, m, _ in TIERS], default=np.inf)

def constrained_optimum(D_inf: float, cost_ratio: float, hardware: bool) -> float:
    """Grid search along the iso-loss curve (the step penalty breaks gradient-based solvers)."""
    Ns = np.logspace(9.65, 11.3, 6000)
    Ds = np.array([tokens_on_iso_loss(EPOCH, n, L0) for n in Ns])
    mult = serving_multiplier(Ns) if hardware else 1.0
    return Ns[np.argmin(6 * Ns * Ds + cost_ratio * 2 * Ns * D_inf * mult)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
D_INF_DEMO = 6e12
logN, logD = np.meshgrid(np.linspace(9.6, 11.3, 400), np.linspace(11, 14, 400))
cost = 6 * 10 ** logN * 10 ** logD + 2 * 10 ** logN * D_INF_DEMO * serving_multiplier(10 ** logN)
ax1.pcolormesh(logN, logD, np.log10(cost), cmap="magma", shading="auto")
ax1.contour(logN, logD, EPOCH.loss(10 ** logN, 10 ** logD), levels=[L0], colors="c")
for N_star, mk, lab in [(constrained_optimum(D_INF_DEMO, 1, False), "wo", "smooth optimum"),
                        (constrained_optimum(D_INF_DEMO, 1, True), "c*", "with VRAM cliffs")]:
    ax1.plot(np.log10(N_star), np.log10(tokens_on_iso_loss(EPOCH, N_star, L0)), mk, ms=10, label=f"{lab}: {N_star / 1e9:.1f}B")
for v, _, lab in TIERS[:3]:
    ax1.axvline(np.log10(v / BYTES_PER_PARAM), color="w", ls="--", lw=0.8)
ax1.set(xlabel="log10 N", ylabel="log10 D_tr", title=f"log10 lifecycle cost, D_inf = {D_INF_DEMO:.0e}")
ax1.legend(loc="upper right", fontsize=8)

smooth = [constrained_optimum(d, 1, False) for d in D_INF_GRID]
stepped = [constrained_optimum(d, 1, True) for d in D_INF_GRID]
ax2.semilogx(D_INF_GRID, np.array(smooth) / 1e9, "k--", label="smooth optimum")
ax2.semilogx(D_INF_GRID, np.array(stepped) / 1e9, "c-", lw=2, label="with VRAM cliffs")
for v, _, lab in TIERS[:2]:
    ax2.axhline(v / BYTES_PER_PARAM / 1e9, color="gray", ls=":", lw=1)
    ax2.text(D_INF_GRID[0], v / BYTES_PER_PARAM / 1e9 + 0.5, f"{lab} limit", fontsize=8)
ax2.set(xlabel="lifetime served tokens D_inf", ylabel="N* (billions)", title="Optima stick just below memory tiers")
ax2.legend()
for v, _, lab in TIERS:
    print(f"{lab:>10}: fits N <= {v / BYTES_PER_PARAM / 1e9:6.1f}B")
plt.show()
```
```text
    1x24GB: fits N <=   10.0B
    1x80GB: fits N <=   33.3B
 2x80GB TP: fits N <=   66.7B
 4x80GB TP: fits N <=  133.3B
 8x80GB TP: fits N <=  266.7B
```
![Output of cell 6]({{ '/assets/blog/chinchilla-overtraining-economics/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 13. Left: total cost across model size and training data, where darker means cheaper. The white dashed lines are GPU memory limits and the cyan curve is the target loss. Taking memory into account moves the best choice from 12.8B (white dot) to 10.0B (star), the largest model that fits on a single 24 GB card. Right: across a wide range of traffic, the memory-aware optimum (solid cyan) stays pinned at that 10B limit while the smooth optimum (dashed) keeps moving.*

In the heatmap, the dashed white lines mark the 24 GB, 80 GB and 160 GB limits, and cost jumps at each one when moving right. The smooth optimum (white dot) is a 12.8B model, which would need an 80 GB card. Once the cliffs are included, the optimum (cyan star) moves to 10.0B, the largest model that fits on a single 24 GB card, and makes up the lost parameters with extra training tokens along the same iso-loss curve.

The right panel shows that the effect holds across a wide range of traffic. From roughly $$6 \times 10^{12}$$ to $$2.5 \times 10^{13}$$ served tokens, the memory-aware optimum stays fixed at 10B while the smooth optimum keeps moving. Memory tiers are a plausible contributor to why released model families cluster at sizes such as 7 to 8B, 32B and 70B. In bf16, an 8B model fits on a single 24 GB card, a 32B model on a single 80 GB card, and a 70B model's weights on two 80 GB cards. The calculation shows how a smooth optimum over a wide band of traffic can be pulled onto such a boundary, although real release decisions also reflect factors outside this analysis.

## Reading a model card backwards

The same machinery can be run in reverse on a realistic release: an 8B model trained on 15T tokens. Given $$N$$ and $$D_{\text{tr}}$$, the left-hand side of the boxed condition can be computed directly, and the condition solved for the serving volume that would make this choice optimal:

$$D_{\text{inf}}^{\text{implied}} = \frac{3D_{\text{tr}}}{c_{\text{inf}}/c_{\text{tr}}}\left(\frac{\alpha A N^{-\alpha}}{\beta B D_{\text{tr}}^{-\beta}} - 1\right).$$

The cell also finds the Chinchilla-optimal model with the same loss, by bisection on compute, to show what the alternative would have looked like. It then turns to data supply. If 15T unique tokens are not available, some must be seen more than once, and [Muennighoff et al. (2023)](https://arxiv.org/abs/2305.16264) model the value of such repeated data with an "effective data" formula:

$$D' = U_D + U_D R_D^* \left(1 - e^{-R_D / R_D^*}\right),$$

where $$U_D$$ is the number of unique tokens, $$R_D$$ the number of repetitions (epochs minus one) and $$R_D^*$$ a fitted constant of about 15 in their paper (the code uses 15.4). While $$R_D \ll R_D^*$$, repeated tokens are worth almost as much as fresh ones, and however many epochs are run, the total saturates at $$U_D(1 + R_D^*)$$. The cell assumes an illustrative pool of 5T unique tokens.

```python
N_CARD, D_CARD = 8e9, 15e12  # an 8B model trained on 15T tokens
L_card = EPOCH.loss(N_CARD, D_CARD)
lhs = balance_ratio(EPOCH, N_CARD, D_CARD)
print(f"8B @ 15T: D/N = {D_CARD / N_CARD:,.0f} (~{D_CARD / N_CARD / 20:.0f}x Chinchilla), loss = {L_card:.4f}")
for c in [1.0, 5.0, 10.0]:
    implied = 3 * D_CARD * (lhs - 1) / c  # invert  LHS = 1 + c * D_inf / (3 D)
    print(f"  optimal if lifetime serving D_inf ~ {implied:.1e} tokens  (c_inf/c_tr = {c:g})")

C_same = 6 * N_CARD * D_CARD
lo, hi = 1e20, 1e26  # bisect on compute for the Chinchilla model with the same loss
for _ in range(100):
    mid = math.sqrt(lo * hi)
    lo, hi = (mid, hi) if EPOCH.loss(*chinchilla_optimum(EPOCH, mid)) > L_card else (lo, mid)
N_eq, D_eq = chinchilla_optimum(EPOCH, hi)
print(f"Chinchilla model with same loss: {N_eq / 1e9:.1f}B on {D_eq / 1e12:.2f}T "
      f"(training FLOPs {C_same / (6 * N_eq * D_eq):.1f}x cheaper, serving {N_eq / N_CARD:.1f}x pricier per token)\n")

R_STAR = 15.4  # Muennighoff et al.: value of repeated tokens decays exponentially, e-folding scale ~15 extra epochs
UNIQUE = 5e12  # illustrative pool of unique tokens
print(f"Unique pool {UNIQUE / 1e12:.0f}T, repeated:  epochs -> effective tokens -> loss of an 8B model")
for epochs in [1, 2, 3, 4, 8, 16, 32]:
    R = epochs - 1
    D_eff = UNIQUE + UNIQUE * R_STAR * (1 - math.exp(-R / R_STAR))
    print(f"  {epochs:>3} epochs ({epochs * UNIQUE / 1e12:>5.0f}T seen) -> {D_eff / 1e12:5.1f}T effective "
          f"({D_eff / (epochs * UNIQUE):4.0%}) -> loss {EPOCH.loss(N_CARD, D_eff):.4f}")
print(f"  ceiling: {UNIQUE * (1 + R_STAR) / 1e12:.0f}T effective tokens no matter how many epochs")
```
```text
8B @ 15T: D/N = 1,875 (~94x Chinchilla), loss = 2.0249
  optimal if lifetime serving D_inf ~ 1.9e+14 tokens  (c_inf/c_tr = 1)
  optimal if lifetime serving D_inf ~ 3.8e+13 tokens  (c_inf/c_tr = 5)
  optimal if lifetime serving D_inf ~ 1.9e+13 tokens  (c_inf/c_tr = 10)
Chinchilla model with same loss: 33.8B on 0.64T (training FLOPs 5.5x cheaper, serving 4.2x pricier per token)

Unique pool 5T, repeated:  epochs -> effective tokens -> loss of an 8B model
    1 epochs (    5T seen) ->   5.0T effective (100%) -> loss 2.0405
    2 epochs (   10T seen) ->   9.8T effective ( 98%) -> loss 2.0301
    3 epochs (   15T seen) ->  14.4T effective ( 96%) -> loss 2.0254
    4 epochs (   20T seen) ->  18.6T effective ( 93%) -> loss 2.0225
    8 epochs (   40T seen) ->  33.1T effective ( 83%) -> loss 2.0169
   16 epochs (   80T seen) ->  52.9T effective ( 66%) -> loss 2.0132
   32 epochs (  160T seen) ->  71.7T effective ( 45%) -> loss 2.0111
  ceiling: 82T effective tokens no matter how many epochs
```

Under the Epoch fit, the 8B/15T model reaches a loss of 2.0249, and that choice is lifecycle-optimal if the model serves about $$1.9 \times 10^{14}$$ tokens over its life with FLOP-priced serving, or $$3.8 \times 10^{13}$$ if serving FLOPs cost five times as much. At $$10^{11}$$ tokens per day, the second figure corresponds to about a year of traffic. That is a large volume for a single deployment. An open-weights model, however, is typically served by many independent operators at once, which makes the figure plausible in aggregate.

The alternative would have been a Chinchilla-optimal model with 33.8B parameters, trained on 0.64T tokens to the same loss. It would cost 5.5 times less to train, but 4.2 times more for every token it serves.

Data supply is the last question. With 5T unique tokens, three epochs provide 14.4T effective tokens, 96% of the 15T seen, so repetition is nearly free at that level. This agrees with Muennighoff et al.'s finding that up to about four epochs of repeated data are almost as good as fresh data. Beyond that, returns diminish quickly. Sixteen epochs (80T tokens seen) are worth only 52.9T effective tokens (66%), and no number of epochs exceeds 82T. The loss column tells the same story: going from 4 to 32 epochs, eight times the compute, improves the 8B model's loss only from 2.0225 to 2.0111. Pushing a small model much further requires genuinely new data, which helps explain the current interest in synthetic data.

## The limits of overtraining

The optimizer will keep shrinking the model for as long as forecast traffic grows. Three effects outside the scaling law stop that process.

Data repetition, already quantified in cell 7, comes first: effective data saturates. If the iso-loss curve calls for more training tokens than the effective-data ceiling allows, that point on the curve is unreachable, and the smallest feasible model is larger than the optimizer's answer.

Quantization is a second limit. Overtrained small models are usually served with quantized weights (INT8, INT4 or FP4) to save further memory and bandwidth. [Kumar et al. (2024)](https://arxiv.org/abs/2411.04330) find that the loss increase caused by post-training quantization grows as models are trained on more data, to the point where additional pretraining data can make the quantized model *worse*. One intuitive interpretation is that a heavily overtrained model stores more information in each weight, so rounding each weight costs more. Overtraining and aggressive quantization therefore work against each other, and pushing either to its limit erodes the gains of the other. The post deliberately omits a plot of this trade-off, because drawing one would require fitted constants that could not be verified here.

Fine-tuning adds a third. [Springer et al. (2025)](https://arxiv.org/abs/2503.19206) report that heavily overtrained base models can perform worse after instruction tuning or other fine-tuning than models trained on fewer tokens. Pretraining loss, the only quantity optimized in this post, stops being a sufficient target once post-training is taken into account.

Edge deployment on phones, robots and vehicles is the extreme case of the same economics. Memory and power budgets are fixed and latency limits are strict. Because the model runs on every device, the incentive to overtrain small models is strongest there, and so is the exposure to quantization.

## Where the research stands

The lifecycle view is now a standard way to frame model sizing, and recent work extends it in three directions.

[Gadre et al. (2024)](https://arxiv.org/abs/2403.08540) fit scaling laws that extrapolate jointly in model size and degree of overtraining, and relate loss to downstream task error. This makes it possible to choose a point deep in the overtrained regime from small pilot runs, instead of relying on a law fitted near Chinchilla ratios.

[Bian et al. (2025)](https://arxiv.org/abs/2501.18107) treat architecture as an additional variable. Models with the same parameter count can differ substantially in inference latency depending on their shape, and once shape enters the inference-aware objective, wider and shallower models come out ahead at equal accuracy. In the notation of this post, $$c_{\text{inf}}$$ depends on the architecture as well as on $$N$$.

[Roberts et al. (2026)](https://arxiv.org/abs/2604.01411) add test-time compute to the budget in the form of repeated sampling, where the model generates several candidate answers at inference and one is selected. Each additional sample multiplies the effective $$D_{\text{inf}}$$, so by the argument developed here, their Train-to-Test laws push the optimum further toward small, overtrained models.

The Chinchilla law itself has also been re-examined. [Porian et al. (2024)](https://arxiv.org/abs/2406.19146) trace the earlier disagreement between [Kaplan et al. (2020)](https://arxiv.org/abs/2001.08361), whose law favored much larger models trained on fewer tokens, and Chinchilla to experimental details: how the last layer's compute was counted, the length of warmup, and optimizer settings that should change with scale. [Pearce & Song (2024)](https://arxiv.org/abs/2406.12907) show that counting only non-embedding parameters at small scale accounts for much of the gap. Both papers attribute the discrepancy to methodology, not to a different underlying law. The fitted constants deserve some skepticism, but the shape of the argument in this post should hold for any reasonable choice of them.

## Conclusion

Chinchilla answers a well-posed question: how to reach a target loss with the least training compute. For that question, its answer of roughly 20 tokens per parameter still holds. A deployed model, however, is judged on a different bill. Once lifetime serving is counted, the optimality condition gains a single term, and the cost lines that define the optimum steepen from Chinchilla's slope of $$-1$$ by a factor of $$1 + c\,D_{\text{inf}}/(3D_{\text{tr}})$$. The tangency point moves toward smaller models trained on far more data. Expected traffic decides how far it moves.

The consequences are concrete. Given a target loss, a traffic forecast and a serving-to-training cost ratio, the optimizer in cells 3 to 5 returns $$N^*$$, $$D_{\text{tr}}^*$$ and the breakeven traffic. In the worked example, an 8B model that matches a 29.4B Chinchilla model costs 3.40 times as much to train and recovers that premium after $$1.12 \times 10^{12}$$ served tokens. Run in reverse, the same condition shows that an 8B model trained on 15T tokens is consistent with roughly $$2 \times 10^{13}$$ to $$2 \times 10^{14}$$ lifetime served tokens, the scale at which training far beyond the Chinchilla ratio becomes the economical choice.

![Flowchart of the lifecycle optimization: target loss, lifetime served tokens and the serving-to-training cost ratio feed training and serving cost, which are minimized on the iso-loss curve to give N* and D_tr*; the result is then checked against VRAM tiers, data repetition and quantization fragility.]({{ '/assets/blog/chinchilla-overtraining-economics/lifecycle-cost-map.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 14. The whole method on one page. Three inputs (the target quality, the expected traffic and the relative price of inference) set the training and serving costs. Minimizing their sum at the target loss gives the model size and the number of training tokens. That answer is then checked against GPU memory, the supply of unique data and the effects of quantization.*

In practice, the method reduces to a short procedure. A team fixes the loss or quality it needs, forecasts lifetime served tokens as realistically as possible, and estimates its serving-to-training cost ratio from the decode utilization of its hardware. Solving the boxed condition gives a smooth optimum. That size is then rounded *down* to the largest model that fits the target GPU memory and trained on the extra tokens needed to stay on the iso-loss curve. Two checks finish the job: that those tokens exist as unique or near-unique data, and that the model still meets its quality targets after quantization.

The result has clear limits. Effective data saturates, aggressive quantization and later fine-tuning can erode part of the benefit, and the fitted constants carry real uncertainty. The direction of the argument should hold regardless. A model that will be served heavily ought to be smaller, and trained for longer, than Chinchilla's rule suggests, and its expected traffic determines how much.

## Further reading

- [Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556): the Chinchilla paper, with its three estimation approaches side by side.
- [Besiroglu et al. (2024), *Chinchilla Scaling: A replication attempt*](https://arxiv.org/abs/2404.10102): why the original parametric fit is inconsistent, and the refit used throughout this post.
- [Sardana et al. (2023), *Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws*](https://arxiv.org/abs/2401.00448): the lifecycle objective, with real-hardware cost modeling and validation runs.
- [Muennighoff et al. (2023), *Scaling Data-Constrained Language Models*](https://arxiv.org/abs/2305.16264): what repeated data is worth, and the effective-data formula.
- [Kumar et al. (2024), *Scaling Laws for Precision*](https://arxiv.org/abs/2411.04330): how training precision and post-training quantization interact with model size and data.
- [Pope et al. (2022), *Efficiently Scaling Transformer Inference*](https://arxiv.org/abs/2211.05102): why decode is memory-bound, and how partitioning choices change serving cost.
- [Gadre et al. (2024), *Language models scale reliably with over-training and on downstream tasks*](https://arxiv.org/abs/2403.08540): scaling laws fitted directly in the overtrained regime.
