---
layout: post
title: "When Thinking Longer Beats Training Bigger: The Economics of Test-Time Compute"
date: 2026-12-02 09:00:00+0530
description: When a small model with many tries beats a bigger model with one, told through how many tries it needs, how many it can afford, and whether anything can spot the right answer.
tags: llm inference scaling-laws reasoning test-time-compute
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


There are two ways to spend extra computing on a language model. One is to train a bigger model and let it answer each question once. Or the small model can stay small and try each question many times, which sounds like the weaker plan because a bigger model usually knows more.

![Flowchart: one fixed FLOP budget goes either to a big model, M times larger, that gets one try per question, or to a small model that gets k tries per question and picks one answer. Which is right more often?]({{ '/assets/blog/test-time-compute-economics/one-budget-two-ways.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The same computing budget, spent two ways. The orange path pays for a bigger model that gets one try per question. The blue path pays for a smaller model that gets many tries and then has to pick one answer.*

Yet many tries can win. In 2024, [Brown et al.](https://arxiv.org/abs/2407.21787) gave DeepSeek-Coder-V2-Instruct up to 250 tries at each issue in SWE-bench Lite, a set of real software bugs. Unit tests decided which tries worked. With one try the model solved 15.9% of the issues, and with 250 it solved 56%. The best single-try system at the time scored 43%. The two systems are not a like-for-like match: the 43% came from a mix of GPT-4o and Claude 3.5 Sonnet, and each "try" in the 250 was a whole multi-step run.

Trying again does not always beat being bigger, and three questions explain why. How many tries does the small model need to match the big one? How many can it afford for the same total computing? And can anything spot the right answer among all those tries? The small model wins only if it can afford at least as many tries as it needs, and something can spot the right answer.

![Hand-drawn path: a small model passes three gates, how many tries it needs, how many it can afford, and whether anything can spot the right answer. Passing all three means thinking longer wins; affording too few tries, or not spotting the right answer, means train bigger.]({{ '/assets/blog/test-time-compute-economics/three-questions.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each yellow box is one question. The small model reaches the green box only if it can afford the tries it needs and something can pick out the right answer. Otherwise training a bigger model is the better plan.*

The numbers that follow are made up to show how the pieces fit, so they say nothing about any real system. Basic probability, logarithms and a little Python are enough to follow along, and all the code runs in about 25 seconds on a laptop. These are the symbols used:

| Symbol | Meaning |
|---|---|
| $$p$$ | chance that one try is right |
| $$k$$ | number of tries |
| $$\lambda$$ | $$-\ln(1-p)$$, the same thing on a handier scale; about $$p$$ when $$p$$ is small |
| $$N$$ | model size, with the small model at $$N=1$$ |
| $$M$$ | how many times bigger the big model is (10 in the examples) |
| $$\gamma$$ | how fast skill grows with size |
| $$R$$ | traffic: FLOPs to serve every query once, divided by FLOPs to train (small model) |

A FLOP is one floating-point calculation, the unit of computing here. The first cell pins the library versions and fixes the random seed.

```python
%pip install -q "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
import math
import numpy as np
import scipy
from scipy import stats
from scipy.optimize import brentq
import matplotlib
import matplotlib.pyplot as plt

SEED = 0
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"   # small model / big model or danger / helper
INK, GRAY = "#33322e", "#8a8984"
plt.rcParams.update({
    "figure.figsize": (7.5, 4.4), "figure.dpi": 110, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "lines.linewidth": 2, "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
})
print(f"numpy {np.__version__} | scipy {scipy.__version__} | matplotlib {matplotlib.__version__} | seed {SEED}")
```
```text
numpy 2.3.3 | scipy 1.16.2 | matplotlib 3.10.8 | seed 0
```

The printed line shows the versions used for every result below.

## How many tries does it take?

Think of a lock whose code changes after every guess. Each try then has the same chance $$p$$, and $$k$$ tries in a row all fail with chance $$(1-p)^k$$. So the chance that at least one is right is

$$\text{pass@}k = 1-(1-p)^k = 1-e^{-\lambda k}, \qquad \lambda = -\ln(1-p).$$

Failure is a falling exponential, and $$\lambda$$ is how fast it falls.

The next cell simulates three problems 20,000 times each. If the formula is right, the dots (simulation) should sit on the lines (formula).

```python
rng = np.random.default_rng(SEED)
PROBLEMS = {"easy": 0.30, "medium": 0.05, "hard": 0.005}   # p = chance that one try is right
ks = np.array([1, 3, 10, 30, 100, 300, 1000])
k_line = np.geomspace(1, 1000, 200)
WORLDS = 20_000                                            # repeat the whole experiment this many times

fig, ax = plt.subplots()
for (name, p), color in zip(PROBLEMS.items(), (GREEN, BLUE, ORANGE)):
    first_hit = rng.geometric(p, WORLDS)                   # number of the first try that is right
    simulated = np.array([(first_hit <= k).mean() for k in ks])
    formula = 1 - (1 - p) ** ks
    ax.plot(k_line, 1 - (1 - p) ** k_line, color=color, label=f"{name}: p = {p}")
    ax.plot(ks, simulated, "o", color=color, ms=7, mec="white")
    print(f"{name:6s} p={p:<5}  10 tries: simulated {simulated[2]:.3f} | formula {formula[2]:.3f}"
          f"   biggest gap {np.abs(simulated - formula).max():.3f}")
ax.set(xscale="log", xlabel="number of tries k", ylabel="chance that at least one try is right",
       title="Lines: 1 - (1 - p)^k.  Dots: simulation")
ax.legend(frameon=False)
plt.show()
```
```text
easy   p=0.3    10 tries: simulated 0.973 | formula 0.972   biggest gap 0.003
medium p=0.05   10 tries: simulated 0.403 | formula 0.401   biggest gap 0.006
hard   p=0.005  10 tries: simulated 0.051 | formula 0.049   biggest gap 0.003
```
![Output of cell 2]({{ '/assets/blog/test-time-compute-economics/cell-02-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each colour is one problem: green is easy, blue is medium, orange is hard. The dots (simulation) sit on the lines (formula). All three get close to 100% in the end, but the hard problem needs far more tries.*

They do. After 10 tries the easy problem is solved 0.973 of the time in simulation and 0.972 by the formula, the medium one 0.403 against 0.401, and the hard one 0.051 against 0.049. The largest gap anywhere is 0.006.

The hard curve sits far to the right. Its $$\lambda$$ is about 71 times smaller than the easy one's, so it needs about 71 times as many tries to reach the same pass rate.

A benchmark is a mix of problems with very different $$\lambda$$, and its failure rate is the average of all those falling curves. The easy problems vanish first. After that only the hardest are left, so the average slows down.

Suppose difficulty follows a Gamma distribution, $$\lambda \sim \text{Gamma}(b, s)$$, where $$b$$ sets how many very hard problems there are and $$s$$ sets the scale. Multiplying the Gamma density by $$e^{-\lambda k}$$ leaves another Gamma curve with a smaller scale, so the average can be done exactly:

$$\begin{aligned}
\mathbb{E}\left[e^{-\lambda k}\right]
&= \int_0^\infty \frac{\lambda^{b-1}e^{-\lambda/s}}{\Gamma(b)\,s^b}\, e^{-\lambda k}\,d\lambda \\
&= \left(\frac{s/(1+sk)}{s}\right)^{b} \\
&= (1+sk)^{-b}.
\end{aligned}$$

When $$sk$$ is large this is close to $$(sk)^{-b}$$, which is a **power law**: a straight line on log-log axes with slope $$-b$$. The benchmark fades slowly even though each problem in it dies off exponentially.

[Schaeffer et al. (2025)](https://arxiv.org/abs/2502.17578) prove a general version. The negative log of the pass rate, which is close to the failure rate once failures are rare, follows a power law with exponent $$b$$ when the density of problems near $$p=0$$ behaves like $$p^{b-1}$$. The Gamma used here has that shape near zero, where $$\lambda \approx p$$.

![As the number of tries k sweeps from 1 to 10,000, seven grey failure curves for single problems drop to the bottom one by one, while the thick blue curve for the whole benchmark slides down slowly and almost straight.]({{ '/assets/blog/test-time-compute-economics/curves-average.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each grey curve is one problem. As the yellow marker moves right, meaning more tries, the grey dots drop off the bottom one by one because those problems are almost surely solved. The thick blue curve is the whole benchmark, a far larger mix than these seven, and it slides down slowly because some very hard problems always remain.*

```python
B, S = 0.4, 0.2                                            # shape and scale of the difficulty mix

def benchmark_pass(k: np.ndarray, b: float = B, s: float = S) -> np.ndarray:
    """Share of problems solved within k tries when lambda ~ Gamma(b, scale=s)."""
    return 1 - (1 + s * np.asarray(k, float)) ** -b

rng = np.random.default_rng(SEED)
lam = rng.gamma(B, S, 200_000)                             # one lambda per problem; small = hard
ks = np.geomspace(1, 10_000, 60)
for k in (1, 10, 100, 1000):
    print(f"k={k:<5} simulated {np.mean(1 - np.exp(-lam * k)):.3f} | formula {benchmark_pass(k):.3f}")
fail = 1 - benchmark_pass(ks)
slope = np.polyfit(np.log(ks[ks > 1000]), np.log(fail[ks > 1000]), 1)[0]
print(f"slope of the tail: {slope:.3f}  (theory: -b = {-B})")

fig, ax = plt.subplots()
for one in np.quantile(lam, [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97]):
    ax.plot(ks, np.exp(-one * ks), color=GRAY, lw=1, alpha=0.7)
ax.plot([], [], color=GRAY, lw=1, label="single problems: fall off a cliff")
ax.plot(ks, fail, color=BLUE, lw=3, label="whole benchmark: a slow slide")
ax.plot(ks[ks > 30], (S * ks[ks > 30]) ** -B, "--", color=ORANGE, label="straight line with slope -b")
ax.set(xscale="log", yscale="log", ylim=(0.02, 1.3), xlabel="number of tries k",
       ylabel="failure rate", title="Fast curves average into a slow one")
ax.legend(frameon=False, loc="lower left")
plt.show()
```
```text
k=1     simulated 0.070 | formula 0.070
k=10    simulated 0.356 | formula 0.356
k=100   simulated 0.705 | formula 0.704
k=1000  simulated 0.880 | formula 0.880
slope of the tail: -0.399  (theory: -b = -0.4)
```
![Output of cell 3]({{ '/assets/blog/test-time-compute-economics/cell-03-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Both axes are stretched. Each step to the right means ten times more tries. Grey curves are single problems and the blue line is the whole benchmark, which on the right lies on the dashed orange line, because a straight line on these axes is what a power law looks like.*

Simulation and formula agree to within 0.001: 0.070 solved at 1 try, 0.356 at 10, about 0.705 at 100 and 0.880 at 1,000. The tail's measured slope is -0.399, against $$-b = -0.4$$ in theory.

Going from 10 to 100 tries adds about 35 points to the pass rate. Going from 100 to 1,000 adds only about 18, because the problems still unsolved are harder.

That gives the first answer. Suppose a model $$M$$ times bigger has a $$\lambda$$ that is $$M^\gamma$$ times larger on every problem. After $$k$$ tries the small model fails with chance $$e^{-\lambda k}$$. The big one fails its single try with chance $$e^{-\lambda M^\gamma}$$. They match at

$$k_{\text{needed}} = M^{\gamma}.$$

If $$\gamma = 1.5$$, matching a model 10 times bigger takes $$10^{1.5} \approx 32$$ tries. If $$\gamma = 0.8$$ it takes about 6. Since $$\gamma$$ is an assumption, several values appear below. One warning: pass@$$k$$ says that some try is right, and doesn't say which.

## Can anything spot the right answer?

A right answer in the pile still has to be found. Unit tests can check code, but most questions need another way to choose.

The simplest is voting: take the most common answer ([Wang et al., 2022](https://arxiv.org/abs/2203.11171) call it self-consistency). Let $$p_0$$ be the chance of the right answer and $$p_1$$ the chance of the most popular wrong one.

Picture a walk. Each try steps $$+1$$ if it gives the right answer, $$-1$$ if it gives the top wrong one, and $$0$$ otherwise, so the average step is $$p_0-p_1$$. A positive average makes the walk drift up, and voting wins. A negative one makes it drift down, and voting loses.

The speed comes from a short calculation. Let $$X$$ be one step. The right answer ties or loses to its rival when the sum of $$k$$ steps is at most 0, and for any $$t>0$$ the chance of that is at most the $$k$$-th power of

$$\mathbb{E}\left[e^{-tX}\right] = p_0e^{-t}+p_1e^{t}+(1-p_0-p_1).$$

This is smallest at $$e^{t}=\sqrt{p_0/p_1}$$, which gives

$$P(\text{the rival ties or wins}) \le \left(1-\left(\sqrt{p_0}-\sqrt{p_1}\right)^2\right)^{k}.$$

The bound covers one rival; with several wrong answers, add one such term for each. It needs $$p_0>p_1$$. If $$p_1>p_0$$ instead, the same formula bounds the chance that the right answer ties or wins, so the flip is exactly at $$p_0=p_1$$.

![Two voting races of 201 votes, one simulated run each: with 35% right and 25% for the top wrong answer, the right answer's lead grows to 13; with the two shares swapped, it falls to 23 votes behind. Dotted lines show the average drift.]({{ '/assets/blog/test-time-compute-economics/vote-race.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each line tracks how far ahead the right answer is as votes come in. On the left the right answer is more common and its lead drifts up; on the right a wrong answer is more common and the lead drifts down. The dotted slanted line is the average drift. This is one random run, so another would wiggle differently.*

The next cell runs both cases. They swap 35% and 25%, and the other 40% of tries scatter over eight different mistakes.

```python
def vote_accuracy(p_right: float, p_rival: float, k: int, n_other: int = 8, runs: int = 20_000) -> float:
    """Chance that the most common answer among k tries is the right one (ties are split at random)."""
    rest = [(1 - p_right - p_rival) / n_other] * n_other   # leftover answers scatter over n_other mistakes
    votes = np.random.default_rng(SEED).multinomial(k, [p_right, p_rival, *rest], runs)
    top = votes.max(axis=1)
    return float(((votes[:, 0] == top) / (votes == top[:, None]).sum(axis=1)).mean())

ks = [1, 3, 5, 11, 21, 51, 101, 201, 401]
good = [vote_accuracy(0.35, 0.25, k) for k in ks]          # right answer is the most common one
bad = [vote_accuracy(0.25, 0.35, k) for k in ks]           # a wrong answer is the most common one
for k in (1, 11, 51, 201):
    i = ks.index(k)
    print(f"k={k:<4} right answer most common: {good[i]:.3f} | wrong answer most common: {bad[i]:.3f}")
bound = (1 - (math.sqrt(0.35) - math.sqrt(0.25)) ** 2) ** 201
print(f"bound on losing to the top rival at k=201: {bound:.3f}  (measured error, any wrong answer {1 - good[ks.index(201)]:.3f})")

fig, ax = plt.subplots()
ax.plot(ks, good, "o-", color=BLUE, mec="white", label="right 35%, top wrong answer 25%")
ax.plot(ks, bad, "o-", color=ORANGE, mec="white", label="right 25%, top wrong answer 35%")
ax.set(xscale="log", ylim=(0, 1.02), xlabel="number of votes k", ylabel="chance the vote picks the right answer",
       title="Voting amplifies whichever answer is most common")
ax.legend(frameon=False, loc="upper left")
plt.show()
```
```text
k=1    right answer most common: 0.351 | wrong answer most common: 0.249
k=11   right answer most common: 0.627 | wrong answer most common: 0.312
k=51   right answer most common: 0.822 | wrong answer most common: 0.176
k=201  right answer most common: 0.966 | wrong answer most common: 0.032
bound on losing to the top rival at k=201: 0.184  (measured error, any wrong answer 0.034)
```
![Output of cell 4]({{ '/assets/blog/test-time-compute-economics/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Blue has the right answer as the most common one, so more votes push accuracy toward 100%. Orange swaps the two. There, more votes push accuracy toward 0%, after a small early rise while a few votes weed out the scattered mistakes.*

When the right answer is most common, voting climbs from 0.351 at one vote to 0.627 at 11, 0.822 at 51 and 0.966 at 201. The bound on losing to the top rival at 201 votes is 0.184, against a measured error of 0.034. The bound is loose, but it falls to zero as votes are added.

When the wrong answer is most common, accuracy first rises from 0.249 to 0.312 at 11 votes. Then it collapses, to 0.176 at 51 and 0.032 at 201. The early rise comes from the eight scattered mistakes, which take 40% of single guesses: voting weeds them out first and then amplifies the leader, which is wrong.

The right answer doesn't need half the votes. It needs more than the single most popular mistake.

The other option is scoring. A checker gives every try a score, and the top one is kept. One good answer is then enough to beat a popular mistake, but scores are noisy, so a lucky wrong answer can win.

Say right answers score $$d$$ higher than wrong ones on average, and 20% of tries are right. The next cell tries three noise types with $$d=1$$, drawing each group's best score directly so that a million tries costs no more than ten.

```python
P_RIGHT, GAP, RUNS = 0.2, 1.0, 200_000                     # right 20% of the time; right answers score 1 higher

def pick_top_accuracy(k: int, noise: str, wrong_spread: float = 1.0) -> float:
    """Chance that the highest-scored of k answers is right. Draws each group's maximum directly."""
    rng = np.random.default_rng(SEED)
    n_right = rng.binomial(k, P_RIGHT, RUNS)
    best = []
    for n, shift, spread in ((n_right, GAP, 1.0), (k - n_right, 0.0, wrong_spread)):
        with np.errstate(divide="ignore"):
            log_u = np.log(rng.random(RUNS)) / n           # max of n uniforms is U^(1/n); -inf when n = 0
        tail = -np.expm1(log_u)                            # 1 - U^(1/n), accurate when n is huge
        score = stats.norm.isf(tail) if noise == "gauss" else -np.log(-log_u)
        best.append(np.where(n > 0, shift + spread * score, -np.inf))
    return float((best[0] > best[1]).mean())

ks = np.unique(np.geomspace(1, 10**6, 25).astype(int))
CASES = {"equal bell-curve noise": ("gauss", 1.0, GREEN), "equal Gumbel noise": ("gumbel", 1.0, BLUE),
         "wrong answers 1.2x noisier": ("gauss", 1.2, ORANGE)}
fig, ax = plt.subplots()
for name, (noise, spread, color) in CASES.items():
    ax.plot(ks, [pick_top_accuracy(int(k), noise, spread) for k in ks], color=color, label=name)
    row = "  ".join(f"k={k:,}: {pick_top_accuracy(k, noise, spread):.3f}" for k in (1, 10, 100, 10_000, 10**6))
    print(f"{name:27s} {row}")
ceiling = P_RIGHT * math.exp(GAP) / (P_RIGHT * math.exp(GAP) + 1 - P_RIGHT)
print(f"Gumbel ceiling from the formula: {ceiling:.3f}")
ax.set(xscale="log", ylim=(0, 1.02), xlabel="number of scored answers k",
       ylabel="chance the top score is right", title="Same gap, same checker idea, three endings")
ax.legend(frameon=False, loc="upper left")
plt.show()
```
```text
equal bell-curve noise      k=1: 0.198  k=10: 0.496  k=100: 0.735  k=10,000: 0.927  k=1,000,000: 0.973
equal Gumbel noise          k=1: 0.198  k=10: 0.373  k=100: 0.402  k=10,000: 0.406  k=1,000,000: 0.406
wrong answers 1.2x noisier  k=1: 0.198  k=10: 0.412  k=100: 0.473  k=10,000: 0.405  k=1,000,000: 0.256
Gumbel ceiling from the formula: 0.405
```
![Output of cell 5]({{ '/assets/blog/test-time-compute-economics/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The chance that the top-scored try is right, for three kinds of score noise with the same gap between right and wrong answers. Green keeps improving, blue goes flat near 40%, and orange peaks and then falls, because its wrong answers have noisier scores. With enough tries, some wrong answer gets lucky.*

The ending depends on the noise:

| Score noise | $$k=10$$ | $$k=100$$ | $$k=10{,}000$$ | $$k=1{,}000{,}000$$ | What happens |
|---|---|---|---|---|---|
| Equal, bell-curve | 0.496 | 0.735 | 0.927 | 0.973 | keeps rising |
| Equal, Gumbel | 0.373 | 0.402 | 0.406 | 0.406 | stalls |
| Wrong answers 1.2 times noisier | 0.412 | 0.473 | 0.405 | 0.256 | rises, then falls |

- With Gumbel noise, taking the best of $$n$$ adds $$\ln n$$ to the score and leaves the noise as wide as before. Both groups grow with $$k$$, so the extra tries cancel out. With $$p_0$$ the share of right tries, the accuracy settles at $$p_0e^{d}/(p_0e^{d}+1-p_0)$$, which is 0.405 here.
- With equal bell-curve noise, the best of $$n$$ sits near $$\sqrt{2\ln n}$$ and gets less and less random, while the gap $$d$$ stays put. Right answers pull clear.
- When wrong answers are noisier, their best score grows about 1.2 times as fast, so it eventually overtakes. Here the chart peaks somewhere between 100 and 200 tries. After that, each extra try mostly helps the checker find a wrong answer it likes.

Both the stall and the fall show up in real experiments. [Brown et al.](https://arxiv.org/abs/2407.21787) measured Llama-3-8B-Instruct on 128 random problems from the MATH test set. From 100 to 10,000 tries, the share of problems with at least one right answer rose from 82.9% to 98.44%, yet the biggest gain from choosing by voting or a reward model was only from 40.50% to 41.41%. [Stroebl et al. (2024)](https://arxiv.org/abs/2411.17501) studied two coding benchmarks whose unit tests sometimes accept wrong code. When wrong answers carried a cost, the best number of tries was often under 10, and no amount of retrying let a weaker model match the single try of a sufficiently strong one.

A checker can also look at each step. [Lightman et al. (2023)](https://arxiv.org/abs/2305.20050) found that a checker trained on step-by-step feedback beat one trained on final-answer feedback at picking solutions on MATH. Pruning bad steps early, as beam search does, has limits. [Snell et al. (2024)](https://arxiv.org/abs/2408.03314) found that it beat plain best-of-many on medium-difficulty questions and got worse on easy ones as its budget grew.

## How many tries can it afford?

Training happens once, but every query has to be served.

Training a model of size $$N$$ on $$D$$ tokens costs about $$6ND$$ FLOPs, and generating one token costs about $$2N$$. Let the small model's training cost be 1 unit. Then serving every query once costs $$R$$ units, and $$k$$ tries each costs $$kR$$:

$$\text{small model, } k \text{ tries:}\quad 1 + kR.$$

Scaling up by $$M$$ gives a big model with $$M$$ times the parameters. Following [Chinchilla](https://arxiv.org/abs/2203.15556), it also trains on $$M$$ times the data, so training costs $$M^2$$, and serving it once costs $$M$$ times as much as serving the small model once:

$$\text{big model, one try:}\quad M^2 + MR.$$

Setting the two equal and solving for $$k$$ gives

$$k_{\text{afford}} = M + \frac{M^2-1}{R}.$$

If the data stays fixed, training costs only $$M$$ times as much, and the answer is $$M+(M-1)/R$$.

The $$M$$ is the serving saving: one big answer costs as much as $$M$$ small ones. The second piece is the training saving, spread over all the traffic, so with few queries it is huge. With many it vanishes, and $$k_{\text{afford}}\to M$$.

With a perfect checker, and with every problem solvable in principle, the small model wins when it needs fewer tries than it can afford:

$$M^{\gamma} < M+\frac{M^2-1}{R}.$$

The next cell compares the two for $$M=10$$.

```python
def affordable_tries(M: float, R: np.ndarray, data_grows: bool = True) -> np.ndarray:
    """Tries per query a small model gets for the cost of training and serving an M-times bigger one."""
    return M + ((M**2 if data_grows else M) - 1) / np.asarray(R, float)

def gamma_limit(M: float, R: float, data_grows: bool = True) -> float:
    """Skill growth below which the small model needs fewer tries (M^gamma) than it can afford."""
    return math.log(float(affordable_tries(M, R, data_grows))) / math.log(M)

M = 10
for R in (0.1, 1, 10, 10**6):
    print(f"R={R:<8} affordable tries {float(affordable_tries(M, R)):8,.1f}   "
          f"gamma limit: data grows {gamma_limit(M, R):.2f} | data fixed {gamma_limit(M, R, False):.2f}")

R_line = np.geomspace(0.01, 1000, 300)
fig, ax = plt.subplots()
ax.plot(R_line, affordable_tries(M, R_line), color=BLUE, label="affordable, data grows with the model")
ax.plot(R_line, affordable_tries(M, R_line, False), "--", color=BLUE, label="affordable, data fixed")
for g in (0.8, 1.5, 2.0):
    need = M**g
    ax.axhline(need, color=ORANGE, lw=1.4)
    ax.text(1000, need * 1.12, f"needed if gamma = {g}:  {need:.0f} tries", ha="right", fontsize=9)
    if need > M:                                           # affordable tries never drop below M
        R_flip = (M**2 - 1) / (need - M)
        ax.plot(R_flip, need, "o", color=INK, ms=7, mec="white")
        print(f"gamma={g}: the small model wins while R < {R_flip:.2f}")
    else:
        print(f"gamma={g}: needs {need:.1f} tries, always affords more than {M}, so it wins at every R")
ax.set(xscale="log", yscale="log", xlabel="traffic R (one-try serving FLOPs / training FLOPs)",
       ylabel="tries per query", title="The small model wins where blue is above orange (M = 10)")
ax.legend(frameon=False, loc="upper right")
plt.show()
```
```text
R=0.1      affordable tries  1,000.0   gamma limit: data grows 3.00 | data fixed 2.00
R=1        affordable tries    109.0   gamma limit: data grows 2.04 | data fixed 1.28
R=10       affordable tries     19.9   gamma limit: data grows 1.30 | data fixed 1.04
R=1000000  affordable tries     10.0   gamma limit: data grows 1.00 | data fixed 1.00
gamma=0.8: needs 6.3 tries, always affords more than 10, so it wins at every R
gamma=1.5: the small model wins while R < 4.58
gamma=2.0: the small model wins while R < 1.10
```
![Output of cell 6]({{ '/assets/blog/test-time-compute-economics/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Blue shows the tries the small model can afford: the solid line assumes the training data grows with the model, and the dashed line keeps it fixed. Orange shows the tries it needs, for three values of $$\gamma$$. The small model wins wherever blue is above orange, and the black dots mark where solid blue crosses orange.*

Reading the output for $$M=10$$:

| Traffic $$R$$ | Affordable tries | Small model wins if $$\gamma$$ is below | Same, with data fixed |
|---|---|---|---|
| 0.1 | 1,000 | 3.00 | 2.00 |
| 1 | 109 | 2.04 | 1.28 |
| 10 | 19.9 | 1.30 | 1.04 |
| 1,000,000 | 10 | 1.00 | 1.00 |

Now fix $$\gamma$$. At $$\gamma=0.8$$ the small model needs 6.3 tries and always affords more than 10, so it wins at any traffic. At $$\gamma=1.5$$ it wins while $$R$$ is below 4.58, and at $$\gamma=2.0$$ only while $$R$$ is below 1.10.

So the "ten times more tries beats ten times bigger" story is the case with no training saving, $$R\to\infty$$, and it holds only for $$\gamma<1$$. The big wins for tries come from low traffic.

## The crossover

The last picture is a map, with model size across and inference tokens per query up, at 1,000 tokens per try. It has two kinds of line.

- Same accuracy. When every problem is solvable, accuracy depends on $$k$$ and $$N$$ only through $$kN^{\gamma}$$. Hold that fixed, and $$\ln k = \text{constant} - \gamma\ln N$$. On log axes that is a straight line with slope $$-\gamma$$.
- Same cost. A model of size $$N$$ costs $$N^2+RNk$$. Holding that at the big model's bill gives $$k=(M^2+RM-N^2)/(RN)$$. The line meets the big model at one try and bends as $$N$$ shrinks, and traffic $$R$$ moves it.

The small model wins if its affordable point lies above the big model's same-accuracy line.

![Map of model size against tokens per query: as traffic R grows from 0.3 to 20, the blue same-cost line drops and the small model's dot sinks below the orange same-accuracy line, so the winner switches from the small model to the big one.]({{ '/assets/blog/test-time-compute-economics/cost-line-tilts.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The orange line joins every choice of model size and tokens with the same accuracy as the big model. The blue line joins every choice with the same cost. As traffic R grows, the blue line sinks and the small model's dot drops below the orange line. From then on the big model wins.*

Some problems may be out of reach for the small model, however many tries it gets. Here 20% are unsolvable at $$N=1$$, a share that shrinks with size as $$0.2\,N^{-0.5}$$. The last cell draws the map at low and high traffic. It uses $$\gamma=1.5$$.

```python
GAMMA, WALL, WALL_SHRINK, TOKENS = 1.5, 0.2, 0.5, 1000     # wall: share N=1 can never solve; 1,000 tokens per try

def accuracy(N: np.ndarray, k: np.ndarray, wall: float = WALL) -> np.ndarray:
    """Perfect-checker accuracy of a model of size N (small model = 1) with k tries."""
    return (1 - wall * N**-WALL_SHRINK) * (1 - (1 + S * k * N**GAMMA) ** -B)

def same_cost_tries(N: np.ndarray, R: float, M: float = 10) -> np.ndarray:
    """Tries that size N affords on the budget of the M-times bigger model answering once."""
    return (M**2 + R * M - N**2) / (R * N)                 # training costs N^2, serving costs R * N * k

big = float(accuracy(10.0, 1.0))
gap = lambda R, wall: float(accuracy(1.0, same_cost_tries(1.0, R), wall) - accuracy(10.0, 1.0, wall))
for R in (1, 10):
    print(f"R={R:<3} small model, {same_cost_tries(1.0, R):.1f} tries: {accuracy(1.0, same_cost_tries(1.0, R)):.3f}"
          f" | big model, 1 try: {big:.3f}")
print(f"crossover: R = {brentq(gap, 0.1, 100, args=(0.0,)):.2f} with no unsolvable problems, "
      f"R = {brentq(gap, 0.1, 100, args=(WALL,)):.2f} with {WALL:.0%} unsolvable at N=1")

N_grid, k_grid = np.meshgrid(np.geomspace(0.7, 30, 300), np.geomspace(0.5, 30_000, 300))
N_line = np.geomspace(0.7, 10, 400)
LABEL_AT = {0.3: (2.2, 1.6e3), 0.6: (20, 9e2), 0.7: (20, 1.6e3), 0.8: (20, 5e3), 0.9: (20, 6e4)}
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
for ax, R in zip(axes, (1, 10)):
    ax.set(xscale="log", yscale="log", xlim=(0.7, 30), ylim=(500, 3e7))   # set scales first so labels fit
    acc = accuracy(N_grid, k_grid)
    lines = ax.contour(N_grid, k_grid * TOKENS, acc, list(LABEL_AT), colors=GRAY, linewidths=1)
    ax.clabel(lines, fmt=lambda v: f"{v:.0%}", fontsize=8, manual=list(LABEL_AT.values()))
    ax.contour(N_grid, k_grid * TOKENS, acc, [big], colors=ORANGE, linewidths=2.5)
    ax.plot([], [], color=ORANGE, lw=2.5, label="same accuracy as the big model")
    ax.plot([], [], color=GRAY, lw=1, label="other same-accuracy lines")
    k_line = same_cost_tries(N_line, R)
    best = int(np.argmax(accuracy(N_line, k_line)))
    ax.plot(N_line, k_line * TOKENS, color=BLUE, label="same cost")
    ax.plot(1, same_cost_tries(1.0, R) * TOKENS, "o", color=BLUE, ms=9, mec="white", zorder=5,
            label="small model, many tries")
    ax.plot(10, TOKENS, "s", color=ORANGE, ms=9, mec="white", zorder=5, label="big model, one try")
    ax.plot(N_line[best], k_line[best] * TOKENS, "*", color=GREEN, ms=16, mec="white", zorder=6,
            label="best use of the budget")
    print(f"R={R:<3} best use of the same budget: size {N_line[best]:.1f}, {k_line[best]:.1f} tries, "
          f"accuracy {accuracy(N_line[best], k_line[best]):.3f}")
    winner = "small model" if gap(R, WALL) > 0 else "big model"
    ax.set(xlabel="model size N (small model = 1)", title=f"Traffic R = {R}: {winner} wins")
    ax.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    ax.minorticks_off()
axes[0].set_ylabel("inference tokens per query")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.11, 1, 1))
plt.show()
```
```text
R=1   small model, 109.0 tries: 0.571 | big model, 1 try: 0.514
R=10  small model, 19.9 tries: 0.379 | big model, 1 try: 0.514
crossover: R = 4.58 with no unsolvable problems, R = 1.95 with 20% unsolvable at N=1
R=1   best use of the same budget: size 5.8, 13.2 tries, accuracy 0.702
R=10  best use of the same budget: size 7.1, 2.1 tries, accuracy 0.540
```
![Output of cell 7]({{ '/assets/blog/test-time-compute-economics/cell-07-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Read each grey line like a height line on a map: every point on it has the accuracy written on it. The blue line is every choice with the same cost, the blue dot is the small model and the orange square is the big one. On the left the dot is above the thick orange line, so the small model wins; on the right it is below, so the big model wins. The green star is the most accurate choice on the same budget.*

At $$R=1$$ the small model gets 109 tries and scores 0.571, beating the big model's 0.514. At $$R=10$$ it can afford only 19.9 tries, scores 0.379 and loses. The crossover is at $$R=1.95$$. Without unsolvable problems it would be at $$R=4.58$$, the value the previous cell gave for $$\gamma=1.5$$.

The gap between 1.95 and 4.58 is the price of the unsolvable problems, which bend the grey lines on the map. On the 90% line, the most a model of size $$N$$ can ever reach is $$1-0.2N^{-0.5}$$, and that passes 90% only when $$N>4$$. So the line shoots up as $$N$$ falls toward 4, however many tokens are spent. That's the wall: zero chance times any number of tries is still zero.

In this example the best choice is in the middle. The star on each panel is the best way to spend the same budget:

| Traffic | Small model, many tries | Big model, one try | Best mix |
|---|---|---|---|
| $$R=1$$ | 0.571 | 0.514 | 0.702 (size 5.8, 13.2 tries) |
| $$R=10$$ | 0.379 | 0.514 | 0.540 (size 7.1, 2.1 tries) |

Training a size-10 model costs 100 units, so shrinking it slightly frees a lot of budget for tries. From the other end, growing from size 1 is cheap to train and raises $$\lambda$$ as $$N^{\gamma}$$. The best spot is where the two pulls balance.

The three questions still decide between the extremes. When the size can be chosen too, the best spot may lie between them.

## Limits and the published evidence

[Snell et al. (2024)](https://arxiv.org/abs/2408.03314) ran a real version of this comparison on math problems. They pitted a model against one with about 14 times more parameters, with the total FLOPs matched and the training data fixed. Extra test-time compute generally did better on easier questions or when there was little inference to serve. The larger model did better on harder questions or when there was a lot.

The toy model can be held up against that. Snell et al. define R as a ratio of tokens, while $$R$$ here counts FLOPs, so their values get divided by 3: 0.16, 0.79 and 22 become about 0.053, 0.263 and 7.33. With fixed data, the affordable tries are $$14+13/R$$, about 258, 63 and 16. Those line up with the budgets marked in their Figure 9, which are $$2^8$$, $$2^6$$ and $$2^4$$. With $$\gamma=1.5$$ the toy needs $$14^{1.5}\approx 52$$ tries, so it would win at the first two and lose at the third. Read off the figure's revisions panel, the small model wins at all three budgets on the two easiest levels, loses at all three on the hardest, and on the middle level loses at the smallest budget, roughly ties at the middle one and wins at the largest. The toy's single $$\gamma$$ cannot copy that split, so this is only a rough match.

Expensive serving also changes what to train. [Sardana et al. (2023)](https://arxiv.org/abs/2401.00448) fix the target quality and choose the model size $$N$$ and training tokens $$D$$ that minimise lifetime FLOPs. They use the Chinchilla-style loss $$L = E + A/N^{\alpha} + B/D^{\beta}$$, where $$E$$ is the loss nobody can remove and $$A,B,\alpha,\beta$$ are fitted numbers. Setting the slopes to zero gives a condition the cheapest choice must satisfy:

$$\frac{A/N^{\alpha}}{A/N^{\alpha}+B/D^{\beta}} = \frac{\beta(1+R_k)}{\alpha+\beta(1+R_k)}.$$

The left side is the share of the removable loss that comes from the model being too small. The right side grows with $$R_k$$, which is all serving FLOPs (including all $$k$$ tries) divided by training FLOPs. When serving is cheap, the share is $$\beta/(\alpha+\beta)$$. When serving dominates, it heads to 1. In plain words: serve a smaller model, trained on far more data. With $$\alpha=\beta$$ the share is a half at $$R_k=0$$, and $$11/12$$ at $$R_k=10$$.

Numbers can't be plugged straight into this condition, because $$R_k$$ itself depends on the $$N$$ and $$D$$ being chosen. Sardana et al. show there is no analytic solution and solve it numerically. They also work out the cost in money, with typical hardware prices and efficiency. For the quality of a 30B Chinchilla model and 1.5 billion requests, training a 16B model on 3.35 trillion tokens cuts that cost by 17%.

[Roberts et al. (2026)](https://arxiv.org/abs/2604.01411) choose size, data and tries together, and the best models come out smaller and far more heavily trained than Chinchilla suggests. Their models are all under 1 billion parameters. The toy model here ties data to size, so it can't show that part.

It also leaves a lot out:

- Difficulty, $$\gamma$$ and the unsolvable share are assumptions. Changing them moves the crossover.
- The tries are independent. A long chain of thought learns from its own mistakes, which is a different mechanism.
- The checker in the map is perfect. The voting and scoring sections show how much a worse one can cost.
- Equal FLOPs are not equal time or money. Sardana et al. report that hardware typically runs at 40 to 60% of its peak in training and can fall to about 1% in inference.

## Conclusion

Choosing between more tries and more training comes down to three questions:

1. How many tries are needed? That depends on how fast skill grows with size, $$M^{\gamma}$$. Problems out of reach at the small size raise the bar.
2. How many are affordable? The answer is $$M+(M^2-1)/R$$. At low traffic that is a lot, and at high traffic it is close to $$M$$.
3. Can anything spot the right answer? Without a test, a small trial run is worth doing first. In the long run, voting works only when the right answer is the most common one, and score-picking can stall or fall.

When the small model needs fewer tries than it can afford and the right answer can be spotted, thinking longer wins. Otherwise training bigger does. When the size can be chosen, the best spot may be between the two extremes.

Changing `GAMMA` and `WALL` in the last cell moves the crossover.

## Further reading

- [Snell et al., 2024](https://arxiv.org/abs/2408.03314): when test-time compute beats a model about 14 times larger, and when it doesn't.
- [Brown et al., 2024](https://arxiv.org/abs/2407.21787): the repeated-sampling results, and the gap between having a right answer and picking it.
- [Schaeffer et al., 2025](https://arxiv.org/abs/2502.17578): the proof behind the slow benchmark curve.
- [Sardana et al., 2023](https://arxiv.org/abs/2401.00448): training choices when serving is counted.
- [Roberts et al., 2026](https://arxiv.org/abs/2604.01411): choosing model size, data and tries together.
- [Stroebl et al., 2024](https://arxiv.org/abs/2411.17501): why imperfect checks limit retrying.
