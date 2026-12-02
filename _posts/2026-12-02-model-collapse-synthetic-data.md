---
layout: post
title: "If Training AI on AI-Generated Data Causes Model Collapse, Why Is Every Frontier Lab Doing It?"
date: 2026-12-02 09:00:00+0530
description: Why training a model on its own output collapses, why a verifier alone still collapses onto correct but identical answers, and what keeping old data changes, shown with bell curves, short derivations and a simulation that gives new results on every run.
tags: llm synthetic-data model-collapse verification reasoning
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

In 2023, [Shumailov et al.](https://arxiv.org/abs/2305.17493) trained a model, let it produce data, trained the next model on that data, and kept going. Each generation came out worse than the one before. The rarer parts of the original data faded away. They called it **model collapse**, and the work was later [published in Nature](https://www.nature.com/articles/s41586-024-07566-y). Going by that alone, nobody would train an AI on AI-generated data.

Labs do, though, and on purpose. The part of [Phi-4's](https://arxiv.org/abs/2412.08905) pretraining mix that Microsoft labels synthetic is 40% of the tokens. [DeepSeek-R1](https://arxiv.org/abs/2501.12948) learned to reason partly from its own answers, with the maths and code ones scored by fixed rules (is the final answer right, does the code pass its tests?).

So what's different? Mostly, what gets into the loop. In its simplest form the collapse loop is sealed, and each generation only ever sees the one before it. R1's loop has a door, and what comes through it is a **verifier**: something outside the model, like a unit test or a compiler, that can tell a right answer from a wrong one. That sounds like enough. In the simulations below it isn't. Nearly every answer stays correct, and little by little they all turn into the same answer. It also takes holding on to older data, above all the original real data, to keep the answers varied.

Bell curves are enough to show all of this, and it's easy to watch one go wrong. The code takes a couple of minutes on a laptop, with small sample sizes so the collapse shows up quickly. Every run draws a fresh random seed. No two sets of graphs will match, so a few runs side by side help show which effects are real and which are luck. Basic probability, logarithms and a little Python are all it takes to follow along.

## A photocopy of a photocopy

A photocopy of a photocopy loses a little detail. The next copy loses a little more, and there's no way to get it back. The same thing happens to about the simplest model there is, a bell curve with a mean $$\mu$$ and a spread $$\sigma$$. Here the truth is $$\mathcal{N}(0, 1)$$, centred on 0 with a spread of 1. To make the next generation, $$M$$ points are drawn from the current curve, and the new $$\mu$$ and $$\sigma$$ are the mean and spread of those points. Then the whole thing repeats.

The trouble is that $$M$$ points only give a noisy guess at the spread, and that guess comes out too small more often than too large. The next generation starts from the guess, so the shrinking builds up. The centre wanders as well, since the mean of $$M$$ points almost never lands exactly where it should.

![A bell curve is sampled at 20 points and refitted, over and over: from generation 0 to 30 its spread falls from 1.00 to 0.22 and its centre drifts right, away from the dashed true curve.]({{ '/assets/blog/model-collapse-synthetic-data/shrinking-bell.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The dashed curve is the truth. In each round, 20 points (the yellow dots) are drawn from the orange curve, which then reshapes itself to fit only those. The first three rounds are slowed down. By generation 30 the curve is thin and has drifted off 0, because every round inherits the errors of the one before. This run was picked because it ends close to the typical spread, and the last second just rewinds to the start.*

How fast does it shrink? The variance (the spread squared) gives the answer, because each refit multiplies it by a random factor:

$$
\sigma_t^2 = \sigma_{t-1}^2\,\frac{Y_t}{M}, \qquad Y_t \sim \chi^2_{M-1},
$$

Here $$Y_t$$ is a chi-squared random number, the sum of $$M-1$$ squared standard normal draws. It averages $$M-1$$. So on average the variance gets multiplied by $$\frac{M-1}{M}$$ every time, and after $$t$$ generations the average variance is $$\left(\frac{M-1}{M}\right)^t$$, whose square root is about $$e^{-t/2M}$$.

A single run looks different, though. A long product of random factors depends on the average of their *logs*, and here the log splits into two pieces:

$$
\mathbb{E}\!\left[\log\frac{Y_t}{M}\right] = \underbrace{\log\frac{M-1}{M}}_{\approx\,-1/M} + \underbrace{\mathbb{E}\!\left[\log\frac{Y_t}{M-1}\right]}_{\approx\,-1/(M-1)} \approx -\frac{2}{M}.
$$

The first piece comes from dividing by $$M$$ rather than $$M-1$$. The second would be there anyway, because $$\log$$ bends downward and the average of a log sits below the log of the average (that's Jensen's inequality, with $$\log 1 = 0$$ here). Even a fit with no built-in bias shrinks. Going from variance to spread halves all of this, so the log of the spread drops by $$1/M$$ per generation and a typical run follows

$$
\sigma_t \approx e^{-t/M}.
$$

The average variance gave $$e^{-t/2M}$$, which is slower. A few runs end up with a large spread and drag the average up, the way one billionaire drags up the average income of a room. Both formulas depend only on $$t/M$$, so with $$M = 10{,}000$$ a hundred generations would barely matter. Using a small $$M$$ is what makes the collapse easy to see.

The setup cell picks a new seed, sample size $$M$$ and generation $$t$$ on every run.

```python
%pip install -q "numpy==2.3.3" "matplotlib==3.10.8"
import math
import numpy as np
import matplotlib.pyplot as plt

SEED = None      # None = new random run every time. Paste a printed seed here to replay that run.
seed = int(np.random.SeedSequence().generate_state(1)[0]) if SEED is None else SEED
rng = np.random.default_rng(seed)
M = int(rng.integers(20, 101))        # sample size: how many points each generation trains on
T_SHOW = int(rng.integers(50, 101))   # generation t: which generation the first graph shows
T = 100                               # every loop runs for 100 generations

INK, GRAY = "#33322e", "#8a8984"
plt.rcParams.update({
    "figure.figsize": (7.5, 4.4), "figure.dpi": 110, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "lines.linewidth": 2, "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
})
print(f"numpy {np.__version__}")
print(f"seed = {seed} | sample size M = {M} | generation t = {T_SHOW}")
```
```text
numpy 2.3.3
seed = 3655184168 | sample size M = 22 | generation t = 76
```

Putting a printed seed into `SEED` brings that run back. Leaving it as `None` gives a new one.

## Two ways to open the loop

One fix is to stop throwing data away. Each new batch goes onto a pile and the model is refitted on the whole pile, including the very first batch, which came from the truth. By the time batch number $$n$$ arrives it's only $$1/n$$ of the pile, so later mistakes count for less and less.

[Gerstgrasser et al. (2024)](https://arxiv.org/abs/2404.01413) prove how much this helps for linear regression. Every batch uses the same inputs $$X$$. The true weights are $$w^*$$ (so $$\hat w_0 = w^*$$), and $$\hat w_n$$ is the fit after $$n$$ batches. The labels for each batch come from the last fit plus some noise $$E_n$$, and the noise pushes the weights off by $$X^\dagger E_n$$, where $$X^\dagger$$ is the pseudo-inverse of $$X$$. Averaging over the pile gives

$$
\hat w_n = \hat w_{n-1} + \frac{1}{n}X^\dagger E_n
\;\;\Rightarrow\;\;
\hat w_n = w^* + \sum_{i=1}^{n}\frac{1}{i}X^\dagger E_i .
$$

Variances of independent noise add up, so the expected squared error grows like $$\sum 1/i^2$$, and that sum never gets past $$\pi^2/6 \approx 1.645$$. However long the loop runs, it stays below 1.65 times that of a fit on real data alone. Replacing the data instead makes it grow like $$n$$, with no ceiling. There are limits to this result. The proof covers linear regression with the same inputs reused every time, and it only limits the damage: the model doesn't get *better* than its real data.

The other way is to check the answers. A verifier is a function $$V(x)$$ that says yes (1) or no (0), and the model trains only on the samples that get a yes. With $$p$$ for the model and $$Z$$ for the **pass rate**, the chance that a sample gets through, the training data now follows

$$
q(x) = \frac{p(x)\,V(x)}{Z}.
$$

The verifier works like a gate. Whatever part of the bell curve falls outside the allowed band is cut off, and what's left is scaled back up. How far does that move the model? The usual measure of the gap between two distributions is the KL divergence, and here it's simple, because every accepted point has $$q/p = 1/Z$$:

$$
\mathrm{KL}(q\,\Vert\,p) = \sum_x q(x)\log\frac{q(x)}{p(x)} = \log\frac{1}{Z} = -\log Z .
$$

(For a smooth curve, the sum becomes an integral.) With $$\log_2$$, the answer is in bits. A 50% pass rate gives 1 bit, and a 0.1% pass rate gives about 10. No single yes or no is worth 10 bits, since each carries at most 1 bit on average; the 10 come from the whole search, about 1,000 tries per success.

The trouble starts when the model gets good. $$Z$$ climbs to 1 and $$-\log Z$$ sinks to 0, because a curve that sits almost entirely inside the gate hardly gets cut. From there the loop is nearly a plain photocopier again. On the way there, the gate squeezes the curve too. Every generation trims the edges and refits a bell curve to what is left.

![Hand-drawn loop: the model makes samples, a verifier rejects the wrong ones, the right ones join a training pile that also holds old data, starting with real data, and the model is refitted on the pile.]({{ '/assets/blog/model-collapse-synthetic-data/verifier-and-anchor.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The loop runs along the blue arrows. The model makes samples, the verifier (green) bins the wrong ones, and the rest join the training pile that the next model learns from. The purple box is the old data that stays in the pile, and its oldest batch is real. In the code that real batch goes in once, and in the verifier loops it has to get past the verifier like everything else.*

Each of these can be on or off, which makes four loops:

| Loop | Verifier? | Keeps old data? | Natural guess |
|---|---|---|---|
| replace | no | no | collapses and wanders |
| keep all data | no | yes | stays varied, never gets more correct |
| verifier only | yes | no | correct, then collapses |
| verifier + keep | yes | yes | correct and varied |

The next cell builds all four. In it, `sd` is $$\sigma$$ and the verifier accepts any $$x$$ between 0.5 and 2.0. Generation 0 is the truth, so the first batch is real data. No more arrives after that. Every loop gets the same random numbers, so only the rules differ.

```python
LO, HI = 0.5, 2.0                     # the verifier accepts x only inside this band
LOOPS = {                             # name: (verify?, which data to train on, colour)
    "replace":         (False, "newest", "#eb6834"),
    "keep all data":   (False, "all",    "#2a78d6"),
    "verifier only":   (True,  "newest", "#eda100"),
    "verifier + keep": (True,  "all",    "#1baf7a"),
}

def sample(mu: np.ndarray, sd: np.ndarray, m: int, verify: bool, rng: np.random.Generator) -> np.ndarray:
    """Draw m points per run; with a verifier, redraw every rejected point until it passes."""
    x = mu[:, None] + sd[:, None] * rng.standard_normal((len(mu), m))
    for _ in range(10_000):
        bad = (x < LO) | (x > HI)
        if not (verify and bad.any()):
            return x
        run = np.nonzero(bad)[0]
        x[bad] = mu[run] + sd[run] * rng.standard_normal(len(run))
    raise RuntimeError("the verifier rejects (almost) everything, so there is nothing to train on")

def train(m: int, verify: bool, data: str, rng: np.random.Generator, runs: int = 1):
    """Refit a Gaussian on its own samples for T generations; return its mean and spread."""
    mu, sd = np.zeros(runs), np.ones(runs)      # generation 0 is the truth, so batch 1 is real data
    mus, sds = [mu], [sd]
    for t in range(T):
        batch = sample(mu, sd, m, verify, rng)
        if t == 0:
            real = batch                        # the only real data; with a verifier, it passed too
        if t == 0 or data == "newest" or (data == "all but real" and t == 1):
            pool = batch
        else:
            pool = np.concatenate([real if data == "real + newest" else pool, batch], axis=1)
        mu, sd = pool.mean(axis=1), pool.std(axis=1)
        mus.append(mu); sds.append(sd)
    return np.array(mus), np.array(sds)         # shape (T + 1, runs)

Phi = np.vectorize(lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))))

def pass_rate(mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Z: the share of the model's own samples that the verifier accepts."""
    return Phi((HI - mu) / sd) - Phi((LO - mu) / sd)

# every loop gets the same random numbers, so only the rules differ
history = {name: train(M, v, d, np.random.default_rng([seed, 2])) for name, (v, d, _) in LOOPS.items()}
print(f"after {T} generations, M = {M}:")
for name, (mus, sds) in history.items():
    z = pass_rate(mus[T], sds[T])[0]
    print(f"  {name:16s} mean {mus[T][0]:+.2f}   spread {sds[T][0]:.3f}   pass rate {z:4.0%}")
```
```text
after 100 generations, M = 22:
  replace          mean +0.84   spread 0.488   pass rate  75%
  keep all data    mean -0.02   spread 1.066   pass rate  28%
  verifier only    mean +1.18   spread 0.074   pass rate 100%
  verifier + keep  mean +1.10   spread 0.271   pass rate  99%
```

The last two loops pass the verifier almost every time. Correctness alone can't show which one is collapsing, but the spread gives it away.

## The four loops side by side

The first graph shows all four at generation $$t$$.

```python
def bell(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))

Y_MAX = 2.0                           # collapsed curves can be very tall, so cut the axis here
fig, ax = plt.subplots()
ax.axvspan(LO, HI, color=GRAY, alpha=0.12, lw=0, label=f"verifier accepts [{LO}, {HI}]")
grid = np.linspace(-4, 4, 800)
ax.plot(grid, bell(grid, 0, 1), color=GRAY, ls="--", label="truth N(0, 1)")
for name, (mus, sds) in history.items():
    mu, sd = mus[T_SHOW][0], sds[T_SHOW][0]
    x = np.sort(np.concatenate([grid, np.linspace(mu - 4 * sd, mu + 4 * sd, 400)]))
    peak = bell(mu, mu, sd)
    off = f", peak {peak:.0f}, off the chart" if peak > Y_MAX else ""
    ax.plot(x, bell(x, mu, sd), color=LOOPS[name][2], label=f"{name} (spread {sd:.2f}{off})")
ax.set(xlim=(-4, 4), ylim=(0, Y_MAX), xlabel="x", ylabel="density",
       title=f"Bell curves at generation t = {T_SHOW}  (M = {M}, seed {seed})")
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
fig.tight_layout()
plt.show()
```
![Output of cell 3]({{ '/assets/blog/model-collapse-synthetic-data/cell-03-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each curve shows the values one loop's model produces at generation t. Wide means varied. Tall and thin means almost the same value every time. The dashed curve is the truth, the grey band is what the verifier accepts, and the legend gives each spread and says when a spike is too tall to fit.*

The details change from run to run, but the overall picture usually holds. The replace loop (orange) tends to be narrower than the truth and off to one side. With all its data kept, the blue curve stays close to the truth, so most of it lies outside the band. Verifier only (yellow) is a thin spike inside the band, often too tall for the chart, and verifier + keep (green) is inside the band too but wider.

The next graph follows the spread through all 100 generations.

```python
gens = np.arange(T + 1)
fig, ax = plt.subplots()
for name, (_, sds) in history.items():
    ax.plot(gens, sds[:, 0], color=LOOPS[name][2], label=name)
ax.plot(gens, np.sqrt(((M - 1) / M) ** gens), color=INK, ls="--", lw=1.4, label="replace: root of the average variance")
ax.plot(gens, np.exp(-gens / M), color=INK, ls=":", lw=1.8, label="replace: a typical run, $e^{-t/M}$")
ax.axvline(T_SHOW, color=GRAY, lw=1)
ax.text(T_SHOW - 1, ax.get_ylim()[1] * 0.97, f"t = {T_SHOW}", ha="right", va="top", color=INK)
ax.set(xlim=(0, T), ylim=(0, None), xlabel="generation t", ylabel=r"spread $\sigma_t$",
       title=f"Spread across {T} generations  (M = {M}, seed {seed})")
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
fig.tight_layout()
plt.show()
```
![Output of cell 4]({{ '/assets/blog/model-collapse-synthetic-data/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each coloured line tracks how varied one loop's values are, so a line sinking toward 0 is a loop collapsing. The smooth lines are the two loops that keep their old data, and the jagged ones are the two that throw it away. In black are the two formulas for the replace loop, dashed for the root of the average variance and dotted for a typical run. The vertical line marks the generation in the graph above.*

One run proves little. The next cell runs every loop 300 times for three small values of $$M$$, plus 5 times for $$M = 10{,}000$$, and takes the median (the middle value). It also has two controls: one takes the real first batch out of the pile, and the other trains on just that real batch and the newest one. The spread to aim for is 1.00 without a verifier and 0.39 with one, which is how spread out the truth is inside the band.

```python
RUNS, SIZES = 300, (20, 58, 100, 10_000)
ROWS = {name: (v, d) for name, (v, d, _) in LOOPS.items()}
ROWS["verifier + keep, minus real"] = (True, "all but real")   # control: is it the real batch that helps?
ROWS["verifier + real"] = (True, "real + newest")              # control: the real batch and the newest one
rng5 = np.random.default_rng([seed, 5])
many = {(m, n): train(m, v, d, rng5, RUNS if m < 1000 else 5) for m in SIZES for n, (v, d) in ROWS.items()}
truth = sample(np.zeros(1), np.ones(1), 1_000_000, True, rng5)

print(f"median spread at generation {T} ({RUNS} runs; 5 runs for M = 10,000)")
print(f"{'':30s}" + "".join(f"{f'M={m}':>9s}" for m in SIZES) + f"{'centre (M=58)':>16s}")
for n in ROWS:
    print(f"{n:30s}" + "".join(f"{np.median(many[m, n][1][T]):9.3f}" for m in SIZES)
          + f"{np.median(many[58, n][0][T]):16.2f}")
print(f"{'replace: root of avg variance':30s}" + "".join(f"{((m - 1) / m) ** (T / 2):9.3f}" for m in SIZES))
print(f"{'replace: e^(-t/M)':30s}" + "".join(f"{math.exp(-T / m):9.3f}" for m in SIZES))
print(f"{'truth inside the band':30s}" + f"{truth.std():9.3f}" * len(SIZES) + f"{truth.mean():16.2f}")

fig, ax = plt.subplots()
for name in ("verifier only", "verifier + keep"):
    mus, sds = many[58, name]
    bits = -np.log2(pass_rate(mus, sds)).mean(axis=1)   # bits the verifier adds, averaged over runs
    ax.plot(gens + 1, bits, color=LOOPS[name][2], label=name)
    print(f"{name:16s} mean bits added in batch 1: {bits[0]:.2f}, batch 10: {bits[9]:.3f}, batch 100: {bits[99]:.4f}")
ax.set(yscale="log", xlim=(1, T), ylim=(1e-6, 4), xlabel="training batch", ylabel="bits added, $-\log_2$(pass rate)",
       title=f"The verifier goes quiet  (M = 58, mean of {RUNS} runs)")
ax.legend(frameon=False)
plt.show()
```
```text
median spread at generation 100 (300 runs; 5 runs for M = 10,000)
                                   M=20     M=58    M=100  M=10000   centre (M=58)
replace                           0.006    0.182    0.357    1.033            0.05
keep all data                     0.914    0.982    0.986    0.995            0.02
verifier only                     0.002    0.039    0.070    0.185            1.17
verifier + keep                   0.269    0.275    0.276    0.278            1.13
verifier + keep, minus real       0.246    0.259    0.261    0.262            1.14
verifier + real                   0.337    0.352    0.347    0.351            1.08
replace: root of avg variance     0.077    0.419    0.605    0.995
replace: e^(-t/M)                 0.007    0.178    0.368    0.990
truth inside the band             0.387    0.387    0.387    0.387            1.04
verifier only    mean bits added in batch 1: 1.81, batch 10: 0.005, batch 100: 0.0001
verifier + keep  mean bits added in batch 1: 1.81, batch 10: 0.042, batch 100: 0.0173
```
![Output of cell 5]({{ '/assets/blog/model-collapse-synthetic-data/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*How much the verifier still teaches, in bits. Each labelled step down the axis is 10 times less. Both loops start at the same place and drop quickly, because the model soon learns to land inside the band. Yellow keeps falling toward nothing. Green falls much more slowly, because the old data keeps its curve wide enough that a few samples still miss.*

The replace loop does what the typical-run formula says. At $$M = 58$$ its median spread lands between 0.15 and 0.2 from one seed to the next, where $$e^{-t/M}$$ says 0.18 and the root of the average variance says 0.42. At $$M = 10{,}000$$ it has hardly shrunk at all. Keeping all the data holds the spread near 0.9 or above, but nothing pulls the curve toward the band.

Verifier only collapses hardest when $$M$$ is small, to about 0.04 at $$M = 58$$ and 0.001 to 0.002 at $$M = 20$$. A larger $$M$$ doesn't save it. At $$M = 10{,}000$$ it still falls to about 0.18, because the gate keeps trimming the edges whatever $$M$$ is. Verifier + keep stays at 0.27 to 0.28 for every $$M$$.

Is that the real data at work? Only partly. Without the real batch the spread is still about 0.25 to 0.26, so old data in general does most of the work here, the early batches being close to the truth anyway. But if the real batch makes up half of every training set, the spread rises to about 0.34 to 0.35, the closest of all to 0.39. Real data helps most when its share doesn't fade.

The graph shows the verifier going quiet. In the verifier-only loop it adds 1.81 bits on average in batch 1, about 0.005 by batch 10 and almost nothing (usually under 0.0003) by batch 100, when it's saying yes to almost everything.

Even verifier + keep isn't there yet. Its spread of about 0.28 falls short of 0.39, and its centre sits near 1.13 when the truth inside the band has 1.04. That isn't sampling noise, because the spread is almost the same for every $$M$$. It's the trimming and refitting. Nor has it stopped: in a longer separate test the spread was down to about 0.245 after 10,000 generations. Keeping old data slows the collapse a great deal without cancelling it.

## Four blobs: the same story in 2D

A problem may have several good solutions, so this time the truth is four blobs of points in 2D, one for each kind of answer. The verifier accepts any point within distance 1 of a blob's centre. The model becomes a mixture of four 2D bell curves, refitted each generation with a few steps of EM (a standard way to fit mixtures) that start from the last fit, or from the true blobs the first time. $$M$$ is drawn between 20 and 40.

```python
CENTRES = np.array([[3.0, 0.0], [0.0, 3.0], [-3.0, 0.0], [0.0, -3.0]])
Blobs = tuple[np.ndarray, np.ndarray, np.ndarray]       # weights, means, covariances
TRUE_BLOBS: Blobs = (np.full(4, 0.25), CENTRES, np.stack([0.25 * np.eye(2)] * 4))

def distances(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x[:, None] - CENTRES, axis=2)

def draw(model: Blobs, n: int, verify: bool, rng: np.random.Generator) -> np.ndarray:
    """Sample the mixture; with a verifier, keep only points within 1 of a true centre."""
    weights, means, covs = model
    chol, kept = np.linalg.cholesky(covs), np.empty((0, 2))
    for _ in range(10_000):
        if len(kept) >= n:
            return kept[:n]
        k = rng.choice(4, size=4 * n if verify else n, p=weights)
        x = means[k] + np.einsum("nij,nj->ni", chol[k], rng.standard_normal((len(k), 2)))
        kept = np.concatenate([kept, x[distances(x).min(axis=1) <= 1] if verify else x])
    raise RuntimeError("the verifier rejects (almost) everything, so there is nothing to train on")

def refit(x: np.ndarray, model: Blobs, steps: int = 4) -> Blobs:
    """A few EM steps, starting from the previous generation's mixture."""
    weights, means, covs = model
    for _ in range(steps):
        d = x[:, None] - means
        logp = (np.log(weights + 1e-300) - 0.5 * np.linalg.slogdet(covs)[1]
                - 0.5 * np.einsum("nki,kij,nkj->nk", d, np.linalg.inv(covs), d))
        resp = np.exp(logp - logp.max(axis=1, keepdims=True))
        resp /= resp.sum(axis=1, keepdims=True)
        count = resp.sum(axis=0) + 1e-9
        alive = count > 1.5                              # a blob with about one point left is frozen
        weights, means = count / count.sum(), np.where(alive[:, None], resp.T @ x / count[:, None], means)
        d = x[:, None] - means
        spread = np.einsum("nk,nki,nkj->kij", resp, d, d) / count[:, None, None]
        covs = np.where(alive[:, None, None], spread, 0) + 1e-7 * np.eye(2)
    return weights, means, covs

def blob_run(m: int, verify: bool, data: str, rng: np.random.Generator) -> dict[int, np.ndarray]:
    """Run one loop; return 400 model samples at generations 1, 20 and 100."""
    model, pool, shots = TRUE_BLOBS, np.empty((0, 2)), {}
    for t in range(1, T + 1):
        batch = draw(model, m, verify, rng)
        pool = np.concatenate([pool, batch]) if data == "all" else batch
        model = refit(pool, model)
        if t in (1, 20, 100):
            shots[t] = draw(model, 400, False, rng)
    return shots

def blobs_left(x: np.ndarray) -> int:
    """How many true blobs still hold at least 2% of the samples."""
    d = distances(x)
    return int((np.bincount(d.argmin(axis=1)[d.min(axis=1) <= 1], minlength=4) >= 0.02 * len(x)).sum())

rng6 = np.random.default_rng([seed, 6])
BLOB_RUNS = 20
sizes = rng6.integers(20, 41, size=BLOB_RUNS)            # each run gets its own M between 20 and 40
runs = {name: [blob_run(int(m), v, d, rng6) for m in sizes] for name, (v, d, _) in LOOPS.items()}

print(f"blobs left out of 4, and share of samples that pass (mean of {BLOB_RUNS} runs, M drawn from 20-40)")
for name in LOOPS:
    for t in (20, 100):
        left = np.mean([blobs_left(r[t]) for r in runs[name]])
        ok = np.mean([(distances(r[t]).min(axis=1) <= 1).mean() for r in runs[name]])
        print(f"  {name:16s} generation {t:3d}: {left:.1f} blobs, {ok:4.0%} pass")

fig, axes = plt.subplots(3, 4, figsize=(10, 7.6), sharex=True, sharey=True)
for col, name in enumerate(LOOPS):
    for row, t in enumerate((1, 20, 100)):
        ax, x = axes[row, col], runs[name][0][t]
        for c in CENTRES:
            ax.add_patch(plt.Circle(c, 1, fill=False, ec=GRAY, lw=1))
        ax.scatter(*x.T, s=9, color=LOOPS[name][2], alpha=0.6, lw=0)
        ax.set(xlim=(-5, 5), ylim=(-5, 5), aspect="equal")
        ax.text(0.97, 0.03, f"{blobs_left(x)} of 4 left", transform=ax.transAxes, ha="right", fontsize=9)
    axes[0, col].set_title(name)
for row, t in enumerate((1, 20, 100)):
    axes[row, 0].set_ylabel(f"generation {t}")
fig.suptitle(f"Four blobs, one run  (M = {sizes[0]}, seed {seed}; circles = what the verifier accepts)")
fig.tight_layout()
plt.show()
```
```text
blobs left out of 4, and share of samples that pass (mean of 20 runs, M drawn from 20-40)
  replace          generation  20: 2.1 blobs,  67% pass
  replace          generation 100: 0.8 blobs,  73% pass
  keep all data    generation  20: 4.0 blobs,  88% pass
  keep all data    generation 100: 4.0 blobs,  88% pass
  verifier only    generation  20: 2.4 blobs, 100% pass
  verifier only    generation 100: 1.1 blobs, 100% pass
  verifier + keep  generation  20: 3.9 blobs,  98% pass
  verifier + keep  generation 100: 3.9 blobs,  99% pass
```
![Output of cell 6]({{ '/assets/blog/model-collapse-synthetic-data/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each column is one loop, and time runs down the page. Dots are 400 samples from the model; circles are what the verifier accepts. When a blob has shrunk to a speck, all its samples are nearly the same point, and an empty circle is a kind of answer that loop has forgotten. The corner number counts the blobs that still hold at least 2% of the samples.*

That's one run. Over 20 runs, on average, the replace loop has about 1 blob left at generation 100, and many of its points fail the verifier (how many changes a lot from one seed to the next). Verifier only is also down to about 1 blob, yet 100% of its points pass. Keeping all the data keeps all 4 blobs with nearly 90% passing, and verifier + keep keeps about 4 with 99% passing.

So the verifier-only loop has a perfect score, and it has forgotten about three of the four kinds of answer. A verifier can reject a bad point, but it can't bring back a good one that nobody sampled. That has to come from data that was kept. [Alemohammad et al. (2023)](https://arxiv.org/abs/2307.01850) reached a similar conclusion for image models, where quality or diversity progressively falls without enough fresh real data in each generation.

## What still breaks, and where the field is

A toy like this leaves out problems that real labs face. If nothing ever passes, so $$Z = 0$$, there's nothing to learn from: a verifier can sharpen what a model sometimes gets right, but it can't create an answer the model never produces. The verifier here is also perfect. Real ones can be gamed. A program can pass its tests by hardcoding the expected output, and [Gao et al. (2022)](https://arxiv.org/abs/2210.10760) measured a similar effect with learned rewards, where optimizing too hard makes the score from a trusted 'gold' judge drop. And some tasks have no verifier at all. No unit test can check a poem.

Variety may be shrinking in real systems as well. [Yue et al. (2025)](https://arxiv.org/abs/2504.13837) found that models trained with verified rewards beat their base model when given one try, but the base model wins when given many. That could mean fewer kinds of answer, though it doesn't prove it.

Reinforcement learning is a close relative of this filter. With a penalty of strength $$\beta$$ on leaving the starting model, the best policy is that model times $$e^{V/\beta}$$, rescaled ([Korbak et al., 2022](https://arxiv.org/abs/2205.11275)). As $$\beta$$ goes to 0, that becomes $$q$$.

Researchers don't fully agree on how far any of this can go. [Feng et al. (2024)](https://arxiv.org/abs/2406.07515) show that verification can prevent collapse, even with imperfect verifiers. [Yi et al. (2025)](https://arxiv.org/abs/2510.16657) find early gains and then a drift toward what they call the verifier's "knowledge center"; unless the verifier is perfectly reliable, the gains level off and may even reverse. On the data side, [Strong Model Collapse (Dohmatob et al., 2024)](https://arxiv.org/abs/2410.04840) shows that in a regression setting even 1% synthetic data can lead to collapse if it differs from the real data, and that simply mixing the two doesn't generally fix it. [Kazdan et al. (2024)](https://arxiv.org/abs/2410.16713) are more hopeful. In the settings they test, keeping all data is stable, and training on a fixed-size sample of it degrades slowly.

## Conclusion

Training on AI-generated data can work when the loop isn't closed. With no help, the model drifts and loses its variety. Old data protects the variety but makes nothing more correct, and a verifier by itself gives correct answers that grow more and more alike. With both, the collapse slows to a crawl. In these tests, the loop that held on to the most variety alongside a verifier was the one where real data stayed a fixed share of the training set.

Anyone training on synthetic data should track how often the answers pass and how different they are from each other. The first can read 100% while the second falls toward zero.

## Further reading

- [Shumailov et al., 2023, *The Curse of Recursion*](https://arxiv.org/abs/2305.17493): the paper that gave model collapse its name.
- [Gerstgrasser et al., 2024, *Is Model Collapse Inevitable?*](https://arxiv.org/abs/2404.01413): why keeping old data limits the damage.
- [Feng et al., 2024, *Beyond Model Collapse*](https://arxiv.org/abs/2406.07515): verification as a way out.
- [Yi et al., 2025, *Escaping Model Collapse via Synthetic Data Verification*](https://arxiv.org/abs/2510.16657): early gains and long-run limits.
- [Dohmatob et al., 2024, *Strong Model Collapse*](https://arxiv.org/abs/2410.04840): a case against simple mixing as a cure.
- [Alemohammad et al., 2023, *Self-Consuming Generative Models Go MAD*](https://arxiv.org/abs/2307.01850): the quality and diversity trade-off in image models.
