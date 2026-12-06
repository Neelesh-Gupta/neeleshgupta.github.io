---
layout: post
title: "Why 99% Softmax Confidence Is often a Lie: Conformal Prediction's Guarantee, and the Limits of Its Guarantee"
date: 2026-12-06 12:30:00+0530
description: "Why a 0.99 softmax score is not a 99% chance of being right, how split conformal prediction turns a few hundred held-out examples into label sets with a finite-sample coverage guarantee, and where that guarantee stops, across calibration draws, hard inputs and drift."
tags: conformal-prediction uncertainty-quantification calibration coverage pytorch
categories: machine-learning
related_posts: false
toc:
  sidebar: left
---

<style>
  /* This post only: fill the window and keep everything inside it, so nothing slides sideways. */
  @media (min-width: 576px) {
    .container[role="main"], .navbar .container, footer .container { max-width: calc(100vw - 32px); }
    .container[role="main"] > .row > .col-sm-3 { flex: 0 0 16%; max-width: 16%; }
    .container[role="main"] > .row > .col-sm-9 { flex: 0 0 84%; max-width: 84%; }
  }
  .post-content img { max-width: min(100%, 960px) !important; height: auto; }
  /* code cells and their printed outputs wrap instead of scrolling */
  .post-content pre, .post-content pre code, .post-content pre.highlight, .post-content pre.highlight code { white-space: pre-wrap; overflow-wrap: anywhere; }
  /* display equations: the widest are split onto two lines; anything left stays inside its own box */
  mjx-container[display="true"] { display: block; max-width: 100%; overflow-x: auto; overflow-y: hidden; }
  @media (max-width: 575px) {
    .post-content mjx-container[display] { font-size: 90% !important; }
  }
</style>
A classifier that reports 0.999 for its top label sounds certain, and it is tempting to read that number as a 99.9% chance of being right. Nothing in how the network was trained makes that reading valid. The small network studied in this post is 79.5% accurate on held-out data, yet it is more than 95% confident on 60% of its mistakes.

Conformal prediction approaches the problem from the other direction. Instead of trusting the model's probabilities, it measures how wrong the model tends to be on a few hundred held-out examples and turns that measurement into sets of labels, or intervals for regression, that contain the true answer at a chosen rate, here 90%. The model stays frozen, and the guarantee rests on a single assumption about the data, exchangeability, rather than on any particular distribution.

The guarantee also comes with fine print, and this post covers both. It builds split conformal prediction from scratch around a deliberately overconfident network, proves why it works with a short rank argument, and then tests each caveat in code: the 90% is an average over calibration sets and over inputs, adaptive scores (APS for classification, CQR for regression) spread it more evenly across easy and hard cases, and under drift it fails unless an online correction such as ACI is added.

*Assumes: softmax and cross-entropy, training an MLP in PyTorch, empirical quantiles, basic probability. Tested with Python 3.11.9, torch 2.13.0 (CPU), numpy 2.3.3, scipy 1.16.2, scikit-learn 1.6.1 and matplotlib 3.10.8; all eight cells run on a laptop CPU in about 85 s.*

## The 0.999 problem: softmax confidence is not a probability of being right

A small network trained on three overlapping classes will often report 0.99 or more for the wrong class on a point it misclassifies. The number sums to one with the others and looks like a probability, but nothing in training ties "0.99" to "right 99% of the time". Two mechanisms push confidence that high.

**Cross-entropy never stops rewarding bigger logits.** For an input with label $$y$$ and logit vector $$z$$, the loss is

$$\ell(z, y) = -\log \frac{e^{z_y}}{\sum_j e^{z_j}} = \log\Big(1 + \sum_{j \ne y} e^{\,z_j - z_y}\Big).$$

If the network already ranks $$y$$ first, then every $$z_j - z_y < 0$$. Multiplying all logits by $$c > 1$$ makes each exponent more negative, so $$\ell$$ strictly falls toward 0 without ever reaching it. Scaling the final layer's weights and bias multiplies every logit by the same factor, so once the model fits a training point, growing the weights keeps lowering the loss, and gradient descent follows that direction. The inflated scale carries over to the inputs the model gets wrong.

**ReLU networks extrapolate linearly.** A ReLU network is piecewise affine: it partitions the input space into polytopes and computes an affine function on each one. Along the ray $$c\,x$$ from almost any point, for large $$c$$ the input stays inside a single unbounded region where the logits grow linearly in $$c$$, and the softmax tends to a one-hot vector. [Hein, Andriushchenko and Bitterwolf (2019)](https://arxiv.org/abs/1812.05720) prove that, under a mild condition that holds almost always, a ReLU classifier becomes arbitrarily confident arbitrarily far from its training data.

The standard repair is **temperature scaling** ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)): the logits are divided by one scalar $$T > 0$$, fitted by minimising negative log-likelihood on a validation set, giving $$\hat p(x) = \mathrm{softmax}(z(x)/T)$$. It reduces the Expected Calibration Error

$$\mathrm{ECE} = \sum_{b=1}^{B} \frac{\lvert B_b \rvert}{N}\,\big\lvert\mathrm{acc}(B_b) - \mathrm{conf}(B_b)\big\rvert,$$

where the $$B_b$$ are bins of the $$N$$ predictions grouped by confidence, and $$\mathrm{acc}$$ and $$\mathrm{conf}$$ are a bin's accuracy and mean confidence. ECE, however, is an average over bins. No value of it, however small, becomes a statement about the next input of the form "the true label is in this set with probability at least 90%", and that is the statement this post is after.

The first cell pins the environment and fixes $$\alpha = 0.1$$, the miscoverage tolerated throughout, so the target coverage is $$1 - \alpha = 90\%$$.

```python
%pip install -q "torch==2.13.0" "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8" "scikit-learn==1.6.1"
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor

SEED = 0
np.random.seed(SEED); torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
torch.set_num_threads(1)  # tiny model: one thread is fastest here and keeps results reproducible
ALPHA = 0.1               # target miscoverage: the true label should land in the set 90% of the time
print(f"torch {torch.__version__} | numpy {np.__version__} | alpha={ALPHA} -> target coverage {1 - ALPHA:.0%}")
```
```text
torch 2.13.0+cpu | numpy 2.3.3 | alpha=0.1 -> target coverage 90%
```

Cell 2 builds the testbed: three spiral arms jittered until neighbouring arms overlap, and a two-hidden-layer MLP trained on only 450 points with no weight decay or early stopping, a reliable recipe for overconfidence. A temperature is fitted on 600 validation points, and the remaining 21,150 are held out for everything that follows. Three things in the output matter: the gap between training and held-out accuracy, how often the model is wrong at more than 95% confidence, and what happens to confidence along the ray $$c\,x$$.

```python
NOISE = 0.08  # std of the Gaussian jitter around each spiral arm; neighbouring arms overlap

def make_spirals(n_per_class: int, noise: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Three interleaved spiral arms in 2D, jittered so that neighbouring arms overlap."""
    X, y = [], []
    for k in range(3):
        t = rng.uniform(0.15, 1.0, n_per_class)                 # position along the arm (= radius)
        theta = 3 * np.pi * t + 2 * np.pi * k / 3
        arm = np.stack([t * np.cos(theta), t * np.sin(theta)], axis=1)
        X.append(arm + noise * rng.normal(size=arm.shape))
        y.append(np.full(n_per_class, k))
    X, y = np.concatenate(X), np.concatenate(y)
    perm = rng.permutation(len(y))
    return X[perm].astype(np.float32), y[perm]

X, y = make_spirals(7_400, NOISE, rng)
X_train, y_train = X[:450], y[:450]         # small training set, so the net can memorise it
X_val, y_val = X[450:1050], y[450:1050]     # used only to fit the temperature
X_pool, y_pool = X[1050:], y[1050:]         # held out; later split into calibration and test

model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
xb, yb = torch.from_numpy(X_train), torch.from_numpy(y_train)
for step in range(2_000):  # no weight decay, no early stopping: keep pushing the training loss down
    loss = F.cross_entropy(model(xb), yb)
    opt.zero_grad(); loss.backward(); opt.step()

def logits_of(Xn: np.ndarray) -> np.ndarray:
    """Frozen model -> float64 logits (float64 avoids softmax ties at exactly 1.0)."""
    with torch.no_grad():
        return model(torch.from_numpy(np.ascontiguousarray(Xn, dtype=np.float32))).double().numpy()

def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = z / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error: |accuracy - confidence| averaged over confidence bins."""
    conf, correct = probs.max(1), probs.argmax(1) == labels
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return total

# Temperature scaling: one scalar T > 0 chosen to minimise validation NLL
temps = np.logspace(-0.5, 1.5, 200)
val_logits = logits_of(X_val)
nll = [-np.log(softmax(val_logits, T)[np.arange(len(y_val)), y_val]).mean() for T in temps]
T_star = float(temps[int(np.argmin(nll))])

pool_logits = logits_of(X_pool)
probs_raw, probs_ts = softmax(pool_logits), softmax(pool_logits, T_star)
wrong = probs_raw.argmax(1) != y_pool
print(f"train acc {(logits_of(X_train).argmax(1) == y_train).mean():.3f} | held-out acc {1 - wrong.mean():.3f}")
print(f"fitted temperature T* = {T_star:.2f}")
print(f"ECE: raw {ece(probs_raw, y_pool):.3f} -> temperature-scaled {ece(probs_ts, y_pool):.3f}")
print(f"wrong answers given with confidence > 0.95: raw {(probs_raw.max(1)[wrong] > 0.95).mean():.1%}"
      f" | temperature-scaled {(probs_ts.max(1)[wrong] > 0.95).mean():.1%}")
print("mean max-softmax along the ray c * x (Hein et al. 2019):")
for c in [1, 2, 5, 20, 100]:
    print(f"  c = {c:>3}: {softmax(logits_of(c * X_pool[:1000])).max(1).mean():.4f}")
```
```text
train acc 0.949 | held-out acc 0.795
fitted temperature T* = 5.84
ECE: raw 0.154 -> temperature-scaled 0.078
wrong answers given with confidence > 0.95: raw 60.0% | temperature-scaled 6.0%
mean max-softmax along the ray c * x (Hein et al. 2019):
  c =   1: 0.9482
  c =   2: 0.9819
  c =   5: 0.9969
  c =  20: 1.0000
  c = 100: 1.0000
```

The network fits 94.9% of its training set but only 79.5% of held-out points, and 60.0% of its held-out mistakes come with raw confidence above 0.95. The fitted $$T^\star = 5.84$$ indicates that the logits were roughly six times too large. Dividing by it halves ECE (0.154 to 0.078) and cuts the confident-and-wrong share to 6.0%, without changing a single prediction, because dividing by a positive constant preserves the order of the logits. The ray test puts Hein et al.'s argument in numbers: scaling 1,000 held-out inputs by $$c$$ lifts the mean top softmax from 0.9482 at $$c = 1$$ to 1.0000 at $$c = 20$$, far outside anything the network saw.

Temperature scaling therefore makes the probabilities less wrong on average, yet it still supports no promise about the next input. Conformal prediction supplies that promise.

## What conformal prediction is: a set with a coverage guarantee

A standard classifier returns one label, and a regression model returns one number. Conformal prediction returns a set instead: a set of candidate labels $$\mathcal{C}(x) \subseteq \mathcal{Y}$$ for classification, where $$\mathcal{Y}$$ is the set of all labels, or an interval for regression. The set is built so that, across new inputs, it contains the true answer at a rate chosen in advance.

Formally, a miscoverage level $$\alpha \in (0, 1)$$ fixes the fraction of misses that is acceptable. Given $$n$$ labelled calibration examples $$(X_1, Y_1), \dots, (X_n, Y_n)$$ and a new input $$X_{n+1}$$ whose label $$Y_{n+1}$$ is unknown, the goal is a set-valued predictor $$\mathcal{C}$$ that satisfies

$$\mathbb{P}\big(Y_{n+1} \in \mathcal{C}(X_{n+1})\big) \;\ge\; 1 - \alpha.$$

Three features of this statement shape the rest of the post.

The probability is taken over the random draw of the calibration data and the test point together. It describes how the procedure behaves over many uses, not how likely any single set is to be right, and the first two pieces of fine print below follow directly from that.

The requirement on its own is easy to meet: the set $$\mathcal{C}(x) = \mathcal{Y}$$, which contains every label, always covers. A useful method meets it with sets that are as small as possible, and the set size $$\lvert \mathcal{C}(x) \rvert$$ then becomes the measure of uncertainty: one label when the model is sure, several when it is not.

The level $$\alpha$$ trades coverage against size. A smaller $$\alpha$$ demands more coverage and forces larger sets, and for the split conformal method used here the sets are nested:

$$\alpha \le \alpha' \;\Longrightarrow\; \mathcal{C}_{\alpha'}(x) \subseteq \mathcal{C}_{\alpha}(x).$$

Tightening $$\alpha$$ can only add labels to a set, never remove them.

![A point prediction gives one class or one number; a conformal prediction set gives several candidate classes or an interval, sized by uncertainty and guaranteed to contain the true answer at least 1 - alpha of the time over new inputs.]({{ '/assets/blog/conformal-prediction-coverage-guarantee/prediction-sets.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The top row contrasts a single predicted class with a set of candidate classes; the bottom row does the same for regression, where the set becomes an interval. The blue banner states what the set promises: across many new inputs, it contains the true answer at the chosen rate. Including every label would always keep that promise, so the useful sets are the smallest ones that still keep it.*

This is a different kind of statement from a softmax probability. A softmax value of 0.97 is a claim about one input that nothing checks. A conformal set comes with a claim about the procedure's error rate that a held-out set can verify. The method gets there by measuring how unusual each candidate answer looks, through a nonconformity score, and comparing it with the same score on calibration examples whose answers are known; the next section gives the recipe.

The animation below makes the trade-off concrete on the spiral classifier from cell 2, using its temperature-scaled probabilities, the $$1 - \hat p$$ score defined in the next section, and the same calibration and test split as cell 3.

![Three example inputs from the spiral classifier as bar charts of class probabilities, with a red inclusion bar that moves as alpha changes: lowering alpha from 0.10 to 0.03 lowers the bar, adds labels to the sets and raises test coverage from 0.909 to about 0.97, while raising alpha to 0.25 shrinks the sets, leaves one empty and drops coverage to about 0.76.]({{ '/assets/blog/conformal-prediction-coverage-guarantee/alpha-sweep.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each bar chart shows one test input's probabilities for the three classes, with a star on the true class. The dashed red line is the inclusion bar: every class whose bar reaches it joins the set. As α falls from 0.10 to 0.03, the bar drops, the sets grow and coverage on the 20,650 test points rises from 0.909 to about 0.97, with sets averaging nearly two labels. As α rises to 0.25, the bar climbs, the sets shrink, one becomes empty and coverage falls to about 0.76. At α = 0.10 the three-way example misses its true class even though overall coverage is 0.909, because the guarantee holds on average across inputs, not for each one.*

## The conformal recipe: score, calibrate, threshold

Conformal prediction leaves the model untouched and needs three ingredients:

1. **A frozen predictor**, here the MLP from cell 2, never retrained.
2. **A nonconformity score** $$s(x, y)$$: a number that is large when label $$y$$ looks surprising for input $$x$$. The simplest choice for a classifier is $$s(x, y) = 1 - \hat p_y(x)$$, one minus the probability the model assigns to $$y$$.
3. **A calibration set** of $$n$$ labelled points $$(X_1, Y_1), \dots, (X_n, Y_n)$$ that the model never trained on.

Each calibration point is scored with its *true* label, $$s_i = s(X_i, Y_i)$$, and the threshold is

$$\hat q = \text{the } \big\lceil (n+1)(1-\alpha) \big\rceil\text{-th smallest of } s_1, \dots, s_n.$$

A new input then receives every label that is no more surprising than that:

$$\mathcal{C}(x) = \{\, y : s(x, y) \le \hat q \,\}.$$

That is the entire algorithm. It finds the surprise level that roughly 90% of correct answers on unseen data stay below, and admits every label under it. The $$(n+1)$$ in place of $$n$$ is a finite-sample correction, explained in the next section.

![Split conformal in three stages: train a model once and freeze it; score a disjoint calibration set and take the ceil((n+1)(1-alpha))-th smallest score as q-hat; then, for every new input, return all labels whose score is at most q-hat.]({{ '/assets/blog/conformal-prediction-coverage-guarantee/split-cp-pipeline.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The diagram shows the three stages. The model is trained once and then frozen. A separate set of 500 labelled examples is scored once to find a threshold. Every new input is scored the same way, and every label whose score falls at or below that threshold goes into its prediction set.*

The method rests on a single assumption, **exchangeability**: the joint distribution of the calibration points and the test point $$(X_{n+1}, Y_{n+1})$$ does not change when their order is shuffled. An i.i.d. sample is exchangeable, and so is a random split of a fixed pool, which is how the experiments below are set up. Nothing is assumed about *what* the distribution is, hence the term "distribution-free".

Cell 3 runs the recipe on the raw, overconfident softmax rather than the temperature-scaled one. The choice is deliberate: if conformal works there, it does not depend on calibrated probabilities. `conformal_quantile` computes $$\hat q$$ as defined above, and `lac_scores` holds $$1 - \hat p_y(x)$$ for all three labels (often called the LAC score, for "least ambiguous classifier"). Only the true label's score enters calibration. With $$n = 500$$ and $$\alpha = 0.1$$, the rank is $$\lceil 501 \times 0.9 \rceil = 451$$.

```python
def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest calibration score: +inf if that rank exceeds n."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    if k < 1:
        return -math.inf
    return float(np.sort(scores)[k - 1])

N_CAL = 500
perm = rng.permutation(len(y_pool))
cal, test = perm[:N_CAL], perm[N_CAL:]
y_test = y_pool[test]

lac_scores = 1.0 - probs_raw                        # nonconformity of every (x, label) pair, shape (N, 3)
cal_scores = lac_scores[cal, y_pool[cal]]           # calibrate on the TRUE label's score only
q_hat = conformal_quantile(cal_scores, ALPHA)
sets = lac_scores[test] <= q_hat                    # (n_test, 3) boolean: is label k in C(x)?
covered = sets[np.arange(len(test)), y_test]
sizes = sets.sum(1)

k = math.ceil((N_CAL + 1) * (1 - ALPHA))
print(f"n_cal = {N_CAL}, q_hat = {k}-th smallest calibration score = {q_hat:.4f}")
print(f"-> label k enters the set when p_k >= 1 - q_hat = {1 - q_hat:.4f}")
print(f"argmax accuracy on test     : {(probs_raw[test].argmax(1) == y_test).mean():.3f}")
print(f"conformal coverage on test  : {covered.mean():.3f}  (target >= {1 - ALPHA:.2f}, n_test = {len(test)})")
print(f"mean set size               : {sizes.mean():.3f}")
print("set-size counts |C| = 0/1/2/3:", np.bincount(sizes, minlength=4).tolist())
```
```text
n_cal = 500, q_hat = 451-th smallest calibration score = 0.9941
-> label k enters the set when p_k >= 1 - q_hat = 0.0059
argmax accuracy on test     : 0.795
conformal coverage on test  : 0.908  (target >= 0.90, n_test = 20650)
mean set size               : 1.376
set-size counts |C| = 0/1/2/3: [0, 13386, 6771, 493]
```

$$\hat q = 0.9941$$, so a label enters the set whenever the model gives it at least 0.59% probability. The bar looks absurdly low, and for this model it should be: when the model is wrong, the true label often receives under 1%, and 500 calibration points are enough to reveal it. The procedure read the miscalibration off held-out data and lowered the bar accordingly. Coverage on the 20,650 test points is 0.908 against a target of 0.90, while top-1 accuracy is 0.795. The sets remain small: 13,386 singletons (64.8%), 6,771 pairs (32.8%) and only 493 sets holding all three labels (2.4%), for a mean size of 1.376.

Nothing in cell 3 knew that the model was overconfident by a factor of six, which raises the question of why coverage lands near 0.90 at all.

## Why it works: a five-line rank argument

The $$n$$ calibration scores can be pictured as dots on a line that cut it into $$n + 1$$ gaps, counting the two open ends. Now add the test score $$s_{n+1} = s(X_{n+1}, Y_{n+1})$$. If the $$n + 1$$ points are exchangeable, nothing distinguishes the test score from the others: it is as likely to be the smallest as the largest, or anything in between. It therefore lands in each gap with probability $$1/(n+1)$$, wherever the gaps happen to sit.

![49 white calibration scores split the score axis into 50 gaps; 100 yellow test scores fall two per gap, the 90 left of the red wall at the 45th score turn teal and the 10 right of it turn red, and warping the axis moves every dot without changing the 90% count.]({{ '/assets/blog/conformal-prediction-coverage-guarantee/rank-order-proof.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*White dots are 49 calibration scores. The red wall sits on the 45th of them. Yellow test scores fall into the gaps between white dots, the same number into every gap, which is what exchangeability guarantees on average. Scores landing left of the wall (teal) are covered and those to the right (red) are not, so the count settles at 90%. When the axis is stretched at the end, every dot moves but the count stays the same, because only the order of the scores matters.*

The proof writes that picture down. It assumes, for now, that there are no ties.

1. Let $$R$$ be the rank of $$s_{n+1}$$ among all $$n + 1$$ scores. By exchangeability, $$R$$ is uniform on $$\{1, \dots, n+1\}$$.
2. Let $$k = \lceil (n+1)(1-\alpha) \rceil$$, so $$\hat q = s_{(k)}$$, the $$k$$-th smallest calibration score.
3. $$Y_{n+1} \in \mathcal{C}(X_{n+1})$$ exactly when $$s_{n+1} \le s_{(k)}$$, which happens exactly when fewer than $$k$$ calibration scores lie below $$s_{n+1}$$, that is, when $$R \le k$$.
4. Therefore $$\mathbb{P}\big(Y_{n+1} \in \mathcal{C}(X_{n+1})\big) = \mathbb{P}(R \le k)$$, which equals $$k/(n+1)$$.
5. Since $$k \ge (n+1)(1-\alpha)$$ and $$k < (n+1)(1-\alpha) + 1$$,

$$1 - \alpha \;\le\; \mathbb{P}\big(Y_{n+1} \in \mathcal{C}(X_{n+1})\big) \;<\; 1 - \alpha + \frac{1}{n+1}.$$

With ties, $$R$$ is no longer exactly uniform, but ties can only help the test score land at or below $$\hat q$$, so the lower bound survives; only the upper bound needs tie-free scores. One edge case remains: if $$\alpha < 1/(n+1)$$, then $$k > n$$, $$\hat q = +\infty$$ and $$\mathcal{C}(x)$$ contains every label. With 500 calibration points, the highest coverage that can be requested before the set becomes trivial is $$500/501 \approx 99.8\%$$.

For the numbers here, $$k/(n+1) = 451/501 = 0.9002$$. The argument never uses the architecture, the calibration of the probabilities or the shape of the data, only that the score is computed the same way for calibration and test points. A poor model produces large sets, not low coverage.

Cell 3's 0.908 sits above the upper bound of 0.9020. This is not a contradiction once the probability is read correctly: it is taken over *both* the calibration draw and the test point, and cell 3 is a single calibration draw. That observation leads to the first piece of fine print.

## Fine print #1: the guarantee is an average over calibration sets

Consider a single, fixed calibration set. Its $$\hat q$$ is then a fixed number, and the coverage measured on unlimited future test data would be $$\mathbb{P}(s_{n+1} \le \hat q \mid \text{calibration set}) = F(\hat q)$$, where $$F$$ is the CDF of the test score. With i.i.d. calibration points and continuous scores, $$F(s_1), \dots, F(s_n)$$ are $$n$$ independent Uniform(0, 1) draws and $$F(\hat q)$$ is their $$k$$-th smallest. The $$k$$-th order statistic of $$n$$ uniforms follows $$\mathrm{Beta}(k, n+1-k)$$ ([Vovk, 2012](https://arxiv.org/abs/1209.2673); [Angelopoulos & Bates, 2021](https://arxiv.org/abs/2107.07511)). Writing $$l = \lfloor (n+1)\alpha \rfloor$$, so that $$k = n + 1 - l$$, the coverage of one calibration set is distributed as

$$\begin{gathered} \mathrm{Beta}(n + 1 - l,\; l), \\ \text{mean } \frac{k}{n+1}, \qquad \text{standard deviation} \approx \sqrt{\frac{\alpha(1-\alpha)}{n}}. \end{gathered}$$

For $$n = 500$$ this is $$\mathrm{Beta}(451, 50)$$, with mean 0.9002 and standard deviation 0.0134. The band $$[1-\alpha,\, 1-\alpha+\tfrac{1}{n+1}] = [0.900, 0.902]$$, by comparison, is almost seven times narrower than one standard deviation, which means it can only describe where the *average* over calibration draws lands. Single draws scatter well outside it.

Cell 4 checks this directly. It reshuffles the 21,150 held-out points 1,000 times into 500 calibration and 20,650 test points and records the coverage of each split. Each split costs one sort, since a point is covered exactly when its true-label score is at most $$\hat q$$.

```python
true_scores = lac_scores[np.arange(len(y_pool)), y_pool]   # covered  <=>  true-label score <= q_hat
n_splits = 1_000
coverages = np.empty(n_splits)
for r in range(n_splits):
    p = rng.permutation(len(y_pool))
    q = conformal_quantile(true_scores[p[:N_CAL]], ALPHA)
    coverages[r] = (true_scores[p[N_CAL:]] <= q).mean()

l = math.floor((N_CAL + 1) * ALPHA)
beta = stats.beta(N_CAL + 1 - l, l)                         # coverage given ONE calibration set
lo_band, hi_band = 1 - ALPHA, 1 - ALPHA + 1 / (N_CAL + 1)
print(f"mean coverage over {n_splits} splits: {coverages.mean():.4f}  | band [{lo_band:.4f}, {hi_band:.4f}]"
      f" -> inside: {lo_band <= coverages.mean() <= hi_band}")
print(f"per-split coverage: min {coverages.min():.3f}, max {coverages.max():.3f}, sd {coverages.std():.4f}"
      f" (Beta({N_CAL + 1 - l}, {l}) sd {beta.std():.4f})")
print(f"splits with coverage < 0.90: {(coverages < 1 - ALPHA).mean():.1%}  (Beta predicts {beta.cdf(1 - ALPHA):.1%})")
print(f"splits inside the band     : {((coverages >= lo_band) & (coverages <= hi_band)).mean():.1%}")

grid = np.linspace(0.84, 0.96, 400)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(coverages, bins=40, density=True, color="#9ecae1", edgecolor="white", label="1,000 random splits")
ax.plot(grid, beta.pdf(grid), color="#08519c", lw=2, label=f"Beta({N_CAL + 1 - l}, {l})")
ax.axvspan(lo_band, hi_band, color="#e6550d", alpha=0.35, label="[1-α, 1-α+1/(n+1)]")
ax.axvline(coverages.mean(), color="black", ls="--", lw=1, label="mean coverage")
ax.set_xlabel("test coverage for one calibration split"); ax.set_ylabel("density")
ax.set_title("The guarantee bounds the average, not every split"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
```
```text
mean coverage over 1000 splits: 0.9002  | band [0.9000, 0.9020] -> inside: True
per-split coverage: min 0.855, max 0.935, sd 0.0130 (Beta(451, 50) sd 0.0134)
splits with coverage < 0.90: 45.8%  (Beta predicts 47.8%)
splits inside the band     : 6.6%
```
![Output of cell 4]({{ '/assets/blog/conformal-prediction-coverage-guarantee/cell-04-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each bar shows how often a given coverage value occurred across 1,000 random calibration splits. The blue curve is the Beta distribution that theory predicts for a single split; the thin orange strip is the narrow band the guarantee describes, and it sits almost exactly at 0.90. The average lands inside the strip, while individual splits spread well beyond it on both sides.*

The mean over 1,000 splits is 0.9002, inside the band, exactly as the theorem states. Individual splits tell a different story. They range from 0.855 to 0.935 with a standard deviation of 0.0130 (the Beta distribution predicts 0.0134), and the histogram follows the Beta curve closely. In all, 45.8% of splits come in under 0.90, against 47.8% predicted, and only 6.6% land inside the band.

Cell 3's 0.908 was one draw from this curve, and any deployment that calibrates once is another. The spread shrinks like $$1/\sqrt{n}$$, so 2,000 calibration points would halve it. When coverage of at least $$1 - \alpha$$ is needed with high probability over the calibration draw (a training-conditional, or PAC, guarantee), $$n$$ and a slightly smaller working $$\alpha$$ can be chosen from the Beta quantiles, as Vovk (2012) and Angelopoulos & Bates (2021) show.

## Fine print #2: marginal, not conditional (and how APS helps)

The theorem also averages over test inputs: $$\mathbb{P}(Y \in \mathcal{C}(X)) \ge 1 - \alpha$$ holds with $$X$$ random. This is **marginal** coverage. What practitioners usually want is **conditional** coverage, $$\mathbb{P}(Y \in \mathcal{C}(X) \mid X = x) \ge 1 - \alpha$$ for every $$x$$: a guarantee for *this* patient rather than for patients on average. A method can reach 90% marginally by covering easy inputs every time and hard ones far less often.

Exact conditional coverage is out of reach without assumptions on the data distribution ([Vovk, 2012](https://arxiv.org/abs/1209.2673); [Barber et al., 2019](https://arxiv.org/abs/1903.04684)). In regression with continuous features, for example, any distribution-free method that achieves it must produce intervals of infinite expected length. The practical alternative is a score that spreads coverage more evenly.

The $$1 - \hat p$$ score holds every input to one global probability bar. For $$\hat p = (0.98, 0.01, 0.01)$$ the set is just the top label, which is appropriate. For $$\hat p = (0.55, 0.40, 0.05)$$ the set is also just the top label whenever the bar sits between 0.40 and 0.55, even though the second label is nearly as likely.

**Adaptive Prediction Sets** (APS, [Romano, Sesia & Candès, 2020](https://arxiv.org/abs/2006.02544)) ask a different question: how much probability mass has to be passed before label $$y$$ is reached? The classes are sorted by $$\hat p(x)$$ in descending order, $$m_y(x)$$ is the total probability of the classes ranked above $$y$$, and the score is

$$\begin{gathered} s(x, y) = m_y(x) + U \cdot \hat p_y(x), \\ U \sim \mathrm{Uniform}(0, 1). \end{gathered}$$

The set $$\{y : s(x, y) \le \hat q\}$$ keeps adding labels in order of probability until the accumulated mass reaches about $$\hat q$$. Confident inputs stop after one label; ambiguous ones continue. The random $$U$$ makes coverage exact rather than conservative, and the rank proof still applies, because it never depended on the choice of score. If $$\hat p$$ were the true posterior $$p(y \mid x)$$, the oracle version of this construction would achieve exact conditional coverage; with a real model, APS is only as good as the model's local probabilities. For problems with hundreds of classes, RAPS ([Angelopoulos et al., 2021](https://arxiv.org/abs/2009.14193)) adds a penalty on low-ranked labels to keep the sets small.

![For the hard input p-hat = (0.55, 0.40, 0.05), the 1 - p-hat score uses one global bar that only y1 clears, while APS stacks the sorted probabilities and keeps adding labels until the cumulative mass reaches q-hat, so y2 joins the set for most draws of U.]({{ '/assets/blog/conformal-prediction-coverage-guarantee/lac-vs-aps.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Both panels show the same uncertain input. On the left, each label must clear one fixed probability bar, so only the top label gets in, even though the second is almost as likely. On the right, APS stacks the probabilities from largest to smallest and keeps adding labels until the stack reaches the threshold, so the second label is usually included. The threshold of 0.90 is chosen for illustration.*

Measuring conditional coverage requires knowing which inputs are genuinely hard. Because the data generator is known, cell 5 computes the true posterior $$p(y \mid x)$$ by averaging the jitter density along each arm (`bayes_posterior`). A test point counts as easy if its true maximum posterior exceeds 0.9 and as hard if it falls below 0.7. Both scores use the temperature-scaled probabilities here, since the two tools do different jobs: temperature scaling makes the score more informative, and conformal turns the score into a guarantee.

Cell 5 also maps the plane: the raw max softmax, and the expected APS set size $$\mathbb{E}_U\,\lvert \mathcal{C}(x) \rvert$$. Label $$k$$ is in the set exactly when $$U \le (\hat q - m_k(x)) / \hat p_k(x)$$, so summing that probability, clipped to $$[0, 1]$$, over labels gives the expected size (`exp_size`).

```python
def bayes_posterior(Xn: np.ndarray, noise: float, n_grid: int = 200) -> np.ndarray:
    """True p(y | x) of our generator: average the Gaussian jitter density along each arm."""
    t = np.linspace(0.15, 1.0, n_grid)
    dens = []
    for k in range(3):
        theta = 3 * np.pi * t + 2 * np.pi * k / 3
        arm = np.stack([t * np.cos(theta), t * np.sin(theta)], axis=1)
        d2 = ((Xn[:, None, :].astype(np.float64) - arm[None]) ** 2).sum(-1)
        dens.append(np.exp(-d2 / (2 * noise**2)).mean(1))
    dens = np.stack(dens, axis=1) + 1e-300
    return dens / dens.sum(1, keepdims=True)

def aps_scores(probs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Randomised APS score for every label: mass of labels ranked above k, plus u * p_k."""
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    mass_above = np.take_along_axis(np.cumsum(sorted_p, 1) - sorted_p, np.argsort(order, 1), 1)
    return mass_above + u[:, None] * probs

bayes_max = bayes_posterior(X_pool[test], NOISE).max(1)
easy, hard = bayes_max > 0.9, bayes_max < 0.7     # difficulty defined by the TRUE posterior, not the model
u = rng.uniform(size=len(y_pool))
score_fns = {"1 - p_hat": 1.0 - probs_ts, "APS": aps_scores(probs_ts, u)}   # both on temperature-scaled probs

print(f"test strata: easy (Bayes max p > 0.9) {easy.mean():.0%} | hard (Bayes max p < 0.7) {hard.mean():.0%}")
print(f"{'score':<10}{'coverage':>9}{'easy':>7}{'hard':>7}{'|C| easy':>10}{'|C| hard':>10}{'empty':>7}")
q_by_score, sets_by_score = {}, {}
for name, S in score_fns.items():
    q = conformal_quantile(S[cal, y_pool[cal]], ALPHA)
    s_sets = S[test] <= q
    cov = s_sets[np.arange(len(test)), y_test]
    sz = s_sets.sum(1)
    q_by_score[name], sets_by_score[name] = q, s_sets
    print(f"{name:<10}{cov.mean():>9.3f}{cov[easy].mean():>7.3f}{cov[hard].mean():>7.3f}"
          f"{sz[easy].mean():>10.2f}{sz[hard].mean():>10.2f}{(sz == 0).mean():>7.1%}")

# Maps over the plane: raw softmax confidence vs APS expected set size (averaged over the tie-break u)
g = np.linspace(-1.25, 1.25, 250)
G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
grid_logits = logits_of(G)
conf_map = softmax(grid_logits).max(1)
pg = softmax(grid_logits, T_star)
mass_above = aps_scores(pg, np.zeros(len(pg)))
# label k is in C(x) iff mass_above_k + u * p_k <= q  <=>  u <= (q - mass_above_k) / p_k
exp_size = np.clip((q_by_score["APS"] - mass_above) / pg, 0, 1).sum(1)
print(f"plane area with raw max-softmax > 0.95: {(conf_map > 0.95).mean():.0%}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
show = test[:900]
for ax, img, title, cmap, vmax in [(axes[0], conf_map, "Raw max softmax", "magma", 1.0),
                                   (axes[1], exp_size, "APS expected set size", "viridis", 3.0)]:
    im = ax.imshow(img.reshape(len(g), len(g)), origin="lower", extent=[g[0], g[-1], g[0], g[-1]],
                   cmap=cmap, vmin=(1 / 3 if vmax == 1.0 else 0.0), vmax=vmax)
    ax.scatter(X_pool[show, 0], X_pool[show, 1], c=y_pool[show], cmap="Set2", s=3, alpha=0.6)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout(); plt.show()
```
```text
test strata: easy (Bayes max p > 0.9) 53% | hard (Bayes max p < 0.7) 17%
score      coverage   easy   hard  |C| easy  |C| hard  empty
1 - p_hat     0.909  0.954  0.825      1.23      1.63   0.0%
APS           0.902  0.928  0.846      1.40      1.77   1.9%
plane area with raw max-softmax > 0.95: 90%
```
![Output of cell 5]({{ '/assets/blog/conformal-prediction-coverage-guarantee/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Left: the network's raw confidence across the plane, where pale yellow means close to 100%. It is nearly certain almost everywhere, including far from any data. Right: the expected number of labels in the APS set, from about one (dark blue) to three (yellow). The sets grow where the spiral arms overlap and stay small where one class clearly dominates, which also includes the empty corners the model has never seen.*

53% of test points are easy and 17% are hard. Both scores meet the marginal target (0.909 for $$1 - \hat p$$, 0.902 for APS), but $$1 - \hat p$$ covers easy points 95.4% of the time and hard points only 82.5%. APS shifts coverage toward the hard points (92.8% easy, 84.6% hard) and pays with larger sets: 1.40 labels on easy points instead of 1.23, and 1.77 on hard ones instead of 1.63. The gap narrows from 12.9 to 8.2 points without closing, because a single global temperature cannot correct overconfidence that varies by region, and APS inherits whatever remains. The 1.9% of empty sets come from the randomisation: when the top label is very likely, $$U \cdot \hat p_{\text{top}}$$ can exceed $$\hat q$$.

The maps make the geometry visible. On the left, raw confidence exceeds 0.95 on 90% of the plane, including the empty corners and the gaps between arms, and drops only along thin decision boundaries. On the right, the expected APS set size is close to one where a single arm dominates, rises toward two in the bands where neighbouring arms overlap, and approaches three near the centre, where all three arms meet. In the empty corners, however, it is still about one. Conformal sets inherit the model's view of the input space, so on their own they do not flag out-of-distribution inputs.

## Set size as a routing signal

Set size is a natural trigger for escalation. When $$\lvert \mathcal{C}(x) \rvert = 1$$, only the top answer clears the calibrated threshold and it can be executed automatically; when $$\lvert \mathcal{C}(x) \rvert \ge 2$$, the input goes to a human or to a stronger model. Cell 6 applies this rule to the APS sets from cell 5 and measures the argmax error rate on each branch. An empty set counts as automatic, because APS returns one only when the top label is very likely.

```python
aps_sizes = sets_by_score["APS"].sum(1)
pred = probs_ts[test].argmax(1)
is_err = pred != y_test
auto = aps_sizes <= 1   # |C| = 1 (or 0, which randomised APS returns only when the top label is very likely)
print(f"overall argmax error rate              : {is_err.mean():.1%}")
print(f"auto-execute (|C| <= 1): {auto.mean():>5.1%} of inputs | argmax error rate {is_err[auto].mean():.1%}")
print(f"escalate     (|C| >= 2): {(~auto).mean():>5.1%} of inputs | argmax error rate {is_err[~auto].mean():.1%}")
print(f"share of all argmax errors caught by escalation: {is_err[~auto].sum() / is_err.sum():.1%}")
```
```text
overall argmax error rate              : 20.5%
auto-execute (|C| <= 1): 48.0% of inputs | argmax error rate 14.1%
escalate     (|C| >= 2): 52.0% of inputs | argmax error rate 26.4%
share of all argmax errors caught by escalation: 66.9%
```

The rule auto-executes 48.0% of inputs at a 14.1% error rate and escalates the other 52.0%, where the error rate is 26.4%. Escalation catches 66.9% of all errors, against an overall error rate of 20.5%. The routing therefore works, but the guarantee does not extend to it. Conformal promises that the true label is in the set 90% of the time and says nothing about whether singletons are right, so the 14.1% is not bounded by $$\alpha$$. A guarantee on the auto-executed error rate itself requires conformal risk control (see "Where the field is now"). Lowering $$\alpha$$ moves inputs to the escalation branch, so choosing $$\alpha$$ amounts to weighing the cost of a miss against the cost of a review.

## Regression: conformalized quantile regression

For regression, the natural score is $$s(x, y) = \lvert y - \hat\mu(x) \rvert$$, the absolute residual of a point predictor $$\hat\mu$$. Then $$\mathcal{C}(x) = [\hat\mu(x) - \hat q,\; \hat\mu(x) + \hat q]$$, a band of constant width. With heteroscedastic noise (noise whose level varies with $$x$$), such a band is too wide where the data is quiet and too narrow where it is loud, while still averaging 90%. This is the marginal-versus-conditional problem again.

**Conformalized quantile regression** (CQR, [Romano, Patterson & Candès, 2019](https://arxiv.org/abs/1905.03222)) starts from models that already account for changing noise: two quantile regressors, $$\hat q_{\text{lo}}(x)$$ for the $$\alpha/2$$ quantile of $$y$$ given $$x$$ and $$\hat q_{\text{hi}}(x)$$ for the $$1 - \alpha/2$$ quantile, each fitted with the **pinball loss**. For quantile level $$\tau$$ and residual $$r = y - q$$,

$$\rho_\tau(r) = \begin{cases} \tau\, r & r \ge 0 \\ (\tau - 1)\, r & r < 0. \end{cases}$$

Under-predicting by one unit costs $$\tau$$ and over-predicting costs $$1 - \tau$$. Setting the derivative of $$\mathbb{E}[\rho_\tau(Y - q)]$$ with respect to $$q$$ to zero gives $$-\tau\, \mathbb{P}(Y > q) + (1 - \tau)\, \mathbb{P}(Y < q) = 0$$, so $$\mathbb{P}(Y < q) = \tau$$: the minimiser is the $$\tau$$-quantile. At $$\tau = 0.95$$, under-predicting costs 19 times as much as over-predicting, which pushes the fit upward.

The band $$[\hat q_{\text{lo}}(x), \hat q_{\text{hi}}(x)]$$ already widens with the noise, but it carries no guarantee, since the quantile models can err in either direction. CQR calibrates it with a score that measures how far $$y$$ falls outside the band,

$$s(x, y) = \max\big(\hat q_{\text{lo}}(x) - y,\;\; y - \hat q_{\text{hi}}(x)\big),$$

which is negative when $$y$$ is inside and positive when it is outside. Taking the conformal quantile $$\hat q$$ of the calibration scores gives the interval

$$\mathcal{C}(x) = \big[\hat q_{\text{lo}}(x) - \hat q,\;\; \hat q_{\text{hi}}(x) + \hat q\big].$$

A band that was too wide receives a negative $$\hat q$$ and shrinks; one that was too narrow grows. The rank proof applies unchanged.

Cell 7 samples $$y = \sin(2x) + 0.3x + \sigma(x)\,\varepsilon$$, $$\varepsilon \sim \mathcal{N}(0, 1)$$, with $$\sigma(x) = 0.05 + 0.5\,(x/5)^2$$, so the noise standard deviation grows elevenfold across $$x \in [0, 5]$$. The models are scikit-learn gradient-boosted trees (`loss="quantile"` is the pinball loss), and `q_res` and `q_cqr` are $$\hat q$$ for the residual band and for CQR respectively. Both methods share 2,000 training and 1,000 calibration points, and the table splits the 5,000 test points into a quiet region ($$x < 1.5$$) and a loud one ($$x > 3.5$$).

```python
def noise_std(x: np.ndarray) -> np.ndarray:
    return 0.05 + 0.5 * (x / 5) ** 2          # quiet on the left, loud on the right

def sample_regression(n: int, rng: np.random.Generator, noise_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    x = rng.uniform(0, 5, n)
    y = np.sin(2 * x) + 0.3 * x + noise_scale * noise_std(x) * rng.normal(size=n)
    return x, y

x_tr, y_tr = sample_regression(2_000, rng)
x_cal, y_cal = sample_regression(1_000, rng)
x_te, y_te = sample_regression(5_000, rng)
gbr = dict(n_estimators=300, max_depth=3, learning_rate=0.1, min_samples_leaf=10, random_state=SEED)
mean_model = GradientBoostingRegressor(loss="squared_error", **gbr).fit(x_tr[:, None], y_tr)
q_lo = GradientBoostingRegressor(loss="quantile", alpha=ALPHA / 2, **gbr).fit(x_tr[:, None], y_tr)
q_hi = GradientBoostingRegressor(loss="quantile", alpha=1 - ALPHA / 2, **gbr).fit(x_tr[:, None], y_tr)

# Split conformal on |residual|: one constant half-width everywhere
res_cal = np.abs(y_cal - mean_model.predict(x_cal[:, None]))
q_res = conformal_quantile(res_cal, ALPHA)
mu_te = mean_model.predict(x_te[:, None])
band_split = (mu_te - q_res, mu_te + q_res)

# CQR: how far y falls outside the predicted quantile band (negative = inside)
lo_cal, hi_cal = q_lo.predict(x_cal[:, None]), q_hi.predict(x_cal[:, None])
q_cqr = conformal_quantile(np.maximum(lo_cal - y_cal, y_cal - hi_cal), ALPHA)
band_cqr = (q_lo.predict(x_te[:, None]) - q_cqr, q_hi.predict(x_te[:, None]) + q_cqr)

quiet, loud = x_te < 1.5, x_te > 3.5
print(f"{'method':<14}{'coverage':>9}{'width':>8}{'cov x<1.5':>11}{'width x<1.5':>13}{'cov x>3.5':>11}{'width x>3.5':>13}")
for name, (lo_b, hi_b) in {"split |res|": band_split, "CQR": band_cqr}.items():
    cov, width = (y_te >= lo_b) & (y_te <= hi_b), hi_b - lo_b
    print(f"{name:<14}{cov.mean():>9.3f}{width.mean():>8.3f}{cov[quiet].mean():>11.3f}{width[quiet].mean():>13.3f}"
          f"{cov[loud].mean():>11.3f}{width[loud].mean():>13.3f}")

xs = np.linspace(0, 5, 300)
mu_xs = mean_model.predict(xs[:, None])
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(x_te[:600], y_te[:600], s=4, color="gray", alpha=0.5, label="test points")
ax.fill_between(xs, mu_xs - q_res, mu_xs + q_res, color="#fdae6b", alpha=0.45, label="split conformal (|residual|)")
ax.fill_between(xs, q_lo.predict(xs[:, None]) - q_cqr, q_hi.predict(xs[:, None]) + q_cqr,
                color="#3182bd", alpha=0.35, label="CQR")
ax.plot(xs, np.sin(2 * xs) + 0.3 * xs, color="black", lw=1, label="true mean")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title("90% intervals: constant width vs CQR"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
```
```text
method         coverage   width  cov x<1.5  width x<1.5  cov x>3.5  width x>3.5
split |res|       0.904   0.933      1.000        0.933      0.715        0.933
CQR               0.914   0.749      0.929        0.263      0.879        1.355
```
![Output of cell 7]({{ '/assets/blog/conformal-prediction-coverage-guarantee/cell-07-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Grey dots are test points and the black line is the true mean. The orange band (constant-width split conformal) has the same width everywhere, so it is too wide on the left, where the data is quiet, and too narrow on the right, where it is noisy. The blue band (CQR) is narrow where the data is quiet and wide where it is noisy. Where the two bands overlap, the shading appears grey.*

Both methods meet the target overall: 0.904 for the constant band and 0.914 for CQR. Region by region, the picture is very different. The constant band is 0.933 wide everywhere, so it covers 100% of the quiet region and only 71.5% of the loud one. CQR is 0.263 wide in the quiet region and 1.355 in the loud one, covering 92.9% and 87.9%, and it is also narrower on average (0.749). The loud region remains slightly under-covered, the same marginal-versus-conditional effect seen with APS, but far less so than under the constant band.

## Fine print #3: when exchangeability breaks

Every guarantee so far rests on the test point being exchangeable with the calibration set. Under distribution shift, it is not. The test score then no longer lands in every gap equally often. If the data become noisier after calibration, test scores pile up beyond the threshold and coverage falls, with no warning from the method. What can be done depends on what is known about the shift.

**Covariate shift with a known density ratio.** When only the input distribution changes, from $$P(X)$$ to $$\tilde P(X)$$, while $$P(Y \mid X)$$ stays fixed, [Tibshirani et al. (2019)](https://arxiv.org/abs/1904.06019) restore the guarantee by weighting each calibration score by $$w(X_i) = d\tilde P(X_i) / dP(X_i)$$ and taking a weighted quantile, with the test point's own weight assigned to a point mass at $$+\infty$$. There is a catch. The ratio $$w$$ must be known or estimated well, which is a hard problem in high dimensions, so it is not implemented here.

**Arbitrary drift, observed online.** In a stream, each new outcome reveals whether the last interval covered it, and **Adaptive Conformal Inference** (ACI, [Gibbs & Candès, 2021](https://arxiv.org/abs/2106.00170)) turns that feedback into a control signal. It keeps a running level $$\alpha_t$$, builds the interval at that level, observes the miss indicator $$\mathrm{err}_t = \mathbb{1}\{Y_t \notin \mathcal{C}_t(X_t)\}$$, and updates

$$\alpha_{t+1} = \alpha_t + \gamma\,(\alpha - \mathrm{err}_t).$$

A miss lowers $$\alpha_t$$ by $$\gamma(1-\alpha)$$, which widens the next interval; a hit raises it by $$\gamma\alpha$$, which narrows it slowly. The level settles where misses occur at rate $$\alpha$$ on average.

The resulting guarantee assumes nothing about the data, and its proof takes three lines:

1. **$$\alpha_t$$ stays in $$[-\gamma,\, 1 + \gamma]$$.** When $$\alpha_t < 0$$ the interval is the whole real line, so $$\mathrm{err}_t = 0$$ and $$\alpha_t$$ can only rise; it falls only from $$\alpha_t \ge 0$$, and by at most $$\gamma$$. Symmetrically, when $$\alpha_t > 1$$ the set is empty, $$\mathrm{err}_t = 1$$, and each rise is at most $$\gamma$$.
2. **Telescoping the updates** gives $$\alpha_{T+1} - \alpha_1 = \gamma \sum_{t=1}^{T} (\alpha - \mathrm{err}_t)$$.
3. **Dividing by $$\gamma T$$ and applying step 1** gives

$$\begin{aligned} \left\lvert \frac{1}{T} \sum_{t=1}^{T} \mathrm{err}_t - \alpha \right\rvert &= \frac{\lvert \alpha_{T+1} - \alpha_1 \rvert}{\gamma T} \\ &\le \frac{\max(\alpha_1,\, 1 - \alpha_1) + \gamma}{\gamma T}. \end{aligned}$$

The long-run miss rate therefore converges to $$\alpha$$ at rate $$1/(\gamma T)$$ for *any* data sequence, adversarial or not. The bound says nothing about coverage in any particular window or about interval width, and ACI may satisfy it by occasionally returning an infinite interval.

![A stream of 1,000 regression residuals; at t = 200 the noise doubles and the residual cloud spreads upward. The fixed orange threshold is crossed far more often, while ACI's blue threshold rises each time a miss pushes alpha_t down, keeping 50-step rolling coverage near 0.90.]({{ '/assets/blog/conformal-prediction-coverage-guarantee/aci-recovery.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The animation replays the stream from cell 8. Grey dots are the model's errors over time, the dashed orange line is the fixed threshold, and the blue line is ACI's threshold; red dots mark ACI misses and orange rings mark misses of the fixed threshold. After the noise doubles at t = 200, errors cross the orange line far more often, while each miss pushes ACI's level α_t down (bottom panel) and its threshold up, until misses return to about one in ten. The tall blue spikes are the few steps where ACI's interval became infinite.*

Cell 8 streams 1,000 points from the cell 7 generator, and at $$t = 200$$ the noise doubles. The mean model and its 1,000 calibration residuals stay frozen. The static method keeps cell 7's threshold, while ACI recomputes the quantile of the same residuals at level $$\alpha_t$$ at every step, with $$\gamma = 0.01$$, and returns an infinite interval whenever $$\alpha_t < 1/(n+1)$$.

```python
T_STREAM, T_DRIFT, GAMMA, WINDOW = 1_000, 200, 0.01, 50
stream = [sample_regression(1, rng, noise_scale=1.0 if t < T_DRIFT else 2.0) for t in range(T_STREAM)]
xs_t = np.array([s[0][0] for s in stream]); ys_t = np.array([s[1][0] for s in stream])
mu_t = mean_model.predict(xs_t[:, None])          # model and calibration scores stay frozen from cell 7

alpha_t, alphas, err_static, err_aci = ALPHA, [], [], []
for t in range(T_STREAM):
    resid = abs(ys_t[t] - mu_t[t])
    err_static.append(resid > q_res)                             # fixed alpha = 0.1
    err_aci.append(resid > conformal_quantile(res_cal, alpha_t))  # alpha_t <= 1/(n+1) gives an infinite interval
    alphas.append(alpha_t)
    alpha_t += GAMMA * (ALPHA - err_aci[-1])                     # miss -> lower alpha_t (wider); hit -> raise it
err_static, err_aci, alphas = np.array(err_static, float), np.array(err_aci, float), np.array(alphas)

roll = lambda e: 1 - np.convolve(e, np.ones(WINDOW) / WINDOW, mode="valid")
bound = (max(ALPHA, 1 - ALPHA) + GAMMA) / (GAMMA * T_STREAM)
print(f"coverage before drift (t < {T_DRIFT})   : static {1 - err_static[:T_DRIFT].mean():.3f} | ACI {1 - err_aci[:T_DRIFT].mean():.3f}")
print(f"coverage after settling (t >= 400)  : static {1 - err_static[400:].mean():.3f} | ACI {1 - err_aci[400:].mean():.3f}")
print(f"alpha_t: start {ALPHA:.3f}, mean over t >= 400 {alphas[400:].mean():.4f}, min {alphas.min():.4f}")
print(f"infinite ACI intervals: {(alphas <= 1 / (len(res_cal) + 1)).sum()} of {T_STREAM}")
print(f"ACI long-run |mean err - alpha| = {abs(err_aci.mean() - ALPHA):.4f} <= bound {bound:.4f}: "
      f"{abs(err_aci.mean() - ALPHA) <= bound}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
tt = np.arange(WINDOW - 1, T_STREAM)
ax1.plot(tt, roll(err_static), color="#e6550d", label="static split conformal")
ax1.plot(tt, roll(err_aci), color="#3182bd", label="ACI")
ax1.axhline(1 - ALPHA, color="black", ls="--", lw=1); ax1.axvline(T_DRIFT, color="gray", ls=":")
ax1.set_ylabel(f"rolling coverage ({WINDOW} steps)"); ax1.legend(fontsize=8, loc="lower left")
ax2.plot(alphas, color="#3182bd"); ax2.axhline(ALPHA, color="black", ls="--", lw=1); ax2.axvline(T_DRIFT, color="gray", ls=":")
ax2.set_ylabel(r"$\alpha_t$"); ax2.set_xlabel("time step t")
ax1.set_title("Noise doubles at t = 200: static coverage drops, ACI recovers")
plt.tight_layout(); plt.show()
```
```text
coverage before drift (t < 200)   : static 0.915 | ACI 0.900
coverage after settling (t >= 400)  : static 0.740 | ACI 0.897
alpha_t: start 0.100, mean over t >= 400 0.0229, min -0.0040
infinite ACI intervals: 10 of 1000
ACI long-run |mean err - alpha| = 0.0070 <= bound 0.0910: True
```
![Output of cell 8]({{ '/assets/blog/conformal-prediction-coverage-guarantee/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Top: coverage over the most recent 50 steps for both methods, with the 90% target dashed. After the drift at t = 200, the fixed method (orange) stays well below target, while ACI (blue) recovers within roughly a hundred steps and then fluctuates around 90%. Bottom: ACI's working level α_t, which drops sharply after the drift so that its intervals widen.*

Before the drift both methods cover about 90% (0.915 static, 0.900 ACI). Once the noise doubles, the static interval is too narrow and stays that way, covering 0.740 from $$t = 400$$ onward. ACI's $$\alpha_t$$ falls to an average of 0.0229 after $$t = 400$$, which means it now requests the 97.7th percentile of the frozen residuals instead of the 90th, and its coverage returns to 0.897. On 10 steps $$\alpha_t$$ dipped below $$1/(n+1)$$ (its minimum was −0.0040) and ACI returned an infinite interval, the honest answer when no calibration residual is large enough. The long-run miss gap is 0.0070, well inside the bound of 0.0910.

The plot also shows where the guarantee stops. ACI's 50-step rolling coverage keeps fluctuating around 0.90 and dips to roughly 0.85 at times, because the bound concerns the long-run average rather than any window. A larger $$\gamma$$ reacts faster to drift but makes $$\alpha_t$$, and with it the interval width, noisier.

## Where this shows up: safety margins and conformal factuality

**Safety margins for planning.** [Lindemann et al. (2023)](https://arxiv.org/abs/2210.10254) calibrate the errors of a learned trajectory predictor with conformal prediction, producing regions that contain the true future positions of dynamic agents, such as pedestrians, with probability at least $$1 - \alpha$$, and feed those regions to a model predictive controller as constraints. The resulting probabilistic safety guarantee does not require an accurate predictor. It requires calibration data that is exchangeable with deployment, an assumption that deserves scrutiny once the robot's own actions begin to change how the pedestrians move.

**Factuality for language models.** [Mohri & Hashimoto (2024)](https://arxiv.org/abs/2402.10978) split a language model's answer into individual claims, score the reliability of each, and drop those below a conformally calibrated threshold, so that with probability at least $$1 - \alpha$$ every surviving claim is correct. The price is a less specific answer; the recipe is still score, calibrate, threshold.

## Where the field is now

Each piece of fine print above has an active line of research behind it.

**Losses other than miscoverage.** [Conformal risk control](https://arxiv.org/abs/2208.02814) (Angelopoulos et al., 2022) bounds the expected value of any bounded monotone loss, such as the false negative rate of a segmentation mask. It is the appropriate tool when the quantity of interest is the error rate on the inputs that are acted on, as in the routing example.

**Achievable conditional coverage.** [Gibbs, Cherian & Candès (2023)](https://arxiv.org/abs/2305.12616) give guarantees that hold simultaneously over a user-chosen class of subgroups or covariate shifts, a middle ground between marginal and fully conditional coverage. [Cherian, Gibbs & Candès (2024)](https://arxiv.org/abs/2406.09714) apply this to LLM claim filtering, so that the guarantee adapts to the prompt and fewer correct claims are discarded.

**Online methods beyond ACI.** [Conformal PID control](https://arxiv.org/abs/2307.16895) (Angelopoulos, Candès & Tibshirani, 2023) adds integral and forecasting terms to ACI's update so that the threshold anticipates trends. [Angelopoulos, Jordan & Tibshirani (2025)](https://arxiv.org/abs/2501.08330) study gradient equilibrium, the property that the average gradient along a sequence of online iterates converges to zero, show that gradient descent with a constant step size achieves it, and use it to calibrate predicted quantiles under distribution shift. ACI's long-run coverage is an instance of the same mechanism.

**What the guarantee means.** [Snell & Griffiths (2025)](https://arxiv.org/abs/2502.13228) recast conformal prediction as Bayesian quadrature, which gives a richer picture of the range of losses likely to be observed at test time than a single bound on the expected loss. This addresses the same concern as fine print #1.

For a complete treatment of the theory, [Angelopoulos, Barber & Bates (2024)](https://arxiv.org/abs/2411.11824), *Theoretical Foundations of Conformal Prediction*, covers it at book length.

## What conformal prediction is not

Each limitation below appeared in a cell's output.

- It calibrates nothing. Conformal returns sets and leaves $$\hat p$$ unchanged; cell 3's probabilities were still six times too sharp afterwards.
- Its coverage is not per input. Hard spiral points received 82.5% coverage under $$1 - \hat p$$ and 84.6% under APS (cell 5), and the loud regression region received 71.5% from the constant band (cell 7).
- The bound says nothing about a particular calibration split: 45.8% of single draws came in below 0.90 (cell 4).
- It does not flag out-of-distribution inputs. APS returned sets of about one label in the empty corners of the plane (cell 5).
- Drift breaks it unless an online correction is added. Static coverage fell to 0.740 when the noise doubled (cell 8).
- Singletons can still be wrong: auto-executed inputs had a 14.1% error rate (cell 6).

![Concept map of split conformal's guarantee: what it gives (any frozen model, finite-sample, distribution-free, exchangeability only), what it does not give with the cell that shows each gap, and the partial fixes (APS/CQR, larger n, weighted conformal, ACI) that address some of them.]({{ '/assets/blog/conformal-prediction-coverage-guarantee/guarantee-fine-print.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The map summarises the post. The green column lists what split conformal guarantees, the red column lists what it does not guarantee, each with the cell that demonstrated the gap, and the blue column lists the partial fixes and the gap each one addresses.*

## Conclusion

A softmax probability describes how the model scored one input; it does not say how often the model is right. Split conformal prediction closes that gap with very little machinery: a nonconformity score, a few hundred held-out examples and one quantile, wrapped around a model that is never retrained. The rank argument guarantees coverage of at least $$1 - \alpha$$ for any model and any data distribution, provided the data are exchangeable. On the spiral classifier, whose logits were six times too large and which was over 95% confident on 60% of its mistakes, it delivered 90.8% coverage with 1.376 labels per set on average.

The guarantee holds on average over calibration draws and over inputs, and only while deployment data stay exchangeable with the calibration set. Adaptive scores such as APS and CQR spread coverage more evenly across easy and hard inputs, larger calibration sets narrow the spread between deployments, and online corrections such as ACI restore long-run coverage under drift; none of them turns the guarantee into a per-input promise. In practice, that suggests treating set size as the uncertainty signal, checking coverage on held-out data before relying on it, monitoring it after deployment, and choosing $$\alpha$$ by weighing the cost of a missed answer against the cost of a larger set or a human review.

## Further reading

- [Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*](https://arxiv.org/abs/2107.07511): the most accessible starting point. Short and code-first, it covers APS, CQR and the distribution of coverage.
- [Lei, G'Sell, Rinaldo, Tibshirani & Wasserman, *Distribution-Free Predictive Inference for Regression*](https://arxiv.org/abs/1604.04173): the split-conformal method for regression and its finite-sample proofs.
- [Romano, Sesia & Candès, *Classification with Valid and Adaptive Coverage*](https://arxiv.org/abs/2006.02544) and [Angelopoulos et al., *Uncertainty Sets for Image Classifiers using Conformal Prediction*](https://arxiv.org/abs/2009.14193): APS and RAPS, with ImageNet-scale experiments.
- [Romano, Patterson & Candès, *Conformalized Quantile Regression*](https://arxiv.org/abs/1905.03222): CQR, with the pinball-loss setup used in cell 7.
- [Gibbs & Candès, *Adaptive Conformal Inference Under Distribution Shift*](https://arxiv.org/abs/2106.00170) and [Tibshirani, Barber, Candès & Ramdas, *Conformal Prediction Under Covariate Shift*](https://arxiv.org/abs/1904.06019): the two responses to fine print #3.
- [Vovk, *Conditional validity of inductive conformal predictors*](https://arxiv.org/abs/1209.2673) and [Barber, Candès, Ramdas & Tibshirani, *The limits of distribution-free conditional predictive inference*](https://arxiv.org/abs/1903.04684): why fine prints #1 and #2 are limits of the setting that no amount of engineering removes.
- [Angelopoulos, Barber & Bates, *Theoretical Foundations of Conformal Prediction*](https://arxiv.org/abs/2411.11824): the reference text once the introductory guide has done its job.
