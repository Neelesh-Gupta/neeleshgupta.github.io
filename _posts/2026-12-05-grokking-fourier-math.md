---
layout: post
title: "Why Neural Networks Only Seem to Snap From Memorization to Understanding: The Fourier Math of Grokking"
date: 2026-12-05 15:30:00+0530
description: How a small Transformer learns modular addition with a set of Fourier clocks, why weight decay makes training switch from memorization to that circuit, and why validation accuracy reveals the change only at the very end.
tags: grokking interpretability fourier weight-decay training-dynamics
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
  /* tables fit the column and wrap their text */
  .post-content table { width: 100%; table-layout: fixed; }
  .post-content th, .post-content td { overflow-wrap: anywhere; word-break: normal; }
  @media (max-width: 575px) {
    .post-content mjx-container[display] { font-size: 90% !important; }
    .post-content table { font-size: 82%; }
    .post-content table td, .post-content table th { padding: .4rem .3rem; }
  }
</style>

Few training curves in deep learning are as puzzling as the one behind grokking. A small Transformer learns to add numbers modulo 113, fits every one of its training examples within the first fifteen hundred steps, and then appears to stall. Its accuracy on unseen pairs stays at the level of random guessing for thousands of further steps. Then, with no new data and no change to the training recipe, that accuracy climbs to almost 100% in a comparatively short burst. It is tempting to read the burst as a sudden moment of insight.

The published analyses of this experiment tell a quieter story. Throughout the long flat stretch, the network is assembling a compact algorithm that places numbers on circles and adds them with the angle-addition identities of trigonometry, while weight decay slowly dismantles the lookup table it built first. The jump in accuracy marks the point at which that gradual reorganization finally becomes visible to a thresholded metric.

This article follows that account from the inside out. It describes the circuit the network learns, proves that the circuit produces exactly the right answer, explains why training eventually prefers it to memorization, and then turns to measurement: why accuracy hides the transition, and which signals reveal it thousands of steps earlier. The treatment is theoretical. Every training curve and number is taken from the papers cited along the way, and the only background assumed is university-level machine learning: embeddings, a Transformer block, softmax cross-entropy and the AdamW optimizer.

## Generalization that arrives thousands of steps late

The phenomenon was first reported by [Power et al.](https://arxiv.org/abs/2201.02177) in 2022. They trained small Transformers on tables of modular arithmetic, such as $$a \div b \bmod 97$$ with half of all pairs used for training. Training accuracy was close to perfect before $$10^3$$ optimization steps. Validation accuracy showed almost no sign of generalization until about $$10^5$$ steps and reached the same level only near $$10^6$$, roughly a thousand times more steps than fitting the training set had taken. Nothing changed in between: there was no new data, no schedule change, and training accuracy had been near 100% throughout. The authors called the delayed jump *grokking*.

[Nanda et al. (2023)](https://arxiv.org/abs/2301.05217) reproduced the effect in a cleaner setting, which this article follows throughout. The task is $$(a + b) \bmod 113$$, the model is trained on 30% of all pairs, and training is full-batch, so one step equals one epoch. The network has memorized its training set by about step 1,400. Validation accuracy remains near chance ($$1/113 \approx 0.9\%$$) long after that point, and "after around 10,000 epochs, the network generalizes and test accuracy increases to near 100%."

Conventional wisdom reads perfect training accuracy combined with chance-level validation accuracy as overfitting, and treats overfitting as the end of useful training. That raises an obvious question: what is the optimizer doing for some eight thousand steps when the training loss has almost nothing left to give?

The answer begins with a concrete result. A network can perform modular addition *exactly* by placing numbers on circles and applying the angle-addition identities from high-school trigonometry, and once that circuit is understood, the rest of the behavior follows from it:

- What is learned: a "clock" that turns addition into rotation.
- Why the answer is exact: waves at a few frequencies reinforce one another only at the correct answer.
- Why training prefers it: the clock needs far less weight norm than a lookup table, and weight decay steadily penalizes norm.
- Why the change looks sudden: the clock grows smoothly, but accuracy is a thresholded metric that registers it only at the end.

![Schematic four-panel dashboard after Nanda et al. (2023): train accuracy saturates by step 1.4k while validation accuracy stays flat until about 9.4k; meanwhile the weight norm falls, restricted loss falls and excluded loss rises during circuit formation, before validation accuracy jumps in cleanup]({{ '/assets/blog/grokking-fourier-math/grokking-dashboard.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*How to read this animation: all four panels share the same horizontal axis, the training step. Panel (a) shows the puzzle itself: training accuracy reaches 100% early, while validation accuracy stays flat until roughly step 9,400. Panels (b) to (d) show what changes underneath during that flat stretch: the overall size of the weights shrinks, the loss of the clock-only part of the network falls, and the loss with the clock removed rises. The curves are sketched to match the shapes reported by Nanda et al. (2023); they are not measured data.*

## Modular addition as a laboratory

Training dynamics are usually hard to study for two reasons: the full space of inputs a model might see cannot be enumerated, and the algorithm it ought to learn is unknown. Modular addition removes both obstacles.

The input space is finite. There are $$113^2 = 12{,}769$$ ordered pairs $$(a, b)$$, and every one of them can be listed and scored. A random 30% (3,830 pairs) forms the training set, and the remaining 8,939 form the validation set, pairs the model never sees during training. A lookup table built from the 3,830 training pairs carries no information about the other 8,939, so memorization and generalization separate cleanly: only a representation of the rule itself can transfer. Because the correct algorithm is known in advance, the trained network's internals can be checked directly against it.

The model studied by Nanda et al. is deliberately small. Its input consists of three tokens, $$a$$, $$b$$ and "=" (an equals-sign token that marks the end of the question, so every input reads like the prompt "17 28 =" and the answer is predicted right after it). The model produces logits over the 113 possible answers at the "=" position. It has a single Transformer layer: an embedding of width 128, four attention heads, an MLP with 512 ReLU neurons, no LayerNorm, and an unembedding back to the 113 answers. Training uses full-batch AdamW with learning rate $$10^{-3}$$ and weight decay $$\lambda = 1$$. That unusually large weight decay turns out to be central to the story.

## Numbers as points on a clock

### A clock with 113 hours

"$$x \bmod 113$$" means the remainder left when $$x$$ is divided by 113. Addition modulo 113 therefore works in two steps: add the two numbers as usual, then keep only the remainder after dividing by 113. Three examples cover every case:

- $$17 + 28 = 45$$. The sum is below 113, so nothing is removed and the answer is 45.
- $$100 + 20 = 120 = 113 + 7$$. One full 113 is removed and the answer is 7.
- $$112 + 112 = 224 = 113 + 111$$. This is the largest possible sum, and the answer is 111.

A remainder after dividing by 113 can never be 113 or more, since another 113 could then be taken out. The only possible results are therefore $$0, 1, \dots, 112$$: exactly 113 values, with 112 as the largest. The inputs $$a$$ and $$b$$ are drawn from the same 113 values, and the model picks its answer from among them, so every question has exactly 113 candidate answers.

The number 113 itself is the modulus chosen by Nanda et al. Its one property that matters for this article is that it is prime (divisible only by 1 and itself). That fact is used twice below: it guarantees that every clock uses all of its positions, and it guarantees that even a single clock points to exactly the right answer. Any other prime would behave the same way.

A familiar wall clock already performs this arithmetic, modulo 12 instead of 113. Writing the top of the dial as 0, a clock shows the hours $$0, 1, \dots, 11$$, and 5 hours after 9 o'clock it reads 2, because $$9 + 5 = 14 = 12 + 2$$. A clock with 113 hours, labelled 0 to 112, does the same for this task. Starting with the hand at hour $$a$$ and moving it forward $$b$$ hours, the hand lands on $$(a + b) \bmod 113$$. Passing hour 112 brings it back to 0 with no special rule, because travelling around a circle performs the wrap-around automatically; a clock never needs an "if the sum is larger than 112, subtract 113" step.

The network ends up using precisely this idea. When each number is represented as a position on a circle, addition becomes rotation.

### From one clock to many

Place the number $$x$$ at angle $$\omega_1 x$$ on the unit circle, where $$\omega_1 = 2\pi / 113$$. Its coordinates are $$(\cos \omega_1 x, \sin \omega_1 x)$$. Number 0 sits at angle 0, number 1 one notch further round, and so on. Adding $$b$$ rotates every point by the angle $$\omega_1 b$$, and since $$\omega_1 \cdot 113 = 2\pi$$ is a full turn, 113 lands back on 0.

Nothing requires the hand to advance by one notch per number. Define frequency $$k$$ by the angle

$$
\omega_k = \frac{2\pi k}{p}, \qquad p = 113,
$$

and place $$x$$ at angle $$\omega_k x$$. The hand now jumps $$k$$ notches for each unit increase in $$x$$. With $$k = 14$$, the numbers $$0, 1, 2, \dots, 8$$ land on notches $$0, 14, 28, \dots, 112$$, and 9 lands on notch 13 (since $$126 - 113 = 13$$). The arrangement looks scrambled, yet two properties survive.

1. Every frequency uses all 113 notches. Because 113 is prime, multiplication by $$k$$ (for $$1 \le k \le 112$$) permutes the numbers modulo 113, so no two numbers ever share a notch.
2. Addition is still rotation. $$\omega_k (a + b) = \omega_k a + \omega_k b$$, so adding $$b$$ rotates every point on clock $$k$$ by $$\omega_k b$$.

The network therefore has 56 distinct clocks available, each a valid way of turning addition into rotation. The reason the count is 56 appears below.

![The 113 numbers on a clock: at k = 1 consecutive numbers sit on adjacent notches; morphing to k = 14 scrambles the order but every number keeps its own notch; adding b = 28 rotates every point rigidly, carrying 17 onto the notch of 45]({{ '/assets/blog/grokking-fourier-math/clock-embedding.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each dot is one of the numbers 0 to 112 placed on a circle. With k = 1, neighboring numbers sit side by side; switching to k = 14 shuffles their order, but every number still has its own spot. Adding 28 then turns the whole circle by one fixed angle, which carries the dot for 17 onto the spot previously occupied by 45, because 17 + 28 = 45.*

### The Fourier basis on 113 points

A function $$f$$ that assigns a number to each of $$x = 0, 1, \dots, 112$$ is simply a list of 113 numbers, and therefore a vector in $$\mathbb{R}^{113}$$. Each column of the embedding matrix (one of its 128 coordinates, read as a function of which token came in) is a vector of exactly this kind.

The *Fourier basis* on $$\mathbb{Z}_{113}$$ is the following set of 113 vectors:

$$
\mathbf{1}, \quad \cos(\omega_k x), \quad \sin(\omega_k x), \quad k = 1, \dots, 56.
$$

Here $$\mathbf{1}$$ is the constant vector, and each $$\cos(\omega_k x)$$ is the vector whose $$x$$-th entry is $$\cos(2\pi k x / 113)$$. This gives $$1 + 2 \times 56 = 113$$ vectors, matching the dimension of the space. The list stops at 56 because frequency $$113 - k$$ is frequency $$k$$ running backwards ($$\cos(\omega_{p-k} x) = \cos(\omega_k x)$$ and $$\sin(\omega_{p-k} x) = -\sin(\omega_k x)$$), so it contributes no new direction.

These vectors are mutually orthogonal. For $$j, k \in \{1, \dots, 56\}$$:

$$
\begin{aligned}
\sum_{x=0}^{p-1} \cos(\omega_j x)\cos(\omega_k x) &= \frac{p}{2}\,\delta_{jk}, \\
\sum_{x=0}^{p-1} \sin(\omega_j x)\sin(\omega_k x) &= \frac{p}{2}\,\delta_{jk}, \\
\sum_{x=0}^{p-1} \cos(\omega_j x)\sin(\omega_k x) &= 0,
\end{aligned}
$$

where $$\delta_{jk}$$ is 1 if $$j = k$$ and 0 otherwise. All three identities rest on a single fact: summing $$\cos(\omega_m x)$$ or $$\sin(\omega_m x)$$ over all 113 values of $$x$$ gives zero unless $$m$$ is a multiple of 113. (The product-to-sum formulas turn each product above into sums of this kind with $$m = j \pm k$$, and the fact itself is proved in the section on interference below.) Geometrically, the points $$\omega_m x$$ for $$x = 0, \dots, 112$$ are spread evenly around the circle, so their coordinates cancel.

Since 113 orthogonal vectors in a 113-dimensional space form a basis, the **discrete Fourier transform (DFT)** amounts to expressing a vector in this basis. After normalization it is an orthogonal change of coordinates. The coefficient on $$\cos(\omega_k x)$$ is $$\frac{2}{p}\sum_x f(x)\cos(\omega_k x)$$, and the same formula with $$\sin$$ gives the other half. The 113 numbers are unchanged; they are simply viewed in coordinates where "how much of this vector lives on clock $$k$$" is a single readable quantity.

Applying this to the embedding matrix $$W_E$$ (113 rows, one per number, and 128 columns) means taking the DFT of every column and summing the squared coefficients at each frequency $$k$$. A randomly initialized embedding spreads its energy across all 56 frequencies. Nanda et al. found that the trained $$W_E$$ "only has significant nonnegligible norm at 6 frequencies," five of which carry the algorithm: the **key frequencies** $$K = \{14, 35, 41, 42, 52\}$$. For each key frequency, the embedding therefore stores where every number sits on that clock, namely the pair $$(\cos \omega_k a, \sin \omega_k a)$$, within some two-dimensional plane of the 128-dimensional space.

![Two 113-notch clocks: on clock k = 1 the numbers 0-3 sit on neighbouring notches; on clock k = 14 the numbers 0, 1, 2 sit 14 notches apart and 9 lands on notch 13, yet every number keeps its own notch because 113 is prime; a side panel shows the DFT turning one embedding coordinate into a spectrum with a few tall bars]({{ '/assets/blog/grokking-fourier-math/clock-primer.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The two clocks show the same 113 numbers arranged at two different speeds; because 113 is prime, no two numbers ever land on the same notch. The panel on the right shows what the Fourier transform does to one column of the embedding: it turns 113 raw numbers into a bar chart of how much of that column lives on each clock. In the trained network a handful of bars at the key frequencies dominate. The bar heights here are illustrative.*

## How the network adds: the Clock circuit

With five clocks stored in the embedding, a single input $$(a, b)$$ can be followed through the network. Nanda et al. reverse-engineered the algorithm as three steps, and [Zhong et al. (2023)](https://arxiv.org/abs/2306.17844) later gave it the name **Clock** algorithm.

**Step 1: embed.** For each key frequency $$k \in K$$, token $$a$$ becomes the point $$(\cos \omega_k a, \sin \omega_k a)$$ on clock $$k$$, and token $$b$$ becomes $$(\cos \omega_k b, \sin \omega_k b)$$.

**Step 2: rotate.** The network needs the point corresponding to $$a + b$$, and the angle-addition identities construct it from the two points already available:

$$
\begin{aligned}
\cos\big(\omega_k(a+b)\big) &= \cos(\omega_k a)\cos(\omega_k b) \\
&\quad - \sin(\omega_k a)\sin(\omega_k b)
\end{aligned}
$$

$$
\begin{aligned}
\sin\big(\omega_k(a+b)\big) &= \sin(\omega_k a)\cos(\omega_k b) \\
&\quad + \cos(\omega_k a)\sin(\omega_k b)
\end{aligned}
$$

In geometric terms this is multiplication of unit complex numbers, $$e^{i\omega_k a} \cdot e^{i\omega_k b} = e^{i\omega_k (a+b)}$$: multiplying two points on the unit circle adds their angles. The right-hand sides contain *products* of a feature of $$a$$ with a feature of $$b$$. A linear layer cannot compute a product. This step therefore requires the network's nonlinear components, and according to Nanda et al. it "is computed in the attention and MLP layers". The attention heads are approximately bilinear (their attention weights multiply the value-output vectors to create degree-2 terms), and the ReLU neurons of the MLP complete the sums. All of this takes place at the "=" position, where the answer is read out.

**Step 3: read out.** For each candidate answer $$c$$, the output weights compare the rotated point with the position of $$c$$ on the same clock. That comparison is the dot product of the unit vectors $$(\cos \omega_k(a+b), \sin \omega_k(a+b))$$ and $$(\cos \omega_k c, \sin \omega_k c)$$:

$$
\begin{aligned}
\text{logit}(c) &\approx \sum_{k \in K} \alpha_k \Big[\cos\big(\omega_k(a+b)\big)\cos(\omega_k c) \\
&\qquad\qquad + \sin\big(\omega_k(a+b)\big)\sin(\omega_k c)\Big] \\
&= \sum_{k \in K} \alpha_k \cos\big(\omega_k(a + b - c)\big).
\end{aligned}
$$

The bracketed term is the cosine of the angle between two clock hands, one pointing at $$a + b$$ and the other at $$c$$. The weight $$\alpha_k > 0$$ sets how strongly clock $$k$$ votes. The logit for answer $$c$$ therefore measures how closely $$c$$ lines up with $$a + b$$, summed over five clocks. According to the paper, this single formula "explains 95% of the variance in the original logits." The final step is carried out by the unembedding matrix multiplied by the MLP's output weights, which Nanda et al. treat as a single readout matrix.

This is the sense in which grokking has a provable answer to the question of what was learned. Rather than asking which of roughly a quarter of a million weights matter, the analysis reduces to asking which five clocks the network uses and how strongly each one votes.

![The Clock algorithm in three steps: embed tokens a and b on five clocks, rotate with the angle-addition identities computed by attention and the MLP at the '=' position, then read out logit(c) as a sum of cos(w_k(a+b-c)) whose argmax is (a+b) mod 113]({{ '/assets/blog/grokking-fourier-math/clock-circuit.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The diagram follows one input through the network from top to bottom. The two numbers are first placed on five clocks; attention and the MLP then combine them into the rotated position for a + b; finally, the output layer scores every candidate answer by how closely its own position lines up with that result. In this idealized circuit the highest score always belongs to (a + b) mod 113, as the next section proves.*

## Why the answer comes out exactly right

The logit formula depends on $$a$$, $$b$$ and $$c$$ only through $$m = a + b - c$$, and the correct answer is the $$c$$ with $$m \equiv 0 \pmod{113}$$. Whether the circuit produces the right answer is therefore a question about a single function:

$$
f(m) = \sum_{k \in K} \cos\!\left(\frac{2\pi k m}{p}\right).
$$

For now, assume every $$\alpha_k = 1$$; unequal positive weights do not change the argument.

### When every frequency votes

Begin with the case in which all frequencies contribute. The claim is:

$$
\begin{aligned}
S(m) &= \sum_{k=1}^{p-1} \cos\!\left(\frac{2\pi k m}{p}\right) \\
&= \begin{cases}
p - 1 & \text{if } m \equiv 0 \pmod p,\\
-1 & \text{otherwise.}
\end{cases}
\end{aligned}
$$

*Proof.* Let $$\zeta = e^{2\pi i m / p}$$, so the $$k$$-th term is the real part of $$\zeta^k$$. If $$m \equiv 0$$, every $$\zeta^k = 1$$ and the sum is $$p - 1$$. Otherwise $$\zeta \ne 1$$ but $$\zeta^p = 1$$, and the geometric series gives

$$
\begin{aligned}
\sum_{k=0}^{p-1} \zeta^k &= \frac{\zeta^p - 1}{\zeta - 1} = 0 \\
\Longrightarrow\quad \sum_{k=1}^{p-1} \zeta^k &= -1 ,
\end{aligned}
$$

whose real part is $$S(m) = -1$$. This completes the proof.

Geometrically, the points $$\zeta^0, \zeta^1, \dots, \zeta^{p-1}$$ are the corners of a regular 113-gon, which is balanced about its center, so they sum to zero. (This is the same cancellation that produced orthogonality in the Fourier basis.) Pairing frequency $$k$$ with $$113 - k$$, the 56 distinct frequencies give exactly 56 at the right answer and exactly $$-\tfrac12$$ at each of the 112 wrong ones: a perfect spike.

### Five frequencies suffice when the modulus is prime

The trained network uses 5 clocks rather than 56. With a sparse set $$K$$:

- At the right answer, every term equals $$\cos(0) = 1$$, so $$f(0) = \vert K\vert $$.
- At any wrong answer, $$m \not\equiv 0$$. Since $$p$$ is prime and $$0 < k < p$$, the product $$k m$$ is not a multiple of $$p$$ either, so the angle $$2\pi k m / p$$ is not a whole number of turns. Hence $$\cos(2\pi k m / p) < 1$$ strictly, for every $$k \in K$$.

It follows that $$f(m) < \vert K\vert  = f(0)$$ for every wrong answer: **the argmax is exactly $$c = (a + b) \bmod p$$ for any non-empty $$K$$, even a single frequency.** Primality is essential here. With $$p = 12$$ and $$k = 6$$, $$\cos(2\pi \cdot 6 m / 12) = \cos(\pi m)$$ also equals 1 at $$m = 2$$, so that clock cannot distinguish $$c$$ from $$c - 2$$.

### Exact, but with a thin margin

For the inputs $$a = 17$$, $$b = 28$$, the right answer is $$c = 45$$. Using only $$k = 14$$, the closest competitors are the numbers whose hands sit one notch away from that of 45 on clock 14. Because $$14 \times 8 = 112 \equiv -1 \pmod{113}$$, they are $$m = \pm 8$$, that is, $$c = 37$$ and $$c = 53$$. Their logit is $$\cos(2\pi/113) \approx 0.99845$$, against 1 for the right answer: a margin of about 0.0015. The circuit is exact, yet any noise in a real network's logits would easily overturn a margin that small. The nearest competitor is also 8 away from the answer rather than 1, because each clock defines "nearby" in its own way.

Additional clocks resolve the problem because each clock's near-misses fall on different values of $$c$$, while only $$c = 45$$ receives a full vote from all of them. Because cosine is symmetric, wrong answers always tie in mirror-image pairs, one as far above 45 as the other is below it. With equal weights, adding the frequencies one at a time gives:

| clocks used | logit at $$c = 45$$ | best wrong answers (tied) | their logit | margin |
|---|---|---|---|---|
| {14} | 1 | 37 and 53 | 0.998 | 0.0015 |
| {14, 35} | 2 | 29 and 61 | 1.955 | 0.045 |
| {14, 35, 41} | 3 | 100 and 103 | 2.329 | 0.671 |
| {14, 35, 41, 42} | 4 | 29 and 61 | 3.241 | 0.759 |
| {14, 35, 41, 42, 52} | 5 | 29 and 61 | 2.590 | 2.410 |

The margin grows from 0.0015 to 2.41, roughly half the height of the peak. This is **constructive interference** at the right answer and **destructive interference** everywhere else, the same effect that allows a sum of waves to form a sharp pulse. The trained network also learns unequal $$\alpha_k$$ and scales up its logits, so that the softmax converts this margin into near-certain confidence.

![The waves cos(w_k (45 - c)) for k = 14, 35, 41, 42 and 52 added one at a time: with k = 14 alone many peaks are nearly tied, and as clocks are added only c = 45 keeps growing, reaching 5 against a best wrong answer of 2.59]({{ '/assets/blog/grokking-fourier-math/wave-interference.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Each thin line is one clock's vote for every possible answer c from 0 to 112, and the thick yellow line is their running total. A single clock produces many near-ties. As more clocks are added, their votes agree only at c = 45, so the peak there keeps growing while every other peak stays low. The counter shows the margin listed in the table above.*

The circuit is therefore exact, and with five clocks its margin is comfortable. That leaves the central question: if this solution exists and also fits the training set, why does training spend its first 1,400 steps building something else, and the following 8,000 slowly switching over?

## Why training eventually prefers the clock

There are at least two ways for the network to drive training loss to zero. It can build a lookup table that stores, for each of the 3,830 training pairs, enough to push that pair's answer above the others. Alternatively, it can build the clock: five frequencies together with the circuitry that rotates and reads them out. On the training set the two are indistinguishable. They differ in how much weight norm each requires and in how readily gradient descent finds them.

### A lookup table cannot share

A lookup table has nothing to share between its entries. Knowing the answer for $$(3, 7)$$ says nothing about $$(3, 8)$$, so every pair needs some capacity of its own, and the total weight norm grows with the number of pairs stored. The clock behaves in the opposite way. Its size is fixed by the five frequencies and the circuit that combines them, and *every* one of the 12,769 pairs reuses the same machinery. Doubling the number of training pairs leaves the cost of the clock unchanged.

At equal training loss, the clock is therefore the lower-norm solution. This argument is a heuristic. [Varma et al. (2023)](https://arxiv.org/abs/2309.02390) make it precise through the notion of *circuit efficiency*, the logit a circuit produces per unit of parameter norm. In their account the generalizing circuit is the more efficient one, and the memorizing circuit becomes less efficient as the training set grows, which predicts a critical dataset size below which memorization remains the cheaper option.

Why, then, does memorization come first? A common explanation is that it is easier to *find*. Each training pair's gradient directly raises that pair's own answer, so a table assembles itself one entry at a time from the first step, whereas the clock helps no pair until the embedding, attention, MLP and unembedding all agree on the same frequencies. Training reaches the quick solution first and pays for it later.

### Decoupled weight decay

AdamW applies weight decay as a step separate from the gradient update ([Loshchilov & Hutter, 2017](https://arxiv.org/abs/1711.05101)):

$$
\begin{aligned}
\theta \;\leftarrow\; \theta &- \eta\,\underbrace{\widehat{m}_t / (\sqrt{\widehat{v}_t} + \epsilon)}_{\text{Adam step}} \\
&- \eta\lambda\,\theta .
\end{aligned}
$$

Here $$\theta$$ is any weight, $$\eta = 10^{-3}$$ the learning rate, $$\lambda = 1$$ the weight decay, and $$\widehat m_t, \widehat v_t$$ Adam's running gradient moments. The final term multiplies every weight by $$(1 - \eta\lambda) = 0.999$$ at every step. Without any opposing gradient, 1,000 steps would shrink every weight to $$0.999^{1000} \approx 0.37$$ of its original size.

Once training loss is near zero, the gradient pushes back only as hard as necessary to keep the training answers correct, and any weight that is not needed for that purpose decays away. The combined dynamics therefore drift toward the lowest-norm way of fitting the training set, which by the argument above is the clock. The drift is slow. The clock has to grow while the table shrinks, and training loss must stay near zero throughout.

[Liu, Michaud & Tegmark (2022)](https://arxiv.org/abs/2210.01117) offer a back-of-the-envelope estimate of how slow. If the weights start at norm $$w_0$$ and generalization requires them to sit in a band around a smaller norm $$w_c$$, shrinking at rate $$\gamma$$ takes approximately

$$
t \approx \frac{\ln(w_0 / w_c)}{\gamma}.
$$

With AdamW the per-step rate is $$\gamma = \eta\lambda = 10^{-3}$$, so each factor of $$e$$ of shrinkage costs about 1,000 steps. A switch lasting several thousand steps is consistent with a norm that must fall by a few factors of $$e$$. It is an order-of-magnitude estimate, not a precise prediction.

### Three phases of training

Nanda et al. divide training into three phases, and each boundary coincides with an inflection point in the norm of the weights.

- Memorization (steps 0 to 1.4k). Training loss falls to near zero while test loss stays high, and no clock is yet visible.
- Circuit formation (1.4k to 9.4k). Training and test loss both remain flat, so from the outside nothing appears to happen. Internally, the clock is being built and the table taken apart: restricted loss (defined in the next section) starts to fall, excluded loss rises, and the sum of squared weights declines smoothly under weight decay.
- Cleanup (9.4k to 14k). The remaining memorization weights are pruned. The sum of squared weights drops sharply, the Fourier spectra of the embedding and of the readout weights become sparse, and test loss "suddenly drops." In the paper's words, the sudden transition to perfect test accuracy "occurs during cleanup, after the generalizing mechanism is learned."

![Grokking's three phases (not to scale): memorization from step 0 to 1.4k while a lookup table grows, circuit formation from 1.4k to 9.4k while the clock grows and the schematic weight norm falls slowly, and cleanup from 9.4k to 14k when the table is pruned, the norm drops sharply and validation accuracy jumps]({{ '/assets/blog/grokking-fourier-math/three-phases.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Training divides into three stretches. First, the network memorizes the training pairs. Next, while every visible loss curve stays flat, it builds the clock and weight decay begins to shrink the weights. Finally, the leftover memorization is pruned, the weights shrink sharply, and validation accuracy jumps. The curve sketches the trend reported by Nanda et al. (2023) and is not drawn to scale.*

### What happens without weight decay

If weight decay drives the switch, removing it should stall the switch, and the published experiments show exactly that. Nanda et al. report that their "networks do not grok on the modular arithmetic task without weight decay or some other form of regularization," and that "smaller amounts of weight decay causes the network to take significantly longer to grok." Power et al. found that weight decay had the largest effect on data efficiency among the interventions they tested; compared with most of the alternatives, it more than halved the training data needed to generalize.

One caveat applies, and it returns in the final section. These results show that weight decay *drives* grokking in this setting; they do not establish that nothing else could.

## Progress that accuracy does not show

During circuit formation, training and test loss stay flat for roughly 8,000 steps, so neither can reveal the clock as it forms. A different instrument is needed. Nanda et al. built measures that target the mechanism directly, using the Fourier picture developed above.

### Restricted and excluded loss

Fix an answer $$c$$ and treat its logit as a function of the input pair, $$L_c(a, b)$$: a vector with 12,769 entries, one per pair. The Fourier basis extends naturally to two variables, so this vector can be decomposed into waves in $$a$$ and $$b$$ and split into three parts:

$$
\begin{aligned}
L_c(a,b) \;=\; &\underbrace{\bar L_c}_{\text{constant}} \\
&+ \underbrace{L_c^{\text{key}}(a,b)}_{\text{waves } \cos\omega_k(a+b),\ \sin\omega_k(a+b),\ k \in K} \\
&+ \underbrace{L_c^{\text{rest}}(a,b)}_{\text{everything else}} .
\end{aligned}
$$

The middle term is precisely the clock's contribution from the circuit described earlier: for fixed $$c$$, $$\cos(\omega_k(a+b-c))$$ is a combination of $$\cos \omega_k(a+b)$$ and $$\sin \omega_k(a+b)$$. Two losses follow.

- **Restricted loss** is the cross-entropy of $$\bar L_c + L_c^{\text{key}}$$, that is, the logits with everything except the clock removed. It is low only if the clock *by itself* answers correctly. (The paper describes keeping the constant and the corresponding 2D Fourier terms for the five key frequencies; the reference implementation keeps the $$a+b$$ waves and evaluates this loss over all pairs.)
- **Excluded loss** is the cross-entropy of $$L_c - L_c^{\text{key}}$$ on the *training* pairs, that is, the logits with the clock removed. It rises once the network's training performance depends on the clock rather than on the table.

Both measures are projections. The clock directions span a small subspace of logit space, two directions per key frequency for each answer. Restricted loss examines only the projection onto that subspace (together with the constant), and excluded loss only the projection onto its orthogonal complement.

![The logits split by a 2D DFT into a constant, the key-frequency waves (the clock) and everything else (memorization and noise); restricted loss keeps the constant plus the clock, excluded loss keeps the constant plus everything else on training pairs; an inset shows this as projection onto a key subspace]({{ '/assets/blog/grokking-fourier-math/restricted-excluded.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*The network's output scores are split into three parts: a constant, the part produced by the clock, and everything else, which is mostly memorization. Restricted loss keeps only the clock and asks whether it can solve the task on its own. Excluded loss removes the clock and asks whether the network can still fit its training data without it. The small sketch shows the same idea as projecting an arrow onto a flat plane.*

The shapes of these curves are frequently misremembered, so it is worth stating precisely what Nanda et al. report. Restricted loss "begins declining before test loss declines": it starts falling during circuit formation and has an inflection point when grokking begins. Excluded loss does not spike at cleanup. It *rises* throughout circuit formation, as the table that could compensate for the removed clock is dismantled, and then plateaus during cleanup. Over the same period the weight norm falls smoothly. Each of these measures registers progress toward generalization thousands of steps before test accuracy moves.

### Why accuracy misses it

Accuracy is an argmax. A pair scores 1 if the correct logit exceeds all 112 others and 0 otherwise, and that threshold is what turns smooth change into a cliff.

Consider a validation pair during circuit formation. Its logits consist of the clock's signal $$s$$ on the correct answer plus whatever the memorization weights produce, and on a pair the table never stored, that second component behaves roughly like noise $$\varepsilon_c$$ spread across all 113 answers. The pair is answered correctly when

$$
s + \varepsilon_{c^\star} \;>\; \max_{c \ne c^\star} \varepsilon_c .
$$

With 112 competitors, the largest noise term sits well above a typical one: for 112 independent Gaussian noise terms of scale $$\sigma$$, the largest is typically about $$2.5\sigma$$. Validation accuracy therefore stays near chance while $$s$$ is small compared with $$2.5\sigma$$, and then climbs over a short stretch. At the same time, cleanup is shrinking $$\sigma$$. A growing signal and a shrinking noise floor, each changing smoothly, cross a threshold together and appear as a single sharp jump.

[Schaeffer, Miranda & Koyejo (2023)](https://arxiv.org/abs/2304.15004) made the same point about "emergent abilities" in large language models: "nonlinear or discontinuous metrics produce apparent emergent abilities, whereas linear or continuous metrics produce smooth, continuous, predictable changes in model performance." Grokking is a harder case still. Even the continuous metric, validation loss, stays flat through circuit formation, because memorization noise dominates the logits of unseen pairs, so replacing accuracy with loss helps relatively little. What is needed is an instrument that isolates the mechanism, such as restricted loss, or an inexpensive proxy for it, such as the weight norm or the sparsity of the spectrum.

### A trap for early stopping

A standard early-stopping rule monitors validation loss and halts training when it has not improved for a fixed patience window. Applied to the curves reported by Nanda et al., the rule behaves badly. Validation loss stays high through memorization and flat through circuit formation, from roughly step 1,400 to step 9,400, so any patience shorter than about 8,000 steps ends the run before cleanup begins. The result is a model that has memorized its training set, while the run that was a few thousand steps from generalizing is discarded, and the validation curve gives no indication that training stopped too early.

## Signals worth monitoring in practice

Real tasks do not come with a known algorithm, so restricted loss cannot be computed for an arbitrary model. The mechanism nonetheless suggests three inexpensive signals that are worth logging alongside accuracy.

1. Total weight norm. It is essentially free to compute. A norm that keeps falling while training loss is flat indicates that the optimizer is still reorganizing the solution. In the grokking experiments it begins to fall as soon as circuit formation starts, thousands of steps before test accuracy moves.
2. Sparsity of the representations. In modular addition the Fourier spectrum of the embedding collapses from noise onto a few frequencies, and its Gini coefficient rises sharply at cleanup. For a real task the appropriate basis is unknown. Spectral or compressibility measures of weights and activations are the natural analogue, although they remain a plausible proxy rather than an established one.
3. A continuous held-out metric, interpreted with care. Held-out loss, or the margin of the correct logit, should be logged alongside accuracy. As the previous section showed, such a metric is necessary but not sufficient, since memorization noise can hide progress even in the loss.

One practical rule follows: **when weight decay is active and training loss has plateaued near zero, a flat validation curve is not by itself a reason to stop.** A fixed training budget, or a patience window sized to the possible length of such plateaus, is the safer choice.

The same questions are now being studied at scale. [Li, Fan & Zhou (2025)](https://arxiv.org/abs/2506.21551) report grokking-like memorization-to-generalization transitions during one-epoch pretraining of mixture-of-experts LLMs, and propose metrics that track generalization without a test set. Grokking-like long plateaus followed by abrupt gains have also been reported when LLMs are trained with reinforcement learning ([Sun et al., 2025](https://arxiv.org/abs/2509.21016); [Huang et al., 2026](https://arxiv.org/abs/2602.14872) give a theoretical account for RL with verifiable rewards). Whether these runs share a mechanism with the clock-versus-table story remains an open question that the modular-addition setting cannot settle on its own.

## Beyond modular addition

### Omnigrok: grokking on ordinary datasets

[Liu, Michaud & Tegmark (2022)](https://arxiv.org/abs/2210.01117) recast grokking in terms of weight norm. Plotted against weight norm, training loss traces an "L", low for any norm above some threshold, while test loss traces a "U", lowest within a *Goldilocks zone*, a shell of intermediate norm. When training starts far outside that shell, for example with an initialization scaled up by a factor $$\alpha > 1$$, the network fits the training set at large norm but generalizes only once its norm comes down into the zone. With weight decay providing the pull, that takes the $$\ln(w_0/w_c)/\gamma$$ steps estimated earlier. Using large initializations and small training sets, the authors induce grokking on MNIST, on IMDb sentiment classification (with an LSTM) and on QM9 molecules (with a graph network). In their account, grokking is especially dramatic on algorithmic tasks because those tasks depend so heavily on representation learning.

### Clock and Pizza: more than one circuit

[Zhong et al. (2023)](https://arxiv.org/abs/2306.17844) found that modular addition admits more than one Fourier-based solution. Their *Pizza* algorithm also places numbers on circles but skips the multiplication in the rotation step, producing logits proportional to $$\vert \cos(\omega_k(a-b)/2)\vert  \cdot \cos(\omega_k(a+b-c))$$, which requires only an absolute value. Which algorithm a network learns depends on its architecture. The authors interpolate between learned and constant attention using an "attention rate": the Clock algorithm dominates above a phase-change rate and Pizza below it, and deeper networks more often learn non-circular variants. The statement that "the network learns a clock" therefore holds for the architecture studied by Nanda et al. What carries over between the two algorithms is the shared ingredient: circles, and waves that interfere constructively at the right answer.

### Grokking without weight decay

[Prieto et al. (2025)](https://arxiv.org/abs/2501.04697) ask why networks trained without regularization often *fail* to grok, and identify a numerical cause. After overfitting, the cheapest way to lower the loss further is to scale all the logits up, a process they call *naive loss minimization*. The weights grow along their own direction until floating-point arithmetic absorbs the smaller terms of the softmax, at which point loss and gradient round to zero and learning stops: *Softmax Collapse*. They propose two remedies. *StableMax* replaces the softmax, using $$s(x) = x + 1$$ for $$x \ge 0$$ and $$1/(1 - x)$$ for $$x < 0$$ in place of $$e^x$$, while $$\perp$$Grad removes the component of the gradient parallel to the weights. StableMax lets models grok with no regularization at all, and the modified gradient speeds up generalization by preventing naive loss minimization altogether. This refines the weight-norm account above: the norm still matters, and weight decay is one of several ways to keep it from growing without bound.

## Further reading

**Core**

- [Power et al., 2022, "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets"](https://arxiv.org/abs/2201.02177): the paper that named the phenomenon, with the original curves and the weight-decay results.
- [Nanda et al., 2023, "Progress measures for grokking via mechanistic interpretability"](https://arxiv.org/abs/2301.05217) (ICLR 2023): the clock algorithm, the key frequencies, the three phases, and restricted and excluded loss. The main source for this article.
- [Schaeffer, Miranda & Koyejo, 2023, "Are Emergent Abilities of Large Language Models a Mirage?"](https://arxiv.org/abs/2304.15004) (NeurIPS 2023): how thresholded metrics can create the appearance of sudden jumps.
- [Liu, Michaud & Tegmark, 2022, "Omnigrok: Grokking Beyond Algorithmic Data"](https://arxiv.org/abs/2210.01117) (ICLR 2023): the LU mechanism and grokking on MNIST, IMDb and QM9.
- [Zhong, Liu, Tegmark & Andreas, 2023, "The Clock and the Pizza"](https://arxiv.org/abs/2306.17844) (NeurIPS 2023): two different algorithms for the same task, and what decides between them.
- [Prieto, Barsbey, Mediano & Birdal, 2025, "Grokking at the Edge of Numerical Stability"](https://arxiv.org/abs/2501.04697) (ICLR 2025): Softmax Collapse, StableMax and grokking without regularization.

**Background and recent work**

- [Varma et al., 2023, "Explaining grokking through circuit efficiency"](https://arxiv.org/abs/2309.02390): the formal version of the weight-norm argument, including ungrokking and semi-grokking.
- [Kumar, Bordelon, Gershman & Pehlevan, 2023, "Grokking as the Transition from Lazy to Rich Training Dynamics"](https://arxiv.org/abs/2310.06110): grokking as a switch from kernel-like to feature-learning dynamics.
- [Gromov, 2023, "Grokking modular arithmetic"](https://arxiv.org/abs/2301.02679): an analytic solution for a two-layer MLP on the same task.
- [Liu et al., 2022, "Towards Understanding Grokking: An Effective Theory of Representation Learning"](https://arxiv.org/abs/2205.10343) (NeurIPS 2022): the representation-learning view that preceded Omnigrok.
- [Loshchilov & Hutter, 2017, "Decoupled Weight Decay Regularization"](https://arxiv.org/abs/1711.05101) (ICLR 2019): AdamW, whose decoupled decay term drives the weight-norm argument.
- [Li, Fan & Zhou, 2025, "Grokking in LLM Pretraining? Monitor Memorization-to-Generalization without Test"](https://arxiv.org/abs/2506.21551) (ICLR 2026): grokking-like transitions in LLM pretraining, and test-free monitoring.
- [Kumar & Sankaranarayanan, 2026, "Flat Loss, Evolving Features: Grokking in Modular Addition"](https://arxiv.org/abs/2610.22593): held-out accuracy rising while the training loss stays relatively flat, with proofs for one-hidden-layer networks.
- [Sager et al., 2026, "Grokking Can Be Steered: Selecting Desirable Solutions By Choice Of Learning Rule"](https://arxiv.org/abs/2611.19477): different learning rules recover the same Fourier algorithm, with different circuit sizes.
