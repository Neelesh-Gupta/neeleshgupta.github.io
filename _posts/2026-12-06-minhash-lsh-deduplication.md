---
layout: post
title: "Why Deleting Duplicates Makes LLMs Smarter: The Probability Math of MinHash LSH"
date: 2026-12-06 09:00:00+0530
description: Why skewed repetition hurts LLM training, how MinHash and LSH banding find near-duplicates in linear time, and a runnable NumPy implementation checked against the exact answer.
tags: deduplication minhash lsh llm data-curation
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
  @media (max-width: 359px) { .post-content mjx-container[display] { font-size: 78% !important; } }
</style>

Large language models learn from text collected across the web, and the web repeats itself constantly. The same cookie banner appears on millions of pages, news stories are syndicated across hundreds of sites, and scrapers republish entire articles under a new header. Before any of this text reaches a model, production pipelines search it for near-duplicates and remove most of them, and the share of a raw crawl that disappears at this step is often large.

This article explains why that deletion helps and how it is done efficiently. The standard tool is MinHash combined with locality-sensitive hashing (LSH). MinHash turns the similarity of two documents into the probability that a coin lands heads, and LSH banding combines many such coins into a tunable step function, $$P(s) = 1 - (1 - s^r)^b$$, which finds near-duplicate pairs in $$O(N)$$ time instead of comparing every pair. Each idea is developed in the same order: the intuition, the geometry, the probability derivation, and then working NumPy code on a synthetic corpus whose duplicate structure is known exactly. A small language-model experiment at the end shows what deduplication changes about what a model memorizes.

*Prerequisites: undergraduate machine learning, basic probability and calculus, and introductory hashing. The code was tested with Python 3.11.9, NumPy 2.3.3, SciPy 1.16.2, Matplotlib 3.10.8 and PyTorch 2.13.0, and runs on a CPU in about three minutes.*

## Less data, better models

Deep learning is usually described as data-hungry, yet large pretraining pipelines discard much of their web crawl as duplicates and end up with better models. [RefinedWeb](https://arxiv.org/abs/2306.01116) reports that filtering and deduplication *each* roughly halve the data that remains.

[Lee et al. (2022)](https://arxiv.org/abs/2107.06499) found a single 61-word sentence repeated 61,036 times in C4, a dataset that had already been cleaned. Deduplication made their training sets up to 19% smaller. The resulting models had no worse perplexity, reached the same accuracy in fewer training steps, and emitted memorized training text ten times less often.

The problem is also computational. Exact near-duplicate search compares every pair of documents, and at $$10^{10}$$ documents that amounts to $$5 \times 10^{19}$$ comparisons, roughly 1,600 years at a billion comparisons per second.

The article develops two claims. The first is that the harm comes from how unevenly the web repeats itself, rather than from repetition as such. The second is that MinHash with LSH banding is a probability step function that can be tuned to remove this skew in $$O(N)$$, and that its residual errors explain why the rest of the modern deduplication stack exists.

## Why skewed repetition hurts training

A document that appears $$c$$ times is sampled $$c$$ times as often, so it contributes $$c$$ votes to every gradient step. Formally, consider $$n$$ distinct documents, where document $$i$$ has loss $$\ell_i(\theta)$$ and appears $$c_i \ge 1$$ times. The empirical loss on the raw corpus is

$$
\begin{gathered} \mathcal{L}_{\text{raw}}(\theta) = \frac{1}{\sum_j c_j} \sum_{i=1}^{n} c_i\, \ell_i(\theta) \\ = \sum_{i=1}^{n} w_i\, \ell_i(\theta), \\ w_i = \frac{c_i}{\sum_j c_j}, \end{gathered}
$$

and minibatch SGD follows $$\sum_i w_i \nabla \ell_i$$ in expectation. Deduplication sets every $$c_i = 1$$, so $$w_i = 1/n$$.

Uniform repetition ($$c_i = k$$ for all $$i$$) also gives $$w_i = 1/n$$. The minimizer is unchanged, and the effect is equivalent to training for more epochs. [Muennighoff et al. (2023)](https://arxiv.org/abs/2305.16264) find that, for a fixed compute budget, up to about 4 epochs of repeated data change the loss negligibly. Skewed repetition behaves differently because it moves the minimizer. In the synthetic corpus built below, the most-copied template has $$c = 400$$ among 10,000 documents, which gives it 4% of the weight of every gradient for text that carries no new information after its first copy.

Skew has two costs. The first is wasted compute: [Hernandez et al. (2022)](https://arxiv.org/abs/2205.10487) show that repeating 0.1% of the data 100 times (about 10% of training tokens) degrades an 800M-parameter model to the performance of a 400M one. The second is concentrated memorization. In [Kandpal et al. (2022)](https://arxiv.org/abs/2202.06539), a sequence present 10 times is generated about 1,000× more often than one present once, and [Carlini et al. (2023)](https://arxiv.org/abs/2202.07646) report that memorization grows log-linearly with the number of duplicates.

Deduplication is therefore best understood as reweighting the training distribution toward uniform weight over unique content. A good deduplicator collapses the tail of copies while leaving unique content intact. The rest of the article builds one and measures both properties.

## What deduplication actually does

Deduplication takes a corpus of $$N$$ documents and returns a smaller corpus in which each piece of content appears once. The task comes in two forms, and they need very different tools.

**Exact deduplication** treats two documents as duplicates only if they are identical byte for byte. Each document is reduced to a fixed-length hash $$h(d)$$, and duplicates are documents whose hashes match:

$$
d_i \equiv d_j \iff h(d_i) = h(d_j).
$$

A single pass with a hash table finds every group in $$O(N)$$ time. The only risk is an accidental collision. For a $$b$$-bit hash, the birthday bound gives the expected number of colliding pairs as

$$
\mathbb{E}[\text{collisions}] = \binom{N}{2} \, 2^{-b} \approx \frac{N^2}{2^{\,b+1}},
$$

which is about 2.7 for 64-bit hashes at $$N = 10^{10}$$ and about $$10^{-19}$$ for 128-bit hashes. Web-scale pipelines therefore use long hashes for this step.

Exact hashing has a blind spot. Changing a single character, such as a timestamp or a session identifier in a page header, produces an unrelated hash, so the two pages look completely different. Much of the duplication on the web takes exactly this form: the same article with a different header, date or advertisement.

![Two web pages identical except for the minute in their timestamp: their 128-bit hashes differ completely, so exact deduplication keeps both, while their shingle sets overlap almost entirely (J = 0.95), so near-duplicate deduplication catches them]({{ '/assets/blog/minhash-lsh-deduplication/exact-vs-near.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the figure: the two pages differ only in the minute of their timestamp. An exact hash of each page changes completely, so exact deduplication treats them as unrelated and keeps both. Comparing the sets of phrases instead shows that they overlap almost entirely, which is what near-duplicate deduplication detects.*

**Near-duplicate deduplication** replaces equality with a similarity threshold. Given a similarity function $$\operatorname{sim}$$ and a cutoff $$s^\star$$, it builds a duplicate graph

$$
\begin{gathered} G = (V, E), \\ V = \{1, \dots, N\}, \\ E = \{(i, j) : \operatorname{sim}(d_i, d_j) \ge s^\star\}. \end{gathered}
$$

The connected components $$C_1, \dots, C_K$$ of this graph are the duplicate clusters. Deduplication keeps one representative from each cluster. In this article that is the earliest crawled document, $$r_k = \min C_k$$, so

$$
\begin{gathered} \mathcal{D}_{\text{dedup}} = \{\, d_{r_1}, \dots, d_{r_K} \,\}, \\ \text{removed fraction} = 1 - \frac{K}{N}. \end{gathered}
$$

In terms of the loss from the previous section, each cluster now contributes a single document with $$c = 1$$. This is exactly the reweighting toward unique content that the skew argument calls for.

![Twelve documents from five sources in crawl order: exact hashing matches only byte-identical copies, the near-duplicate graph links every family, keeping the earliest document per connected component leaves 5 of 12, and each source's share of training weight equalizes as c_i goes to 1]({{ '/assets/blog/minhash-lsh-deduplication/dedup-in-action.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the animation: twelve documents arrive in crawl order, colored by the source they were copied from. Exact hashing groups only the byte-identical copies. Linking every pair that is similar enough connects all members of each family, and keeping the earliest document in each group leaves 5 of the 12. The bar chart on the right shows the effect on training: the heavily copied orange template stops dominating, and every source ends up with an equal share.*

The rest of the article answers three questions that this definition raises:
- which similarity function to use (the Jaccard similarity of phrase sets);
- how to avoid evaluating it on all $$N(N-1)/2$$ pairs (MinHash and LSH);
- what to do when a connected component contains documents that are not themselves similar (the chaining problem).

The first step is a corpus on which all of this can be tested.

### Setting up

All code runs on a CPU with pinned package versions, without downloads or external data.

```python
%pip install -q --disable-pip-version-check "torch==2.13.0" "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
import time
import zlib
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import scipy
import scipy.sparse as sp
from scipy.integrate import quad
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 0
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)  # one thread: the char-LM numbers are bit-for-bit reproducible
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
print(f"numpy {np.__version__} | scipy {scipy.__version__} | torch {torch.__version__} | CPU only, no downloads")
```
```text
numpy 2.3.3 | scipy 1.16.2 | torch 2.13.0+cpu | CPU only, no downloads
```

### A synthetic web with known duplicates

The true duplicate structure of a real crawl is unknown, so the experiment generates a corpus in which it is known. Each document consists of 6-14 sentences drawn from a small grammar. The text has the shape of English but no meaning, which does not matter, because deduplication never inspects meaning. The function `edit` substitutes, deletes or inserts words at a given rate and models a near-duplicate.

```python
DET = "the a this that every one".split()
ADJ = ("red quiet old bright small heavy gentle cold rapid hidden narrow silver broken distant "
       "warm sharp hollow golden patient tired curious ancient wild clever").split()
NOUN = ("fox river engine teacher garden market lantern signal harbor forest robot island mirror "
        "village student bridge storm library circuit valley painter compass tower kettle orchard "
        "pilot meadow archive window canyon").split()
VERB = "crossed watched followed carried found painted repaired visited measured opened ignored guarded built cleaned studied moved".split()
PREP = "over under near behind beside across through around against beyond".split()
ADV = "quietly slowly again today carefully eagerly twice later".split()
FILLER = ADJ + NOUN + VERB  # pool for random word edits

def make_doc(rng: np.random.Generator) -> list[str]:
    """6-14 sentences of the form: det adj noun verb prep det noun [adv]."""
    words: list[str] = []
    for _ in range(rng.integers(6, 15)):
        s = [DET[rng.integers(6)], ADJ[rng.integers(len(ADJ))], NOUN[rng.integers(len(NOUN))], VERB[rng.integers(len(VERB))],
             PREP[rng.integers(len(PREP))], DET[rng.integers(6)], NOUN[rng.integers(len(NOUN))]]
        if rng.random() < 0.4:
            s.append(ADV[rng.integers(len(ADV))])
        s[-1] += "."
        words += s
    return words

def edit(words: list[str], rate: float, rng: np.random.Generator) -> list[str]:
    """With probability `rate` per word: substitute (60%), delete (20%) or insert after it (20%)."""
    out: list[str] = []
    for w in words:
        u = rng.random()
        if u < 0.6 * rate:
            out.append(FILLER[rng.integers(len(FILLER))])
        elif u < 0.8 * rate:
            continue
        elif u < rate:
            out += [w, FILLER[rng.integers(len(FILLER))]]
        else:
            out.append(w)
    return out

demo = make_doc(np.random.default_rng(1))[:16]
print("original:", " ".join(demo))
print("10% edit:", " ".join(edit(demo, 0.10, np.random.default_rng(2))))
```
```text
original: that patient window crossed under every window twice. this gentle orchard found beside that storm twice.
10% edit: that patient window crossed clever under every circuit twice. this gentle orchard found beside that storm twice.
```

The 10% edit made two changes to the 16-word passage: one inserted word and one substitution. A human reader would treat the two passages as the same text, but a set of 5-word shingles already registers a clear difference, as later sections show.

The corpus mixes five kinds of document. Each document records its family (the source it was copied from), so the true duplicate structure is known exactly:

- templates (15 families): a site header followed by 8 cookie-banner-style sentences, with power-law copy counts of 400, 174, 107 and so on;
- exact clones (300 families): an original plus a Zipf-distributed number of verbatim copies (at most 200), similar to mirrors and scrapers;
- near-duplicates (700 families): 1-3 copies, each with 1-25% of its words edited;
- revision chains (40 families): 8 versions, each a 2% edit of the previous one;
- unique documents: everything else.

The documents are then shuffled into a "crawl order", and deduplication keeps whichever copy appears first.

```python
BOILERPLATE = [  # banner-style sentences that sites copy onto thousands of pages
    "we use cookies to improve your experience on this site.", "by continuing to browse you agree to our use of cookies.",
    "read our privacy policy to learn how we handle your data.", "you can change your cookie settings at any time.",
    "all rights reserved and no part of this page may be copied.", "subscribe to our newsletter for weekly updates and offers.",
    "follow us on social media for the latest news.", "this page may contain affiliate links that support our work.",
    "contact our support team if you have any questions.", "terms of service apply to all visitors and users.",
    "sign in to save your preferences across devices.", "accept all cookies or manage your choices below.",
    "your browser is out of date and some features may not work.", "share this article with your friends and colleagues.",
    "advertisements help keep this website free for everyone.", "please enable javascript to view the full content.",
    "we respect your privacy and never sell your information.", "click here to return to the home page.",
    "related articles are listed at the bottom of the page.", "the copyright notice applies to all text and images here.",
]
docs: list[list[str]] = []; kind: list[str] = []; family: list[int] = []
def add(words: list[str], k: str, fam: int) -> None:
    docs.append(words); kind.append(k); family.append(fam)

fam_id = 0
sites = [f"{ADJ[i % len(ADJ)]}{NOUN[(7 * i) % len(NOUN)]}.com" for i in range(40)]
for rank in range(1, 16):  # 15 boilerplate templates with Zipf-like copy counts 400, 174, 107, ...
    body = " ".join(rng.choice(BOILERPLATE, size=8, replace=False)).split()
    for _ in range(round(400 / rank**1.2)):
        add(["welcome", "to", f"{sites[rng.integers(40)]}."] + body, "template", fam_id)
    fam_id += 1
for _ in range(300):  # exact clones: an original plus Zipf(2) copies (capped at 200)
    src = make_doc(rng); add(src, "original", fam_id)
    for _ in range(min(int(rng.zipf(2.0)), 200)):
        add(list(src), "clone", fam_id)
    fam_id += 1
for _ in range(700):  # near-duplicates: 1-3 copies, each with 1-25% of words edited
    src = make_doc(rng); add(src, "original", fam_id)
    for _ in range(rng.integers(1, 4)):
        add(edit(src, rng.uniform(0.01, 0.25), rng), "near-dup", fam_id)
    fam_id += 1
for _ in range(40):  # revision chains v0 -> v1 -> ... -> v7, each a 2% edit of the previous version
    cur = make_doc(rng); add(cur, "original", fam_id)
    for _ in range(7):
        cur = edit(cur, 0.02, rng); add(cur, "chain", fam_id)
    fam_id += 1
while len(docs) < 10_000:  # the rest is unique content
    add(make_doc(rng), "unique", fam_id); fam_id += 1

perm = rng.permutation(len(docs))  # shuffle into "crawl order"
docs = [docs[i] for i in perm]; kind = np.array(kind, dtype=object)[perm]; family = np.array(family)[perm]
N = len(docs)
fam_sizes = np.bincount(family)
n_words = np.array([len(d) for d in docs])
first_seen = np.zeros(N, dtype=bool); first_seen[np.unique(family, return_index=True)[1]] = True
print(f"{N:,} documents, {n_words.sum():,} words | by kind: {dict(Counter(kind).most_common())}")
print(f"families: {len(fam_sizes):,} | largest 5: {np.sort(fam_sizes)[::-1][:5].tolist()}")
print(f"words in repeat copies (not the first member of their family): {n_words[~first_seen].sum() / n_words.sum():.1%}")

sizes, counts = np.unique(fam_sizes, return_counts=True)
plt.figure(figsize=(6, 3.6))
plt.loglog(sizes, counts, "o", ms=5)
plt.xlabel("copies in family (log)"); plt.ylabel("number of families (log)")
plt.title("Duplicate counts are heavy-tailed")
plt.show()
```
```text
10,000 documents, 736,892 words | by kind: {'unique': 5210, 'near-dup': 1409, 'template': 1082, 'original': 1040, 'clone': 979, 'chain': 280}
families: 6,265 | largest 5: [400, 174, 150, 126, 107]
words in repeat copies (not the first member of their family): 37.5%
```
![Output of cell 3]({{ '/assets/blog/minhash-lsh-deduplication/cell-03-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the figure: each point counts how many families have a given number of copies, with both axes on a log scale. The point at the far left is the large number of documents that appear only once. The bumps at 2-4 and at 8 copies are the near-duplicate families and the revision chains, and the scattered points on the right are the few templates and clones copied tens to hundreds of times.*

Of the 6,265 families, 5,210 are single unique documents, while the five largest have 400, 174, 150, 126 and 107 members. In total, 37.5% of all words sit in repeated copies. The points on the right of the plot are the skewed $$c_i$$ that deduplication is meant to remove.

## Documents as sets of phrases

Two pages are near-duplicates when they share most of their short phrases, wherever on the page those phrases appear. A **$$k$$-shingle** is a run of $$k$$ consecutive words, and a document is represented by the *set* of its shingles. With $$k = 5$$, the sentence "the quiet fox crossed the river" yields "the quiet fox crossed the" and "quiet fox crossed the river". Two shingle sets $$A$$ and $$B$$ are compared by their **Jaccard similarity**:

$$
J(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert} \in [0, 1].
$$

Geometrically, each document is a corner of the hypercube $$\{0, 1\}^{V}$$, where $$V$$ is the shingle vocabulary (463,610 shingles here). Jaccard similarity is the overlap of two binary vectors divided by their combined support, whereas cosine similarity divides the same overlap by $$\sqrt{\lvert A \rvert \lvert B \rvert}$$. Jaccard is used here because it is the quantity MinHash estimates exactly. The choice of $$k$$ acts as a dial: a small $$k$$ makes unrelated pages share common phrases, and a large $$k$$ lets a single edited word break up to $$k$$ shingles.

Exact deduplication needs all $$\binom{N}{2}$$ pairs. The next cell computes them for the 10,000 documents, and the result serves as ground truth for every later check.

### Shingling the corpus and computing exact Jaccard

The binary vectors are stacked into a sparse matrix $$X$$ (documents × shingles). Then $$(X X^\top)_{ij} = \lvert A_i \cap A_j \rvert$$, and $$\lvert A \cup B \rvert = \lvert A \rvert + \lvert B \rvert - \lvert A \cap B \rvert$$. Each shingle is hashed to a 32-bit integer with `crc32`.

```python
K, S_STAR = 5, 0.8
def shingle_hashes(words: list[str], k: int = K) -> np.ndarray:
    """Set of word k-shingles, each hashed to a 32-bit integer."""
    grams = {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}
    return np.array(sorted(zlib.crc32(g.encode()) for g in grams), dtype=np.uint64)

shingle_sets = [shingle_hashes(d) for d in docs]
set_sizes = np.array([len(s) for s in shingle_sets])
vocab, cols = np.unique(np.concatenate(shingle_sets), return_inverse=True)
X = sp.csr_matrix((np.ones(len(cols), dtype=np.int32), (np.repeat(np.arange(N), set_sizes), cols)), shape=(N, len(vocab)))

t0 = time.perf_counter()
inter = (X @ X.T).tocoo()  # |A ∩ B| for every pair sharing at least one shingle
upper = inter.row < inter.col
gt_i, gt_j, gt_c = inter.row[upper], inter.col[upper], inter.data[upper]
gt_J = gt_c / (set_sizes[gt_i] + set_sizes[gt_j] - gt_c)  # |A∩B| / (|A| + |B| - |A∩B|)
t_brute = time.perf_counter() - t0
gt_key = gt_i.astype(np.int64) * N + gt_j  # sorted lookup table: "true J of pair (i, j)"
order = np.argsort(gt_key); gt_key, gt_i, gt_j, gt_J = gt_key[order], gt_i[order], gt_j[order], gt_J[order]

all_pairs = N * (N - 1) // 2
df = np.asarray(X.sum(axis=0)).ravel()  # documents containing each shingle
work = df * (df - 1) // 2               # pairs the sparse product touches through each shingle
top = np.argsort(df)[::-1][: len(df) // 1000]
print(f"X: {N:,} docs x {X.shape[1]:,} shingles, density {X.nnz / np.prod(X.shape):.2e}")
print(f"all pairs: {all_pairs:,} | share >= 1 shingle: {len(gt_J):,} | J >= {S_STAR}: {(gt_J >= S_STAR).sum():,} | {t_brute:.1f} s")
print(f"naive all-pairs at 1e10 docs: {1e10 * (1e10 - 1) / 2:.1e} comparisons = {5e19 / 1e9 / 3.15e7:,.0f} years at 1e9/s")
print(f"sparse product work: {work.sum():,} pair-touches; top 0.1% most common shingles cause {work[top].sum() / work.sum():.0%} of it")
```
```text
X: 10,000 docs x 463,610 shingles, density 1.50e-04
all pairs: 49,995,000 | share >= 1 shingle: 641,217 | J >= 0.8: 131,466 | 0.2 s
naive all-pairs at 1e10 docs: 5.0e+19 comparisons = 1,587 years at 1e9/s
sparse product work: 18,840,311 pair-touches; top 0.1% most common shingles cause 98% of it
```

Of 49,995,000 possible pairs, 641,217 share at least one shingle and 131,466 clear the cutoff $$s^\star = 0.8$$. Those 131,466 pairs form the answer key. Computing them took 0.2 s, whereas naive all-pairs comparison at $$10^{10}$$ documents would take 1,587 years.

The last printed line deserves attention. The sparse product visits every pair of documents that share a shingle, so its cost is

$$
\text{work} = \sum_{\text{shingles } g} \binom{\mathrm{df}_g}{2},
$$

where $$\mathrm{df}_g$$ is the number of documents containing shingle $$g$$. This is an inverted index, and its cost is quadratic in each shingle's frequency rather than in $$N$$. Here the 0.1% most common shingles (boilerplate such as "we use cookies to improve") account for 98% of the work. On the web, a single cookie-banner shingle present on $$10^7$$ pages costs $$\sim 5 \times 10^{13}$$ pair comparisons on its own. The skew that harms training also breaks the exact algorithm, and it reappears later as "mega-buckets" in LSH.

## MinHash: turning similarity into a coin flip

The goal is a short, fixed-length fingerprint whose comparison estimates $$J$$. The idea is to put every shingle in the vocabulary into a random order and record, for each document, which of its shingles comes first. Similar documents share most of their shingles, so their first shingle usually matches.

**Why the probability is exactly $$J$$.** Let $$\pi$$ be a uniformly random permutation of the vocabulary, $$\min \pi(A)$$ the smallest rank in $$A$$, and $$x^\star$$ the lowest-ranked element of $$A \cup B$$.

1. By symmetry, $$x^\star$$ is uniform over $$A \cup B$$.
2. If $$x^\star \in A \cap B$$, it comes first in both sets, so $$\min \pi(A) = \min \pi(B)$$.
3. If $$x^\star \in A \setminus B$$, then $$\min \pi(A) = \pi(x^\star)$$, while every element of $$B$$ ranks later, so the minima differ. The case $$B \setminus A$$ is symmetric.

The minima therefore agree exactly when $$x^\star$$ falls in the intersection:

$$
\begin{gathered} \Pr\big[\min \pi(A) = \min \pi(B)\big] \\ = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert} = J(A, B). \end{gathered}
$$

![Why MinHash works: the 8 shingles of A ∪ B (6 shared, 1 only in A, 1 only in B) are put in a random order, and the signatures match exactly when the first element falls in A ∩ B, so Pr[match] = 6/8 = J]({{ '/assets/blog/minhash-lsh-deduplication/minhash-geometry.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the figure: all the shingles of both documents are shuffled into one random order, and only the first one matters. If that first shingle belongs to both documents, their MinHash values agree; if it belongs to only one of them, the values differ. Here 6 of the 8 shingles are shared, so the values agree with probability 6/8, which is exactly the Jaccard similarity.*

**From one coin to an estimator.** A single permutation yields one Bernoulli($$J$$) coin. With $$m$$ independent permutations, the **MinHash signature** is $$\big(\min \pi_1(A), \dots, \min \pi_m(A)\big)$$, and the estimate is the fraction of slots that agree:

$$
\begin{gathered} \hat J = \frac{1}{m} \sum_{i=1}^{m} \mathbf{1}\big[\min \pi_i(A) = \min \pi_i(B)\big], \\ \mathbb{E}[\hat J] = J, \\ \operatorname{Var}(\hat J) = \frac{J(1-J)}{m}. \end{gathered}
$$

These are the mean and variance of an average of $$m$$ independent Bernoulli variables. At $$m = 128$$ and $$J = 0.8$$ the standard error is $$\sqrt{0.8 \cdot 0.2 / 128} \approx 0.035$$, regardless of document length.

In practice, a random permutation of billions of shingles cannot be stored, so pipelines use a universal hash family instead,

$$
\begin{gathered} h_i(x) = (a_i x + b_i) \bmod p, \\ a_i \in \{1, \dots, p - 1\},\ b_i \in \{0, \dots, p - 1\}, \end{gathered}
$$

where $$p$$ is a large prime (production systems use $$2^{61} - 1$$). The proof requires min-wise independence, meaning that every element is equally likely to be the minimum, and a linear family only approximates this property ([Broder, Charikar, Frieze & Mitzenmacher, 1998](https://doi.org/10.1145/276698.276781)). The next two cells measure the resulting bias directly.

### Computing MinHash signatures

In the code, `hash_a` and `hash_b` are the $$a_i$$ and $$b_i$$, and `sig[d, i]` is $$\min_{x \in A_d} h_i(x)$$. The code uses $$p = 2^{31} - 1$$ so that $$a x < 2^{62}$$ fits in `uint64`, and `np.minimum.reduceat` takes each document's minimum in a single vectorized pass.

```python
M = 128
P = np.uint64((1 << 31) - 1)  # Mersenne prime 2^31-1, so a*x < 2^62 fits in uint64 (production: 2^61-1 with 128-bit products)
hash_a = rng.integers(1, P, size=M, dtype=np.uint64)
hash_b = rng.integers(0, P, size=M, dtype=np.uint64)

def minhash(shingle_sets: list[np.ndarray], a: np.ndarray, b: np.ndarray, chunk: int = 16) -> np.ndarray:
    """(N, m) signature: column i is min over each set of h_i(x) = (a_i x + b_i) mod P."""
    flat = np.concatenate(shingle_sets) % P
    offsets = np.r_[0, np.cumsum([len(s) for s in shingle_sets])[:-1]]
    sig = np.empty((len(shingle_sets), len(a)), dtype=np.uint64)
    for s in range(0, len(a), chunk):  # a chunk of hash functions at a time keeps memory small
        H = (a[s:s + chunk, None] * flat[None, :] + b[s:s + chunk, None]) % P
        sig[:, s:s + chunk] = np.minimum.reduceat(H, offsets, axis=1).T
    return sig

t0 = time.perf_counter()
sig = minhash(shingle_sets, hash_a, hash_b)
t_minhash = time.perf_counter() - t0
k = np.flatnonzero((gt_J > 0.75) & (gt_J < 0.85))[0]
i, j = gt_i[k], gt_j[k]
print(f"signatures: {sig.shape}, one fixed-length row per document regardless of its length, {t_minhash:.1f} s")
print(f"pair ({i}, {j}): true J = {gt_J[k]:.3f} | agreeing signature slots {(sig[i] == sig[j]).sum()}/{M} -> Ĵ = {(sig[i] == sig[j]).mean():.3f}")
```
```text
signatures: (10000, 128), one fixed-length row per document regardless of its length, 0.9 s
pair (41, 4579): true J = 0.757 | agreeing signature slots 92/128 -> Ĵ = 0.719
```

Every document is now represented by 128 integers, whatever its length. For the pair (41, 4579), $$\hat J = 0.719$$ against a true $$0.757$$. The error of $$-0.038$$ equals one standard error ($$\sqrt{0.757 \cdot 0.243 / 128}$$), and an estimator of this kind misses by at least that much about a third of the time.

The next cell checks bias and spread across many pairs. One precaution is needed: the 400 copies of the top template form about 80,000 pairs with nearly identical signature agreement, and counting all of them would repeat essentially the same coin flip 80,000 times. `diverse_pairs` therefore keeps at most three pairs per combination of families.

### Checking the estimator against theory

```python
def diverse_pairs(max_per: int = 3) -> np.ndarray:
    """Indices into the ground-truth pairs, at most `max_per` per (family, family) combination.
    Copies of one template give near-identical pairs, so counting them all would fake the statistics."""
    fa, fb = family[gt_i].astype(np.int64), family[gt_j].astype(np.int64)
    combo = np.minimum(fa, fb) * len(fam_sizes) + np.maximum(fa, fb)
    order = rng.permutation(len(combo)); order = order[np.argsort(combo[order], kind="stable")]
    first = np.r_[True, combo[order][1:] != combo[order][:-1]]
    rank = np.arange(len(order)) - np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    return np.sort(order[rank < max_per])

pool = diverse_pairs()
pool = pool[(gt_J[pool] >= 0.1) & (gt_J[pool] < 1)]  # exact clones (J = 1) are trivially right
J_true = gt_J[pool]
J_hat = (sig[gt_i[pool]] == sig[gt_j[pool]]).mean(axis=1)
print(f"{len(pool):,} diverse pairs with 0.1 <= J < 1\n{'true J':>9} {'pairs':>6} {'bias':>8} {'std(Ĵ-J)':>9} {'sqrt(J(1-J)/m)':>15}")
for lo in np.arange(0.1, 1.0, 0.1):
    sel = (J_true >= lo) & (J_true < lo + 0.1)
    theory = np.sqrt(np.mean(J_true[sel] * (1 - J_true[sel]) / M))
    print(f"{lo:4.1f}-{lo + 0.1:<4.1f} {sel.sum():>6} {np.mean(J_hat[sel] - J_true[sel]):>+8.4f} "
          f"{np.std(J_hat[sel] - J_true[sel]):>9.4f} {theory:>15.4f}")
print(f"standard error at J = 0.8, m = {M}: {np.sqrt(0.8 * 0.2 / M):.4f}")

grid = np.linspace(0, 1, 200); band = 2 * np.sqrt(grid * (1 - grid) / M)
plt.figure(figsize=(5, 4.6))
plt.fill_between(grid, grid - band, grid + band, alpha=0.2, label=r"$\pm 2\sqrt{J(1-J)/m}$")
plt.scatter(J_true, J_hat, s=4, alpha=0.5, label="sampled pairs")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("true Jaccard J"); plt.ylabel(f"MinHash estimate Ĵ (m = {M})"); plt.legend(loc="upper left")
plt.title("MinHash: an unbiased coin-flip estimator")
plt.show()
```
```text
1,735 diverse pairs with 0.1 <= J < 1
   true J  pairs     bias  std(Ĵ-J)  sqrt(J(1-J)/m)
 0.1-0.2     560  +0.0009    0.0288          0.0312
 0.2-0.3     345  +0.0035    0.0368          0.0381
 0.3-0.4     217  -0.0000    0.0392          0.0420
 0.4-0.5     171  +0.0014    0.0474          0.0438
 0.5-0.6     143  +0.0034    0.0435          0.0439
 0.6-0.7     100  -0.0051    0.0375          0.0422
 0.7-0.8      76  +0.0052    0.0392          0.0382
 0.8-0.9      69  -0.0002    0.0273          0.0325
 0.9-1.0      54  +0.0010    0.0194          0.0232
standard error at J = 0.8, m = 128: 0.0354
```
![Output of cell 6]({{ '/assets/blog/minhash-lsh-deduplication/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the figure: each orange dot is one pair of documents, with its true Jaccard similarity on the horizontal axis and the MinHash estimate from 128 hash values on the vertical axis. The dots scatter evenly around the dashed diagonal, so the estimate is correct on average, and they stay within the shaded band that the variance formula predicts.*

Across 1,735 diverse pairs, the per-bin bias stays within $$\pm 0.005$$. The spread tracks $$\sqrt{J(1-J)/m}$$ (for example, 0.0435 against 0.0439 at $$J \in [0.5, 0.6)$$), and the scatter follows $$y = x$$ inside the $$\pm 2\sigma$$ band. The top two bins come in slightly below theory; they contain only 69 and 54 pairs, and pairs from the same families are not fully independent. Any bias from the linear hash family is too small to matter at this scale.

That leaves $$N^2/2$$ fingerprint comparisons, which the next idea removes.

## LSH banding and the S-curve

**Locality-sensitive hashing (LSH)** hashes signatures so that similar documents share a bucket, and then compares documents only within buckets. Hashing the whole signature would catch only exact matches, so the signature is cut into $$b$$ **bands** of $$r$$ rows ($$b \cdot r \le m$$), and each band is hashed into its own table. Two documents become a **candidate pair** if any band matches on all $$r$$ rows.

**Deriving the S-curve.** For a pair with Jaccard similarity $$s$$, each row agrees independently with probability $$s$$. One band matches with probability $$s^r$$, and all $$b$$ bands miss with probability $$(1 - s^r)^b$$, so

$$
P(s) = 1 - \left(1 - s^{r}\right)^{b}.
$$

Rows act as an AND: increasing $$r$$ shifts the curve to the right and makes it steeper. Bands act as an OR: increasing $$b$$ shifts it to the left. Together they bend the linear relationship $$\Pr[\text{row agrees}] = s$$ into something close to a step function. Under a fixed $$m = b \cdot r$$, steepness is bought with rows and paid for in bands.

![LSH S-curve P(s) = 1 - (1 - s^r)^b under a fixed budget of 128 hashes, morphing from (b, r) = (64, 2) to (8, 16) and back: as r grows the curve slides right and sharpens, the red false-positive area below s* = 0.8 shrinks while the orange false-negative area grows, and the s_0.5 and s_infl anchors move past the cutoff]({{ '/assets/blog/minhash-lsh-deduplication/s-curve-morph.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the animation: the total budget stays fixed at 128 hash values while the split moves from 64 bands of 2 rows to 8 bands of 16 rows and back. With few rows the curve rises early, so many dissimilar pairs are flagged for comparison (red area). With many rows it rises late, so some genuine near-duplicates above 0.8 are missed (orange area). Tuning means choosing the split that keeps both areas small.*

**Three anchors for tuning.** Three points locate the step, and they are often confused.

*The classic heuristic.* Setting $$s^r = 1/b$$ gives $$t_{\text{approx}} = (1/b)^{1/r}$$ and

$$
\begin{gathered} P(t_{\text{approx}}) = 1 - \left(1 - \tfrac{1}{b}\right)^{b} \\ \approx 1 - e^{-1} \approx 0.632 \quad (\text{large } b), \end{gathered}
$$

This is the threshold given in [Mining of Massive Datasets, ch. 3](http://www.mmds.org/mmds/v2.1/ch03-lsh.pdf). It marks the 63% point; the 50% point is the next anchor.

*The exact 50% point.* Solving $$P(s) = 1/2$$ gives

$$
\begin{gathered} (1 - s^r)^b = \tfrac12 \\ \Rightarrow\; 1 - s^r = 2^{-1/b} \\ \Rightarrow\; s_{0.5} = \left(1 - 2^{-1/b}\right)^{1/r}. \end{gathered}
$$

*The steepest point* is where $$P''(s) = 0$$. With $$u = s^r$$:

$$
P'(s) = b\,r\,s^{r-1}(1-u)^{b-1},
$$

$$
P''(s) = b\,r\,s^{r-2}(1-u)^{b-2}\Big[(r-1)(1-u) - (b-1)\,r\,u\Big].
$$

The prefactor is positive, so the bracket vanishes when $$u = \frac{r-1}{br-1}$$:

$$
s_{\text{inflect}} = \left(\frac{r-1}{br-1}\right)^{1/r}.
$$

For $$r = 1$$ this is 0. With one row per band the curve is concave everywhere and has no step at all.

**Tuning as an objective.** Pairs below $$s^\star$$ that collide waste verification work, and pairs above $$s^\star$$ that never collide are duplicates that survive. If every similarity level is treated as equally likely, the two errors are areas:

$$
\begin{gathered} \text{FP}(b, r) = \int_0^{s^\star} P(s)\,ds, \\ \text{FN}(b, r) = \int_{s^\star}^{1} \big(1 - P(s)\big)\,ds. \end{gathered}
$$

The tuning step minimizes $$\text{FP} + \text{FN}$$ over $$b \cdot r \le 128$$. On real data, the false-positive area would be weighted by how many pairs occur at each similarity.

### Choosing the bands and rows

`p_candidate` implements $$P(s)$$, and `error_areas` integrates the false-positive and false-negative areas with `quad`. The table sweeps the power-of-two splits of 128, and the final search tries every $$b \cdot r \le 128$$.

```python
def p_candidate(s: np.ndarray | float, b: int, r: int) -> np.ndarray | float:
    """Probability that two docs with Jaccard s agree on all r rows of at least one of b bands."""
    return 1 - (1 - np.power(s, r)) ** b

def anchors(b: int, r: int) -> tuple[float, float, float]:
    t_approx = (1 / b) ** (1 / r)                    # s^r = 1/b, where P ≈ 1 - 1/e
    s_half = (1 - 2 ** (-1 / b)) ** (1 / r)          # P(s) = 0.5 exactly
    s_inflect = ((r - 1) / (b * r - 1)) ** (1 / r)   # P''(s) = 0, the steepest point
    return t_approx, s_half, s_inflect

def error_areas(b: int, r: int, s_star: float = S_STAR) -> tuple[float, float]:
    fp = quad(lambda s: p_candidate(s, b, r), 0, s_star)[0]      # dissimilar pairs that still collide
    fn = quad(lambda s: 1 - p_candidate(s, b, r), s_star, 1)[0]  # similar pairs that never collide
    return fp, fn

print(f"{'b':>4} {'r':>4} {'t_approx':>9} {'s_0.5':>7} {'s_infl':>7} {'P(0.8)':>7} {'FP area':>8} {'FN area':>8}")
for r in [1, 2, 4, 8, 16, 32, 64, 128]:
    b = M // r
    fp, fn = error_areas(b, r)
    print(f"{b:>4} {r:>4} {anchors(b, r)[0]:>9.3f} {anchors(b, r)[1]:>7.3f} {anchors(b, r)[2]:>7.3f} "
          f"{p_candidate(S_STAR, b, r):>7.3f} {fp:>8.4f} {fn:>8.4f}")

BANDS, ROWS = min(((b, r) for r in range(1, M + 1) for b in range(1, M // r + 1)), key=lambda br: sum(error_areas(*br)))
fp, fn = error_areas(BANDS, ROWS)
print(f"\nbest (b, r) over all b*r <= {M}: ({BANDS}, {ROWS}), uses {BANDS * ROWS} hashes | FP {fp:.4f} + FN {fn:.4f} = {fp + fn:.4f}")
print("its anchors t_approx / s_0.5 / s_inflect = " + " / ".join(f"{v:.3f}" for v in anchors(BANDS, ROWS)))

s = np.linspace(0, 1, 400)
pb = p_candidate(s, BANDS, ROWS)
plt.figure(figsize=(7, 4.2))
for r in [2, 4, 8, 16, 32]:
    plt.plot(s, p_candidate(s, M // r, r), lw=1, alpha=0.6, label=f"b={M // r}, r={r}")
plt.plot(s, pb, "k", lw=2.2, label=f"best: b={BANDS}, r={ROWS}")
plt.fill_between(s, 0, pb, where=s < S_STAR, color="red", alpha=0.18, label="false-positive area")
plt.fill_between(s, pb, 1, where=s >= S_STAR, color="orange", alpha=0.3, label="false-negative area")
for v, name in zip(anchors(BANDS, ROWS)[1:], ["$s_{0.5}$", "$s_{infl}$"]):
    plt.plot(v, p_candidate(v, BANDS, ROWS), "ko")
    plt.annotate(name, (v, p_candidate(v, BANDS, ROWS)), xytext=(-34, 6), textcoords="offset points")
plt.axvline(S_STAR, color="gray", ls="--", lw=1)
plt.xlabel("Jaccard similarity s"); plt.ylabel("P(candidate pair)"); plt.legend(fontsize=7, loc="upper left")
plt.title(f"LSH S-curves under a budget of m = {M} hashes")
plt.show()
```
```text
   b    r  t_approx   s_0.5  s_infl  P(0.8)  FP area  FN area
 128    1     0.008   0.005   0.000   1.000   0.7922   0.0000
  64    2     0.125   0.104   0.089   1.000   0.6899   0.0000
  32    4     0.420   0.383   0.392   1.000   0.4207   0.0000
  16    8     0.707   0.674   0.696   0.947   0.1383   0.0013
   8   16     0.878   0.856   0.875   0.204   0.0101   0.0563
   4   32     0.958   0.944   0.957   0.003   0.0001   0.1377
   2   64     0.989   0.981   0.989   0.000   0.0000   0.1770
   1  128     1.000   0.995   1.000   0.000   0.0000   0.1922

best (b, r) over all b*r <= 128: (9, 13), uses 117 hashes | FP 0.0253 + FN 0.0333 = 0.0586
its anchors t_approx / s_0.5 / s_inflect = 0.844 / 0.819 / 0.840
```
![Output of cell 7]({{ '/assets/blog/minhash-lsh-deduplication/cell-07-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the figure: each thin curve is one way of splitting 128 hash values into bands and rows, and the thick black curve is the best split found, 9 bands of 13 rows. The red sliver shows dissimilar pairs (similarity below 0.8) that will still be compared, and the orange sliver shows near-duplicates that will be missed. The two dots mark where the curve crosses 50% and where it is steepest.*

With $$(64, 2)$$, nothing above 0.8 is missed, but the 50% point sits at 0.104 and the false-positive area is 0.69. With $$(4, 32)$$, $$P(0.8) = 0.003$$. Between $$(16, 8)$$ and $$(8, 16)$$, $$P(0.8)$$ falls from 0.947 to 0.204, a swing large enough that $$(b, r)$$ should be chosen deliberately rather than guessed.

The search selects $$(9, 13)$$, which uses 117 hashes and has a total error area of 0.0586. Its anchors are $$t_{\text{approx}} = 0.844$$, $$s_{0.5} = 0.819$$ and $$s_{\text{inflect}} = 0.840$$, so the true 50% point lies 0.025 below the threshold given by the $$(1/b)^{1/r}$$ rule. With a cutoff of 0.8, that gap determines what happens to pairs between 0.80 and 0.82.

The same formulas explain published settings:

- [Lee et al. (2022)](https://arxiv.org/abs/2107.06499) use 450 bands of 20 rows, which gives $$s_{0.5} \approx 0.72$$;
- [FineWeb](https://arxiv.org/abs/2406.17557) uses 14 bands of 8 rows, which gives $$s_{0.5} \approx 0.68$$ and $$P(0.75) \approx 0.77$$, matching the 77% the paper reports.

Both place the 50% point below their target similarity, accepting extra candidates in exchange for fewer missed duplicates. Lee et al. then verify each candidate before treating it as a duplicate.

### Bucketing signatures and comparing with brute force

For each band, documents with identical 13-row slices share a bucket (`np.unique(..., return_inverse=True)`), and every pair within a bucket becomes a candidate. No step loops over all pairs. The cell then checks recall and precision, the candidate rate in each similarity bin against $$P(s)$$, and the distribution of bucket sizes.

![Two near-duplicate documents (A, B) and an unrelated one (C) break into shingles, collapse into 12-row MinHash signatures, split into 4 bands of 3 rows, and drop into 4 hash tables: A and B land in the same bucket in band 2 and become a candidate pair, while C collides with nothing]({{ '/assets/blog/minhash-lsh-deduplication/shingles-to-buckets.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the animation: three documents pass through the pipeline. A and B are near-duplicates and C is unrelated (the card texts are abbreviated). Each document becomes a column of 12 MinHash values, which is cut into 4 bands of 3. Each band is placed in its own hash table. A and B agree on every value in band 2, so that band lands in the same bucket and the pair is flagged for comparison. C never shares a bucket with anything, so it is never compared.*

```python
def lsh_candidates(sig: np.ndarray, b: int, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Pair keys i*N+j (i < j) that share >= 1 band bucket, plus the size of every non-singleton bucket."""
    keys, bucket_sizes = [], []
    for band in range(b):
        _, bucket = np.unique(sig[:, band * r:(band + 1) * r], axis=0, return_inverse=True)  # same r-row slice -> same bucket
        order = np.argsort(bucket, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(bucket[order]) != 0])
        lengths = np.diff(np.r_[starts, N])
        for st, ln in zip(starts[lengths > 1], lengths[lengths > 1]):
            members = np.sort(order[st:st + ln])
            ii, jj = np.triu_indices(ln, 1)
            keys.append(members[ii].astype(np.int64) * N + members[jj])
        bucket_sizes.append(lengths[lengths > 1])
    return np.unique(np.concatenate(keys)), np.concatenate(bucket_sizes)

def true_jaccard(keys: np.ndarray) -> np.ndarray:
    """Brute-force J of each pair key (pairs sharing no shingle have J = 0)."""
    pos = np.clip(np.searchsorted(gt_key, keys), 0, len(gt_key) - 1)
    return np.where(gt_key[pos] == keys, gt_J[pos], 0.0)

t0 = time.perf_counter()
cand, bucket_sizes = lsh_candidates(sig, BANDS, ROWS)
t_lsh = time.perf_counter() - t0
ci, cj = cand // N, cand % N
cand_J = true_jaccard(cand)
verified = (sig[ci, :BANDS * ROWS] == sig[cj, :BANDS * ROWS]).mean(axis=1) >= S_STAR  # cheap Ĵ check per pair
print(f"(b, r) = ({BANDS}, {ROWS}) | MinHash {t_minhash:.1f} s + LSH {t_lsh:.1f} s | brute force {t_brute:.1f} s")
print(f"candidate pairs: {len(cand):,} of {all_pairs:,} ({len(cand) / all_pairs:.2%})")
true_dup = gt_J >= S_STAR
print(f"recall    @ J >= {S_STAR}: candidates {np.isin(gt_key[true_dup], cand).mean():.3f} | after Ĵ check {np.isin(gt_key[true_dup], cand[verified]).mean():.3f}")
print(f"precision @ J >= {S_STAR}: candidates {(cand_J >= S_STAR).mean():.3f} | after Ĵ check {(cand_J[verified] >= S_STAR).mean():.3f}")

pool = diverse_pairs()
hit = np.isin(gt_key[pool], cand)
print(f"\n{'J bin':>9} {'pairs':>6} {'measured':>9} {'predicted':>10}")
meas, mids = [], []
for lo in np.arange(0.0, 1.0, 0.1):
    sel = (gt_J[pool] >= lo) & (gt_J[pool] < (lo + 0.1 if lo < 0.85 else 1.01))  # last bin includes J = 1
    meas.append(hit[sel].mean()); mids.append(gt_J[pool][sel].mean())
    print(f"{lo:4.1f}-{lo + 0.1:<4.1f} {sel.sum():>6} {hit[sel].mean():>9.3f} {p_candidate(gt_J[pool][sel], BANDS, ROWS).mean():>10.3f}")
pair_load = bucket_sizes * (bucket_sizes - 1) // 2
print(f"\nnon-singleton buckets: {len(bucket_sizes):,} | largest 5: {np.sort(bucket_sizes)[::-1][:5].tolist()}")
print(f"buckets with >= 100 docs: {(bucket_sizes >= 100).sum()} ({(bucket_sizes >= 100).mean():.1%}) "
      f"hold {pair_load[bucket_sizes >= 100].sum() / pair_load.sum():.0%} of all in-bucket pairs")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(s, p_candidate(s, BANDS, ROWS), "k", lw=1.5, label=r"analytic $1-(1-s^r)^b$")
ax[0].plot(mids, meas, "o", color="tab:blue", label="measured on the corpus")
ax[0].set_xlabel("true Jaccard J"); ax[0].set_ylabel("fraction of pairs that became candidates"); ax[0].legend()
ax[0].set_title("The S-curve predicts the system")
ax[1].hist(bucket_sizes, bins=np.logspace(np.log10(2), np.log10(bucket_sizes.max() + 1), 30), log=True)
ax[1].set_xscale("log"); ax[1].set_xlabel("bucket size (docs, log)"); ax[1].set_ylabel("number of buckets (log)")
ax[1].set_title("Boilerplate creates mega-buckets")
plt.tight_layout(); plt.show()
```
```text
(b, r) = (9, 13) | MinHash 0.9 s + LSH 0.2 s | brute force 0.2 s
candidate pairs: 129,547 of 49,995,000 (0.26%)
recall    @ J >= 0.8: candidates 0.985 | after Ĵ check 0.985
precision @ J >= 0.8: candidates 1.000 | after Ĵ check 1.000

    J bin  pairs  measured  predicted
 0.0-0.1   25412     0.000      0.000
 0.1-0.2     569     0.000      0.000
 0.2-0.3     336     0.000      0.000
 0.3-0.4     222     0.000      0.000
 0.4-0.5     175     0.000      0.000
 0.5-0.6     142     0.000      0.004
 0.6-0.7      87     0.034      0.038
 0.7-0.8      73     0.192      0.203
 0.8-0.9      77     0.584      0.622
 0.9-1.0     618     1.000      0.998

non-singleton buckets: 4,613 | largest 5: [271, 262, 259, 234, 225]
buckets with >= 100 docs: 33 (0.7%) hold 82% of all in-bucket pairs
```
![Output of cell 8]({{ '/assets/blog/minhash-lsh-deduplication/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the figure: on the left, the black line is the S-curve predicted by the formula, and the blue dots are the fraction of document pairs in each similarity range that actually became candidates; the dots lie on the line. On the right, the histogram shows how many documents land in each bucket, on log scales. Most buckets hold a few documents, while a small number hold more than a hundred. Those large buckets come from boilerplate templates and generate most of the comparisons.*

The per-bin table is the central result. The measured candidate rates match $$P(s)$$: 0.034 against 0.038 at $$[0.6, 0.7)$$, 0.192 against 0.203 at $$[0.7, 0.8)$$, 0.584 against 0.622 at $$[0.8, 0.9)$$, and zero below 0.5. A formula derived on paper predicts the behaviour of the running system, which is what makes LSH an engineering tool: the designer chooses the curve, and the system follows it.

LSH emits 129,547 candidates (0.26% of all pairs), with a recall of 0.985 and a precision of 1.000. Recall is this high because most true duplicates are clones and template copies at $$J \approx 1$$.

The timings point the other way. **At 10,000 documents, brute force is faster** (0.2 s against 0.9 + 0.2 s). LSH wins as the corpus grows: its cost is roughly linear in $$N$$, while the cost of the inverted index grows with the square of shingle frequency.

The right panel shows the skew again. Only 33 buckets (0.7%) hold 82% of all within-bucket pairs, because boilerplate creates giant buckets and a bucket of $$n$$ documents produces $$n(n-1)/2$$ pairs. Clustering needs only connectivity, so production code emits $$n - 1$$ star edges per bucket; the code here enumerates every pair only to measure the rates.

## From pairs to clusters, and the chaining problem

Candidate pairs are edges, duplicate clusters are **connected components**, and deduplication keeps one document per component. **Union-Find** computes the components. Each document starts as its own root, `find` follows parent pointers to the root (with path halving to keep the trees shallow), and `union` attaches the larger root to the smaller one. Each component therefore keeps its *earliest-crawled* document, and path halving keeps each lookup cheap: logarithmic amortized time, and close to constant if union by rank is added.

The difficulty is that similarity is not transitive. A component guarantees only a *path* of similar pairs between its members, and chaining arises in two ways:

1. False bridges. A loose $$(b, r)$$ links dissimilar pairs by chance. With $$(64, 2)$$, $$P(0.1) \approx 0.47$$, so a single stray edge can merge two unrelated clusters.
2. True chains. A sequence of small revisions (v0 → v1 → … → v7) links versions whose ends have drifted apart.

![Two document clusters linked only within themselves until (b, r) is loosened from (9, 13) to (64, 2): two low-similarity edges through bridge node B (J = 0.35 and 0.30) merge both clusters into one component even though J(d3, d8) = 0.04, and verifying each edge with Ĵ ≥ 0.8 cuts the bridge and restores the two clusters]({{ '/assets/blog/minhash-lsh-deduplication/chaining-trap.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the animation: two separate groups of near-duplicates (blue and green) are linked only within each group. When the bands are made too loose, two weak links through document B appear, and the clustering step merges both groups into one red cluster, even though d3 and d8 have almost nothing in common. Checking each link before it is used removes the weak links, and the two groups separate again.*

**Edge verification** keeps an edge only if $$\hat J \ge s^\star$$ on the full signature, which removes false bridges. The **member-vs-kept check** removes a document only if it resembles the document actually kept, which handles true chains. The evaluation counts **content lost**: removed documents whose true $$J$$ to the kept document is below 0.8.

### Clustering with Union-Find and measuring lost content

```python
def union_find(n: int, ii: np.ndarray, jj: np.ndarray) -> np.ndarray:
    """Connected components; the smallest index in each component is its root (the doc we keep)."""
    parent = list(range(n))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving keeps the trees shallow
            x = parent[x]
        return x
    for i, j in zip(ii.tolist(), jj.tolist()):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(x) for x in range(n)])

def dedup(ii: np.ndarray, jj: np.ndarray, check_kept: bool, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Removed-mask and roots. With check_kept, a member is dropped only if Ĵ(member, kept doc) >= s*."""
    root = union_find(N, ii, jj)
    removed = root != np.arange(N)
    if check_kept:
        m = np.flatnonzero(removed)
        removed[m] = (sig[m, :cols] == sig[root[m], :cols]).mean(axis=1) >= S_STAR
    return removed, root

def report(name: str, removed: np.ndarray, root: np.ndarray) -> None:
    """'Content lost' = a removed doc whose true J to the doc we kept is below s*."""
    m = np.flatnonzero(removed)
    inter = np.asarray(X[m].multiply(X[root[m]]).sum(axis=1)).ravel()
    j_kept = inter / (set_sizes[m] + set_sizes[root[m]] - inter)
    print(f"{name:<36} removed {len(m):>5,} | content lost {(j_kept < S_STAR).sum():>5,} | worst J to kept doc {j_kept.min():.2f}")

ref_root = union_find(N, gt_i[gt_J >= S_STAR], gt_j[gt_J >= S_STAR])
report("brute force: all true J >= 0.8 edges", ref_root != np.arange(N), ref_root)
for b, r in [(64, 2), (BANDS, ROWS)]:
    keys, _ = lsh_candidates(sig, b, r)
    ii, jj = keys // N, keys % N
    ok = (sig[ii, :b * r] == sig[jj, :b * r]).mean(axis=1) >= S_STAR
    print(f"-- (b, r) = ({b}, {r}): {len(keys):,} candidate pairs, {(~ok).sum():,} fail the Ĵ >= {S_STAR} check")
    report("   no verification", *dedup(ii, jj, False, b * r))
    report("   verify each edge", *dedup(ii[ok], jj[ok], False, b * r))
    report("   verify edge + member vs kept doc", *dedup(ii[ok], jj[ok], True, b * r))

removed_final, _ = dedup(ci[verified], cj[verified], True, BANDS * ROWS)
print(f"\nfinal: removed {removed_final.sum():,} / {N:,} docs ({removed_final.mean():.1%}), {n_words[removed_final].sum() / n_words.sum():.1%} of words")
print("removed by kind:", dict(Counter(kind[removed_final]).most_common()))
```
```text
brute force: all true J >= 0.8 edges removed 2,352 | content lost    38 | worst J to kept doc 0.51
-- (b, r) = (64, 2): 513,539 candidate pairs, 382,071 fail the Ĵ >= 0.8 check
   no verification                   removed 3,728 | content lost 2,197 | worst J to kept doc 0.00
   verify each edge                  removed 2,356 | content lost    63 | worst J to kept doc 0.42
   verify edge + member vs kept doc  removed 2,310 | content lost    22 | worst J to kept doc 0.72
-- (b, r) = (9, 13): 129,547 candidate pairs, 41 fail the Ĵ >= 0.8 check
   no verification                   removed 2,326 | content lost    57 | worst J to kept doc 0.53
   verify each edge                  removed 2,305 | content lost    35 | worst J to kept doc 0.63
   verify edge + member vs kept doc  removed 2,282 | content lost    14 | worst J to kept doc 0.72

final: removed 2,282 / 10,000 docs (22.8%), 23.1% of words
removed by kind: {'template': 1067, 'clone': 800, 'original': 235, 'chain': 134, 'near-dup': 46}
```

Without verification, loose LSH performs poorly. $$(64, 2)$$ yields 513,539 candidates, of which 382,071 fail the $$\hat J$$ check. Union-Find merges them regardless, and the content of 2,197 documents is lost; the worst case shares essentially nothing with the document that was kept.

Edge verification repairs most of this, reducing the loss for loose LSH to 63 documents. Tuned $$(9, 13)$$ LSH produces only 41 failing candidates to begin with and loses 57 documents, or 35 with verification.

Exact edges still chain. Brute-force $$J \ge 0.8$$ edges lose 38 documents to transitive chains with no LSH error involved. The member-vs-kept check closes most of the remaining gap: $$(9, 13)$$ with both checks loses 14 documents, fewer than exact edges alone.

The final pass removes 22.8% of documents, and exactly one copy of each of the 15 templates survives. Documents labelled "original" appear among the removed because the pipeline keeps the earliest crawled copy, which may be a clone with identical content. Only 46 of the 1,409 near-duplicates are removed, a direct consequence of using 5-shingles. An edit rate $$e$$ leaves a shingle intact with probability of about $$(1 - e)^5$$, and $$J \approx f/(2 - f)$$ for a surviving fraction $$f$$. A threshold of $$J = 0.8$$ therefore corresponds to $$e \approx 2.3\%$$, and most of the 1-25% edits fall below the cutoff. Catching looser rewrites requires a lower $$s^\star$$ or a smaller $$k$$.

## Does deduplication change what a model learns?

The final experiment asks whether a model trained on the deduplicated corpus behaves differently. Both runs share the model, the initialization, the random stream and the number of training predictions; only the corpus changes.

The model is a fixed-window character MLP in the style of [Bengio et al. (2003)](https://www.jmlr.org/papers/v3/bengio03a.html), which reads 32 characters and predicts the next one. Recurrent and attention models were more than 10× slower on the available CPU, and the question concerns the data, so a simple architecture is sufficient. Generalization is measured as bits per character on 200 fresh unique documents. Memorization is measured on the 25 most-copied passages, using bits per character and greedy continuation (the number of characters, out of 50, generated correctly before the first mistake).

The experiment is deliberately small. It can show the direction of the effect, but not its magnitude at scale.

### The model, the corpora and the probes

```python
text_raw = "\n".join(" ".join(d) for d in docs)
text_dedup = "\n".join(" ".join(docs[i]) for i in np.flatnonzero(~removed_final))
text_heldout = "\n".join(" ".join(make_doc(np.random.default_rng(1000 + k))) for k in range(200))  # fresh unique docs
chars = sorted(set(text_raw + text_heldout)); stoi = {c: i for i, c in enumerate(chars)}
encode = lambda t: torch.tensor([stoi[c] for c in t], dtype=torch.long)
data_raw, data_dedup, data_heldout = encode(text_raw), encode(text_dedup), encode(text_heldout)
CTX = 32  # characters of context the model sees

class CharMLP(nn.Module):
    """Fixed-window neural LM (Bengio et al., 2003 style): embed CTX chars, 2-layer MLP, predict the next char."""
    def __init__(self, vocab: int, emb: int = 16, hidden: int = 384) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.net = nn.Sequential(nn.Linear(CTX * emb, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, vocab))
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, CTX) -> logits (B, vocab)
        return self.net(self.emb(x).flatten(1))

def windows(data: torch.Tensor, starts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return data[starts[:, None] + torch.arange(CTX)], data[starts + CTX]

@torch.no_grad()
def bits_per_char(model: CharMLP, data: torch.Tensor) -> float:
    x, y = windows(data, torch.arange(len(data) - CTX))
    return F.cross_entropy(model(x), y).item() / np.log(2)

probe_text = [" ".join(docs[np.flatnonzero(family == f)[0]]) for f in np.argsort(fam_sizes)[::-1][:25]]  # 25 most-copied
probes = [(t[40:40 + CTX], t[40 + CTX:40 + CTX + 50]) for t in probe_text]

@torch.no_grad()
def memorization(model: CharMLP) -> tuple[float, float, int]:
    """Bits/char on the most-copied passages, plus greedy continuation of 50 chars after each prompt:
    mean chars correct before the first mistake, and number of fully verbatim continuations."""
    bpc = float(np.mean([bits_per_char(model, encode(t)) for t in probe_text]))
    ctx = torch.stack([encode(p) for p, _ in probes]); gen = []
    for _ in range(50):
        nxt = model(ctx).argmax(-1)
        gen.append(nxt); ctx = torch.cat([ctx[:, 1:], nxt[:, None]], 1)
    wrong = torch.stack(gen, 1) != torch.stack([encode(c) for _, c in probes])
    matched = torch.where(wrong.any(1), wrong.int().argmax(1), torch.tensor(50))  # index of first mistake
    return bpc, matched.float().mean().item(), int((matched == 50).sum())

print(f"vocab {len(chars)} chars | params {sum(p.numel() for p in CharMLP(len(chars)).parameters()):,}")
print(f"raw {len(data_raw):,} chars | dedup {len(data_dedup):,} chars | held-out {len(data_heldout):,} chars")
print(f"probe prompt {probes[0][0]!r} -> continuation {probes[0][1]!r}")
```
```text
vocab 28 chars | params 356,060
raw 4,691,471 chars | dedup 3,646,225 chars | held-out 97,492 chars
probe prompt ' cookies or manage your choices ' -> continuation 'below. by continuing to browse you agree to our us'
```

The model has 356,060 parameters, and deduplication removed 22% of the characters. The sample probe is cookie-banner text that the raw corpus repeats hundreds of times.

### Training both models on the same budget

Each model sees 768,000 next-character predictions, less than one epoch of either corpus. Any difference therefore reflects how much of each batch consists of repeated text, and multi-epoch overfitting cannot explain it.

```python
STEPS, BATCH = 3000, 256

def train(data: torch.Tensor) -> tuple[CharMLP, list[float]]:
    torch.manual_seed(SEED); model = CharMLP(len(chars))
    gen = torch.Generator().manual_seed(SEED)  # identical init and sampling stream for both corpora
    opt = torch.optim.Adam(model.parameters(), lr=2e-3); curve = []
    for step in range(1, STEPS + 1):
        x, y = windows(data, torch.randint(0, len(data) - CTX, (BATCH,), generator=gen))
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            curve.append(bits_per_char(model, data_heldout))
    return model, curve

print(f"budget per model: {STEPS} steps x {BATCH} = {STEPS * BATCH:,} next-char predictions")
curves = {}
for name, data in [("raw", data_raw), ("dedup", data_dedup)]:
    t0 = time.perf_counter()
    model, curves[name] = train(data)
    bpc, matched, exact = memorization(model)
    print(f"{name:>5}: held-out {curves[name][-1]:.3f} bits/char | most-copied passages {bpc:.3f} bits/char | "
          f"greedy continuation {matched:.1f}/50 chars correct, {exact}/{len(probes)} verbatim | {time.perf_counter() - t0:.0f} s")

plt.figure(figsize=(6, 3.6))
for name, curve in curves.items():
    plt.plot(np.arange(500, STEPS + 1, 500), curve, "o-", label=name)
plt.xlabel("training step"); plt.ylabel("held-out bits per char (unseen unique docs)"); plt.legend()
plt.title("Same token budget: raw vs deduplicated corpus")
plt.show()
```
```text
budget per model: 3000 steps x 256 = 768,000 next-char predictions
  raw: held-out 0.673 bits/char | most-copied passages 0.362 bits/char | greedy continuation 11.8/50 chars correct, 2/25 verbatim | 86 s
dedup: held-out 0.660 bits/char | most-copied passages 3.361 bits/char | greedy continuation 1.6/50 chars correct, 0/25 verbatim | 83 s
```
![Output of cell 11]({{ '/assets/blog/minhash-lsh-deduplication/cell-11-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the figure: both curves show how well each model predicts new documents it has never seen, in bits per character (lower is better), as training progresses. The deduplicated model (orange) is slightly ahead at every checkpoint, with the largest gap early in training. The difference is small, and with a single run it is suggestive rather than conclusive.*

The memorization gap is large. On the most-copied passages, the raw model needs 0.362 bits per character and the deduplicated model 3.361. The raw model continues 11.8 characters correctly on average (2 of 25 passages verbatim), against 1.6 for the deduplicated model. Most of the boilerplate vocabulary never appears in ordinary documents, so for the deduplicated model these passages are close to unseen text. A few hundred copies turned rare text into the most-rehearsed text in the corpus, consistent with what [Kandpal et al. (2022)](https://arxiv.org/abs/2202.06539) observed at scale.

Generalization changes much less: 0.660 against 0.673 bits per character on unseen documents. The deduplicated model leads at every checkpoint, most clearly early in training, which is consistent with [Lee et al. (2022)](https://arxiv.org/abs/2107.06499). A single run of a small model cannot establish a generalization gain, however, and none is claimed here.

## What MinHash misses

MinHash asks whether two *whole documents* share most of their phrases. Two kinds of redundancy fall outside that question.

**Shared passages inside different documents.** Two unrelated 1,000-word articles that end with the same 60-word licence footer have $$J \approx 0.03$$, yet a model trained on a million such pages sees the footer a million times. Exact substring deduplication with a **suffix array** ([Manber & Myers, 1993](https://doi.org/10.1137/0222058)) catches this case. When every suffix of the concatenated corpus is sorted, any repeated substring becomes a shared prefix of *adjacent* suffixes. For `banana`, the sorted suffixes are `a`, `ana`, `anana`, `banana`, `na`, `nana`, and the repeat `ana` appears in the neighbours `ana` and `anana`. One $$O(n \log n)$$ sort followed by a linear scan finds every repeated span of at least 50 tokens. [Lee et al. (2022)](https://arxiv.org/abs/2107.06499) used this method to delete the repeated *span* while keeping the documents.

**Same meaning, different words.** "The fox crossed the river quietly" and "Quietly, a fox made its way over the stream" have $$J = 0$$, but a text encoder places them close together in embedding space. **SemDeDup** ([Abbas et al., 2023](https://arxiv.org/abs/2303.09540)) embeds every document, runs $$k$$-means so that comparisons stay within clusters, and removes near-identical embeddings by cosine similarity. The cost is an embedding pass over the entire corpus, and the definition of "redundant" is set by the encoder.

![The three-layer dedup stack: exact substring dedup with suffix arrays, then fuzzy document dedup with MinHash LSH and Union-Find (this post's code), then semantic dedup with SemDeDup, each annotated with what it catches and what it misses]({{ '/assets/blog/minhash-lsh-deduplication/three-layer-stack.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the figure: the corpus passes through three stages from left to right, and each stage hands a cleaner corpus to the next. Exact substring removal deletes repeated passages such as shared footers. MinHash deduplication, the method built in this article, removes near-identical documents. Semantic deduplication removes documents that say the same thing in different words. Each box lists what its stage catches and what it lets through.*

## Deduplication at web scale and beyond text

At $$10^{10}$$ documents, the stages of the pipeline have very different costs:

1. Shingling and MinHash. Each document is processed independently, so this stage parallelizes easily.
2. The shuffle. Each document emits $$b$$ records of the form (band key → document id), and records with equal keys must meet on one machine. With $$b = 9$$ and 16-byte records, this amounts to about 1.4 TB of network traffic, and moving it takes longer than the hashing itself.
3. Buckets. The skew returns here: a single cookie-banner key can place millions of documents on one machine. Pipelines emit star edges, cap giant buckets, or strip boilerplate beforehand.
4. Connected components. Distributed label propagation needs a number of rounds proportional to the graph's diameter, and long chains make that diameter large.

![Distributed MinHash LSH dedup in three stages: per-document shingling and MinHash in parallel, a cross-document shuffle into skewed buckets that emit star edges (the bottleneck), and a distributed connected-components graph stage that verifies edges and keeps one document per component]({{ '/assets/blog/minhash-lsh-deduplication/petabyte-pipeline.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*About the figure: the work splits into three stages. The first processes each document on its own and parallelizes easily. The second, outlined in orange, must bring matching band keys together from every machine, and it is limited by network traffic and by a few very large buckets. The third links the candidate pairs into clusters across all machines and keeps one document from each cluster.*

For the same reason, the choice between CPU and GPU matters less than it might appear. MinHash runs well on GPUs (NVIDIA's [NeMo Curator](https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/fuzzy.html) provides an implementation); the difficult parts are the shuffle, the skewed keys and the graph.

More deduplication is also not automatically better. [FineWeb](https://arxiv.org/abs/2406.17557) found that *global* MinHash across 96 snapshots removed up to 90% of the oldest snapshots for only a modest gain, and the 10% that was kept was *worse* than the data removed. Deduplicating each snapshot separately scored better. [Nemotron-CC](https://arxiv.org/abs/2412.02595), by contrast, argues for global deduplication. The open question is the right scope for deduplication.

**Beyond text.** Driving fleets record long stretches of near-identical highway cruising, and teleoperation logs accumulate many frames of an idle gripper. Replacing shingles with windows of frames and Jaccard with cosine similarity in an embedding space, the same reweighting argument applies: collapsing the redundant tail directs more of the gradient toward rare events such as near-misses, occlusions and failed grasps.

## Trade-offs and takeaways

| Parameter | Increase it | Decrease it |
|---|---|---|
| Shingle size $$k$$ | Fewer chance overlaps; one edit breaks up to $$k$$ shingles | Catches looser rewrites; more common-phrase overlap |
| Signature length $$m$$ | Error $$\sqrt{J(1-J)/m}$$ shrinks | Cheaper, noisier |
| Rows per band $$r$$ | Steeper curve, shifted right: fewer FPs, more misses | More candidates and bridges |
| Bands $$b$$ | Curve shifts left: fewer misses, more shuffle | Less shuffle, more misses |
| Cutoff $$s^\star$$ | Removes only near-verbatim copies | Removes more, risks distinct content |

Failure modes to plan for:

- Unverified candidates chain. Verifying each edge before a union reduced content lost from 2,197 documents to 63 in this experiment.
- True chains survive exact edges, so removed documents should be compared with the document that is kept.
- A few mega-buckets produce most of the pairs and need a memory budget of their own.
- The removal rate says little about quality; deduplication should be judged by downstream model quality.

In summary, web repetition is skewed, the skew pulls both training and memorization toward boilerplate, and MinHash with LSH banding is a tunable step function that removes it in $$O(N)$$, provided candidates are verified before they are merged. Variants such as SimHash, b-bit, weighted and one-permutation MinHash change the constants while leaving the argument intact.

## Where the field is now

Recent work treats deduplication as a weighting decision, which is the framing this article started from.

- [FineWeb2 (Penedo et al., 2025)](https://arxiv.org/abs/2506.20920) deduplicates per language and then upsamples documents according to the size of their duplicate cluster ("rehydration"), treating duplication as a quality signal.
- [SoftDedup (He et al., 2024)](https://arxiv.org/abs/2407.06654) down-weights frequent data instead of deleting it and needs at least 26% fewer training steps for comparable perplexity. It applies the $$w_i$$ reweighting from the skew section directly.
- Cheaper indexes are emerging. [DCLM (Li et al., 2024)](https://arxiv.org/abs/2406.11794) finds a Bloom-filter method within 0.2 points of MinHash and easier to scale, and [LSHBloom (Khan et al., 2024)](https://arxiv.org/abs/2411.04257) reports deduplication 12× faster and using 18× less disk than MinHash LSH on peS2o.

## Conclusion

Removing duplicates from training data is mainly a way of correcting its proportions. Web text repeats itself unevenly, and a handful of heavily copied pages can claim a disproportionate share of every gradient update and of what a model memorizes. MinHash makes the similarity of two documents measurable with a short fingerprint, and LSH banding turns that measurement into a threshold whose behaviour can be derived on paper and confirmed on real counts. In the experiments here, the predicted S-curve matched the measured candidate rates, verification proved essential to avoid merging unrelated documents, and a small language model trained on the deduplicated corpus memorized the most-copied passages far less while generalizing at least as well.

The same reasoning carries beyond the specific numbers. The choice of shingle size, bands and rows determines which kinds of redundancy are caught and which are missed, and no single setting removes everything: exact substring matching and semantic methods cover the cases that MinHash cannot. Current practice increasingly treats deduplication as a weighting decision, and its success is best judged by the quality of the model trained on the result, whatever share of the data it removes.

## Further reading

Theory:
- [Broder (1997), "On the resemblance and containment of documents"](https://doi.org/10.1109/SEQUEN.1997.666900): the original MinHash paper.
- [Broder, Charikar, Frieze & Mitzenmacher (2000), "Min-Wise Independent Permutations"](https://doi.org/10.1006/jcss.1999.1690): when hash families can stand in for random permutations.
- [Leskovec, Rajaraman & Ullman, *Mining of Massive Datasets*, ch. 3](http://www.mmds.org/mmds/v2.1/ch03-lsh.pdf): shingling, MinHash and banding, with exercises.

Why deduplication matters:
- [Lee et al. (2022), "Deduplicating Training Data Makes Language Models Better"](https://arxiv.org/abs/2107.06499): MinHash and suffix-array deduplication of C4, with the memorization and efficiency results.
- [Kandpal et al. (2022)](https://arxiv.org/abs/2202.06539) and [Carlini et al. (2023)](https://arxiv.org/abs/2202.07646): how memorization scales with duplicate count.
- [Hernandez et al. (2022)](https://arxiv.org/abs/2205.10487) and [Muennighoff et al. (2023)](https://arxiv.org/abs/2305.16264): skewed repetition versus uniform repetition.

Modern pipelines:
- [RefinedWeb (Penedo et al., 2023)](https://arxiv.org/abs/2306.01116), [FineWeb (Penedo et al., 2024)](https://arxiv.org/abs/2406.17557) and [Dolma (Soldaini et al., 2024)](https://arxiv.org/abs/2402.00159): how deduplication fits into full web-data pipelines.
- [SemDeDup (Abbas et al., 2023)](https://arxiv.org/abs/2303.09540): embedding-based deduplication, which removes 50% of LAION-440M with minimal performance loss.
