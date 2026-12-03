---
layout: post
title: "The Sensor That Doesn't Exist: How a Digital Twin Estimates Wear Its Sensors Can't Measure"
date: 2026-12-03 09:00:00+0530
description: How a digital twin of a heated metal rod estimates wear that its three temperature sensors cannot measure, and what neural operators add, with fair speed tests against classical solvers.
tags: digital-twins neural-operators kalman-filter control physics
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

Machines rarely stay the way they were designed. Bearings loosen, pipes clog, surfaces corrode, and the simulation that matched a machine on its first day in service matches it a little less every month. Anyone responsible for running such a machine eventually runs into the same difficulty. The drawings and simulations describe the machine that was built, while the decisions concern the machine as it is now.

A digital twin is an attempt to close that gap. It runs alongside a physical object, reads its sensors, keeps revising its picture of the object's condition, and uses that picture to decide what the object should do next. The term comes from engineering, but the ingredients will look familiar to anyone who works in machine learning: a hidden state, a stream of noisy observations, a model of how the state evolves, and a decision to be made at every step.

What makes a good twin hard to build is that its requirements pull against each other. The model inside it has to be accurate, yet also fast enough to try dozens of options before each decision. On large problems, detailed physics solvers can take hours for a single run. Neural networks can be trained to stand in for them, but away from their training data they can be badly wrong while looking perfectly reasonable, and on small problems a well-chosen solver may be faster. And even a flawless model drifts out of date if the object keeps wearing out and nobody tells it.

The pages below work through that tension on an example small enough to run on a laptop processor in under ten minutes: a heated metal rod that slowly loses its ability to spread heat. Along the way they cover where the cost of physics comes from, how neural networks can learn physics and where they fail, and how three noisy sensors can be used to estimate a kind of wear that none of them measures. Some Python, basic calculus and probability, and a general familiarity with neural networks are all that is assumed. The code, results and animation scripts are in a [companion repository](https://github.com/Neelesh-Gupta/digital-twin-wear-estimation).

## What is a digital twin?

A digital twin is a computational model of one particular physical object, kept up to date with data from that object and used to make decisions about it. Most of the meaning sits in the word *particular*. A simulation of an engine type describes every engine of that type equally well. The digital twin of engine number 4071 describes that single engine, including whatever wear it has picked up over its own life.

Three things are needed to build one. There has to be a physical object, whether an engine, a bridge, a factory line or a metal rod. There has to be a model that can predict how the object will behave. And there has to be a connection between the two that works in both directions, so that sensor readings reach the model and the model's decisions reach the object.

The idea is about two decades old. [Fuller et al. (2019)](https://arxiv.org/abs/1911.01276) trace the terminology to a presentation by Michael Grieves in 2003, and a [2012 paper on future NASA and U.S. Air Force vehicles](https://ntrs.nasa.gov/citations/20120008178) describes a simulation tied so closely to its vehicle that it would "mirror the life of its flying twin". Since then the name has been used loosely. Fuller and colleagues, building on work by Kritzinger et al., separate three levels according to how data moves between the object and the model:

| Level | From object to model | From model to object | Illustration: an engine |
|---|---|---|---|
| Digital model | No automatic flow | No automatic flow | A design simulation on an engineer's desk |
| Digital shadow | Automatic | No automatic flow | A dashboard that follows the live engine |
| Digital twin | Automatic | Automatic | A system that follows the live engine and adjusts its controls |

By this test, many systems described as twins are really models or shadows. The same survey also lists as a misconception the belief that a twin must be an exact 3D model. A list of 64 temperatures can be at the heart of a twin, as the rod will show, provided that it is connected to a real object in both directions.

For a reader coming from machine learning, the quickest way in is to translate. The true condition of the object is a hidden state, and the sensors give partial, noisy observations of it. The model is a dynamics model, or world model, that predicts the next state from the current state and an action. Folding new readings into the model's estimate, which engineers call *data assimilation*, can be seen as Bayesian inference carried out online. Wear is a hidden parameter that drifts over time, and choosing the next action is a matter of planning or of a learned policy. [Kapteyn, Pretorius and Willcox (2020)](https://arxiv.org/abs/2012.05841) put the relationship between an object and its twin on a mathematical footing, by writing them as coupled dynamical systems that interact through observations and control inputs.

Their example also shows what the abstractions look like in practice. The object is an unmanned aircraft. Its hidden state is the health of its structure, expressed as the percentage of stiffness lost in two regions. In a simulated mission, simulated strain sensors supply the observations, and the twin has to decide how tightly the aircraft may turn. A turn at 3g is sharper but loads the structure more than a turn at 2g, so the right answer depends on damage that cannot be seen directly.

Day to day, then, a twin goes around a loop. It reads the sensors, compares them with what it expected, and revises its estimate of the object's condition. It simulates what would happen under several possible actions, picks the best one that is still safe, and sends it to the object. Then it does the same again, for as long as the object stays in service.

## How digital twins go beyond simulations

Most digital twins contain a simulation, so the two are easy to confuse. The difference lies in what happens after the simulation has been built. A conventional simulation is given a set of assumptions and left to run. [IBM's overview](https://www.ibm.com/think/topics/digital-twin) draws the same line: a simulation plays out scenarios fixed in advance, while a twin follows the real conditions as they change. Several practical advantages follow from that.

The first is that a twin can stay accurate. An error in a simulation's starting assumptions stays in the simulation, and if the real object changes, the gap widens. A twin sees the gap in its sensor readings and can correct it, provided it adjusts the quantity that really changed. The last experiment shows what happens when it adjusts the wrong one. The second is that a twin describes an individual. Two identical pumps installed on the same day will age differently, and while a simulation treats them alike, each twin carries the history of its own pump. A twin can also estimate what its sensors do not measure. No sensor on the rod used below reports wear, yet wear can be estimated from how the temperature readings depart from the prediction. Finally, a twin can act. A simulation informs a person who may change something later. A twin feeds its decision straight back to the object and sees the result in the next reading.

None of this makes simulations obsolete. A twin needs a physical object, sensors and a reliable connection, which usually makes it the more expensive of the two, and it inherits the errors of the model inside it. When an object exists only as a design, or when a question is asked once, a simulation is usually the better tool. A twin earns its cost when an object runs for a long time, changes while it runs, and has to be controlled throughout.

## The running example: a rod that wears out

The object in what follows is a metal rod of length 1, in made-up units. Both ends are held cold at temperature 0 and a single heater warms the middle. Three sensors, at about 0.20, 0.51 and 0.78 along the rod, report the temperature with a little noise. How quickly heat moves along the rod is set by its *heat-spread rate* $$\alpha$$ (alpha), and during the experiment $$\alpha$$ quietly falls from 0.10 to 0.04. That fall stands in for wear, and the twin is never told about it.

![Two panels of peak temperature against time. Without sensor feedback, the simulation stays near 0.9 while the real rod climbs past 2. With feedback from three sensors, the corrected model stays with the real rod.]({{ '/assets/blog/digital-twin-wear-estimation/open-vs-closed.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 1. What sensor feedback changes. The white line is the real rod, which grows hotter as it wears out. In the top panel, the simulation (orange) receives no data and keeps assuming the rod is new, so its prediction stays flat while the truth moves away. In the bottom panel, the model (blue) is corrected by three sensors and stays with the real rod. Both use the same heater settings. This is the sensing half of a digital twin; control is added near the end.*

Two short equations describe the whole arrangement:

$$z_{t+1} = f(z_t, q_t) + w_t$$

$$y_t = h(z_t) + v_t$$

Here $$z_t$$ is the *state* at step $$t$$, made up of the temperature at 64 points along the rod together with $$\log\alpha$$ (the logarithm keeps $$\alpha$$ above zero). The heater strength $$q_t$$ is the only thing that can be controlled. The model $$f$$ moves the state forward by one step, and $$w_t$$ collects everything the model leaves out, including the wear. The second equation says what the sensors see: $$h$$ picks out three points of the state, $$v_t$$ is sensor noise, and $$y_t$$ is the resulting set of three readings.

Geometrically, the state is a single point in a space with 65 directions, one for each number. A simulation traces one fixed path through that space. A twin's path is tugged back toward the sensor readings at every step.

Wear matters here because heat can leave only through the cold ends. If it spreads more slowly, it piles up in the middle. For a rod of length $$L$$ heated evenly with strength $$q$$ (in units where the heat capacity is 1), the temperature settles at a peak of

$$u_{\text{peak}} = \frac{q L^2}{8\alpha}$$

The heater in this example is concentrated in the middle, which changes the factor 1/8 but not the dependence on $$1/\alpha$$. As $$\alpha$$ drops from 0.10 to 0.04, the same heater setting therefore leads to a final temperature 2.5 times higher.

![The loop in two rows. Top, the real world: the heater warms the rod and three sensors read it. Bottom, the digital twin: the correction step updates temperature and wear, the fast model predicts, and the planner sends a heater setting back.]({{ '/assets/blog/digital-twin-wear-estimation/twin-loop.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 2. The complete loop, with the real world in green and the digital twin in blue. The heater warms the rod and the sensors measure it. The correction step (yellow) updates the twin's estimates of temperature and wear, the fast model predicts what each option would do, and the planner sends the chosen setting back to the heater.*

The code is written as Jupyter notebook cells and was tested with Python 3.11.9 and torch 2.13.0. The first cell loads the libraries and fixes the random seed; timings will still vary a little from run to run.

```python
%pip install -q "torch==2.13.0" "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
import time
import numpy as np
import scipy
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.fft import dst, idst, dstn, idstn
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter

SEED = 0
torch.manual_seed(SEED)
torch.set_num_threads(4)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, GRAY = "#33322e", "#8a8984"
plt.rcParams.update({
    "figure.figsize": (7.5, 4.2), "figure.dpi": 110, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "lines.linewidth": 2, "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
})
print(f"torch {torch.__version__} | numpy {np.__version__} | scipy {scipy.__version__} | seed {SEED}")
```
```text
torch 2.13.0+cpu | numpy 2.3.3 | scipy 1.16.2 | seed 0
```

## Why physics can be slow

How expensive is it to simulate physics properly? In one [public collection of car airflow simulations](https://arxiv.org/abs/2408.11969), each car needed about 160 million grid cells, and a typical run took around 40 hours on 1,536 processor cores. No controller could try 50 plans at that price. The rod is vastly simpler, but it is enough to show where the cost comes from.

Heat flows from hot to cold, so a point that is hotter than its neighbours cools down and a colder one warms up. To turn that into an equation, consider one thin slice of the rod, from $$x$$ to $$x + \Delta x$$, and write $$u(x,t)$$ for the temperature. In the same units, heat flows to the right at a rate $$-\alpha\, \partial u/\partial x$$: downhill, and faster where the slope is steeper. The slice gains what flows in, loses what flows out, and receives whatever the heater supplies:

$$\frac{\partial u}{\partial t} = \frac{\text{flow in} - \text{flow out}}{\Delta x} + q\,b(x)$$

Making the slice thinner and thinner gives the *heat equation*,

$$\frac{\partial u}{\partial t} = \alpha\, \frac{\partial^2 u}{\partial x^2} + q\, b(x)$$

in which $$b(x)$$ is the fixed shape of the heater (`heater(n)` in the code) and $$q$$ its strength. The second derivative has a simple geometric reading, since it measures how much the temperature curve bends. Where the curve forms a hill it bends downward and sinks, where it forms a valley it bends upward and rises, and where it is straight it stays put unless the heater is on.

Curves with many wiggles bend strongly and flatten fast, which leads to a useful shortcut. A single sine wave with $$k$$ bumps, $$\sin(k\pi x)$$, keeps its shape under the heat equation and only fades:

$$a_k(t) = a_k(0)\, e^{-\alpha k^2 \pi^2 t}$$

where $$a_k$$ is the height of wave $$k$$. With $$\alpha = 0.1$$ and one step of 0.05, the first wave loses about 5% of its height and the eighth about 96%. Because any temperature profile on the grid is a sum of such waves, it can be split into waves, faded one wave at a time (with the heater's share added to each wave), and reassembled. That is what `wave_step` does, and it provides the reference answer for the rod experiments that follow. (The PINN is checked against the same fading formula, and the 2D plate, which has no such shortcut, uses a different reference.) The neural operator introduced later is built on the same idea.

Most equations have no such shortcut and have to be stepped forward numerically. The basic (explicit) solver cuts the rod into pieces of width $$\Delta x$$, and at each time step $$\Delta t$$ it moves every point toward its neighbours. If the step is too long, a point overshoots, overshoots further on the way back, and the solution blows up. The fastest zigzag wave is multiplied at each step by roughly

$$1 - \frac{4\alpha\,\Delta t}{\Delta x^2}$$

and for the solution to stay stable this factor must not fall below $$-1$$. That gives the limit

$$\Delta t \le \frac{\Delta x^2}{2\alpha}$$

so halving the spacing forces four times as many steps. (The code uses 0.4 in place of 1/2, as a safety margin.)

![A grid of position against time filled cell by cell for 16, 32 and 64 points, with bars showing that the relative number of time steps grows from 4 to 16 to 64.]({{ '/assets/blog/digital-twin-wear-estimation/solver-race.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 3. Why fine grids are expensive. Each small cell is one temperature update, with position running across and time running upward. Every time the number of points doubles, the solver needs four times as many time steps to cover the same period. The step counts in the bars are scaled down for display.*

The fast (implicit) solver escapes this limit by asking a different question: which set of temperatures at the next moment would satisfy the equation? Answering it means solving for all the points together, but every wave then shrinks no matter how long the step is. Long steps become safe, at the price of some error. The next cell builds the exact step and both solvers and times the solvers on 50 rods.

```python
def points(n: int) -> np.ndarray:
    """n evenly spaced points inside a rod of length 1 (both ends are held at 0)."""
    return np.arange(1, n + 1) / (n + 1)

def heater(n: int) -> np.ndarray:
    """One heater with a fixed bump shape in the middle of the rod."""
    return np.exp(-((points(n) - 0.5) / 0.15) ** 2)

def wave_step(u: np.ndarray, alpha: np.ndarray, q: np.ndarray, dt: float = 0.05) -> np.ndarray:
    """Exact step: split into sine waves, let each one fade on its own, add them back up."""
    n = u.shape[-1]
    rate = -np.multiply.outer(np.atleast_1d(alpha), (np.arange(1, n + 1) * np.pi) ** 2)
    heat = np.multiply.outer(np.atleast_1d(q), heater(n))
    waves = np.exp(rate * dt) * dst(u, type=1) + np.expm1(rate * dt) / rate * dst(heat, type=1)
    return idst(waves, type=1)

def basic_step(u: np.ndarray, alpha: float, q: float, dt: float = 0.05) -> tuple[np.ndarray, int]:
    """Basic (explicit) solver: cheap steps, but they must be tiny or the answer explodes."""
    n = u.shape[-1]
    dx = 1 / (n + 1)
    steps = int(np.ceil(dt / (0.4 * dx**2 / alpha)))
    u = np.pad(u, ((0, 0), (1, 1)))
    for _ in range(steps):
        bend = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / dx**2
        u[:, 1:-1] += dt / steps * (alpha * bend + q * heater(n))
    return u[:, 1:-1], steps

def fast_step(u: np.ndarray, alpha: float, q: float, dt: float = 0.05, steps: int = 10) -> np.ndarray:
    """Fast (implicit) solver: solves for the next step directly, so big steps are safe."""
    n = u.shape[-1]
    c = alpha * dt / steps * (n + 1) ** 2
    bands = np.array([np.full(n, -c), np.full(n, 1 + 2 * c), np.full(n, -c)])
    u = u.T
    for _ in range(steps):
        u = solve_banded((1, 1), bands, u + dt / steps * q * heater(n)[:, None])
    return u.T

def best_ms(run, repeats: int = 5) -> float:
    """Fastest of a few runs, in milliseconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return 1000 * min(times)

rng = np.random.default_rng(SEED)
print("50 rods, one step of 0.05, alpha = 0.1, heater strength 1")
for n in (64, 128, 256, 512):
    u = sum(rng.normal(size=(50, 1)) / k * np.sin(k * np.pi * points(n)) for k in range(1, 9))
    exact = wave_step(u, np.full(50, 0.1), np.full(50, 1.0))
    basic, steps = basic_step(u, 0.1, 1.0)
    err = lambda v: np.linalg.norm(v - exact) / np.linalg.norm(exact)
    print(f"{n:3d} points | basic: {steps:4d} steps, {best_ms(lambda: basic_step(u, 0.1, 1.0), 2):6.1f} ms, error {err(basic):.2%}"
          f" | fast: 10 steps, {best_ms(lambda: fast_step(u, 0.1, 1.0)):4.1f} ms, error {err(fast_step(u, 0.1, 1.0)):.2%}")
```
```text
50 rods, one step of 0.05, alpha = 0.1, heater strength 1
 64 points | basic:   53 steps,    2.8 ms, error 0.10% | fast: 10 steps,  1.0 ms, error 0.96%
128 points | basic:  209 steps,   30.4 ms, error 0.02% | fast: 10 steps,  2.0 ms, error 0.74%
256 points | basic:  826 steps,  205.3 ms, error 0.01% | fast: 10 steps,  3.6 ms, error 1.10%
512 points | basic: 3290 steps, 1338.6 ms, error 0.00% | fast: 10 steps, 10.1 ms, error 0.75%
```

Each time the grid doubles, the basic solver's step count grows by about a factor of four, from 53 to 209, 826 and 3290. At 512 points it needs 1338.6 ms, while the fast solver finishes in 10.1 ms and takes 10 steps on every grid.

On the rod, in other words, physics is cheap and a poor choice of solver is expensive. The comparison is not entirely even, because the fast solver is off by around 1% and the basic one by at most 0.10%. On a fixed grid, the basic solver cannot trade that extra accuracy for speed, since longer steps would make it blow up. It could use a coarser grid, which this test does not try. The rods also differ from grid to grid, so the error column should not be read as a trend.

On speed alone, a learned model is worth training only where even a good solver is too slow. The rod does not need one, which makes it a good place to see how such models behave, because the right answer is always available.

## Two ways to learn physics

One family of methods trains a network to represent a single solution. Another trains a network to act as a solver. The difference turns out to matter a great deal for a twin.

### PINNs: one network per solution

A *physics-informed neural network*, or PINN ([Raissi et al., 2017](https://arxiv.org/abs/1711.10561)), takes a position and a time, $$(x, t)$$, and returns the temperature there, $$\hat u(x, t)$$. Its appeal is clearest when data is scarce. An ordinary network fits the few measurements it has and guesses the rest. A PINN is also penalized wherever its answer violates the known physical law, so the law fills the gaps.

One way to picture this is as a sheet stretched above a floor, with position along one side and time along the other. The starting temperature determines one edge of the sheet and the cold ends determine two more. Training then reshapes the rest until the slope of the sheet in time equals $$\alpha$$ times its bend in space. The loss function says the same thing:

$$\mathcal{L} = \mathcal{L}_{\text{data}} + \lambda\, \text{mean}\left[\left(\frac{\partial \hat u}{\partial t} - \alpha \frac{\partial^2 \hat u}{\partial x^2}\right)^2\right]$$

The term $$\mathcal{L}_{\text{data}}$$ measures the mismatch with known values, the squared bracket measures how badly the heat equation is violated (this rod has no heater), and $$\lambda$$ (lambda) sets the balance.

![A wavy sheet over position and time, fixed along its known edges, becomes smooth as the error in the heat equation falls to zero.]({{ '/assets/blog/digital-twin-wear-estimation/pinn-pull.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 4. How a PINN is trained, as an illustration. The sheet is the predicted temperature over position and time. Red areas violate the heat equation strongly and blue areas hardly at all. As the violation shrinks (bar on the right), the sheet settles into the correct solution. The orange edges are drawn fixed for clarity; in a real PINN they are learned too, under a strong penalty.*

In the code, `physics` is the mean squared bracket, computed with automatic differentiation, and `start + ends` is the data term with a weight of 10, which amounts to $$\lambda = 0.1$$. Apart from the starting moment, the network is never shown a temperature from inside the rod. Once trained, it is tested on the starting temperature it learned and on a new one.

```python
pinn = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
optimizer = torch.optim.Adam(pinn.parameters(), lr=3e-3)
predict = lambda x, t: pinn(torch.cat([x, t], dim=1))
start_shape = lambda x: torch.sin(np.pi * x)                       # the one starting temperature it ever sees
ALPHA = 0.1

for it in range(2001):
    x = torch.rand(300, 1, requires_grad=True)
    t = torch.rand(300, 1, requires_grad=True)
    u_x, u_t = torch.autograd.grad(predict(x, t).sum(), (x, t), create_graph=True)
    u_xx, = torch.autograd.grad(u_x.sum(), x, create_graph=True)
    physics = ((u_t - ALPHA * u_xx) ** 2).mean()                   # how badly the heat equation is broken
    x0, t0 = torch.rand(100, 1), torch.rand(100, 1)
    start = ((predict(x0, 0 * x0) - start_shape(x0)) ** 2).mean()  # match the starting temperature
    ends = (predict(0 * t0, t0) ** 2 + predict(0 * t0 + 1, t0) ** 2).mean()
    loss = physics + 10 * (start + ends)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    if it % 500 == 0:
        print(f"step {it:4d} | physics loss {physics.item():.5f} | start loss {start.item():.5f}")

x = torch.linspace(0, 1, 101)[:, None]
t = torch.full_like(x, 0.5)
with torch.no_grad():
    guess = predict(x, t)
fade = lambda k: np.exp(-ALPHA * (k * np.pi) ** 2 * 0.5)
same_start = torch.sin(np.pi * x) * fade(1)
new_start = 0.5 * torch.sin(np.pi * x) * fade(1) + 0.5 * torch.sin(2 * np.pi * x) * fade(2)
for name, truth in (("same starting temperature", same_start), ("new starting temperature", new_start)):
    print(f"error on the {name}: {((guess - truth).norm() / truth.norm()).item():.1%}")
```
```text
step    0 | physics loss 0.00484 | start loss 0.68941
step  500 | physics loss 0.00222 | start loss 0.00003
step 1000 | physics loss 0.00047 | start loss 0.00001
step 1500 | physics loss 0.00032 | start loss 0.00000
step 2000 | physics loss 0.00017 | start loss 0.00000
error on the same starting temperature: 0.2%
error on the new starting temperature: 99.7%
```

For its own rod, the network's error at time 0.5 is 0.2%, obtained from nothing but the equation, the starting temperature and the two ends. For a new starting temperature the error is 99.7%. The exact figure depends on the new start, and the one chosen here forces it close to 100%. The important part is that the network's output does not change at all. Nothing has gone wrong in training. The starting temperature is simply not one of the network's inputs, so when the rod changes the network has no way of knowing and returns its old answer. A standard PINN has to be retrained for each new starting condition. It can also be hard to train in the first place: [Krishnapriyan et al. (2021)](https://arxiv.org/abs/2109.01050) show PINNs failing to learn the relevant physics on problems only slightly more complex than the easy ones.

A twin meets a new temperature profile at every step. What it needs is a network that takes the whole profile as input.

### FNOs: one network for many rods

That is what a *Fourier neural operator*, or FNO ([Li et al., 2020](https://arxiv.org/abs/2010.08895)), provides. An *operator* is a rule that turns one whole function into another, and here it turns the temperature profile now into the profile one step later. ([DeepONet](https://arxiv.org/abs/1910.03193) is another network of this kind.)

The FNO borrows the shortcut from the previous section. The exact solution splits the profile into waves, multiplies each wave by a known number, and adds the waves back together. The FNO follows the same recipe but learns the numbers. There is a geometric reason why this is a sensible thing to learn. A rod can be described by its 64 temperatures or, equally well, by how much of each wave it contains, which amounts to describing the same point using different axes. Along the temperature axes every point affects its neighbours and one step mixes everything together. Along the wave axes, for this equation, each wave shrinks on its own.

Written out, one layer turns $$v$$ into a new $$v'$$:

$$v' = \sigma\big(\mathcal{F}^{-1}(R \cdot \mathcal{F}(v)) + W v\big)$$

The network first turns its three input profiles (temperature, heater and $$\alpha$$) into 20 numbers, called channels, at every point, and these make up $$v$$. A final layer turns the channels back into one number per point, the change in temperature, which is added to the old profile. Inside the layer, the fast Fourier transform $$\mathcal{F}$$ splits $$v$$ into waves and $$\mathcal{F}^{-1}$$ puts it back together. In between, $$R$$ multiplies each of the 12 slowest waves (the constant and the next 11) by a learned matrix and sets all others to zero. Alongside this, $$W$$ mixes the channels at each point separately, and $$\sigma$$ (sigma) is a nonlinear function, here GELU, which lets stacked layers represent nonlinear rules.

![A heat field splits into waves, the slow waves are multiplied by learned numbers, the fast ones are set to zero, and the rest are added together, beside a basic solver stepping cell by cell.]({{ '/assets/blog/digital-twin-wear-estimation/fourier-bypass.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 5. The Fourier path of an FNO layer, illustrated on a 2D plate. On the left, the temperature is split into waves, the slow ones are multiplied by learned numbers, the fast ones are set to zero, and the rest are added together. The second path W and the nonlinearity are left out, and the four multipliers are invented. On the right, the basic solver visits every cell and repeats this for the 634 time steps it needs in the plate test below; the plate is drawn here with fewer cells.*

`FourierLayer.forward` follows the formula line by line, and `RodFNO` stacks two such layers. Before the transform, the temperature and heater profiles are mirrored with their sign reversed. The FFT treats its input as a closed loop, and mirroring makes the two cold ends join up smoothly. The profile of $$\alpha$$ is mirrored without the change of sign. Nothing in the network strictly forces the ends to stay at 0. The network is trained on smooth rods with 64 points and then tested on grids it has never seen, and on rods carrying a fine ripple.

```python
class FourierLayer(nn.Module):
    """FFT, multiply the slow waves by learned numbers R, inverse FFT, plus a pointwise path."""

    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.modes = modes
        self.R = nn.Parameter(torch.randn(modes, width, width, dtype=torch.cfloat) / width)
        self.W = nn.Conv1d(width, width, 1)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        waves = torch.fft.rfft(v)
        kept = torch.zeros_like(waves)                             # the fast waves stay at zero
        kept[..., :self.modes] = torch.bmm(waves[..., :self.modes].permute(2, 0, 1), self.R).permute(1, 2, 0)
        return nn.functional.gelu(torch.fft.irfft(kept, n=v.shape[-1]) + self.W(v))

class RodFNO(nn.Module):
    """Maps (temperature, heater, wear) to the temperature one step later."""

    def __init__(self, heat_rule: bool = False, width: int = 20, modes: int = 12) -> None:
        super().__init__()
        self.heat_rule = heat_rule
        self.lift = nn.Conv1d(3, width, 1)
        self.layers = nn.Sequential(FourierLayer(width, modes), FourierLayer(width, modes))
        self.out = nn.Conv1d(width, 1, 1)

    def forward(self, u: torch.Tensor, alpha: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        n = u.shape[-1]
        size = u.abs().amax(-1) + 0.1 * q + 1e-6 if self.heat_rule else torch.ones(len(u))
        u = u / size[:, None]                                      # heat rule: double the heat, double the answer
        bump = torch.tensor(heater(n), dtype=torch.float32) * (q / size)[:, None]
        flip = torch.stack([u, bump, (10 * alpha[:, None]).expand(-1, n)], dim=1)
        zero = torch.zeros(len(u), 3, 1)
        zero[:, 2] = 10 * alpha[:, None]
        sign = torch.tensor([-1.0, -1.0, 1.0])[None, :, None]      # mirror the rod so its cold ends join up
        loop = torch.cat([zero, flip, zero, sign * flip.flip(-1)], dim=-1)
        return size[:, None] * (u + 0.3 * self.out(self.layers(self.lift(loop)))[:, 0, 1:n + 1])

def tensor(a: np.ndarray) -> torch.Tensor:
    return torch.tensor(a, dtype=torch.float32)

def make_rods(count: int, steps: int, seed: int, alphas=(0.02, 0.15), n: int = 64):
    """Random rods, each stepped forward with the exact wave solution."""
    rng = np.random.default_rng(seed)
    x = points(n)
    u = sum(rng.normal(0, 0.5, (count, 1)) / k * np.sin(k * np.pi * x) for k in range(1, 9))
    u = (u + rng.uniform(0, 1.2, (count, 1)) * np.sin(np.pi * x)) * rng.uniform(0, 1, (count, 1))
    alpha, q = rng.uniform(*alphas, count), rng.uniform(0, 3, count)
    path = [u]
    for _ in range(steps):
        path.append(wave_step(path[-1], alpha, q))
    return tensor(np.stack(path, axis=1)), tensor(alpha), tensor(q)

def train(net: RodFNO, steps: int, updates: int, batch: int, noise: float, lr: float, seed: int, alphas=(0.02, 0.15)) -> float:
    """Train on `steps` steps in a row and return the seconds it took."""
    path, alpha, q = make_rods(3000, steps, seed, alphas)
    opt = torch.optim.Adam(net.parameters(), lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=updates)
    gen = torch.Generator().manual_seed(seed)
    began = time.time()
    for _ in range(updates):
        pick = torch.randint(0, 3000, (batch,), generator=gen)
        u = path[pick, 0] + noise * torch.randn(batch, path.shape[-1], generator=gen)
        loss = 0
        for k in range(steps):
            u = net(u, alpha[pick], q[pick])
            loss = loss + ((u - path[pick, k + 1]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); schedule.step()
    return time.time() - began

torch.manual_seed(SEED)
plain = RodFNO()
train(plain, steps=1, updates=1200, batch=64, noise=0.0, lr=5e-3, seed=1)
for n in (64, 128, 256):
    path, alpha, q = make_rods(500, 1, seed=50, n=n)
    ripple = 0.2 * tensor(np.sin(25 * np.pi * points(n)))          # a fine ripple, finer than any training rod had
    rough = path[:, 0] + ripple
    rough_truth = tensor(wave_step(rough.double().numpy(), alpha.numpy(), q.numpy()))
    with torch.no_grad():
        smooth = (plain(path[:, 0], alpha, q) - path[:, 1]).norm() / path[:, 1].norm()
        rippled = (plain(rough, alpha, q) - rough_truth).norm() / rough_truth.norm()
    where = "trained on this grid" if n == 64 else "never saw this grid"
    print(f"{n:3d} points ({where}) | smooth rods: {smooth.item():.2%} error | rippled rods: {rippled.item():.1%} error")
```
```text
 64 points (trained on this grid) | smooth rods: 0.33% error | rippled rods: 34.3% error
128 points (never saw this grid) | smooth rods: 0.33% error | rippled rods: 34.3% error
256 points (never saw this grid) | smooth rods: 0.33% error | rippled rods: 34.3% error
```

The change of grid causes no trouble. The error on smooth rods is 0.33% at 64, 128 and 256 points, which fits the design: $$R$$ acts on waves and $$W$$ applies the same weights at every point, so neither is tied to a particular grid.

The ripple is another matter. It pushes the error to 34.3%, and it does so even on the grid used for training. The ripple has 25 bumps, whereas the FNO keeps 12 waves and its random training starts contained no more than 8. In the exact solution such a fast wave vanishes almost completely within one step. A separate check at 64 points found that the FNO passes about 91% of it through (91% to 93% across three training seeds), which makes sense given that the network only predicts the change in temperature and adds it to the old profile.

A finer grid, then, does not give the network knowledge it never had. Published studies go further. [Sakarvadia et al. (2025)](https://arxiv.org/abs/2510.06646) find that machine-learned operators are not accurate at resolutions they were not trained on, and propose training on several resolutions at once. On Darcy flow, a standard benchmark for flow through porous material, [Colagrande et al. (2026)](https://arxiv.org/abs/2606.00677) find that running an FNO on a finer grid can be worse than running it on the coarse grid and scaling the result up.

## Where learned models fail

An error of 0.33% sounds harmless. A twin takes many steps, though, and each step begins with the result of the one before, so a network used in this way is fed its own mistakes. The effect is like photocopying a photocopy. The first copy looks fine, and after a hundred rounds the small defects may have become large ones.

How bad it gets depends on where the rod lies relative to the training data. Training covers a region in the space of possible rods, and inside that region the network has learned how to behave. Outside it, nothing in training constrains the answer, yet the answer can look just as smooth as before. A plausible prediction that is wrong and comes with no warning is often called a *hallucination*.

A rough model of the build-up helps. If $$e_t$$ is the error after $$t$$ steps and $$\epsilon$$ (epsilon) is the new error added at each step, then approximately

$$e_{t+1} \approx g\, e_t + \epsilon$$

where $$g$$ is the share of an old error that survives one step. When $$g$$ is below 1 the error levels off near $$\epsilon/(1-g)$$, and when it is above 1 the error keeps growing. Heat flow smooths out disturbances, which makes the rod a forgiving case.

The next cell compares three FNOs. The *healthy-only* network was trained on healthy rods, with $$\alpha$$ between 0.07 and 0.15. The *plain* network saw healthy and worn rods, with $$\alpha$$ between 0.02 and 0.15. The *careful* network saw the same range as the plain one and has two additions: a built-in rule that doubling both the starting temperature and the heater strength doubles the prediction, and extra training over 8 consecutive steps with noise. Each then runs for 300 steps on its own predictions, and the typical error is the median over 300 rods.

![On a worn rod, the FNO trained on healthy rods predicts a smooth but too-cool curve. Its typical error reaches 17.5 percent, while the careful FNO ends at 0.4 percent.]({{ '/assets/blog/digital-twin-wear-estimation/growing-errors.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 6. A plausible but wrong prediction. On the left, the white curve is the exact temperature of one worn rod and the orange curve is the prediction of the healthy-only network. The orange curve stays smooth and believable while falling far below the truth; the red area is the error. On the right, the typical error over 300 worn rods reaches 17.5% for this network and ends at 0.4% for the careful one.*

```python
torch.manual_seed(SEED)
healthy_only = RodFNO()                                            # sees only healthy rods in training
train(healthy_only, 1, 1200, 64, 0.0, 5e-3, seed=1, alphas=(0.07, 0.15))
torch.manual_seed(SEED)
careful = RodFNO(heat_rule=True)                                   # heat rule, then 8 steps in a row with noise
train(careful, 1, 1200, 64, 0.0, 5e-3, seed=1)
train(careful, 8, 300, 32, 0.02, 2e-3, seed=2)

tests = {"healthy rods": (0.07, 0.15), "worn rods": (0.02, 0.05)}
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
for ax, (test, alphas) in zip(axes, tests.items()):
    path, alpha, q = make_rods(300, 300, seed=99, alphas=alphas)
    for name, net, color in (("healthy rods only", healthy_only, ORANGE), ("plain", plain, GRAY), ("careful", careful, BLUE)):
        u, errors = path[:, 0], []
        with torch.no_grad():
            for k in range(1, 301):
                u = net(u, alpha, q)
                errors.append(((u - path[:, k]).norm(dim=1) / path[:, k].norm(dim=1).clamp_min(0.05)).nan_to_num(1e6))
        errors = torch.stack(errors)
        typical = errors.median(dim=1).values
        bad = (errors[-1] > 0.5).float().mean().item()
        print(f"{test:12s} | {name:17s} | typical error: step 1 {typical[0]:.1%}, step 300 {typical[-1]:.1%} | off by over half: {bad:.0%}")
        ax.semilogy(range(1, 301), typical, color=color, label=name)
    ax.set(title=test, xlabel="steps fed its own answers")
axes[0].set_ylabel("typical (median) error")
axes[0].legend(frameon=False)
plt.show()
```
```text
healthy rods | healthy rods only | typical error: step 1 0.2%, step 300 0.6% | off by over half: 0%
healthy rods | plain             | typical error: step 1 0.4%, step 300 1.5% | off by over half: 1%
healthy rods | careful           | typical error: step 1 0.6%, step 300 1.0% | off by over half: 0%
worn rods    | healthy rods only | typical error: step 1 3.6%, step 300 17.5% | off by over half: 6%
worn rods    | plain             | typical error: step 1 0.4%, step 300 4.9% | off by over half: 1%
worn rods    | careful           | typical error: step 1 0.5%, step 300 0.4% | off by over half: 0%
```
![Output of cell 5]({{ '/assets/blog/digital-twin-wear-estimation/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 7. Typical error over 300 steps, on a logarithmic scale where lower is better. On healthy rods (left) all three networks stay below 2%. On worn rods (right) the healthy-only network (orange) is wrong by more than 10% for most of the run, the plain network (gray) drifts upward, and the careful network (blue) stays below 1%.*

On healthy rods the healthy-only network does best in this run, with an error of 0.6% after 300 steps. On worn rods the same network reaches 17.5%, and for 6% of them the result is off by more than half. Nothing in the output gives this away, and worn rods are exactly what this twin will have to deal with.

Seeing worn rods in training is not enough by itself, since the plain network still drifts to 4.9%. The careful network ends at 0.4%. The heat rule and the extra training were added together, so the test cannot say which of them helped most. Nor does careful training help with situations nobody anticipated, and the ripple was one of those.

These numbers depend on the random start of the training. With two other training seeds, the healthy-only network reached 41% and 29% on worn rods, and the careful one 3.4% and 0.8%. On healthy rods the order of the two networks even reversed. In all three cases, though, the careful network was far better on worn rods.

### Is the speed worth it?

Given enough care, a network can be accurate enough. Whether it is also fast enough to justify the trouble depends on what it is compared with. A car advertised as 60 times faster is less impressive once it emerges that the rival was a bicycle.

[McGreivy and Hakim (2024)](https://arxiv.org/abs/2407.07218) propose two rules for a fair comparison: match the methods at equal accuracy or at equal running time, and choose an efficient numerical solver as the rival. Among 76 papers that applied machine learning to fluid-related equations and claimed to outperform a standard solver, they found that 60 (79%) had compared against a weak baseline.

The rules are easiest to follow on a chart with running time across and error upward, where the lower left corner is best. A solver appears as a curve, because its number of steps can be turned up or down. A trained network appears as a single point. What counts is how far that point lies from the curve.

The next cell draws this chart for a 64 by 64 plate. In this made-up problem the plate conducts heat better where it is hotter, so the waves no longer fade independently and the exact shortcut is gone. The fast solver also changes. It computes the true rate of change at each step and then damps it with a sine-wave solve of constant strength, so that long steps stay stable. The network learns from this solver's answers with 60 steps, and it works on the plate without mirroring. Errors are measured against the basic solver run with three times as many steps on the same grid, so they show the error from the time steps and not from the grid. The solvers use one processor thread, so the network is timed with one thread as well, and with four for comparison.

```python
N2, T2 = 64, 0.1
h = 1 / (N2 + 1)
conduct = lambda u: 0.1 * (1 + 2 * np.clip(u, 0, None))            # in this toy plate, hotter spots carry heat better

def change(u: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rate of temperature change on a batch of plates with cold edges."""
    p = np.pad(u, ((0, 0), (1, 1), (1, 1)))
    k = conduct(p)
    flow_x = 0.5 * (k[:, 1:, 1:-1] + k[:, :-1, 1:-1]) * (p[:, 1:, 1:-1] - p[:, :-1, 1:-1]) / h
    flow_y = 0.5 * (k[:, 1:-1, 1:] + k[:, 1:-1, :-1]) * (p[:, 1:-1, 1:] - p[:, 1:-1, :-1]) / h
    return (flow_x[:, 1:] - flow_x[:, :-1]) / h + (flow_y[:, :, 1:] - flow_y[:, :, :-1]) / h + q

def basic_plate(u: np.ndarray, q: np.ndarray, finer: int = 1) -> np.ndarray:
    steps = finer * int(np.ceil(T2 / (0.2 * h**2 / 0.3)))
    for _ in range(steps):
        u = u + T2 / steps * change(u, q)
    return u

def fast_plate(u: np.ndarray, q: np.ndarray, steps: int) -> np.ndarray:
    """Big safe steps: the smooth part is solved with sine waves."""
    lap = (2 - 2 * np.cos(np.pi * np.arange(1, N2 + 1) / (N2 + 1))) / h**2
    damp = 1 + T2 / steps * 0.15 * (lap[:, None] + lap[None])      # 0.15 is half the largest conductivity, 0.3
    for _ in range(steps):
        u = u + idstn(dstn(T2 / steps * change(u, q), type=1, axes=(1, 2)) / damp, type=1, axes=(1, 2))
    return u

def make_plates(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    blob = lambda: np.stack([gaussian_filter(rng.random((N2, N2)), 6) for _ in range(count)])
    u, q = blob(), blob()
    squash = lambda f: (f - f.min((1, 2), keepdims=True)) / np.ptp(f, axis=(1, 2), keepdims=True)
    edge = np.sin(np.pi * points(N2))
    return squash(u) * edge[:, None] * edge[None], 2 * squash(q)

class PlateLayer(nn.Module):
    """The same Fourier layer in two directions."""

    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.m = modes
        self.R = nn.Parameter(torch.randn(2, modes * modes, width, width, dtype=torch.cfloat) / width)
        self.W = nn.Conv2d(width, width, 1)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        m, waves = self.m, torch.fft.rfft2(v)
        kept = torch.zeros_like(waves)
        for R, rows in zip(self.R, (slice(0, m), slice(-m, None))):
            block = waves[:, :, rows, :m].flatten(2).permute(2, 0, 1)
            kept[:, :, rows, :m] = torch.bmm(block, R).permute(1, 2, 0).unflatten(2, (m, m))
        return nn.functional.gelu(torch.fft.irfft2(kept, s=v.shape[-2:]) + self.W(v))

plate_fno = nn.Sequential(nn.Conv2d(4, 16, 1), PlateLayer(16, 8), PlateLayer(16, 8), nn.Conv2d(16, 1, 1))
grid = torch.meshgrid(tensor(points(N2)), tensor(points(N2)), indexing="ij")
stack = lambda u, q: torch.stack([tensor(u), tensor(q), *(g.expand(len(u), -1, -1) for g in grid)], dim=1)

u, q = make_plates(400, seed=1)
answers = tensor(fast_plate(u, q, 60))[:, None]
inputs = stack(u, q)
opt = torch.optim.Adam(plate_fno.parameters(), 5e-3)
schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=600)
began = time.time()
for _ in range(600):
    pick = torch.randint(0, 400, (16,))
    loss = ((plate_fno(inputs[pick]) - answers[pick]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); schedule.step()
train_seconds = time.time() - began

u, q = make_plates(20, seed=2)
truth = basic_plate(u, q, finer=3)
gap = lambda v: np.linalg.norm(v - truth) / np.linalg.norm(truth)
x2 = stack(u, q)
def run_fno(threads: int) -> np.ndarray:
    torch.set_num_threads(threads)
    with torch.no_grad():
        return plate_fno(x2)[:, 0].numpy()

methods = {"basic": lambda: basic_plate(u, q)}
methods |= {f"fast, {k} steps": lambda k=k: fast_plate(u, q, k) for k in (2, 4, 8, 16, 32)}
methods |= {"FNO, 4 threads": lambda: run_fno(4), "FNO, 1 thread": lambda: run_fno(1)}   # the solvers use one thread
times = {name: [] for name in methods}
for turn in range(25):                                             # take turns, because the laptop's speed wanders
    for name, method in methods.items():
        if name != "basic" or turn < 5:
            start = time.perf_counter()
            method()
            times[name].append(1000 * (time.perf_counter() - start))
rows = [(name, gap(method()), np.median(times[name])) for name, method in methods.items()]
torch.set_num_threads(4)
print(f"20 plates of {N2}x{N2} | FNO training took {train_seconds:.0f} s")
fig, ax = plt.subplots()
for name, error, ms in rows:
    print(f"{name:14s} | error {error:6.2%} | {ms:7.1f} ms")
fast = [r for r in rows if r[0].startswith("fast")]
match = np.exp(np.interp(-np.log(rows[-1][1]), [-np.log(r[1]) for r in fast], [np.log(r[2]) for r in fast]))
print(f"fast solver at the FNO's error, read between its points: {match:.1f} ms")
ax.loglog([r[2] for r in fast], [r[1] for r in fast], "o-", color=BLUE, label="fast solver (2 to 32 steps)")
ax.loglog(rows[0][2], rows[0][1], "s", color=GRAY, ms=9, label="basic solver")
ax.loglog(rows[-2][2], rows[-2][1], "D", color=ORANGE, ms=9, mfc="none", mew=2, label="FNO, 4 threads")
ax.loglog(rows[-1][2], rows[-1][1], "D", color=ORANGE, ms=9, label="FNO, 1 thread")
ax.set(xlabel="time for 20 plates (ms)", ylabel="error", title="Lower left is better")
ax.legend(frameon=False)
plt.show()
```
```text
20 plates of 64x64 | FNO training took 65 s
basic          | error  0.01% |  2858.7 ms
fast, 2 steps  | error  3.58% |    22.9 ms
fast, 4 steps  | error  1.89% |    43.0 ms
fast, 8 steps  | error  0.97% |    86.2 ms
fast, 16 steps | error  0.50% |   169.3 ms
fast, 32 steps | error  0.25% |   346.6 ms
FNO, 4 threads | error  3.23% |    57.4 ms
FNO, 1 thread  | error  3.23% |    87.0 ms
fast solver at the FNO's error, read between its points: 25.4 ms
```
![Output of cell 6]({{ '/assets/blog/digital-twin-wear-estimation/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 8. Time against error for 20 plates, on logarithmic scales, where the lower left is best. The blue line is the fast solver with 2 to 32 steps and the gray square is the basic solver. The filled diamond is the FNO on one thread, the same as the solvers, and the hollow diamond is the FNO on four threads. Both diamonds lie to the right of the blue line, so the FNO is slower than the fast solver at the same error.*

The FNO's error is 3.23%. How fast it looks depends on the rival:

| FNO compared with | Rival's time | FNO's time | Result | Fair? |
|---|---|---|---|---|
| Basic solver, 0.01% error | 2858.7 ms | 87.0 ms (1 thread) | FNO about 33 times faster | No: weak rival, unequal errors |
| Fast solver, at 3.23% error | 25.4 ms | 57.4 ms (4 threads) | FNO about 2.3 times slower | No: four threads against one |
| Fast solver, at 3.23% error | 25.4 ms | 87.0 ms (1 thread) | FNO about 3.4 times slower | Yes, by the two rules above |

A change of rival turns a 33-fold advantage into a clear disadvantage. The figure of 25.4 ms is read between the solver's own points at 2 and 4 steps, on logarithmic scales. Each method was timed many times in turn and the median was kept, because the speed of the laptop drifts. The FNO also needed 65 s of training and 400 solved plates before it could be used, and as trained its error is fixed at 3.23%, while the fast solver reaches 0.25% with 32 steps.

The FNO paper reports speeds [up to three orders of magnitude faster](https://arxiv.org/abs/2010.08895) than traditional solvers on its own problems. When McGreivy and Hakim repeated its 2D Navier-Stokes (fluid flow) comparison with a more efficient solver on a coarser grid, the advantage shrank from about 1,000 times to about 7 times, with the FNO on a GPU and the solver on a laptop processor. For another operator network, DeepONet, a similar check on a 1D advection problem turned a reported 24-fold speedup into a result 10 times slower than the solver. The network in this article is small, untuned and run on a laptop processor, so the outcome could well be different on harder physics or on a GPU. For any claim of this kind, the useful questions are which solver was the rival, at what error, and on what hardware.

If the network is slower here, why keep it? For problems as small as the plate and the rod, the solver is the better choice. On the rod, one FNO step was also about 24 times slower than the exact step in a separate test. Neural operators are aimed at problems where even a good solver is too slow, such as the car simulations mentioned earlier. Their training data often comes from that same slow solver, so they pay off only when the trained network is used many times. In principle they can also be trained on recorded measurements, which helps when the governing equation is not fully known. Neither situation is tested in this article. What the last experiment does test is whether a network trained on exact physics can stand in for it inside a twin and still keep the rod below its limit. That matters most on larger problems, where exact physics would be too slow to consult before each decision.

## Keeping the twin synchronized

With models cheap enough to call hundreds of times per decision, attention can turn to the part that makes a twin a twin. Any model whose $$\alpha$$ is never updated will drift away from the rod as it wears, and it falls to the sensors to bring it back.

Suppose two people estimate the same temperature, one of them usually close and the other less reliable. The sensible thing is to combine the two estimates and lean toward the better one, and the mathematics says exactly how far. Let the model predict $$m$$ with variance $$P$$ (the average squared error), and let the sensor read $$y$$ with variance $$S$$. Combine them using a weight $$K$$ between 0 and 1:

$$m' = m + K\,(y - m)$$

If the two errors are unrelated, the combination has variance $$(1-K)^2 P + K^2 S$$. Setting the derivative with respect to $$K$$ to zero gives the best weight,

$$-2(1-K)P + 2KS = 0 \quad\Rightarrow\quad K = \frac{P}{P+S}$$

which is the *Kalman update*. When the model is uncertain and $$P$$ is large, $$K$$ is close to 1 and the sensor is trusted. When the sensor is noisy and $$S$$ is large, $$K$$ is close to 0 and the model is trusted. Either way the new variance, $$PS/(P+S)$$, is smaller than both.

That takes care of the temperature, but no sensor measures $$\alpha$$. The temperature still carries information about it, because a rod that is hotter than predicted is probably spreading heat more slowly than assumed. The connection is easiest to see in a picture. Draw many estimates as dots, with the middle temperature across and $$\log\alpha$$ upward. Hotter estimates tend to have a lower $$\alpha$$, so the dots form a tilted oval. A sensor reading is a vertical band saying that the temperature lies roughly here, and the update pulls the oval toward it. If the reading is hotter than expected, the oval gets narrower and, because it is tilted, its center also slides downward; a cooler reading would move it upward. A reading of temperature has changed the estimate of wear. Had the oval not been tilted, it would have said nothing about wear at all.

![A tilted oval of 60 estimates meets a high sensor reading: the oval narrows and its center moves toward higher temperature and lower alpha, while an untilted oval only moves sideways.]({{ '/assets/blog/digital-twin-wear-estimation/kalman-ovals.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 9. How a temperature reading teaches the twin about wear. Each dot is one estimate, and the blue oval tilts because hotter estimates go with a lower alpha. When a high reading arrives (orange band), the estimates move toward it, and the center shifts right and also down (yellow arrow). In the second part the oval has no tilt and the center only moves sideways. The dots are examples made for the picture; the tilt is the correlation of -0.31 measured in the next cell.*

For the full problem, the 64 temperatures and $$\log\alpha$$ are stacked into one vector $$z$$, and the update becomes

$$z' = z + K\,(y - Hz), \qquad K = C H^{\top} (H C H^{\top} + S)^{-1}$$

The structure is unchanged. $$H$$ selects the three sensor positions, $$S$$ now describes the noise of all three sensors, and $$C$$ is the *covariance*, which records how strongly each pair of numbers varies together. The last row of $$K$$ connects the sensors to $$\log\alpha$$, and it is this row that lets the twin learn the wear.

To estimate $$C$$, the twin runs 60 slightly different copies of itself and measures how they vary together, an approach known as the [ensemble Kalman filter](https://en.wikipedia.org/wiki/Ensemble_Kalman_filter). In the function `correct`, `spread` is $$HCH^{\top} + S$$, `gain` is $$K$$, and the line starting `z = z +` is the update. Each copy receives the reading with its own added noise, which keeps the spread of the copies realistic afterward. At every step, each copy's temperatures and $$\log\alpha$$ also get small random changes, which stand for $$w_t$$, the things the model leaves out. The heater has to be on for any of this to work. This rod starts cold, so with the heater off it would stay cold and reveal nothing about its wear. To test the estimator alone, the heater follows a fixed schedule in this cell and the twin does not yet control it.

```python
SENSORS = [12, 32, 50]                                             # positions of the 3 sensors
NOISE = 0.02                                                       # sensor noise
MEMBERS = 60                                                       # copies of the twin, each a slightly different guess
WOBBLE = np.array([np.sin(k * np.pi * points(64)) for k in range(1, 9)])

def true_alpha(t: int, wear_steps: int = 180) -> float:
    """The rod loses 60% of its heat-spread rate, then stays there."""
    return 0.1 * (1 - 0.6 * min(t / wear_steps, 1))

def correct(temps: np.ndarray, log_alpha: np.ndarray, reading: np.ndarray, learn_wear: bool, rng) -> tuple:
    """Kalman-style update: nudge every copy toward the sensors, by how much each number moves with them."""
    z = np.column_stack([temps, log_alpha])
    away = z - z.mean(axis=0)
    seen = away[:, SENSORS]
    spread = seen.T @ seen / (MEMBERS - 1) + NOISE**2 * np.eye(3)
    gain = away.T @ seen / (MEMBERS - 1) @ np.linalg.inv(spread)
    noisy = reading + NOISE * rng.standard_normal((MEMBERS, 3))
    z = z + (noisy - z[:, SENSORS]) @ gain.T
    return z[:, :64], z[:, 64] if learn_wear else log_alpha

rng = np.random.default_rng(SEED)
real = np.zeros((1, 64))
temps, log_alpha = np.zeros((MEMBERS, 64)), np.log(0.1) + 0.05 * rng.standard_normal(MEMBERS)
truth, guess, low, high = [], [], [], []
for t in range(250):
    q = 1.0 if t % 40 < 20 else 0.5                                # the heater must be on, or the wear cannot be seen
    real = wave_step(real, [true_alpha(t)], [q])
    log_alpha = log_alpha + 0.01 * rng.standard_normal(MEMBERS)    # admit that wear can change
    temps = wave_step(temps, np.exp(log_alpha), np.full(MEMBERS, q))
    temps = temps + 0.005 * rng.standard_normal((MEMBERS, 8)) @ WOBBLE
    reading = real[0, SENSORS] + NOISE * rng.standard_normal(3)
    if t == 100:
        link = np.corrcoef(temps[:, 32], log_alpha)[0, 1]
    temps, log_alpha = correct(temps, log_alpha, reading, True, rng)
    truth.append(true_alpha(t)); guess.append(np.exp(log_alpha.mean()))
    low.append(np.exp(log_alpha.mean() - 2 * log_alpha.std())); high.append(np.exp(log_alpha.mean() + 2 * log_alpha.std()))

print(f"at step 100, middle temperature and log alpha move together with correlation {link:.2f}")
for t in (0, 50, 100, 150, 200, 249):
    print(f"step {t:3d} | true alpha {truth[t]:.3f} | twin's estimate {guess[t]:.3f} (range {low[t]:.3f} to {high[t]:.3f})")
fig, ax = plt.subplots()
ax.fill_between(range(250), low, high, color=BLUE, alpha=0.2, label="twin's range (2 spreads)")
ax.plot(guess, color=BLUE, label="twin's estimate")
ax.plot(truth, color=INK, ls="--", label="true value (hidden)")
ax.set(xlabel="step", ylabel="heat-spread rate alpha", title="Three noisy sensors reveal the wear")
ax.legend(frameon=False)
plt.show()
```
```text
at step 100, middle temperature and log alpha move together with correlation -0.31
step   0 | true alpha 0.100 | twin's estimate 0.100 (range 0.092 to 0.110)
step  50 | true alpha 0.083 | twin's estimate 0.088 (range 0.080 to 0.096)
step 100 | true alpha 0.067 | twin's estimate 0.076 (range 0.070 to 0.082)
step 150 | true alpha 0.050 | twin's estimate 0.059 (range 0.053 to 0.064)
step 200 | true alpha 0.040 | twin's estimate 0.045 (range 0.041 to 0.050)
step 249 | true alpha 0.040 | twin's estimate 0.038 (range 0.035 to 0.042)
```
![Output of cell 7]({{ '/assets/blog/digital-twin-wear-estimation/cell-07-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 10. The estimated heat-spread rate (blue) and the hidden truth (dashed). The shaded band is the twin's own range of uncertainty, two standard deviations of the 60 copies on each side (labeled "2 spreads" in the plot). The estimate follows the truth downward but trails behind it, and for much of the run the truth lies below the band.*

The measured correlation of -0.31 confirms that the oval tilts as expected. (Over 20 random seeds it averaged -0.31 and ranged from -0.48 to -0.10.) With three temperature sensors, the twin follows $$\alpha$$ down and ends at 0.038 against a true value of 0.040.

The estimate is far from perfect. It lags, reading 0.076 at step 100 when the truth is 0.067, and it is overconfident, with the truth outside its stated range at steps 100, 150 and 200. The main reason is the twin's assumption about how wear behaves. It expects $$\log\alpha$$ to wander by about 0.01 per step, up or down at random. Random steps largely cancel, so over 180 steps it expects a total change of only about 0.13, whereas the real wear always goes the same way and adds up to 0.92. Allowing larger steps helps considerably. In an additional test averaged over 20 random seeds, raising the setting from 0.01 to 0.02 cut the share of steps with the truth outside the range from 63% to 4%. The weaker setting is kept here because it makes a harder test for the controller.

![A dial and a chart show the hidden wear falling and the twin's estimate following it late, with the truth outside the twin's range for part of the run.]({{ '/assets/blog/digital-twin-wear-estimation/wear-dial.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 11. The same result as a dial. The white needle is the true heat-spread rate, the blue needle is the twin's estimate, and the shaded wedge is the range the twin considers likely. The wedge turns orange while the truth lies outside it, which is about half of the run. Once the wear stops at step 180, the estimate catches up.*

## Acting on the twin

What remains is to let the twin decide. A chess player considers several moves, discards the losing ones, plays the best of the rest, and thinks again after the opponent's reply. The controller here does much the same, a technique known as *model predictive control*. Starting from the rod's estimated state, it simulates 50 heater strengths and watches 50 temperature curves fan out. Curves that rise above the limit of 1.00 are rejected. Of the rest, the one that stays closest to the target of 0.9 wins, its heater strength is applied for a single step, and a new fan is drawn.

In symbols, the twin is run 8 steps ahead for each heater strength $$q$$ to compute

$$J(q) = \sum_{i=1}^{8} \left(\text{peak}_i(q) - 0.9\right)^2$$

where $$\text{peak}_i(q)$$ is the hottest point of the rod after $$i$$ steps. The controller picks the smallest $$J$$ among the plans whose peak never exceeds 1.00. (If every plan were unsafe, it would simply take the smallest $$J$$.) Each decision costs 400 model steps, 50 plans times 8, with 60 more to advance the copies, which is why the cost of a single model step matters.

Reinforcement learning offers an alternative, in which a second network, the *policy*, is trained through thousands of practice runs inside the twin. A trained policy acts without searching, which is valuable when there are too many options to test. With one heater and 50 settings, searching is simpler and easier to inspect. Both approaches rest on the twin, and a policy trained inside an inaccurate twin inherits its errors.

The final experiment runs the same wearing rod under three arrangements. The first has no correction. It ignores the sensors, which by the definition above makes it a simulation and not a twin. The second uses the sensors to correct the 64 temperatures but leaves $$\alpha$$ at 0.10. The third corrects both temperature and wear. Every arrangement is tried with the exact model and with the careful FNO. The exact model is the important control, because if an arrangement with perfect physics still fails, the neural network cannot be to blame.

```python
TARGET, LIMIT, LOOKAHEAD = 0.9, 1.0, 8
PLANS = np.linspace(0, 3, 50)                                      # 50 heater strengths to try

def fno_step(u: np.ndarray, alpha: np.ndarray, q: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return careful(tensor(u), tensor(alpha), tensor(q)).double().numpy()

def choose(model, now: np.ndarray, alpha: float) -> float:
    """Try all 50 plans inside the twin and return the best safe one."""
    u, cost, unsafe = np.repeat(now[None], 50, axis=0), np.zeros(50), np.zeros(50, dtype=bool)
    for _ in range(LOOKAHEAD):
        u = model(u, np.full(50, alpha), PLANS)
        peak = u.max(axis=1)
        cost += (peak - TARGET) ** 2
        unsafe |= peak > LIMIT
    return PLANS[np.argmin(cost + 1000 * unsafe)]

def run(model, mode: str, seed: int, steps: int = 250) -> tuple[np.ndarray, float]:
    """Control the real rod for 250 steps using only the twin and 3 sensors."""
    rng = np.random.default_rng(seed)
    learn = mode == "temperature + wear"
    real, temps = np.zeros((1, 64)), np.zeros((MEMBERS, 64))
    log_alpha = np.log(0.1) + (0.05 * rng.standard_normal(MEMBERS) if learn else np.zeros(MEMBERS))
    peaks = []
    for t in range(steps):
        q = choose(model, temps.mean(axis=0), np.exp(log_alpha.mean()))
        real = wave_step(real, [true_alpha(t)], [q])
        peaks.append(real.max())
        if learn:
            log_alpha = log_alpha + 0.01 * rng.standard_normal(MEMBERS)
        temps = model(temps, np.exp(log_alpha), np.full(MEMBERS, q))
        if mode != "no correction":
            temps = temps + 0.005 * rng.standard_normal((MEMBERS, 8)) @ WOBBLE
            reading = real[0, SENSORS] + NOISE * rng.standard_normal(3)
            temps, log_alpha = correct(temps, log_alpha, reading, learn, rng)
    return np.array(peaks), float(np.exp(log_alpha.mean()))

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
for ax, (name, model) in zip(axes, (("exact model", wave_step), ("FNO", fno_step))):
    for mode, color in (("no correction", GRAY), ("temperature only", ORANGE), ("temperature + wear", BLUE)):
        results = [run(model, mode, seed) for seed in range(3)]
        peaks = np.array([r[0] for r in results])
        print(f"{name:11s} | {mode:18s} | highest peak {peaks.max(axis=1).mean():.2f}"
              f" | time over the limit {(peaks > LIMIT).mean():4.0%} | final alpha {np.mean([r[1] for r in results]):.3f} (true 0.040)")
        ax.plot(peaks.mean(axis=0), color=color, label=mode)
    ax.axhline(LIMIT, color=INK, ls="--", lw=1.2)
    ax.set(title=f"twin runs on the {name}", xlabel="step")
axes[0].set_ylabel("real rod's peak temperature")
axes[0].legend(frameon=False)
plt.show()
```
```text
exact model | no correction      | highest peak 2.14 | time over the limit  81% | final alpha 0.100 (true 0.040)
exact model | temperature only   | highest peak 1.18 | time over the limit  69% | final alpha 0.100 (true 0.040)
exact model | temperature + wear | highest peak 0.94 | time over the limit   0% | final alpha 0.040 (true 0.040)
FNO         | no correction      | highest peak 2.16 | time over the limit  82% | final alpha 0.100 (true 0.040)
FNO         | temperature only   | highest peak 1.18 | time over the limit  70% | final alpha 0.100 (true 0.040)
FNO         | temperature + wear | highest peak 0.94 | time over the limit   0% | final alpha 0.040 (true 0.040)
```
![Output of cell 8]({{ '/assets/blog/digital-twin-wear-estimation/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 12. The real rod's peak temperature under the three arrangements, averaged over three runs, with the exact model on the left and the FNO on the right. The dashed line is the safety limit. Without correction (gray) the rod overheats badly. With temperature correction only (orange) it settles above the limit. With temperature and wear correction (blue) it stays below the limit throughout.*

Averaged over three runs of 250 steps, the results are as follows. (Where the text below mentions 20 runs or other training seeds, the same code was run again with different random numbers; those runs are not shown.)

| What is corrected | Highest peak (exact / FNO) | Time above the limit (exact / FNO) |
|---|---|---|
| Nothing | 2.14 / 2.16 | 81% / 82% |
| Temperature only | 1.18 / 1.18 | 69% / 70% |
| Temperature and wear | **0.94 / 0.94** | **0% / 0%** |

The first row is what the formula for the steady peak predicts. The controller aims for 0.9, wear makes the same heater setting 2.5 times as effective, and the rod should head for $$0.9 \times 2.5 = 2.25$$. It reached 2.14 and was still rising when the run ended.

The second row is the instructive one. The sensors correct the temperatures at every step and the model is the exact equation, yet the rod spends 69% of the time above the limit. The twin still believes that heat escapes as quickly as it did on the first day, so after every correction its next prediction is too cool again, and its plans look safer inside the twin than they turn out to be on the rod. It keeps treating the symptom without finding the cause.

Once wear is estimated as well, the same controller stays below the limit in all three runs, late estimate and all. The result held when the exact model was run with 20 random seeds: the hottest moment of any run was 0.956. Correcting temperature alone, by contrast, let the rod cross the limit in all 20 runs, and it spent 67% of the time above it. Two things make up for the lag: the sensors keep correcting the temperature, and the target of 0.9 leaves a margin below the limit. The margin is needed. In 20 runs with the exact model, a target of 0.95 crossed the limit once, by 0.002, while a target of 0.97 crossed it in every run and spent 20% of the time above it. Correcting temperature alone can be made safe too, but only by aiming much lower: it took a target of 0.75 to keep all 20 runs below the limit.

The exact model and the FNO give nearly identical results, which suggests that correction matters more here than the choice of model. Further runs support that reading. With the healthy-only network in place of the careful one, the rod again stayed below the limit. This was true for all three training seeds, with a highest peak of 0.977, even though those networks were off by 17% to 41% on worn rods when left to run on their own. Frequent correction most likely keeps the errors from building up. The wear estimate seems to absorb part of them as well, since with two of the three networks it ended at 0.035 against a true value of 0.040.

![With the same controller and sensors, the twin that corrects only temperature leaves the real rod above the limit, and the twin that also corrects wear keeps it below.]({{ '/assets/blog/digital-twin-wear-estimation/closed-loop-sandbox.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 13. The full loop, shown at three moments for each of the two corrected twins. On the left is the real rod with its three sensors. On the right, the twin's curve is pulled toward the sensor readings (orange dots), and the twin then tests heater plans over the next 8 steps: a red plan exceeds the limit at one of them, a green plan at none, and yellow is the plan it chooses. Every fan starts at the twin's current estimate, which in the temperature-only case can already lie above the limit. The twin that corrects only temperature believes alpha is 0.100, and its chosen plan appears to bring the rod back under the limit while the real rod stays too hot. The twin that also corrects wear keeps the rod below the limit.*

## Use in industry, and limits of this example

The companies that use digital twins describe them in their own terms, and the following claims are theirs. BMW reports [digital twins of over 30 production sites](https://newsroom.bmwgroup.com/global/bmw-group-scales-virtual-factory), says that collision checks for its production lines, which used to take almost four weeks of real testing, now take three days of simulation, and *projects* production planning costs up to 30% lower. Airbus says that its data-driven approach is being implemented [across all its divisions](https://airbus.com/en/newsroom/stories/2025-04-digital-twins-accelerating-aerospace-innovation-from-design-to-operations) and that over 12,000 aircraft are connected to its Skywise platform. On the software side, NVIDIA PhysicsNeMo is an [open-source PyTorch framework](https://github.com/NVIDIA/physicsnemo) for physics machine learning that includes FNOs and graph neural networks.

These pages do not say that every system closes the loop in the way the rod does, and a system need not do so to be useful. Two questions settle whether a system is a twin in the sense used here: does live data correct it, and do its decisions flow back to the object? A third shows how good a twin it is likely to be over time: does it learn how its own object is ageing?

The rod leaves out a good deal. Real parts have complicated shapes and far larger grids. The twin and the rod share the same equation, whereas a real twin misses some of the physics and may mistake what it misses for wear. Wear is a single number here, while real wear varies across an object, and three sensors may not be able to tell several hidden causes apart. The conditions are also kind: one heater, cold ends, and noise of a known size. The twin is also told the right starting value of $$\alpha$$ and the true size of the sensor noise. The planner uses only the average estimate, although a more cautious one would test each plan against many of the 60 copies. The middle sensor sits almost exactly at the hottest point, so a plain feedback controller with no model at all can also keep this rod safe; in 20 test runs its worst peak was 0.977. What the twin adds is an estimate of the wear itself and the ability to test plans before acting, neither of which a plain controller provides. Finally, runs of 250 steps on one simulated rod are a demonstration, which is some distance from a proof of safety.

## Conclusion

A model that runs fast enough makes it possible to compare many plans before acting. It becomes part of a digital twin once it is connected to a real object in both directions, with live data correcting its estimates and its decisions acting on the object. On the rod, with the same controller and the same exact equation, correcting the temperature alone left the rod above its limit 69% of the time. Estimating one more hidden number brought that to 0%.

The experiments suggest several lessons, which would need testing again on larger problems. Hidden wear can be estimated from a few noisy sensors when it varies together with something they measure, the rest of the model is right, and no other hidden change looks the same. A standard PINN represents one solution and has to be retrained for the next, while an FNO takes the whole profile as input. A network can be accurate in training and unreliable outside it, although frequent correction can hide the damage. A controller needs a safety margin, and a better estimate allows that margin to be smaller. And a speedup means little until the rival solver, the error level and the hardware are all stated.

Several extensions suggest themselves: planning with all 60 copies in place of their average, tuning how quickly the filter expects wear to change, and adding a second hidden parameter to see whether three sensors can still separate the causes.

## Further reading

- [Digital Twin: Enabling Technologies, Challenges and Open Research](https://arxiv.org/abs/1911.01276) (Fuller et al., 2019): a survey that sets out the model, shadow and twin definitions.
- [A Probabilistic Graphical Model Foundation for Enabling Predictive Digital Twins at Scale](https://arxiv.org/abs/2012.05841) (Kapteyn et al., 2020): a mathematical description of a twin in terms close to machine learning.
- [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895) (Li et al., 2020): the original FNO paper.
- [Physics Informed Deep Learning (Part I)](https://arxiv.org/abs/1711.10561) (Raissi et al., 2017): the first of the two original PINN papers.
- [Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations](https://arxiv.org/abs/2407.07218) (McGreivy and Hakim, 2024): how to judge speed claims.
- [The False Promise of Zero-Shot Super-Resolution in Machine-Learned Operators](https://arxiv.org/abs/2510.06646) (Sakarvadia et al., 2025): why claims about arbitrary resolution need care.
- [Limits of Resolution Equivariance in Fourier Neural Operators](https://arxiv.org/abs/2606.00677) (Colagrande et al., 2026): a short workshop paper on the same question.
- [DrivAerML](https://arxiv.org/abs/2408.11969) (Ashton et al., 2024): the car airflow simulations mentioned above.
