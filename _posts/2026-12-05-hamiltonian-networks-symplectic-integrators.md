---
layout: post
title: "Why Neural Networks Break Conservation of Energy: Hamiltonian Networks and Symplectic Integrators Build It In Twice"
date: 2026-12-05 13:30:00+0530
description: Why a pendulum model with a near-perfect training fit still gains energy in long rollouts, and how Hamiltonian neural networks and symplectic integrators build conservation in twice, from phase space to a Port-Hamiltonian network with friction.
tags: hamiltonian-neural-networks symplectic-integrators physics-informed-ml dynamics pytorch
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

Neural networks are increasingly used as simulators. They learn how a physical system evolves from data, then predict its future one step at a time, and fields as different as model-based reinforcement learning, molecular dynamics and robotics depend on them. Their training objective, however, only ever looks one step ahead. A model can fit its data almost perfectly, with a velocity error that amounts to $$1.8 \times 10^{-6}$$ per step, and still produce long rollouts that break the most basic property of the system it was trained on: conservation of energy.

This post examines that failure on the simplest system where it appears, a frictionless pendulum, and traces it to two separate sources. The first is the model, since a network that regresses a velocity vector has no notion of energy. The second is the integrator that turns predicted velocities into a trajectory. The remedy mirrors the diagnosis. A Hamiltonian Neural Network learns a single scalar energy $$H_\theta$$ and derives the motion as $$J\nabla H_\theta$$, and a symplectic integrator called leapfrog steps it forward in a way that respects the same geometry. Each idea is developed intuitively, geometrically, mathematically and in runnable PyTorch code.

*The post assumes familiarity with PyTorch training loops, MLPs, gradients and partial derivatives, and the notion of an ODE and a time step. No physics beyond school mechanics is needed: Hamiltonians, phase space, symplectic maps and Liouville's theorem are introduced from first principles. The code was tested with Python 3.11.9, torch 2.13.0, numpy 2.3.3 and scipy 1.16.2, and runs on a CPU in 7 to 10 minutes, almost all of it spent training five small networks.*

## A near-perfect fit that still blows up

Consider a frictionless pendulum, whose energy should stay fixed forever. An MLP with two hidden layers is trained on noisy measurements of how fast the pendulum's state changes, taken at a thousand random states. On held-out states, its velocity error, scaled to the size of a single time step ($$h = 0.1$$; a full swing at the 1-radian amplitude used later takes about 67 steps), is $$1.8 \times 10^{-6}$$. By any ordinary ML standard, the model is finished.

The picture changes once the model is run forward. Stepped with explicit Euler, the simulated pendulum holds 42,000 times its starting energy after 1,000 steps and is spinning over the top. A better integrator, leapfrog, keeps the first 1,000 steps within 7.4% of the starting energy, but by 10,000 steps the energy has run away to 730,000 times its initial value.

Improving the model alone does not solve the problem either. A Hamiltonian Neural Network (HNN) predicts a single number, the energy, in place of a velocity vector; stepped with Euler, its energy still grows almost fivefold. Only the HNN stepped with leapfrog stays on its orbit. Its true energy remains within about 2.5% of the starting value for all 10,000 steps, in the same band at the end as at the beginning.

That is the central claim of this post: **energy conservation has to be built in twice, once in the model and once in the integrator.** A lower training loss substitutes for neither, and removing either half lets long rollouts drift or explode.

![Four phase-space panels racing a true pendulum for 1,000 steps: MLP + Euler and HNN + Euler spiral outward and go over the top, MLP + leapfrog keeps its energy close for now while its timing lags, and HNN + leapfrog stays on the true orbit with energy within 2.5%]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/orbit-divergence.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 1. The same pendulum simulated four ways for 1,000 steps, each compared with the true motion. Both Euler simulations spiral outward and end up spinning over the top. The MLP with leapfrog still looks fine at this point (its failure comes later, around step 7,000). Only the HNN with leapfrog keeps following the true orbit.*

The sections that follow build up each idea in turn and arrive at four results:

1. a three-line derivation of why $$\dot z = J\nabla H_\theta$$ conserves $$H_\theta$$ for *any* weights, and which energy that is;
2. a geometric explanation of why Euler spirals outward while leapfrog's kick-drift-kick steps preserve phase-space area;
3. a separable HNN in about 20 lines of PyTorch, rolled out with leapfrog;
4. an extension to friction (a Port-Hamiltonian network) in which the model can only lose energy.

## A short primer on phase space

Two numbers describe a pendulum completely: its angle $$q$$ and its momentum $$p$$ (with unit mass and length, $$p$$ is simply the angular velocity). Together they determine the entire future motion, so the pair *is* the state. Plotting it as a point $$z = (q, p)$$ in a plane gives **phase space**, where every state is a point and every motion is a curve.

The total energy is a function on that plane, called the **Hamiltonian**:

$$H(q, p) = \underbrace{\tfrac{1}{2}p^2}_{\text{kinetic}} + \underbrace{(1 - \cos q)}_{\text{potential}}.$$

It can be pictured as a landscape, with a bowl around the resting state $$(0, 0)$$ and ridges at $$q = \pm\pi$$, where the pendulum stands upside down. Hamilton's equations describe how the state moves across it:

$$\dot q = \frac{\partial H}{\partial p}, \qquad \dot p = -\frac{\partial H}{\partial q}.$$

For the pendulum they give $$\dot q = p$$ and $$\dot p = -\sin q$$, which is Newton's second law written in a different form.

The geometric reading of these equations underpins everything that follows. The gradient $$\nabla H = (\partial H/\partial q,\ \partial H/\partial p)$$ points uphill. The velocity $$(\dot q, \dot p) = (\partial H/\partial p,\ -\partial H/\partial q)$$ is that gradient rotated by 90 degrees, so it points along the contour line instead. The state therefore never climbs or descends: it slides along a level set of $$H$$, and the energy stays constant. In matrix form,

$$\dot z = J\,\nabla_z H(z), \qquad J = \begin{bmatrix} 0 & 1 \\ -1 & 0 \end{bmatrix},$$

where $$J$$ is the 90-degree rotation (built from $$n \times n$$ identity blocks, $$\begin{bmatrix} 0 & I \\ -I & 0 \end{bmatrix}$$, for $$n$$ positions). The phase portrait is thus the contour map of $$H$$. It has closed loops at low energy (swinging back and forth, known as libration), the **separatrix** at $$H = 2$$ where the pendulum can just reach the upright position, and open curves above it (rotation over the top).

![Left: a pendulum at angle q with momentum p. Right: the same state as one point in the (q, p) plane, on the contours of H: closed libration loops, the dashed separatrix at H = 2 and open rotation curves, with the velocity J grad H running along the contour and grad H pointing uphill]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/phase-space-primer.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 2. The same pendulum seen two ways. On the left is the physical pendulum, at angle q and with momentum p. On the right, that state becomes a single dot in phase space. Each curve is a line of constant energy: the closed blue loops are ordinary swings, the dashed orange curve (the separatrix) is the boundary between swinging and spinning, and the open green curves are a pendulum spinning over the top. The violet arrow is the direction the state actually moves, along its energy curve; the red arrow points straight uphill in energy, at a right angle to it.*

Cell 1 pins package versions and switches to float64 throughout. Some of the energy errors measured later are of order $$10^{-10}$$, and double precision keeps rounding error well below that.

```python
%pip install -q "torch==2.13.0" "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
import math
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

SEED = 0
np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_default_dtype(torch.float64)  # float64 so energy drifts of 1e-8 are measurable, not rounding noise
device = "cpu"  # every model here is tiny; CPU keeps the printed numbers identical for every reader
torch.set_num_threads(4)  # tiny matrices: more threads only add scheduling overhead
ARTIFACTS = Path(".blog"); ARTIFACTS.mkdir(exist_ok=True)  # arrays saved here drive the animations
Field = Callable[[torch.Tensor], torch.Tensor]  # maps states z of shape (N, 2) to dz/dt of shape (N, 2)
print(f"torch {torch.__version__} | numpy {np.__version__} | device={device} | dtype=float64")
```
```text
torch 2.13.0+cpu | numpy 2.3.3 | device=cpu | dtype=float64
```

Cell 2 builds the ground truth: three orbits, one for each type of motion, integrated with SciPy's adaptive eighth-order `DOP853` solver at a relative tolerance of $$10^{-10}$$. In the code, `pendulum_energy` is $$H$$ and `pendulum_rhs` is $$(p, -\sin q)$$.

```python
def pendulum_energy(q, p):
    """H(q, p) = p^2/2 + (1 - cos q) for m = l = g = 1. Accepts numpy arrays or torch tensors."""
    cos = torch.cos if isinstance(q, torch.Tensor) else np.cos
    return 0.5 * p**2 + (1 - cos(q))

def pendulum_rhs(t: float, z: np.ndarray) -> list[float]:
    """Hamilton's equations: dq/dt = dH/dp = p, dp/dt = -dH/dq = -sin q."""
    q, p = z
    return [p, -np.sin(q)]

def wrap(q: np.ndarray) -> np.ndarray:
    """Map angles into [-pi, pi) and break the line where it jumps, so rotating orbits plot cleanly."""
    w = (q + np.pi) % (2 * np.pi) - np.pi
    w[1:][np.abs(np.diff(w)) > np.pi] = np.nan
    return w

ORBITS = {"libration": (1.0, 0.0), "near separatrix": (3.0, 0.0), "rotation": (0.0, 2.2)}
t_eval = np.linspace(0, 20, 2001)
truth = {}
for name, z0 in ORBITS.items():
    sol = solve_ivp(pendulum_rhs, (0, 20), z0, method="DOP853", rtol=1e-10, atol=1e-12, t_eval=t_eval)
    E = pendulum_energy(sol.y[0], sol.y[1])
    truth[name] = sol.y
    print(f"{name:>16}: E0 = {E[0]:.4f} | max relative energy drift over t in [0, 20] = {np.abs(E / E[0] - 1).max():.1e}")

qq, pp = np.meshgrid(np.linspace(-np.pi, np.pi, 301), np.linspace(-3, 3, 301))
HH = pendulum_energy(qq, pp)
np.savez(ARTIFACTS / "phase_space.npz", qq=qq, pp=pp, HH=HH, **{k.replace(" ", "_"): v for k, v in truth.items()})

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.contour(qq, pp, HH, levels=np.linspace(0.1, 4, 14), colors="0.8", linewidths=0.8)
ax.contour(qq, pp, HH, levels=[2.0], colors="0.3", linestyles="--", linewidths=1.0)  # separatrix: E = 2
for (name, y), c in zip(truth.items(), ["C0", "C1", "C2"]):
    ax.plot(wrap(y[0].copy()), y[1], color=c, lw=2, label=f"{name} (E = {pendulum_energy(y[0, 0], y[1, 0]):.2f})")
ax.set(xlabel="angle q (rad)", ylabel="momentum p", title="Pendulum phase space: orbits run along contours of H")
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout(); plt.show()
```
```text
       libration: E0 = 0.4597 | max relative energy drift over t in [0, 20] = 2.8e-10
 near separatrix: E0 = 1.9900 | max relative energy drift over t in [0, 20] = 2.5e-10
        rotation: E0 = 2.4200 | max relative energy drift over t in [0, 20] = 4.2e-10
```
![Output of cell 2]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/cell-02-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 3. Three accurately simulated orbits, one for each kind of motion: a gentle swing (blue), a swing that almost reaches the top (orange), and continuous spinning (green). Each stays on its own grey energy contour, which is what exact physics looks like in phase space.*

Each orbit traces a single contour of $$H$$, with an energy drift of at most $$4.2 \times 10^{-10}$$. The near-separatrix orbit ($$E_0 = 1.9900$$) follows the dashed eye-shaped boundary, while the rotating orbit ($$E_0 = 2.4200$$) leaves the right edge of the plot and reappears on the left, since $$q = \pm\pi$$ is the same angle. `DOP853` achieves this through sheer accuracy, with adaptive steps of twelve stages each, and preserves no geometric structure. Learned simulators instead run with fixed, coarse steps, and that regime is the subject of the rest of the post.

## The integrator: how exact physics can still gain energy

Any model, learned or not, only supplies the velocity $$\dot z = f(z)$$. An **integrator** turns that velocity into a sequence of states $$z_0, z_1, \dots$$ using a fixed step $$h$$, and this step alone can destroy energy conservation. No neural network is required for the failure; exact physics is enough.

**Explicit Euler** moves along the current velocity for time $$h$$:

$$z_{n+1} = z_n + h\, f(z_n).$$

At small angles $$1 - \cos q \approx q^2/2$$, and the pendulum reduces to a harmonic oscillator, $$H = \tfrac{1}{2}(q^2 + p^2)$$, whose orbits are circles. One Euler step gives

$$q_{n+1} = q_n + h\,p_n, \qquad p_{n+1} = p_n - h\,q_n,$$

and squaring and adding (the cross terms $$\pm 2h\,q_n p_n$$ cancel) yields

$$q_{n+1}^2 + p_{n+1}^2 = (1 + h^2)\,(q_n^2 + p_n^2).$$

Every step therefore multiplies the energy by exactly $$1 + h^2$$ ($$1 + h^2\omega^2$$ at frequency $$\omega$$). The growth is geometric, $$(1 + h^2)^n$$, rather than a slow linear drift. Geometrically, Euler moves along the tangent to the orbit, and a tangent line always leaves a circle on the outside, so the state spirals outward.

Euler also inflates **phase-space area**. The Jacobian of one step, $$\begin{bmatrix} 1 & h \\ -h & 1 \end{bmatrix}$$, has determinant $$1 + h^2$$, so any small patch of states grows by that factor at every step. For the full pendulum the determinant is $$1 + h^2\cos q$$: above 1 near the bottom of the swing and below 1 near the top.

**Leapfrog** (also known as Störmer-Verlet, or velocity Verlet in molecular dynamics) splits each step into three moves. For $$H = T(p) + V(q)$$:

$$\begin{gathered} \underbrace{p \leftarrow p - \tfrac{h}{2}\,V'(q)}_{\text{kick}}, \qquad \underbrace{q \leftarrow q + h\,T'(p)}_{\text{drift}}, \\ \underbrace{p \leftarrow p - \tfrac{h}{2}\,V'(q)}_{\text{kick}}. \end{gathered}$$

The kick changes $$p$$ by an amount that depends only on $$q$$, so each vertical line of states slides rigidly up or down, a **vertical shear**. The drift is the corresponding **horizontal shear**. A deck of cards pushed sideways is a useful analogy: the shape of the deck changes, but its area cannot. In terms of Jacobians,

$$\begin{gathered} \det\begin{bmatrix} 1 & 0 \\ -\tfrac{h}{2}V''(q) & 1 \end{bmatrix} = 1, \\ \det\begin{bmatrix} 1 & h\,T''(p) \\ 0 & 1 \end{bmatrix} = 1, \end{gathered}$$

and because determinants multiply, every leapfrog step preserves area exactly, for any $$h$$. In two dimensions this property is precisely what **symplectic** means (in higher dimensions symplecticity is a stronger condition, which leapfrog also satisfies).

![A square patch of states on the harmonic oscillator: seven explicit Euler steps inflate it and spiral it off the circle, while leapfrog's kick (vertical shear), drift (horizontal shear), kick only shear it, keeping its area at exactly 1.000]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/leapfrog-shears.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 4. A small square of starting states on a simple oscillator, stepped forward by each method. Euler steps make the square grow and drift outward, off its circle. Leapfrog's three moves only slide the square up and down or sideways, like pushing a deck of cards, so its shape tilts while its area stays exactly the same (1.000).*

The consequence for energy comes from backward error analysis ([Hairer, Lubich & Wanner, 2003](https://doi.org/10.1017/S0962492902000144)). To very high accuracy, the leapfrog trajectory is the exact trajectory of a nearby system with a **shadow Hamiltonian**

$$\tilde H = H + h^2 H_2 + h^4 H_4 + \dots$$

which leapfrog conserves (over exponentially long times, for analytic $$H$$, which includes the pendulum and tanh networks). Since $$\tilde H$$ is fixed and lies within $$O(h^2)$$ of $$H$$, the true energy can only oscillate by $$O(h^2)$$, and the error never accumulates. Euler has no such conserved shadow quantity, so its error compounds.

Cell 3 tests these predictions on the exact pendulum field. The functions `euler_step` and `leapfrog_step` accept any vector field, so the same code later steps the neural networks, and `step_det` computes the Jacobian determinant of a single step with autograd.

```python
def true_field(z: torch.Tensor) -> torch.Tensor:
    """The exact pendulum vector field (dq/dt, dp/dt) = (p, -sin q)."""
    return torch.stack([z[:, 1], -torch.sin(z[:, 0])], dim=1)

def euler_step(field: Field, z: torch.Tensor, h: float) -> torch.Tensor:
    return z + h * field(z)

def leapfrog_step(field: Field, z: torch.Tensor, h: float) -> torch.Tensor:
    """Kick-drift-kick (Stormer-Verlet). Symplectic when dq/dt depends only on p and dp/dt only on q."""
    q, p = z[:, :1], z[:, 1:]
    p = p + 0.5 * h * field(torch.cat([q, p], 1))[:, 1:]  # kick: p moves, q fixed (vertical shear)
    q = q + h * field(torch.cat([q, p], 1))[:, :1]        # drift: q moves, p fixed (horizontal shear)
    p = p + 0.5 * h * field(torch.cat([q, p], 1))[:, 1:]  # kick again
    return torch.cat([q, p], 1)

def rollout(field: Field, step, z0: torch.Tensor, h: float, n_steps: int) -> torch.Tensor:
    """Apply `step` n_steps times; returns states of shape (n_steps + 1, N, 2)."""
    zs = [z0]
    for _ in range(n_steps):
        zs.append(step(field, zs[-1], h).detach())  # detach: no autograd graph across time steps
    return torch.stack(zs)

def rel_energy(traj: torch.Tensor) -> torch.Tensor:
    E = pendulum_energy(traj[..., 0], traj[..., 1])
    return E / E[0]

H_STEP = 0.1
small = rollout(true_field, euler_step, torch.tensor([[0.1, 0.0]]), H_STEP, 1000)
ratio_small = rel_energy(small)[:, 0]
print(f"Euler, small swing (q0 = 0.1), 200 steps: E/E0 = {ratio_small[200]:.3f} | predicted (1 + h^2)^200 = {(1 + H_STEP**2)**200:.3f}")
big_euler = rel_energy(rollout(true_field, euler_step, torch.tensor([[1.0, 0.0]]), H_STEP, 1000))[:, 0]
print(f"Euler, q0 = 1.0, 1000 steps: E/E0 = {big_euler[-1]:.1f}  (the pendulum has been pumped over the top)")

lf_err = {}
for h in (0.1, 0.05):
    n = round(100 / h)  # same physical time T = 100 for both step sizes
    lf_err[h] = (rel_energy(rollout(true_field, leapfrog_step, torch.tensor([[1.0, 0.0]]), h, n))[:, 0] - 1)
    print(f"Leapfrog, q0 = 1.0, h = {h:<4}, T = 100: max |E/E0 - 1| = {lf_err[h].abs().max():.2e} | final = {lf_err[h][-1]:+.2e}")
print(f"halving h shrinks leapfrog's energy wobble by {lf_err[0.1].abs().max() / lf_err[0.05].abs().max():.2f}x  (O(h^2) predicts 4x)")

def step_det(step, field: Field, z: torch.Tensor, h: float) -> float:
    """Determinant of the Jacobian of one integrator step: how much it scales phase-space area."""
    J = torch.autograd.functional.jacobian(lambda x: step(field, x.view(1, 2), h).view(2), z)
    return torch.linalg.det(J).item()

for q in (0.0, 1.0, 2.5):
    z = torch.tensor([q, 0.3])
    print(f"q = {q:3.1f}: Euler det = {step_det(euler_step, true_field, z, H_STEP):.6f} (1 + h^2 cos q = {1 + H_STEP**2 * math.cos(q):.6f})"
          f" | leapfrog det = {step_det(leapfrog_step, true_field, z, H_STEP):.6f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.4))
steps = np.arange(301)
ax1.semilogy(steps, ratio_small[:301], lw=2, label="explicit Euler, q0 = 0.1")
ax1.semilogy(steps, (1 + H_STEP**2) ** steps, "k--", lw=1, label="predicted (1 + h^2)^n")
ax1.set(xlabel="step n", ylabel="E_n / E_0 (log)", title="Euler pumps energy in every step")
ax1.legend(fontsize=8)
for h, c in zip(lf_err, ["C1", "C2"]):
    ax2.plot(np.arange(len(lf_err[h])) * h, lf_err[h], color=c, lw=0.8, label=f"leapfrog, h = {h}")
ax2.set(xlabel="time t", ylabel="E / E_0 - 1", title="Leapfrog's energy error wobbles but never drifts")
ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()
```
```text
Euler, small swing (q0 = 0.1), 200 steps: E/E0 = 7.242 | predicted (1 + h^2)^200 = 7.316
Euler, q0 = 1.0, 1000 steps: E/E0 = 12.0  (the pendulum has been pumped over the top)
Leapfrog, q0 = 1.0, h = 0.1 , T = 100: max |E/E0 - 1| = 2.31e-03 | final = -2.38e-04
Leapfrog, q0 = 1.0, h = 0.05, T = 100: max |E/E0 - 1| = 5.77e-04 | final = -6.73e-05
halving h shrinks leapfrog's energy wobble by 4.00x  (O(h^2) predicts 4x)
q = 0.0: Euler det = 1.010000 (1 + h^2 cos q = 1.010000) | leapfrog det = 1.000000
q = 1.0: Euler det = 1.005403 (1 + h^2 cos q = 1.005403) | leapfrog det = 1.000000
q = 2.5: Euler det = 0.991989 (1 + h^2 cos q = 0.991989) | leapfrog det = 1.000000
```
![Output of cell 3]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/cell-03-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 5. Left: under Euler, the energy of an exact pendulum grows by the same factor at every step, so on a logarithmic scale it rises as a straight line, matching the predicted curve. Right: under leapfrog, the energy error rises and falls inside a fixed band and never drifts. Halving the step size (green) makes the band four times narrower.*

All three predictions are confirmed.

- Euler's growth is geometric. Starting from $$q_0 = 0.1$$, 200 steps multiply the energy by 7.242, against a predicted $$(1 + h^2)^{200} = 7.316$$ (the pendulum is not exactly harmonic, even at 0.1 rad). Starting from $$q_0 = 1.0$$, 1,000 steps leave 12.0 times the initial energy, well beyond the separatrix at $$2/0.4597 \approx 4.35$$: exact physics, stepped with Euler, ends up spinning over the top.
- Leapfrog oscillates without drifting. At $$h = 0.1$$ the largest energy error is $$2.31 \times 10^{-3}$$, and the final error is ten times smaller. Halving $$h$$ shrinks the error band by a factor of 4.00, the $$h^2$$ scaling of the shadow Hamiltonian appearing directly in the numbers.
- The determinants match the derivation to six digits. Euler's are $$1.010000$$, $$1.005403$$ and $$0.991989$$ at $$q = 0, 1, 2.5$$, exactly $$1 + h^2\cos q$$, while leapfrog's are $$1.000000$$.

Cell 3 contains no neural network at all, so no amount of training can fix this half of the problem.

## The model: learning an energy instead of a velocity

The standard way to learn dynamics is direct regression: an MLP $$f_\theta$$ maps $$(q, p)$$ to $$(\dot q, \dot p)$$ and is trained with mean squared error. Nothing in this model encodes the existence of energy. Its outputs can form any vector field, including one that spirals gently inward or outward. Such a spiral costs almost nothing in MSE, yet it compounds over a rollout.

Cell 4 builds the dataset and this baseline. The setup follows [Greydanus et al. (2019)](https://arxiv.org/abs/1906.01563) in training on noisy derivative targets. Here the targets are true derivatives at 1,000 random states with $$q \in [-\pi, \pi]$$ and $$p \in [-2.5, 2.5]$$ (covering both sides of the separatrix), plus Gaussian noise with standard deviation 0.05; a further 1,000 clean states are held out for testing. The MLP has two hidden layers of 128 tanh units and is trained with full-batch Adam for 2,000 steps. Every model in the post shares this data, width, optimiser and step count, so only the model structure and the integrator differ.

```python
N_TRAIN, N_TEST, NOISE, TRAIN_STEPS = 1000, 1000, 0.05, 2000
gen = torch.Generator().manual_seed(SEED)

def sample_states(n: int) -> torch.Tensor:
    """States drawn uniformly from the box q in [-pi, pi], p in [-2.5, 2.5] (covers both sides of the separatrix)."""
    box = torch.tensor([math.pi, 2.5])
    return (torch.rand(n, 2, generator=gen) * 2 - 1) * box

z_train = sample_states(N_TRAIN)
dz_train = true_field(z_train) + NOISE * torch.randn(N_TRAIN, 2, generator=gen)  # noisy derivative targets
z_test = sample_states(N_TEST)
dz_test = true_field(z_test)  # clean targets for evaluation

def mlp(in_dim: int, out_dim: int, width: int = 128) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, out_dim))

class VectorFieldMLP(nn.Module):
    """Baseline: regress the velocity vector (dq/dt, dp/dt) directly from (q, p)."""
    def __init__(self) -> None:
        super().__init__()
        self.net = mlp(2, 2)

    def forward(self, z: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        return self.net(z)

def train(model: nn.Module, z: torch.Tensor, dz: torch.Tensor, steps: int = TRAIN_STEPS, lr: float = 1e-3) -> nn.Module:
    """Full-batch Adam on the derivative MSE, cosine-decayed learning rate."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for step in range(steps + 1):
        loss = ((model(z, create_graph=True) - dz) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0:
            print(f"  step {step:4d} | train MSE (noisy targets) = {loss.item():.2e}")
    return model

def report(model: nn.Module, name: str) -> None:
    field_mse = ((model(z_test) - dz_test) ** 2).mean().item()
    print(f"{name}: held-out derivative MSE = {field_mse:.1e} | one-step next-state MSE at h = {H_STEP} = {H_STEP**2 * field_mse:.1e}")

torch.manual_seed(SEED)
mlp_model = train(VectorFieldMLP(), z_train, dz_train)
report(mlp_model, "MLP")
print(f"MLP parameters: {sum(p.numel() for p in mlp_model.parameters()):,}")
```
```text
  step    0 | train MSE (noisy targets) = 1.12e+00
  step  500 | train MSE (noisy targets) = 2.92e-03
  step 1000 | train MSE (noisy targets) = 2.53e-03
  step 1500 | train MSE (noisy targets) = 2.48e-03
  step 2000 | train MSE (noisy targets) = 2.48e-03
MLP: held-out derivative MSE = 1.8e-04 | one-step next-state MSE at h = 0.1 = 1.8e-06
MLP parameters: 17,154
```

The training loss settles at $$2.48 \times 10^{-3}$$, which is the noise floor ($$0.05^2 = 2.5 \times 10^{-3}$$), meaning all of the signal has been fitted. The held-out derivative error is $$1.8 \times 10^{-4}$$. Multiplied by the squared step size at $$h = 0.1$$, which converts a velocity error into the error it adds to one step, this gives $$1.8 \times 10^{-6}$$, the figure the output labels "one-step next-state MSE". This is the model described at the start of the post.

**The Hamiltonian Neural Network** instead predicts a single scalar, a learned energy $$H_\theta(q, p)$$, and *derives* the velocity from Hamilton's equations:

$$\dot z = J\,\nabla_z H_\theta(z).$$

Autograd supplies the gradient. In return, the model gains two guarantees that hold for every setting of the weights, before any training takes place.

*Guarantee 1: $$H_\theta$$ is conserved.* By the chain rule,

$$\frac{dH_\theta}{dt} = \nabla H_\theta^\top \dot z = \nabla H_\theta^\top J\, \nabla H_\theta = 0.$$

because $$J$$ is skew-symmetric: the scalar $$v^\top J v$$ equals its own transpose $$v^\top J^\top v = -v^\top J v$$, so it must be zero. In two dimensions, $$J$$ maps $$(a, b)$$ to $$(b, -a)$$, which is perpendicular to it. This is the primer's picture ("rotate the gradient, slide along the contour") applied to a learned landscape.

*Guarantee 2: the flow preserves area.* Divergence measures how quickly a vector field expands area locally. For the HNN,

$$\begin{aligned} \nabla \cdot \dot z &= \frac{\partial}{\partial q}\frac{\partial H_\theta}{\partial p} + \frac{\partial}{\partial p}\left(-\frac{\partial H_\theta}{\partial q}\right) \\ &= \frac{\partial^2 H_\theta}{\partial q\,\partial p} - \frac{\partial^2 H_\theta}{\partial p\,\partial q} = 0, \end{aligned}$$

since the mixed partial derivatives of a smooth (tanh) network are equal. The flow therefore neither shrinks nor inflates any region of phase space, which is **Liouville's theorem**, holding here by construction.

The conserved quantity is $$H_\theta$$, the *learned* energy, which is not the same as the true energy $$H$$. The HNN's orbits are contours of its own energy surface, and wherever that surface is inaccurate, the true energy varies along the orbit by roughly the size of the mismatch. The resulting error is bounded and does not grow, although it is not zero.

One design decision remains. Leapfrog's moves are shears only if $$\partial H / \partial q$$ depends on $$q$$ alone and $$\partial H / \partial p$$ on $$p$$ alone. For a general $$H_\theta(q, p)$$, the kick would need $$\partial H_\theta / \partial q$$ evaluated at the *new* momentum, which turns each step into an implicit equation. The energy is therefore learned in **separable** form,

$$H_\theta(q, p) = T_\theta(p) + V_\theta(q),$$

with one small MLP each for the kinetic and potential energy, so that leapfrog remains explicit. The cost is that systems in which $$q$$ and $$p$$ are coupled (a double pendulum in angle coordinates, or a charged particle in a magnetic field) require an implicit symplectic integrator such as the implicit midpoint rule, at several network evaluations per step.

![Three pipelines: the baseline MLP maps (q, p) straight to a velocity that can be any vector field; the separable HNN predicts one scalar H_theta = V_theta(q) + T_theta(p), differentiates it and rotates the gradient by J, so dH_theta/dt = 0 for any weights, then steps with leapfrog; the Port-Hamiltonian network multiplies the same gradient by (J - R) with R = L L^T, so dH_theta/dt <= 0]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/mlp-vs-hnn.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 6. The three models side by side. The plain MLP (top) maps a state straight to a velocity, and nothing stops that velocity field from creating energy. The HNN (middle) outputs a single energy value, takes its gradient and rotates it by 90 degrees, which keeps its learned energy constant by construction. The Port-Hamiltonian network (bottom) adds a learned friction term, so its energy can only go down.*

Cell 5 contains the whole model. `energy` computes $$T_\theta(p) + V_\theta(q)$$, `grad_energy` differentiates it, and `forward` rotates the gradient by $$J$$, returning $$(\partial H/\partial p,\ -\partial H/\partial q)$$. The subtle line is `create_graph=True`. The loss is defined on a *gradient* of $$H_\theta$$, so backpropagating through it requires second derivatives, and autograd must retain the graph of the first gradient. Rollouts do not need this, so the flag is switched off there.

```python
class SeparableHNN(nn.Module):
    """Learn one scalar H_theta(q, p) = T_theta(p) + V_theta(q); the dynamics are J grad H_theta."""
    def __init__(self) -> None:
        super().__init__()
        self.T = mlp(1, 1)  # kinetic energy, a function of momentum only
        self.V = mlp(1, 1)  # potential energy, a function of position only

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        return self.T(z[:, 1:]) + self.V(z[:, :1])

    def grad_energy(self, z: torch.Tensor, create_graph: bool) -> torch.Tensor:
        with torch.enable_grad():
            z = z if z.requires_grad else z.detach().requires_grad_(True)
            # create_graph=True during training: the loss is on a gradient, so we backprop through a gradient
            return torch.autograd.grad(self.energy(z).sum(), z, create_graph=create_graph)[0]

    def forward(self, z: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        dH = self.grad_energy(z, create_graph)
        return torch.cat([dH[:, 1:], -dH[:, :1]], dim=1)  # J grad H = (dH/dp, -dH/dq)

torch.manual_seed(SEED)
hnn = train(SeparableHNN(), z_train, dz_train)
report(hnn, "HNN")
print(f"HNN parameters: {sum(p.numel() for p in hnn.parameters()):,}")

q_grid = torch.linspace(-math.pi, math.pi, 200).unsqueeze(1)
p_grid = torch.linspace(-2.5, 2.5, 200).unsqueeze(1)
with torch.no_grad():
    V_learned = (hnn.V(q_grid) - hnn.V(torch.zeros(1, 1))).squeeze()  # energy is only defined up to a constant
    T_learned = (hnn.T(p_grid) - hnn.T(torch.zeros(1, 1))).squeeze()
V_true, T_true = (1 - torch.cos(q_grid)).squeeze(), (0.5 * p_grid**2).squeeze()
print(f"max |V_theta - (1 - cos q)| = {(V_learned - V_true).abs().max():.3f} | max |T_theta - p^2/2| = {(T_learned - T_true).abs().max():.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.2))
ax1.plot(q_grid, V_true, "k--", lw=1, label="true 1 - cos q"); ax1.plot(q_grid, V_learned, lw=2, label="learned V_theta(q)")
ax1.set(xlabel="q", ylabel="potential energy", title="Learned potential"); ax1.legend(fontsize=8)
ax2.plot(p_grid, T_true, "k--", lw=1, label="true p^2 / 2"); ax2.plot(p_grid, T_learned, lw=2, color="C1", label="learned T_theta(p)")
ax2.set(xlabel="p", ylabel="kinetic energy", title="Learned kinetic energy"); ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()
```
```text
  step    0 | train MSE (noisy targets) = 1.19e+00
  step  500 | train MSE (noisy targets) = 2.51e-03
  step 1000 | train MSE (noisy targets) = 2.46e-03
  step 1500 | train MSE (noisy targets) = 2.45e-03
  step 2000 | train MSE (noisy targets) = 2.45e-03
HNN: held-out derivative MSE = 5.0e-05 | one-step next-state MSE at h = 0.1 = 5.0e-07
HNN parameters: 33,794
max |V_theta - (1 - cos q)| = 0.021 | max |T_theta - p^2/2| = 0.009
```
![Output of cell 5]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/cell-05-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 7. The two parts of the energy the HNN learned, plotted against the true formulas (dashed). Both the learned potential energy (left) and the learned kinetic energy (right) lie almost exactly on the true curves, even though the network only ever saw noisy velocities.*

The HNN also reaches the noise floor ($$2.45 \times 10^{-3}$$), with a held-out error of $$5.0 \times 10^{-5}$$, 3.6 times lower than the MLP's, most likely because a model that can only express Hamiltonian fields cannot fit the non-Hamiltonian part of the noise. It does have twice as many parameters (33,794 versus 17,154). The rollouts below show that this is not what separates the two models.

The learned components correspond to recognisable physics. $$V_\theta$$ lies within 0.021 of $$1 - \cos q$$ and $$T_\theta$$ within 0.009 of $$p^2/2$$, compared after subtracting their values at zero (adding a constant to $$H_\theta$$ changes no gradient, so the offset is arbitrary). The network recovered gravity and kinetic energy from noisy velocities alone, because $$J\nabla H_\theta$$ only produces the right velocities if the learned energy is approximately right.

## Testing every combination of model and integrator

The experiment now has two models with similar one-step accuracy and two integrators. Cell 6 runs all four combinations from $$z_0 = (1, 0)$$ (a 57° swing, $$E_0 = 0.4597$$) at $$h = 0.1$$ for 1,000 steps against the `DOP853` ground truth, and reports the range of the true energy and the trajectory error. It then runs both leapfrog models for 10,000 steps, to answer a question that 1,000 steps cannot: is the energy error drifting, or only oscillating?

```python
N_ROLL = 1000
z0 = torch.tensor([[1.0, 0.0]])
t_roll = np.arange(N_ROLL + 1) * H_STEP
ref = solve_ivp(pendulum_rhs, (0, t_roll[-1]), z0[0].numpy(), method="DOP853", rtol=1e-10, atol=1e-12, t_eval=t_roll).y.T
ref_t = torch.from_numpy(ref)

models = {"MLP": mlp_model, "HNN": hnn}
integrators = {"Euler": euler_step, "leapfrog": leapfrog_step}
grid = {}
print(f"{'model + integrator':<18} | {'min E/E0':>8} | {'max E/E0':>9} | {'traj MSE (mean)':>15}")
for m_name, model in models.items():
    for i_name, step in integrators.items():
        traj = rollout(lambda z: model(z), step, z0, H_STEP, N_ROLL)[:, 0]
        e = rel_energy(traj)
        mse_t = ((traj - ref_t) ** 2).sum(1)
        grid[f"{m_name}+{i_name}"] = {"traj": traj, "E": e, "mse": mse_t}
        print(f"{m_name + ' + ' + i_name:<18} | {e.min():8.3f} | {e.max():9.3f} | {mse_t.mean():15.2e}")

best = grid["HNN+leapfrog"]["traj"]
with torch.no_grad():
    H_rest = hnn.energy(torch.zeros(1, 2)).item()  # H_theta has an arbitrary additive constant: measure from rest
    H_theta = hnn.energy(best).squeeze() - H_rest
E_true = pendulum_energy(best[:, 0], best[:, 1])
print(f"\nHNN + leapfrog: learned H_theta / H_theta(start) stays in [{(H_theta / H_theta[0]).min():.4f}, {(H_theta / H_theta[0]).max():.4f}]")
print(f"                true E / E0               stays in [{(E_true / E_true[0]).min():.4f}, {(E_true / E_true[0]).max():.4f}]")

N_LONG = 10_000  # 10x longer, leapfrog only: does the energy error drift or stay bounded?
long_err = {}
for m_name, model in models.items():
    e = rel_energy(rollout(lambda z: model(z), leapfrog_step, z0, H_STEP, N_LONG)[:, 0])
    long_err[m_name] = (e - 1).abs()
    print(f"{m_name} + leapfrog, {N_LONG:,} steps: max |E/E0 - 1| in steps 0-1k = {long_err[m_name][:1000].max():.3f}, "
          f"in steps 9k-10k = {long_err[m_name][-1000:].max():.3f}")
np.savez(ARTIFACTS / "rollouts_2x2.npz", t=t_roll, ref=ref, **{k.replace("+", "_"): v["traj"].numpy() for k, v in grid.items()},
         **{f"long_{k}_abs_err": v.numpy() for k, v in long_err.items()})

COLORS = {"MLP+Euler": "C3", "MLP+leapfrog": "C1", "HNN+Euler": "C4", "HNN+leapfrog": "C2"}
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
(ax_ph, ax_E), (ax_mse, ax_long) = axes
ax_ph.contour(qq, pp, HH, levels=np.linspace(0.1, 4, 14), colors="0.85", linewidths=0.7)
for name, r in grid.items():
    ax_ph.plot(wrap(r["traj"][:, 0].numpy()), r["traj"][:, 1], color=COLORS[name], lw=0.6, label=name)
    ax_E.semilogy(t_roll, r["E"], color=COLORS[name], lw=1.2, label=name)
    ax_mse.semilogy(t_roll, r["mse"] + 1e-12, color=COLORS[name], lw=1.2, label=name)
ax_ph.plot(ref[:, 0], ref[:, 1], "k--", lw=1.2, label="truth")
for m_name, err in long_err.items():
    ax_long.semilogy(np.arange(N_LONG + 1) * H_STEP, err + 1e-12, color=COLORS[f"{m_name}+leapfrog"], lw=0.6, label=f"{m_name}+leapfrog")
ax_ph.set(xlim=(-math.pi, math.pi), ylim=(-3, 3), xlabel="q", ylabel="p", title="Phase space, 1,000 steps")
ax_E.set(xlabel="time t", ylabel="true E / E0 (log)", title="True energy along each rollout")
ax_mse.set(xlabel="time t", ylabel="squared error vs truth (log)", title="Trajectory error")
ax_long.set(xlabel="time t", ylabel="|E / E0 - 1| (log)", title=f"Leapfrog only, {N_LONG:,} steps")
for ax in (ax_ph, ax_E, ax_long):
    ax.legend(fontsize=7, loc="upper right")
plt.tight_layout(); plt.show()
```
```text
model + integrator | min E/E0 |  max E/E0 | traj MSE (mean)
MLP + Euler        |    1.000 | 41954.302 |        2.27e+04
MLP + leapfrog     |    0.997 |     1.074 |        1.15e+00
HNN + Euler        |    0.005 |     4.753 |        1.73e+02
HNN + leapfrog     |    0.998 |     1.025 |        5.45e-02

HNN + leapfrog: learned H_theta / H_theta(start) stays in [0.9977, 1.0000]
                true E / E0               stays in [0.9981, 1.0253]
MLP + leapfrog, 10,000 steps: max |E/E0 - 1| in steps 0-1k = 0.074, in steps 9k-10k = 731852.295
HNN + leapfrog, 10,000 steps: max |E/E0 - 1| in steps 0-1k = 0.025, in steps 9k-10k = 0.025
```
![Output of cell 6]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/cell-06-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 8. Top left: the paths the four combinations trace in phase space. The two leapfrog runs stay close to the true orbit (black) over 1,000 steps, while the two Euler runs spiral away. Top right: the true energy over time, on a logarithmic scale. Bottom left: how far each run drifts from the true trajectory. Bottom right: the two leapfrog runs extended to 10,000 steps. The MLP's energy error creeps upward and then explodes, while the HNN's stays in the same band from start to finish.*

Each combination behaves differently:

- **MLP + Euler** gains energy from the first step, crosses the separatrix at about t = 23 (the energy curve shoots up shortly before $$t = 30$$), and ends at 41,954 times its starting energy.
- **HNN + Euler** shows that a correct model structure cannot compensate for a poor integrator. For 30 time units its energy curve lies on top of the MLP's. It peaks at 4.75 times the initial energy, goes over the top, then drains to 0.005 times and recovers. Since $$\nabla H^\top f = 0$$, a Taylor expansion puts the energy change of one Euler step at about $$\tfrac{h^2}{2}\left(p^2 \cos q + \sin^2 q\right)$$ (for the exact field that the HNN approximates), which is negative near the top of the swing, where $$\cos q < 0$$.
- **MLP + leapfrog** is the misleading case. Over 1,000 steps its energy stays between 0.997 and 1.074 times the initial value, which looks acceptable. The 10,000-step run (bottom right) shows the error slowly increasing, followed by a separatrix crossing near $$t = 700$$ and a runaway to 731,852 times the initial energy.
- **HNN + leapfrog** shows no trend. Its energy stays between 0.998 and 1.025 times the initial value, with the same worst-case error (0.025) in the last thousand steps as in the first.

The two "HNN + leapfrog" lines in the output distinguish two kinds of error. The model's own energy $$H_\theta$$ (measured relative to its learned resting state) stays in a band from 0.9977 to 1.0000, a width of $$2.3 \times 10^{-3}$$. That is essentially the same size as the $$2.31 \times 10^{-3}$$ shadow-Hamiltonian oscillation leapfrog showed on the *exact* pendulum in cell 3, as expected when the learned energy is close to the true one. The true energy moves in a wider band, up to 1.025, because the orbit follows a contour of $$H_\theta$$ rather than $$H$$. The integrator's error is therefore small and oscillatory, the model's error is larger and fixed, and neither grows.

One caveat appears in the bottom-left panel. Even HNN + leapfrog drifts away from the true trajectory, reaching a mean squared error of $$5.45 \times 10^{-2}$$, because its period is slightly wrong. Structure keeps the model on a plausible orbit; it does not keep the model at the correct point along that orbit.

Taken together, the one-step losses of the two models lie within a factor of four of each other, and over 1,000 steps both leapfrog models look bounded (worst energy errors of 7.4% and 2.5%). Only the long rollout separates them, and only the model with both forms of structure survives it.

## Liouville's theorem in action

The zero-divergence result predicts a second invariant, phase-space area, which can be observed directly by pushing a cloud of states through each model. Cell 7 starts 100 states in a $$0.3 \times 0.3$$ square at $$(1, 0)$$, together with a 1,000-point boundary loop used to measure area with the shoelace formula, and runs all four combinations for 200 steps. It also computes the divergence of each learned field with autograd on the held-out states.

```python
def square_patch(center: tuple[float, float], side: float, n_grid: int = 10, n_edge: int = 250) -> tuple[torch.Tensor, torch.Tensor]:
    """100 interior states on a grid, plus a densely sampled boundary loop for measuring area."""
    c = torch.tensor(center)
    s = torch.linspace(-side / 2, side / 2, n_grid)
    interior = torch.stack(torch.meshgrid(s, s, indexing="ij"), -1).reshape(-1, 2) + c
    u = torch.linspace(-side / 2, side / 2, n_edge + 1)[:-1]
    hs = side / 2
    edges = [torch.stack([u, torch.full_like(u, -hs)], 1), torch.stack([torch.full_like(u, hs), u], 1),
             torch.stack([-u, torch.full_like(u, hs)], 1), torch.stack([torch.full_like(u, -hs), -u], 1)]
    return interior, torch.cat(edges) + c

def polygon_area(loop: torch.Tensor) -> float:
    """Shoelace formula for a closed polygon given as (M, 2) vertices in order."""
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * (x * y.roll(-1) - x.roll(-1) * y).sum().abs().item()

N_BLOB = 200
interior, boundary = square_patch(center=(1.0, 0.0), side=0.3)
A0 = polygon_area(boundary)
blob = {}
for m_name, model in models.items():
    for i_name, step in integrators.items():
        pts = rollout(lambda z: model(z), step, torch.cat([interior, boundary]), H_STEP, N_BLOB)
        areas = np.array([polygon_area(pts[k, len(interior):]) / A0 for k in range(N_BLOB + 1)])
        blob[f"{m_name}+{i_name}"] = {"pts": pts[::5].numpy(), "area": areas}
        print(f"{m_name + ' + ' + i_name:<18}: area / initial area after {N_BLOB} steps = {areas[-1]:.4f} (min {areas.min():.4f}, max {areas.max():.4f})")

def divergence(model: nn.Module, z: torch.Tensor) -> torch.Tensor:
    """d(dq/dt)/dq + d(dp/dt)/dp via autograd: the local rate at which the field expands area."""
    z = z.detach().requires_grad_(True)
    f = model(z, create_graph=True)
    dfq = torch.autograd.grad(f[:, 0].sum(), z, create_graph=True)[0][:, 0]
    dfp = torch.autograd.grad(f[:, 1].sum(), z, create_graph=True)[0][:, 1]
    return (dfq + dfp).detach()

for name, model in models.items():
    div = divergence(model, z_test)
    print(f"{name} field divergence on held-out states: mean |div| = {div.abs().mean():.1e}, max |div| = {div.abs().max():.1e}")
np.savez(ARTIFACTS / "liouville_blob.npz", n_interior=len(interior), t=np.arange(0, N_BLOB + 1, 5) * H_STEP,
         **{k.replace("+", "_") + "_pts": v["pts"] for k, v in blob.items()},
         **{k.replace("+", "_") + "_area": v["area"] for k, v in blob.items()})

fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
for ax, ((name, r), c) in zip(axes[:4], zip(blob.items(), ["C3", "C1", "C4", "C2"])):
    ax.contour(qq, pp, HH, levels=np.linspace(0.1, 4, 14), colors="0.85", linewidths=0.6)
    for k, alpha in ((0, 0.35), (-1, 1.0)):
        ax.fill(r["pts"][k, len(interior):, 0], r["pts"][k, len(interior):, 1], color=c, alpha=alpha * 0.5)
    ax.set(xlim=(-math.pi, math.pi), ylim=(-3, 3), title=f"{name}\narea x{r['area'][-1]:.3f}", xlabel="q")
    axes[4].plot(np.arange(N_BLOB + 1) * H_STEP, r["area"], color=c, label=name)
axes[0].set_ylabel("p")
axes[4].set(xlabel="time t", ylabel="area / initial area", title="Phase-space area"); axes[4].legend(fontsize=7)
plt.tight_layout(); plt.show()
```
```text
MLP + Euler       : area / initial area after 200 steps = 2.6223 (min 1.0000, max 2.8356)
MLP + leapfrog    : area / initial area after 200 steps = 1.1593 (min 1.0000, max 1.1911)
HNN + Euler       : area / initial area after 200 steps = 2.2453 (min 1.0000, max 2.3909)
HNN + leapfrog    : area / initial area after 200 steps = 1.0000 (min 1.0000, max 1.0000)
MLP field divergence on held-out states: mean |div| = 2.7e-02, max |div| = 2.1e-01
HNN field divergence on held-out states: mean |div| = 0.0e+00, max |div| = 0.0e+00
```
![Output of cell 7]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/cell-07-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 9. The faint square marks where 100 starting states begin; the coloured shape is where they end up after 200 steps. Each panel title gives the final area relative to the starting area. Only HNN + leapfrog keeps it at exactly 1.000. The rightmost panel tracks the area over time for all four combinations.*

After 200 steps the area has grown by a factor of 2.62 under MLP + Euler, 1.16 under MLP + leapfrog and 2.25 under HNN + Euler. Under HNN + leapfrog it reads 1.0000 at every step, even as the patch shears into a curved sliver. The shearing happens because higher-energy states swing slightly more slowly, so the outer edge of the patch falls behind. Liouville's theorem constrains area, not shape.

The divergence explains the difference. The MLP's field has a divergence averaging $$2.7 \times 10^{-2}$$ in magnitude (up to 0.21), so it acts as a weak source or sink almost everywhere. The HNN's divergence is exactly $$0.0$$, because with a separable energy $$\partial \dot q / \partial q = \partial T_\theta'(p) / \partial q$$ is identically zero, and so is the other term.

This also explains why leapfrog could not rescue the MLP. The MLP's $$\dot p$$ depends on $$p$$ and its $$\dot q$$ on $$q$$, so its kick and drift have determinants $$1 + \tfrac{h}{2}\,\partial f_p / \partial p$$ and $$1 + h\,\partial f_q / \partial q$$ rather than 1. A symplectic integrator preserves the structure of the vector field it is given, and an unstructured field has no structure to preserve.

![A 0.3 by 0.3 patch of 100 pendulum states pushed through four model and integrator pairs for 200 steps: its area grows 2.62x under MLP + Euler, 1.16x under MLP + leapfrog and 2.25x under HNN + Euler, while under HNN + leapfrog it shears into a crescent at exactly 1.000x its starting area]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/liouville-blob.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 10. The same experiment as an animation. Under HNN + leapfrog, the patch of states stretches into a thin curved sliver, yet its area never changes. Under the other three combinations, the patch grows as it moves.*

## When energy should leave: Port-Hamiltonian networks

Real machines have friction and motors, so strict energy conservation is the wrong prior for them. The remedy is to change the structure, keeping the idea of building it in. The **Port-Hamiltonian** form, a classical framework from control theory that [Desai et al. (2021)](https://arxiv.org/abs/2107.08024) adapted to neural networks, is

$$\dot z = \big(J - R(z)\big)\,\nabla_z H(z) + G(z)\,u,$$

where $$R(z)$$ is a symmetric positive semidefinite **dissipation** matrix (representing friction or drag), $$u$$ is an external input such as a motor torque, and $$G(z)$$ determines where that input enters. The same chain-rule argument gives

$$\begin{aligned} \frac{dH}{dt} &= \underbrace{\nabla H^\top J\,\nabla H}_{=\,0} - \nabla H^\top R\,\nabla H + \nabla H^\top G\,u \\ &\le\; \nabla H^\top G\,u. \end{aligned}$$

Positive semidefiniteness means $$v^\top R\, v \ge 0$$. With the motor off, the energy can therefore only decrease, and with the motor on, it can increase by at most the power injected. This is the energy balance of a real machine, expressed as a guarantee.

To ensure the guarantee holds throughout training, $$R = L L^\top$$ is parameterised through a learned matrix $$L$$, so that $$v^\top L L^\top v = \lVert L^\top v \rVert^2 \ge 0$$ regardless of what the optimiser does. It is the same strategy as building $$J$$ into the HNN. For the damped pendulum, $$\dot p = -\sin q - \gamma p$$, the true $$R$$ is $$\begin{bmatrix} 0 & 0 \\ 0 & \gamma \end{bmatrix}$$: friction acts on momentum only. The term $$G(z)\,u$$ is where control enters ([Zhong et al., 2019](https://arxiv.org/abs/1909.12077)); here it is zero.

Cell 8 trains a conservative HNN and a `PortHamiltonianNN` (the separable HNN plus a learned lower-triangular $$2 \times 2$$ matrix $$L$$) on a damped pendulum with $$\gamma = 0.1$$, then rolls both out from $$(2, 0)$$ using RK4 at $$h = 0.05$$. RK4 is chosen deliberately. It is not symplectic, but once energy is supposed to leave the system, preserving it is no longer the goal.

```python
GAMMA = 0.1  # true friction coefficient: dp/dt = -sin q - GAMMA * p

def damped_field(z: torch.Tensor) -> torch.Tensor:
    return torch.stack([z[:, 1], -torch.sin(z[:, 0]) - GAMMA * z[:, 1]], dim=1)

class PortHamiltonianNN(SeparableHNN):
    """dz/dt = (J - R) grad H_theta with R = L L^T, which is positive semidefinite for any L."""
    def __init__(self) -> None:
        super().__init__()
        self.L = nn.Parameter(0.1 * torch.randn(2, 2))

    def R(self) -> torch.Tensor:
        L = torch.tril(self.L)
        return L @ L.T

    def forward(self, z: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        dH = self.grad_energy(z, create_graph)
        return torch.cat([dH[:, 1:], -dH[:, :1]], dim=1) - dH @ self.R()  # (J - R) grad H, R symmetric

def rk4_step(field: Field, z: torch.Tensor, h: float) -> torch.Tensor:
    k1 = field(z); k2 = field(z + 0.5 * h * k1); k3 = field(z + 0.5 * h * k2); k4 = field(z + h * k3)
    return z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

dz_damped = damped_field(z_train) + NOISE * torch.randn(N_TRAIN, 2, generator=gen)
torch.manual_seed(SEED)
print("conservative HNN on damped data:"); hnn_damped = train(SeparableHNN(), z_train, dz_damped)
torch.manual_seed(SEED)
print("Port-Hamiltonian NN on damped data:"); phnn = train(PortHamiltonianNN(), z_train, dz_damped)
R = phnn.R().detach()
print(f"learned R = [[{R[0, 0]:.4f}, {R[0, 1]:.4f}], [{R[1, 0]:.4f}, {R[1, 1]:.4f}]]  (true: [[0, 0], [0, {GAMMA}]])")

N_DAMP, H_DAMP = 1000, 0.05
z0_d = torch.tensor([[2.0, 0.0]])
t_d = np.arange(N_DAMP + 1) * H_DAMP
ref_d = solve_ivp(lambda t, z: [z[1], -np.sin(z[0]) - GAMMA * z[1]], (0, t_d[-1]), z0_d[0].numpy(),
                  method="DOP853", rtol=1e-10, atol=1e-12, t_eval=t_d).y.T
damped = {"truth": torch.from_numpy(ref_d),
          "HNN": rollout(lambda z: hnn_damped(z), rk4_step, z0_d, H_DAMP, N_DAMP)[:, 0],
          "PHNN": rollout(lambda z: phnn(z), rk4_step, z0_d, H_DAMP, N_DAMP)[:, 0]}
for name, traj in damped.items():
    E = pendulum_energy(traj[:, 0], traj[:, 1])
    print(f"{name:>5}: true energy {E[0]:.3f} -> {E[-1]:.3f} after t = {t_d[-1]:.0f}")
with torch.no_grad():
    H_ph = phnn.energy(damped["PHNN"]).squeeze()
rises = torch.diff(H_ph)
print(f"PHNN learned energy H_theta: {int((rises > 0).sum())} of {N_DAMP} steps increase it; largest single-step rise = {max(rises.max().item(), 0.0):.1e}")

with torch.no_grad():
    zg = torch.from_numpy(np.stack([qq.ravel(), pp.ravel()], 1))
    H_grid_cons = (hnn.energy(zg) - hnn.energy(torch.zeros(1, 2))).reshape(qq.shape).numpy()
    H_grid_ph = (phnn.energy(zg) - phnn.energy(torch.zeros(1, 2))).reshape(qq.shape).numpy()
np.savez(ARTIFACTS / "energy_bowl.npz", qq=qq, pp=pp, H_conservative=H_grid_cons, H_phnn=H_grid_ph, t=t_d,
         phnn_traj=damped["PHNN"].numpy(), hnn_traj=damped["HNN"].numpy(), truth=ref_d, R=R.numpy())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
for (name, traj), c in zip(damped.items(), ["k", "C4", "C2"]):
    ax1.plot(t_d, pendulum_energy(traj[:, 0], traj[:, 1]), color=c, lw=2 if name == "truth" else 1.2, label=name)
    ax2.plot(traj[:, 0], traj[:, 1], color=c, lw=2 if name == "truth" else 0.8, label=name)
ax1.set(xlabel="time t", ylabel="true energy E", title="Damped pendulum: only the PHNN loses energy"); ax1.legend(fontsize=8)
ax2.contour(qq, pp, HH, levels=np.linspace(0.1, 4, 14), colors="0.85", linewidths=0.6)
ax2.set(xlim=(-math.pi, math.pi), ylim=(-3, 3), xlabel="q", ylabel="p", title="Phase space: spiral into the bottom of the bowl"); ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()
```
```text
conservative HNN on damped data:
  step    0 | train MSE (noisy targets) = 1.21e+00
  step  500 | train MSE (noisy targets) = 1.28e-02
  step 1000 | train MSE (noisy targets) = 1.28e-02
  step 1500 | train MSE (noisy targets) = 1.28e-02
  step 2000 | train MSE (noisy targets) = 1.28e-02
Port-Hamiltonian NN on damped data:
  step    0 | train MSE (noisy targets) = 1.21e+00
  step  500 | train MSE (noisy targets) = 2.61e-03
  step 1000 | train MSE (noisy targets) = 2.55e-03
  step 1500 | train MSE (noisy targets) = 2.54e-03
  step 2000 | train MSE (noisy targets) = 2.54e-03
learned R = [[0.0000, -0.0008], [-0.0008, 0.1013]]  (true: [[0, 0], [0, 0.1]])
truth: true energy 1.416 -> 0.011 after t = 50
  HNN: true energy 1.416 -> 1.416 after t = 50
 PHNN: true energy 1.416 -> 0.011 after t = 50
PHNN learned energy H_theta: 0 of 1000 steps increase it; largest single-step rise = 0.0e+00
```
![Output of cell 8]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/cell-08-out-1.png' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 11. A pendulum with friction. Left: the true energy over time. The conservative HNN (purple) cannot lose energy and keeps swinging at its starting level, while the Port-Hamiltonian network (green) follows the true decay (black) almost exactly. Right: the same runs in phase space. The true and Port-Hamiltonian paths spiral in to the resting point at the centre, while the HNN keeps circling.*

The conservative HNN plateaus at a training MSE of $$1.28 \times 10^{-2}$$, five times the noise floor, and in rollout its energy goes from 1.416 to 1.416: it swings indefinitely. The Port-Hamiltonian network reaches the noise floor and learns

$$\begin{gathered} R \approx \begin{bmatrix} 0.0000 & -0.0008 \\ -0.0008 & 0.1013 \end{bmatrix} \\ \text{against}\quad \begin{bmatrix} 0 & 0 \\ 0 & 0.1 \end{bmatrix}: \end{gathered}$$

that is, friction on momentum only, with its strength within 1.3% of the true value, without being told where to look. Its energy follows the true decay from 1.416 down to 0.011, and the learned $$H_\theta$$ increased in 0 of 1,000 steps. (The guarantee is exact in continuous time; a discrete RK4 step could in principle raise the energy slightly near the turning points, but none did.)

![The learned Port-Hamiltonian energy as a 3D bowl with the field drawn on the floor: under J grad H the ball circles at constant height, then with R = L L^T switched on it spirals to the bottom as the learned energy counts down from 1.422 to about 0.01]({{ '/assets/blog/hamiltonian-networks-symplectic-integrators/energy-bowl.gif' | relative_url }}){: .img-fluid .rounded .z-depth-1 style="max-width: 100%; height: auto; display: block; margin: 1rem auto;" data-zoomable="true"}

*Figure 12. The energy learned by the Port-Hamiltonian network, drawn as a 3D bowl, with the current state shown as a ball. With friction switched off, the ball circles the bowl at a constant height, so its energy does not change. Once the learned friction is switched on, the ball spirals down to the bottom and the energy readout falls with it. The arrows on the floor show the direction of motion; in the friction phase their inward tilt is exaggerated four times so that it is visible.*

## Why this matters beyond the pendulum

In world models and model-based reinforcement learning, a policy optimised against a learned simulator tends to exploit the simulator's mistakes. In the words of [Kurutach et al. (2018)](https://arxiv.org/abs/1802.10592), the policy "tends to exploit regions where insufficient data is available". A model that creates energy offers the cheapest such exploit, in the form of free momentum. Hamiltonian structure does not eliminate model exploitation, but it removes this particular route.

Molecular dynamics (MD) follows the same pattern. MD integrates with velocity Verlet (leapfrog) and computes forces as $$F = -\nabla E$$ of a scalar energy, which is the HNN idea. [Bigi et al. (2024)](https://arxiv.org/abs/2412.11569) show that ML potentials which predict forces directly make MD simulations unstable, and [Bigi et al. (2025)](https://arxiv.org/abs/2508.01068) learn long-time-step MD updates that are symplectic by construction in order to avoid energy drift. Robotics (energy-shaping control) and long-term orbital integration rely on the same two structures.

Nothing in the argument is specific to two dimensions. Two coupled oscillators have a 4D state $$(q_1, q_2, p_1, p_2)$$ and a $$4 \times 4$$ $$J = \begin{bmatrix} 0 & I \\ -I & 0 \end{bmatrix}$$. This matrix is still skew-symmetric, the mixed partial derivatives still cancel, and leapfrog's moves are still volume-preserving shears; in the code, only the tensor shapes change. What no longer works is drawing it.

## Open questions and limitations

**Is the benefit really symplectic structure?** [Gruver et al. (2022)](https://arxiv.org/abs/2202.04836) argue that much of the HNN's advantage on benchmarks comes from second-order structure ($$\dot q$$ tied to momentum) rather than from symplecticity or energy conservation, and they note that many real systems do not conserve energy in any case. The pendulum shows why the two effects are hard to separate: for a system with one degree of freedom, *any* field of the form $$\dot q = p$$, $$\dot p = a_\theta(q)$$ is Hamiltonian, with $$V(q) = -\int a_\theta\,dq$$. The MLP in this post fails because it has neither property. In higher dimensions $$a_\theta(q)$$ must also be a gradient field, and the two inductive biases come apart.

**What if momentum is not measured?** [Lagrangian Neural Networks (Cranmer et al., 2020)](https://arxiv.org/abs/2003.04630) learn a scalar $$L_\theta(q, \dot q)$$ from positions and velocities instead, at the cost of a Hessian solve per step.

**Coupled energies.** A non-separable $$H_\theta(q, p)$$ requires an implicit symplectic integrator, or a network that is itself a symplectic map, as in SympNets and [Symplectic Neural Flows (Canizares et al., 2024)](https://arxiv.org/abs/2412.16787).

**Learned energy is not true energy.** Structure keeps errors bounded and physically plausible, even far from the training data, but it does not make them small. The 2.5% band in cell 6 is this model's error, and better data would shrink it. Recent work adds further guarantees through parameterisation, such as provable global stability for port-Hamiltonian networks ([Roth et al., 2025](https://arxiv.org/abs/2502.02480)).

## Conclusion

A low one-step loss indicates that each predicted velocity is approximately right. It says nothing about whether errors cancel or compound over time, and that is what decides the quality of a long rollout. Conservation laws are what make errors cancel in physical systems, and a network inherits them only when they are built in twice: velocities computed as $$J\nabla H_\theta$$ (or $$(J - R)\nabla H_\theta$$ when energy should leave the system), and an integrator that preserves that structure. Either half alone fails within 10,000 steps. Together, they hold the energy within a band of about 2.5% for all 10,000.

Two natural extensions of this code are a double pendulum with a non-separable $$H_\theta$$ stepped by the implicit midpoint rule, and the same four-way comparison trained on finite differences of positions instead of clean derivatives.

## Further reading

- [Greydanus, Dzamba & Yosinski, "Hamiltonian Neural Networks" (NeurIPS 2019)](https://arxiv.org/abs/1906.01563): the original HNN paper, and the source of the noisy-derivative setup used here.
- [Hairer, Lubich & Wanner, "Geometric numerical integration illustrated by the Störmer–Verlet method" (Acta Numerica, 2003)](https://doi.org/10.1017/S0962492902000144): leapfrog, symplecticity and the shadow Hamiltonian, from the authors of the standard textbook on the subject.
- [Gruver, Finzi, Stanton & Wilson, "Deconstructing the Inductive Biases of Hamiltonian Neural Networks" (ICLR 2022)](https://arxiv.org/abs/2202.04836): the most detailed critique of where HNNs' advantages come from, and useful reading before choosing an architecture.
- [Desai et al., "Port-Hamiltonian Neural Networks for Learning Explicit Time-Dependent Dynamical Systems" (2021)](https://arxiv.org/abs/2107.08024): dissipation and external forcing within the same framework.
- [Piccinini et al., "Embedding Physics Priors in Robot Learning: A Survey" (2026)](https://arxiv.org/abs/2609.22319): a current overview of Lagrangian, Hamiltonian and port-Hamiltonian models in robotics.
- Related variants: [Symplectic ODE-Net](https://arxiv.org/abs/1909.12077) adds control inputs; [Symplectic Recurrent Neural Networks](https://arxiv.org/abs/1909.13334) train through a leapfrog integrator over multi-step trajectories; [SympNets](https://arxiv.org/abs/2001.03750) learn symplectic maps directly; and [Hamiltonian Generative Networks](https://arxiv.org/abs/1909.13789) learn the Hamiltonian from pixels.
