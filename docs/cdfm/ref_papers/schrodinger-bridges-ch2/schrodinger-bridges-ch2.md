---
title: 'Foundations of Schrödinger Bridges for Generative Modeling — Chapter 2: The Dynamic Schrödinger Bridge Problem'
slug: schrodinger-bridges-ch2
type: paper
year: 2026
venue: arXiv preprint
tags:
- schrodinger-bridges
- stochastic-processes
- ito-calculus
- path-measures
- fokker-planck
- girsanov
- generative-modeling
depth: 2.5
source_file: raw/schrodinger-bridges-ocr/schrodinger-bridges-sec2.md
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
## 0. Chapter Overview

Chapter 2 is the most technically demanding chapter in the book. It lifts the static SB problem from Chapter 1 — which was about optimal *couplings* between two distributions — into the space of *stochastic processes*: continuously-evolving random paths over time. This is the version that actually matters for generative modeling.

The chapter builds the machinery from scratch:
- **2.1–2.2**: What is dynamic OT, and how does adding stochasticity give us the dynamic SB?
- **2.3**: The core toolkit — Itô SDEs, path measures, and how to "steer" a stochastic process
- **2.4**: Fokker-Planck (how distributions evolve forward under an SDE) and Feynman-Kac (how functions evolve backward)
- **2.5**: Girsanov's theorem — the key tool for changing the measure of a stochastic process
- **2.6**: KL divergence between path measures — the quantity the dynamic SB minimizes
- **2.7**: The full dynamic SB problem with arbitrary reference dynamics, and its characterization as a system of nonlinear PDEs
- **2.8–2.9**: Hopf-Cole transform (linearizes the nonlinear PDE system) and the connection to dynamic OT
- **2.10**: Closing remarks

**Why all this machinery?** Because the dynamic SB says: "find the SDE that starts at $\pi_0$, ends at $\pi_T$, and deviates as little as possible from a reference SDE (e.g., Brownian motion)." Answering this requires knowing how to measure KL divergence between *entire trajectory distributions*, not just between endpoint distributions. That's what sections 2.3–2.6 provide.

---

## 1. Dynamic Optimal Transport Problem

### 1.1. From Static to Dynamic OT

**Section gist:** Dynamic OT reformulates the static OT problem as finding a continuous velocity field that flows mass from $\pi_0$ to $\pi_T$ while minimizing total kinetic energy. The solution is deterministic straight-line transport. This is the starting point; the dynamic SB adds stochasticity on top.

---

Chapter 1 asked: what is the cheapest *coupling* (joint distribution) between $\pi_0$ and $\pi_T$? Chapter 2 asks something richer: what is the cheapest *continuous flow* from $\pi_0$ to $\pi_T$?

The key insight connecting them: the quadratic transport cost $\|\mathbf{x}_T - \mathbf{x}_0\|^2$ (straight-line distance) equals the minimum kinetic energy of any path connecting $\mathbf{x}_0$ to $\mathbf{x}_T$:

$$\|\mathbf{x}_T - \mathbf{x}_0\|^2 = \inf_{\mathbf{x}_t: \mathbf{x}_0 \to \mathbf{x}_T} \int_0^T \|\mathbf{v}_t(\mathbf{x})\|^2 dt \tag{2.1}$$

**In simple words:** Moving from point A to point B in a straight line at constant speed uses the least energy. The right-hand side says: integrate the squared velocity over time to get total kinetic energy, and minimize over all possible paths. The minimum is achieved by the straight-line path. So the static OT cost and the dynamic kinetic energy cost are equivalent.

This reframes OT as: instead of assigning each grain of mass $\mathbf{x}_0$ to a destination $\mathbf{x}_T$, find a time-varying velocity field $\mathbf{v}_t(\mathbf{x})$ that carries the entire distribution $p_t$ from $\pi_0$ to $\pi_T$ while minimizing total kinetic energy.

**Definition 2.1 (Dynamic OT Problem):** Given marginals $\pi_0, \pi_T$, find the optimal probability flow $p_t^*$ and velocity field $\mathbf{v}_t^*$ minimizing:

$$\inf_{(p_t, \mathbf{v}_t)} \left\{ \int_0^T \int_{\mathbb{R}^d} \|\mathbf{v}_t(\mathbf{x})\|^2 p_t(\mathbf{x}) \, d\mathbf{x} \, dt \right\} \quad \text{s.t.} \quad \begin{cases} \partial_t p_t + \nabla \cdot (p_t \mathbf{v}_t) = 0 \\ p_0 = \pi_0, \quad p_T = \pi_T \end{cases} \tag{Dynamic OT}$$

**In simple words:** The objective is the average kinetic energy: at each time $t$ and each location $\mathbf{x}$, we pay $\|\mathbf{v}_t(\mathbf{x})\|^2$ proportional to how much mass $p_t(\mathbf{x})$ is there. The continuity equation $\partial_t p_t + \nabla \cdot (p_t \mathbf{v}_t) = 0$ is conservation of probability mass — mass can't appear or disappear, it can only flow. The boundary conditions force the flow to start at $\pi_0$ and end at $\pi_T$.

The solution is a time-linear interpolation of the optimal transport map $M^*$:

$$M_t^*(\mathbf{x}_0) = (1-t)\mathbf{x}_0 + t M^*(\mathbf{x}_0), \quad \mathbf{x}_0 \sim \pi_0 \tag{Optimal Transport Map}$$

**In simple words:** Each particle follows a straight line from its starting position $\mathbf{x}_0$ to its OT-assigned destination $M^*(\mathbf{x}_0)$, moving at constant velocity. The whole system is deterministic — no randomness, no branching, pure straight-line flow.

![[2603.18992v1_p29_1.jpeg|600]]
*Figure 3: Static vs Dynamic OT. Left: static OT assigns $\pi_0$ points directly to $\pi_T$ points via a coupling. Right: dynamic (Benamou-Brenier) OT finds a time-dependent velocity field $\mathbf{v}_t(\mathbf{x})$ that continuously carries mass from $\pi_0$ to $\pi_T$ along straight-line trajectories, minimizing total kinetic energy.*

> **Note:** This deterministic straight-line solution is elegant but fundamentally limited. Real physical systems don't move in straight lines — molecules diffuse, particles undergo Brownian motion, biological cells follow noisy trajectories. The dynamic SB is what you get when you allow the underlying dynamics to be stochastic. And that's where things get interesting.

## 2. Dynamic Schrödinger Bridge Problem

**Section gist:** The dynamic SB asks: among all stochastic processes that bridge $\pi_0$ and $\pi_T$, which one deviates least from a reference process (like Brownian motion)? This is exactly the same question as the static SB, but now for entire random trajectories instead of endpoint couplings. The answer is a drift-corrected version of the reference SDE — the correction being the "optimal control" that guides the process toward $\pi_T$. Computing this correction is what the rest of Chapter 2 is about.

---

This is the main definition of the entire chapter — and indeed, the core of the whole book from Chapter 2 onward.

**The setup:** Instead of deterministic velocity fields, we now work with *stochastic processes* — entire random trajectories $\{X_t\}_{t \in [0,T]}$ that evolve under an SDE. The collection of all such trajectories is a *path measure* $\mathbb{P} \in \mathcal{P}(C([0,T]; \mathbb{R}^d))$ — a probability distribution over the space of continuous paths.

**The reference process $\mathbb{Q}$:** We have a baseline stochastic dynamics, typically something simple like Brownian motion or an Ornstein-Uhlenbeck process. $\mathbb{Q}$ is the path measure of this reference.

**Definition 2.2 (Dynamic SB Problem):** Given marginals $\pi_0, \pi_T$ and reference path measure $\mathbb{Q}$, find:

$$\mathbb{P}^* = \underset{\mathbb{P} \in \mathcal{P}(C([0,T];\mathbb{R}^d))}{\arg\min} \left\{ \text{KL}(\mathbb{P} \| \mathbb{Q}) : p_0 = \pi_0, \; p_T = \pi_T \right\} \tag{Dynamic SB Problem}$$

where the KL divergence on path space is:

$$\text{KL}(\mathbb{P} \| \mathbb{Q}) = \mathbb{E}_{\mathbb{P}}\left[\log \frac{d\mathbb{P}}{d\mathbb{Q}}\right] \tag{2.2}$$

**In simple words:** Out of all possible stochastic processes that start with distribution $\pi_0$ at time 0 and end with distribution $\pi_T$ at time $T$, find the one whose *entire trajectory distribution* is closest (in KL divergence) to the reference process $\mathbb{Q}$. The KL divergence here is between *path measures* — not just between endpoint distributions. It measures how different the complete trajectory behavior is, not just where things start and end.

![[2603.18992v1_p30_1.jpeg|600]]
*Figure 4 (left): Pure Brownian motion $dX_t = \sigma_t dB_t$ — trajectories spread randomly with no directional pull. This is a typical reference process $\mathbb{Q}$.*

![[2603.18992v1_p30_2.jpeg|600]]
*Figure 4 (right): A controlled Itô process $dX_t = (f(X_t,t) + \sigma_t \mathbf{u}(X_t,t))dt + \sigma_t dB_t$ with control drift $\mathbf{u}(\mathbf{x},t) := \frac{T - \mathbf{x}}{T - t + s}$ that pulls trajectories toward $X_T = 2$. This is what the optimal $\mathbb{P}^*$ looks like — the reference process steered toward the target marginal.*

> **Note:** The comparison between Figure 4 left and right is the visual intuition for the entire SB framework. Left is $\mathbb{Q}$ — uncontrolled, going nowhere in particular. Right is $\mathbb{P}^*$ — the same stochastic character but now pulled toward the target. The "pull" is the control drift $\mathbf{u}^*$. Finding the optimal $\mathbf{u}^*$ is equivalent to solving the dynamic SB problem. Everything in Chapters 2–6 is about how to compute this optimal drift.

**The connection to Chapter 1:** The static SB minimized $\text{KL}(\pi_{0,T} \| q)$ over joint distributions. The dynamic SB minimizes $\text{KL}(\mathbb{P} \| \mathbb{Q})$ over *path measures*. The static problem is a special case: if you only care about the joint distribution of $(X_0, X_T)$ and not the intermediate trajectory, you recover the static SB. The dynamic version is strictly richer — it specifies the full trajectory, not just the endpoint coupling.

**What happens in the limit of vanishing noise?** As $\sigma \to 0$, the SDE becomes deterministic and $\text{KL}(\mathbb{P} \| \mathbb{Q})$ reduces to the kinetic energy integral from the dynamic OT problem. So dynamic OT is the deterministic limit of dynamic SB.

## 3. Path Measures and Itô Processes

This section builds the full mathematical toolkit for working with stochastic processes. Every concept here will be used in the derivations that follow.

### 3.1. Stochastic Processes and Filtrations

A **stochastic process** $\mathbf{X}_{0:T} = (\mathbf{X}_t)_{t \in [0,T]}$ is a collection of random variables indexed by time — a random trajectory through $\mathbb{R}^d$.

A **filtration** $(\mathcal{F}_t)_{t \in [0,T]}$ is the "information available up to time $t$" — formally, the sigma-algebra generated by the process history: $\mathcal{F}_t := \sigma(\mathbf{X}_\tau : 0 \leq \tau \leq t)$.

**Definition 2.3 ($\mathcal{F}_t$-Adapted Process):** A process $\mathbf{X}_{0:T}$ is $\mathcal{F}_t$-adapted if $\mathbf{X}_t$ is determined by information up to time $t$ — no future peeking. Formally, $\{\mathbf{X}_t \in S\} \in \mathcal{F}_t$ for all measurable sets $S$.

**In simple words:** Saying a process is "$\mathcal{F}_t$-adapted" means it can't predict the future — the value of the process at time $t$ depends only on what has happened up to time $t$. This is a basic causality requirement: you can't steer your SDE based on where it will be tomorrow.

### 3.2. Brownian Motion

**Definition 2.4 (Brownian Motion):** $(\mathbf{B}_t)_{t \in [0,T]}$ starts at $\mathbf{B}_0 = \mathbf{0}$ and evolves via:

$$\mathbf{B}_{t+\Delta t} = \mathbf{B}_t + \sqrt{\Delta t} \, \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d) \tag{2.5}$$

so increments are Gaussian: $\mathbf{B}_{t+\Delta t} - \mathbf{B}_t \sim \mathcal{N}(\mathbf{0}, \Delta t \, \mathbf{I}_d)$, independent of $\mathcal{F}_t$.

**In simple words:** Brownian motion is the mathematical model of a particle moving in a fluid — at each tiny time step, it gets a random Gaussian kick in a random direction. The variance of the kick is proportional to the time step length. No memory, no drift — just pure random diffusion. This is the canonical reference process $\mathbb{Q}$ in most SB applications.

### 3.3. Itô Processes and SDEs

**Definition 2.5 (Itô Process):** An Itô process satisfies:

$$d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t, t) \, dt + \boldsymbol{\Sigma}_t \, d\mathbf{B}_t \tag{2.7}$$

where $\mathbf{f}(\mathbf{x}, t)$ is the **drift** (deterministic tendency) and $\boldsymbol{\Sigma}_t$ is the **diffusion coefficient** (how much randomness is injected). In scalar diffusion form: $d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t, t)dt + \sigma_t d\mathbf{B}_t$.

**In simple words:** An SDE has two terms. The drift $\mathbf{f}$ says "the particle tends to move in this direction." The diffusion term $\sigma_t d\mathbf{B}_t$ says "but at each step, add a random Gaussian noise of size $\sigma_t$." Together, they describe a particle being systematically pulled somewhere while simultaneously being randomly jostled. Almost every generative model (diffusion, flow, SB) is a special case of this.

**Definition 2.6 (Controlled Itô Process):** Introduce a **control drift** $\mathbf{u}(\mathbf{x}, t)$ that steers the process:

$$d\mathbf{X}_t^u = \left(\mathbf{f}(\mathbf{X}_t^u, t) + \boldsymbol{\Sigma}_t \mathbf{u}(\mathbf{X}_t^u, t)\right) dt + \boldsymbol{\Sigma}_t \, d\mathbf{B}_t \tag{Controlled SDE}$$

**In simple words:** The control $\mathbf{u}$ is an extra push on top of the reference drift $\mathbf{f}$. Crucially, it is scaled by $\boldsymbol{\Sigma}_t$ — the same diffusion matrix. This is not just a notational choice: scaling by $\boldsymbol{\Sigma}_t$ ensures the controlled process stays absolutely continuous with respect to the reference (Girsanov's theorem requires this). Intuitively, you can only steer the process in directions that are already "supported" by the noise — you can't push the particle orthogonally to where the randomness lives.

> **Note:** This is one of those things that feels pedantic but has deep consequences. If you add the control without scaling by $\sigma_t$, you can push the process into directions where the reference has zero probability — and then the KL divergence between the controlled process and the reference becomes infinite. The $\sigma_t$ scaling keeps them in the same measure-theoretic universe. This is the reason the SB objective can be written as a finite integral over the control, as we'll see in Section 2.6.

### 3.4. Itô's Formula

This is the stochastic calculus chain rule — one of the most used results in the book.

**Theorem 2.7 (Itô's Formula):** For an Itô process with $d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t, t)dt + \boldsymbol{\Sigma}_t d\mathbf{B}_t$ and a smooth function $\phi(\mathbf{x}, t) \in C^{2,1}$:

$$d\phi(\mathbf{X}_t, t) = \left[\partial_t \phi + \mathbf{f}^\top \nabla\phi + \frac{1}{2}\text{Tr}(\boldsymbol{\Sigma}_t \boldsymbol{\Sigma}_t^\top \nabla^2 \phi)\right]dt + \nabla\phi^\top \boldsymbol{\Sigma}_t \, d\mathbf{B}_t \tag{Itô's Formula}$$

For scalar diffusion $\sigma_t$ and time-independent $\phi(\mathbf{x})$:

$$d\phi(\mathbf{X}_t) = \left[\mathbf{f}(\mathbf{X}_t, t)^\top \nabla\phi(\mathbf{X}_t) + \frac{\sigma_t^2}{2} \Delta\phi(\mathbf{X}_t)\right]dt + \nabla\phi(\mathbf{X}_t)^\top \sigma_t \, d\mathbf{B}_t \tag{2.10}$$

**In simple words:** In regular calculus, if $Y = \phi(X)$ and $X$ changes, then $dY = \phi'(X) dX$ (chain rule). For stochastic processes, you get an extra term: $\frac{1}{2}\sigma_t^2 \Delta\phi$. This comes from the fact that $dB_t^2 = dt$ (Brownian motion increments squared equal the time step — this is Itô's lemma). So stochastic processes have an extra "second derivative correction" that deterministic processes don't. This term is why stochastic calculus looks different from regular calculus.

**Proof key step:** The extra term comes from the quadratic variation of Brownian motion. In normal calculus, $(dx)^2 \approx 0$ for small $dx$. But $(dB_t)^2 = dt$ is not negligible — it's a first-order term! This is why you need the Hessian term $\frac{1}{2}\text{Tr}(\boldsymbol{\Sigma}\boldsymbol{\Sigma}^\top \nabla^2\phi)$.

**Corollary 2.8 (Itô Formula for Controlled SDEs):** For controlled SDE with drift $\mathbf{f} + \sigma_t \mathbf{u}$:

$$d\phi(\mathbf{X}_t^u, t) = \left[\partial_t\phi + (\mathbf{f} + \sigma_t\mathbf{u})^\top\nabla\phi + \frac{\sigma_t^2}{2}\Delta\phi\right]dt + \nabla\phi^\top \sigma_t \, d\mathbf{B}_t \tag{Controlled Itô Formula}$$

### 3.5. Infinitesimal Generator

The **infinitesimal generator** $\mathcal{A}_t$ of an SDE is the operator that describes how a test function $\phi$ changes instantaneously under the process:

$$(\mathcal{A}_t \phi)(\mathbf{x}, t) := \mathbf{f}(\mathbf{x},t)^\top \nabla\phi(\mathbf{x},t) + \frac{\sigma_t^2}{2}\Delta\phi(\mathbf{x},t) \tag{Uncontrolled Generator}$$

$$(\mathcal{A}_t^u \phi)(\mathbf{x}, t) := (\mathbf{f} + \sigma_t \mathbf{u})(\mathbf{x},t)^\top \nabla\phi(\mathbf{x},t) + \frac{\sigma_t^2}{2}\Delta\phi(\mathbf{x},t) = (\mathcal{A}_t\phi) + \mathbf{u}^\top\nabla\phi \tag{Controlled Generator}$$

**In simple words:** The generator tells you the *expected rate of change* of any observable $\phi(X_t)$ under the SDE. It's a differential operator — apply it to any smooth function and it spits out another function describing how fast that function changes on average. The controlled generator is the uncontrolled one plus a directional derivative in the control direction $\mathbf{u}^\top \nabla\phi$. With the generator, Itô's formula becomes the compact: $d\phi(\mathbf{X}_t, t) = (\partial_t + \mathcal{A}_t)\phi \, dt + \sigma_t \nabla\phi^\top d\mathbf{B}_t$.

### 3.6. Martingales

**Definition 2.10 (Martingale):** A process $\mathbf{Y}_{0:T}$ is a martingale if $\mathbb{E}[\mathbf{Y}_t | \mathcal{F}_s] = \mathbf{Y}_s$ for all $s \leq t$ — i.e., the best prediction of the future value is the current value.

$$\mathbb{E}[\mathbf{Y}_t | \mathcal{F}_s] = \mathbf{Y}_s \implies \mathbb{E}[\mathbf{Y}_t] = \mathbb{E}[\mathbf{Y}_s] \tag{Martingale Property}$$

If $\mathbf{Y}_t = \phi(\mathbf{X}_t, t)$ is a martingale, then the generator vanishes: $(\mathcal{A}_t\phi)(\mathbf{X}_t,t) = 0$.

**In simple words:** A martingale is a "fair game" — knowing history doesn't let you predict whether it'll go up or down next. Brownian motion itself is a martingale. The condition $\mathcal{A}_t\phi = 0$ is the PDE version of the martingale property — it says the drift and diffusion terms perfectly cancel so there's no net expected change.

> **Note:** Martingales are the bridge between SDEs and PDEs. The statement "$\phi(\mathbf{X}_t, t)$ is a martingale iff $(\partial_t + \mathcal{A}_t)\phi = 0$" connects the probabilistic world (expectations under a stochastic process) to the analytic world (solutions to PDEs). This connection is the Feynman-Kac theorem, coming up in Section 2.4.

### 3.7. Path Measures

**Section gist:** Section 2.3 builds the vocabulary for the rest of the chapter. A stochastic process is a random trajectory; an Itô SDE specifies it via drift + diffusion; a control drift steers it (scaled by $\sigma_t$ to stay absolutely continuous); Itô's formula is the stochastic chain rule with an extra Laplacian correction; the infinitesimal generator encodes how observables change under the SDE; a path measure is the distribution over all possible trajectories. All of these pieces combine in Section 2.6 to express the KL divergence between two path measures as a tractable integral over the control drift.

---

**Definition 2.11 (Controlled Path Measure):** A path measure $\mathbb{P}^u \in \mathcal{P}(C([0,T]; \mathbb{R}^d))$ is the probability distribution *over entire trajectories* induced by the controlled SDE. $\mathbb{P}^u(S)$ = probability that a trajectory falls in set $S$ when generated under the controlled SDE.

**In simple words:** While the SDE tells you *how* to simulate one trajectory, the path measure tells you *the distribution over all possible trajectories*. It's like the difference between a single particle's path (one sample) and the distribution over all possible paths (the path measure). The reference path measure $\mathbb{Q}$ corresponds to $\mathbf{u} \equiv 0$ (no control, just the reference dynamics).

> **Note:** This is the space in which the dynamic SB lives. $\mathbb{P}^*$ is a path measure — a distribution over entire trajectories. Minimizing $\text{KL}(\mathbb{P} \| \mathbb{Q})$ over path measures is the dynamic SB. Computing this requires knowing how to express the KL divergence between path measures explicitly — which is what Sections 2.5 and 2.6 do via Girsanov's theorem.

## 4. Fokker-Planck and Feynman-Kac Equations

Two fundamental results connect SDEs to PDEs. They are complementary: Fokker-Planck goes *forward in time* (how does the distribution evolve?), Feynman-Kac goes *backward in time* (how does the expected future value depend on current state?). Both will appear repeatedly in the SB theory.

### 4.1. Fokker-Planck Equation (Forward PDE)

**Theorem 2.12 (Fokker-Planck Equation):** For the SDE $d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t, t)dt + \sigma_t d\mathbf{B}_t$, the marginal density $p_t$ of $\mathbf{X}_t$ evolves as:

$$\partial_t p_t(\mathbf{x}) = -\nabla \cdot (\mathbf{f}(\mathbf{x},t) p_t(\mathbf{x})) + \frac{\sigma_t^2}{2} \Delta p_t(\mathbf{x}) \tag{Fokker-Planck Equation}$$

**In simple words:** The Fokker-Planck equation is the continuity equation for probability density. It has two terms: (1) the **drift term** $-\nabla \cdot (\mathbf{f} p_t)$ says "mass moves in the direction the drift $\mathbf{f}$ pushes it" — this is just conservation of mass along the drift flow. (2) The **diffusion term** $\frac{\sigma_t^2}{2}\Delta p_t$ says "the stochastic noise spreads the density outward" — the Laplacian measures how much the density is more concentrated than its surroundings, and the positive coefficient means it smooths out over time. Together: drift pushes the density around, noise spreads it out.

**Derivation sketch:** Apply the simplest form of Itô's formula to a test function $\phi(\mathbf{x})$, take the expectation over the SDE (the stochastic term vanishes), integrate by parts twice (to move the derivatives from $\phi$ to $p_t$), and since the identity holds for *all* smooth test functions, the integrands must be equal — giving the FP equation.

**Remark 2.13:** The FP equation is a stochastic generalization of the continuity equation from dynamic OT: $\partial_t p_t + \nabla \cdot (p_t \mathbf{v}) = 0$. The Laplacian term $\frac{\sigma_t^2}{2}\Delta p_t$ is the extra piece — it captures the spreading of probability mass due to Brownian motion, which the deterministic continuity equation lacks.

> **Note:** The Fokker-Planck equation is the connection between the SDE world and the PDE world. Every diffusion model lives in both: you simulate via the SDE (sample trajectories), but you analyze the density evolution via the FP equation (study how distributions change). Derivations like the score-matching objective rely on FP implicitly every time they reason about $p_t$.

**Corollary 2.14 (Controlled Fokker-Planck):** For the controlled SDE with drift $\mathbf{f} + \sigma_t \mathbf{u}$, the controlled marginal density evolves as:

$$\partial_t p_t(\mathbf{x}) = -\nabla \cdot \left((\mathbf{f}(\mathbf{x},t) + \sigma_t \mathbf{u}(\mathbf{x},t)) p_t(\mathbf{x})\right) + \frac{\sigma_t^2}{2}\Delta p_t(\mathbf{x}) \tag{Controlled Fokker-Planck}$$

**In simple words:** The control $\mathbf{u}$ simply adds an extra transport term to the FP equation. The density now flows along *both* the reference drift $\mathbf{f}$ and the control drift $\sigma_t \mathbf{u}$.

### 4.2. Feynman-Kac Equation (Backward PDE)

**Section gist:** Fokker-Planck is the forward view: given an SDE, how does the distribution of particles evolve over time? It's a PDE for $p_t$, with a drift term (mass flows with $\mathbf{f}$) and a diffusion term (noise spreads mass out). Feynman-Kac is the backward view: what is the expected future reward starting from position $\mathbf{x}$ at time $t$, given an SDE and a terminal payoff? It's a backward PDE whose solution equals a stochastic expectation. Together, they give the tools to describe the SB's optimal process: a forward-evolving density that hits $\pi_T$ and a backward-evolving potential that enforces how it gets there.

---

**Theorem 2.15 (Feynman-Kac):** For the SDE $d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t,t)dt + \sigma_t d\mathbf{B}_t$ with terminal reward $\Phi(\mathbf{x})$ and running cost $c(\mathbf{x},t)$, the function:

$$r(\mathbf{x}, t) = \mathbb{E}\left[\exp\left(-\int_t^T c(\mathbf{X}_s, s) ds\right) \Phi(\mathbf{X}_T) \;\middle|\; \mathbf{X}_t = \mathbf{x}\right] \tag{Feynman-Kac Formula}$$

solves the **backward PDE**:

$$\partial_t r(\mathbf{x},t) + \langle \mathbf{f}(\mathbf{x},t), \nabla r(\mathbf{x},t)\rangle + \frac{\sigma_t^2}{2}\Delta r(\mathbf{x},t) - c(\mathbf{x},t)r(\mathbf{x},t) = 0, \quad r(\mathbf{x},T) = \Phi(\mathbf{x}) \tag{Feynman-Kac PDE}$$

**In simple words:** Feynman-Kac says: the solution to a certain class of backward PDEs equals a stochastic expectation. Specifically, if you want to know the "expected discounted future value" starting from state $\mathbf{x}$ at time $t$ — where you discount future rewards by a running cost $c$ — you can compute it by simulating the SDE forward and taking an average. This is a deep connection: PDEs ↔ expected values over stochastic paths.

**Why "backward"?** The PDE runs backward in time: the terminal condition $r(\mathbf{x}, T) = \Phi(\mathbf{x})$ is known, and you solve backward to $t < T$. This is opposite to Fokker-Planck, which runs forward from $p_0 = \pi_0$.

**Derivation sketch:** Define $M_\tau = e^{-\int_t^\tau c ds} \cdot r(\mathbf{X}_\tau, \tau)$ and show it's a martingale. A martingale has zero drift (by Itô's product rule). Setting the drift of $M_\tau$ to zero gives exactly the Feynman-Kac PDE. Since $M_\tau$ is a martingale, $\mathbb{E}[M_T] = M_t$, which gives the representation formula.

> **Note:** The Feynman-Kac theorem is genuinely beautiful — it's one of the deepest results in the theory of stochastic processes. It says that probabilistic simulation and analytical PDEs are two faces of the same coin. In the SB context, the "expected future reward" interpretation will reappear when we derive the Schrödinger potentials as backward-evolving functions: they satisfy PDEs of exactly the Feynman-Kac type (specifically, the HJB equation and its linearization via Hopf-Cole in Section 2.8).

**Corollary 2.16 (Kolmogorov Backward Equation):** Special case with no running cost ($c \equiv 0$):

$$r(\mathbf{x}, t) = \mathbb{E}_{\mathbb{Q}}\left[\Phi(\mathbf{X}_T) | \mathbf{X}_t = \mathbf{x}\right], \qquad \partial_t r + \langle \mathbf{f}, \nabla r\rangle + \frac{\sigma_t^2}{2}\Delta r = 0 \tag{Kolmogorov Backward}$$

**In simple words:** If there's no running cost, the expected future reward equals the expected terminal value — just average the terminal reward $\Phi(\mathbf{X}_T)$ over all paths starting from $\mathbf{x}$ at time $t$. This is the backward diffusion equation.

**The forward-backward duality:** Fokker-Planck propagates the density $p_t$ forward from $p_0 = \pi_0$. Feynman-Kac propagates "value functions" backward from the terminal condition. The dynamic SB is characterized by both: a forward density $p_t$ (marginal of the SDE) that starts at $\pi_0$, and a backward potential that enforces the terminal constraint $\pi_T$. This forward-backward structure is the mathematical core of Chapters 3 and 4.

## 5. Girsanov's Theorem

This section answers: *how does adding a drift to an SDE change the probability of a trajectory?* This is exactly what we need to compute $\text{KL}(\mathbb{P} \| \mathbb{Q})$ on path space — the objective of the dynamic SB.

### 5.1. Intuition and Derivation

**Setup:** The reference process is pure Brownian motion $\sigma\mathbb{B}$ with diffusion coefficient $\sigma$. The controlled process $\mathbb{P}$ adds a drift $\mathbf{u}(\mathbf{X}_t, t)$. Same noise, different drift — same "accidents" of randomness, but with a systematic push.

**In discrete time:** A Brownian path at step $k$ has transition:

$$\sigma\mathbb{B}(\mathbf{B}_{t_{k+1}} | \mathbf{B}_{t_k}) = \mathcal{N}(\mathbf{B}_{t_{k+1}} | \mathbf{B}_{t_k}, \sigma^2\Delta t \, \mathbf{I}_d) \tag{2.36}$$

The controlled process has transition:

$$\mathbb{P}(\mathbf{X}_{t_{k+1}} | \mathbf{X}_{t_k}) = \mathcal{N}(\mathbf{X}_{t_{k+1}} | \mathbf{X}_{t_k} + \sigma\mathbf{u}(\mathbf{X}_{t_k}, t_k)\Delta t, \, \sigma^2\Delta t \, \mathbf{I}_d) \tag{2.39}$$

**In simple words:** Both processes have the same Gaussian noise. The controlled process just shifts the mean by $\sigma\mathbf{u}\Delta t$ — the drift pushes the center, but the random spread is identical. The ratio of these Gaussians (evaluated along a path generated by Brownian motion) gives the likelihood ratio.

**Computing the density ratio:** Along a Brownian path $\mathbf{X}_{t_{k+1}} = \mathbf{X}_{t_k} + \sigma\Delta\mathbf{B}_{t_k}$, the ratio $\frac{\mathbb{P}}{\sigma\mathbb{B}}$ telescopes over time steps (since both processes are Markov). Expanding and simplifying:

$$\frac{d\mathbb{P}}{d\sigma\mathbb{B}}(\mathbf{X}_{0:T}) = \exp\left(\sum_k \mathbf{u}(\mathbf{X}_{t_k}, t_k)^\top \Delta\mathbf{B}_{t_k} - \frac{1}{2}\sum_k \|\mathbf{u}(\mathbf{X}_{t_k}, t_k)\|^2 \Delta t\right) \tag{2.42}$$

**In simple words:** The log-ratio is an inner product between the control drift $\mathbf{u}$ and the Brownian increments $\Delta\mathbf{B}_{t_k}$, minus a penalty term $\frac{1}{2}\|\mathbf{u}\|^2\Delta t$. The first term measures "how aligned is the drift with the actual noise?" — if the drift pushes in the same direction as the random step, the path is more likely under $\mathbb{P}$ than $\sigma\mathbb{B}$. The penalty $\frac{1}{2}\|\mathbf{u}\|^2$ says "large drifts are intrinsically less likely" — they correspond to paths that would require strong control.

**Taking the continuous-time limit** ($\Delta t \to 0$, sums become integrals):

$$\frac{d\mathbb{P}}{d\sigma\mathbb{B}}(\mathbf{X}_{0:T}) = \exp\left(-\frac{1}{2}\int_0^T \|\mathbf{u}(\mathbf{X}_t, t)\|^2 dt + \int_0^T \mathbf{u}(\mathbf{X}_t, t)^\top d\mathbf{B}_t\right) \tag{2.43}$$

**In simple words:** This is the Radon-Nikodym derivative between the two path measures. It says: the probability of a trajectory under the controlled process, relative to pure Brownian motion, is an exponential of two terms — (1) a stochastic integral $\int \mathbf{u}^\top d\mathbf{B}_t$ (the "alignment" term, always random), and (2) a deterministic penalty $-\frac{1}{2}\int \|\mathbf{u}\|^2 dt$ (the "effort" term, pays for having a nonzero drift).

### 5.2. Formal Statement

**Section gist:** Girsanov's theorem says: changing the drift of a Brownian motion from 0 to $\mathbf{u}$ is equivalent to multiplying every trajectory's probability by a specific exponential factor. This factor is the Radon-Nikodym derivative $\frac{d\mathbb{P}}{d\mathbb{Q}}$ between path measures. Its logarithm — which is what appears in the KL divergence — equals $\int \mathbf{u}^\top d\mathbf{B}_t - \frac{1}{2}\int\|\mathbf{u}\|^2 dt$. Section 2.6 takes the expectation of this to get the exact KL divergence between path measures as a clean integral over the squared control: $\text{KL}(\mathbb{P}^u\|\mathbb{Q}) = \frac{1}{2}\int_0^T \mathbb{E}[\|\mathbf{u}(\mathbf{X}_t, t)\|^2]dt$.

---

**Theorem 2.17 (Girsanov's Theorem):** Given $\mathbb{P}' \ll \mathbb{P}$, define the density process $Z_t := \mathbb{E}_\mathbb{P}\left[\frac{d\mathbb{P}'}{d\mathbb{P}} | \mathcal{F}_t\right]$. Then there exists an adapted process $(\boldsymbol{\theta}_t)$ such that:

$$Z_t = \exp\left(-\frac{1}{2}\int_0^t \|\boldsymbol{\theta}_s\|^2 ds + \int_0^t \boldsymbol{\theta}_s^\top d\mathbf{B}_s\right) \tag{2.45}$$

and $\mathbf{B}'_t := \mathbf{B}_t - \int_0^t \boldsymbol{\theta}_s ds$ is a standard Brownian motion under $\mathbb{P}'$.

**In simple words:** Girsanov says: you can change the measure (i.e., pretend you're in a different stochastic world) by reweighting paths with the exponential factor $Z_t$. Under the new measure $\mathbb{P}'$, the process $\mathbf{B}'_t$ (which is just $\mathbf{B}_t$ minus the drift integral) looks like pure Brownian motion. This is powerful: it says that adding a drift to a Brownian motion is equivalent to a change of probability measure. The drift doesn't change the *trajectories*, only the *probabilities* assigned to them.

> **Note:** Girsanov's theorem is the bridge between the world of SDEs and the world of KL divergences on path space. Without it, computing $\text{KL}(\mathbb{P}\|\mathbb{Q})$ for path measures would be intractable — there's no closed form for the density of a general SDE path. But Girsanov gives us the ratio $\frac{d\mathbb{P}}{d\mathbb{Q}}$ explicitly as the exponential in (2.43). From there, the KL divergence is just a log-expectation, which becomes the energy integral we'll see in Section 2.6.

**Lemma 2.18 (Novikov's Condition):** For the change of measure to be valid (i.e., $Z_t$ must be a true martingale with $\mathbb{E}[Z_t] = 1$), we need:

$$\mathbb{E}\left[\exp\left(\frac{1}{2}\int_0^T \|\boldsymbol{\theta}_t\|^2 dt\right)\right] < \infty \tag{Novikov's Condition}$$

**In simple words:** Novikov's condition is a check that the drift $\mathbf{u}$ doesn't "explode" — that the total energy $\int \|\mathbf{u}\|^2 dt$ doesn't grow so fast that the exponential weight becomes infinite. If it does, the change of measure breaks down (the reweighted measure doesn't integrate to 1). In practice for SB, this holds whenever $\mathbf{u}$ is square-integrable, which is the natural assumption.

## 6. Path Measure KL Divergence

**Section gist:** The KL divergence between two path measures with controls $\hat{\mathbf{u}}$ and $\mathbf{u}$ equals the expected squared difference in their drifts, integrated over time. When the reference has zero control ($\mathbf{u} = 0$), the KL divergence is the expected squared magnitude of the control drift. This is the payoff for all the machinery in Sections 2.3–2.5: the dynamic SB problem (minimize KL from reference subject to marginal constraints) is now a stochastic optimal control problem (minimize expected quadratic cost subject to marginal constraints). The rest of Chapter 2 characterizes the optimal solution.

---

This section delivers the central formula that makes the dynamic SB objective tractable.

**Definition 2.19 (KL Divergence Between Path Measures):** Just like in the static case, the path-measure KL divergence is:

$$\text{KL}(\mathbb{P}' \| \mathbb{P}) = \mathbb{E}_{\mathbb{P}'}\left[\log\frac{d\mathbb{P}'}{d\mathbb{P}}\right] = \int_{C([0,T];\mathbb{R}^d)} \log\frac{d\mathbb{P}'}{d\mathbb{P}}(\mathbf{X}_{0:T}) \, d\mathbb{P}'(\mathbf{X}_{0:T}) \tag{2.47}$$

The difficulty: how do you compute $\frac{d\mathbb{P}'}{d\mathbb{P}}$ for path measures? Girsanov's theorem does this.

![[2603.18992v1_p45_1.jpeg|600]]
![[2603.18992v1_p45_2.jpeg|600]]
![[2603.18992v1_p45_3.jpeg|600]]
*Figure 5: Change of Measure via Radon-Nikodym Derivative. Top left: trajectories under reference $\mathbb{Q}$ (uncontrolled drift). Bottom left: trajectories under controlled $\mathbb{P}^u$ (additional drift pushes toward target). Right: the same reference trajectories are reweighted by the RN derivative — paths aligned with the control get higher probability; paths opposing it get lower probability. Color encodes $\log\frac{d\mathbb{P}^u}{d\mathbb{Q}}$.*

**Theorem 2.20 (RN Derivative of Controlled Itô Path Measures):** For two controlled SDEs with drifts $\mathbf{u}$ and $\hat{\mathbf{u}}$ (same reference drift $\mathbf{f}$ and diffusion $\sigma_t$):

$$\frac{d\mathbb{P}^{\hat{u}}}{d\mathbb{P}^u}(\mathbf{X}_{0:T}^u) = \exp\left(-\frac{1}{2}\int_0^T \|(\hat{\mathbf{u}} - \mathbf{u})(\mathbf{X}_t^u, t)\|^2 dt + \int_0^T (\hat{\mathbf{u}} - \mathbf{u})(\mathbf{X}_t^u, t)^\top d\mathbf{B}_t^u\right) \tag{Path RND}$$

**In simple words:** The ratio of probabilities of a trajectory under two different SDEs is an exponential that depends only on the *difference* in their drifts $\hat{\mathbf{u}} - \mathbf{u}$. The first term $-\frac{1}{2}\int\|\hat{\mathbf{u}} - \mathbf{u}\|^2 dt$ is a deterministic penalty (larger drift difference = more different). The second term $\int(\hat{\mathbf{u}} - \mathbf{u})^\top d\mathbf{B}_t$ is stochastic (how aligned is the drift difference with the Brownian noise?).

*Proof idea:* Use $\boldsymbol{\theta}_t := (\hat{\mathbf{u}} - \mathbf{u})(\mathbf{X}_t^u, t)$ in Girsanov's theorem. Under the new measure induced by $\mathbf{Z}_T$, the Brownian motion becomes $\mathbf{B}'_t = \mathbf{B}_t^u - \int_0^t \boldsymbol{\theta}_s ds$. Substituting back into the $\mathbf{u}$-SDE and simplifying shows that the resulting SDE matches the $\hat{\mathbf{u}}$-SDE exactly, so $\mathbb{P}' = \mathbb{P}^{\hat{u}}$.

**Corollary 2.21 (Path KL Divergence):** The KL divergence between two path measures with controls $\hat{\mathbf{u}}$ and $\mathbf{u}$ is:

$$\text{KL}(\mathbb{P}^{\hat{u}} \| \mathbb{P}^u) = \mathbb{E}_{\mathbf{X}_{0:T}^{\hat{u}} \sim \mathbb{P}^{\hat{u}}}\left[\frac{1}{2}\int_0^T \|(\hat{\mathbf{u}} - \mathbf{u})(\mathbf{X}_t^{\hat{u}}, t)\|^2 dt\right] \tag{Path KL Divergence}$$

For $\mathbf{u} \equiv 0$ (reference path measure $\mathbb{Q}$):

$$\boxed{\text{KL}(\mathbb{P}^u \| \mathbb{Q}) = \mathbb{E}_{\mathbf{X}_{0:T}^u \sim \mathbb{P}^u}\left[\frac{1}{2}\int_0^T \|\mathbf{u}(\mathbf{X}_t^u, t)\|^2 dt\right]} \tag{2.55}$$

**This is the most important formula in Chapter 2.** The KL divergence between a controlled process $\mathbb{P}^u$ and the reference $\mathbb{Q}$ equals the expected total squared control energy. It's the kinetic energy of the control drift, averaged over trajectories of the controlled process.

**In simple words:** "How far is my controlled process from the reference?" = "How hard did I have to push the process?" The KL divergence on path space is literally the expected squared effort of the control. A zero-control process ($\mathbf{u} \equiv 0$) has zero KL divergence from the reference (it IS the reference). Large controls cost proportionally more.

**Proof:** Plug the RN derivative into the KL definition, expand the log, and split the expectation into the quadratic term and the Itô integral. The Itô integral vanishes under the expectation with respect to $\mathbb{P}^{\hat{u}}$ — but carefully: you need to rewrite $d\mathbf{B}^u$ in terms of $d\mathbf{B}^{\hat{u}}$ using Girsanov first, so that the Itô integral is under its own measure and equals zero. After the change of measure, the $-\frac{1}{2}\|\hat{\mathbf{u}}-\mathbf{u}\|^2$ and $+\|\hat{\mathbf{u}}-\mathbf{u}\|^2$ terms combine to give $+\frac{1}{2}\|\hat{\mathbf{u}}-\mathbf{u}\|^2$.

> **Note:** This quadratic structure is the key to why SB objectives are tractable. Minimizing $\text{KL}(\mathbb{P}\|\mathbb{Q})$ subject to marginal constraints on $\mathbb{P}$ is equivalent to minimizing a *quadratic cost on the control drift* — $\int\|\mathbf{u}\|^2 dt$ — subject to the controlled process hitting the right marginals. This connects directly to optimal control theory (Chapter 3), where minimizing quadratic running costs is the bread and butter of the Hamilton-Jacobi-Bellman equation.

> **Note:** The formula $\text{KL}(\mathbb{P}^u\|\mathbb{Q}) = \frac{1}{2}\mathbb{E}[\int\|\mathbf{u}\|^2 dt]$ is the formal justification for why the dynamic SB = the entropy-regularized version of dynamic OT. In dynamic OT, you minimize kinetic energy $\int\|\mathbf{v}_t\|^2 p_t dt$ (deterministic velocity). In dynamic SB, you minimize $\mathbb{E}[\frac{1}{2}\int\|\mathbf{u}\|^2 dt]$ (squared control, expectation over stochastic paths). Same structure, but now stochastic.

## 7. Schrödinger Bridge with Arbitrary Reference Dynamics

Now we can finally write the dynamic SB problem in its full operational form and derive the PDEs that characterize the optimal control.

### 7.1. The Dynamic SB as Stochastic Optimal Control

**Definition 2.22 (Dynamic SB Problem — Control Form):** Find the optimal control drift $\mathbf{u}^*$ minimizing:

$$\inf_{\mathbf{u} \in \mathcal{U}} \mathbb{E}_{\mathbf{X}_{0:T}^u \sim \mathbb{P}^u}\left[\int_0^T \frac{1}{2}\|\mathbf{u}(\mathbf{X}_t^u, t)\|^2 dt\right] \tag{Dynamic SB}$$

$$\text{s.t.} \quad d\mathbf{X}_t^u = (\mathbf{f}(\mathbf{x},t) + \sigma_t\mathbf{u}(\mathbf{x},t))dt + \sigma_t d\mathbf{B}_t, \qquad \mathbf{X}_0^u \sim \pi_0, \quad \mathbf{X}_T^u \sim \pi_T$$

**In simple words:** Minimize the expected total squared control effort, subject to: (1) the state evolves via the controlled SDE, (2) it starts at $\pi_0$, and (3) it ends at $\pi_T$. The feasible set $\mathcal{U}$ contains all smooth controls that don't grow faster than linearly in $\mathbf{x}$ (ensuring the SDE is well-posed).

This is exactly a stochastic optimal control problem with quadratic running cost. The dynamic SB is SOC.

**Equivalent density formulation:** Rewrite in terms of the marginal density $p_t$ (via Fokker-Planck):

$$\inf_{(\mathbf{u}, p_t)} \int_0^T \int_{\mathbb{R}^d} \frac{1}{2}\|\mathbf{u}(\mathbf{x},t)\|^2 p_t(\mathbf{x}) d\mathbf{x} \, dt \tag{Density Dynamic SB}$$

$$\text{s.t.} \quad \partial_t p_t = -\nabla\cdot(p_t(\mathbf{f} + \sigma_t\mathbf{u})) + \frac{\sigma_t^2}{2}\Delta p_t, \qquad p_0 = \pi_0, \quad p_T = \pi_T$$

**In simple words:** Same problem, but instead of averaging over stochastic paths, integrate the cost against the density $p_t(\mathbf{x})$ at each time step. The Fokker-Planck equation links $p_t$ to $\mathbf{u}$: any change in the control changes how the density flows.

### 7.2. Optimality Conditions: The HJB-FP System

Introducing a Lagrange multiplier $\psi_t(\mathbf{x})$ to enforce the Fokker-Planck constraint, taking variations with respect to $\mathbf{u}$ and $p_t$, and using integration by parts to move derivatives off $p_t^*$ — the optimality conditions are:

**Proposition 2.23 (HJB-FP System):** The optimal pair $(\mathbf{u}^*, p_t^*)$ satisfies:

$$\left\{\begin{array}{l} \partial_t \psi_t + \frac{\sigma_t^2}{2}\|\nabla\psi_t\|^2 + \langle\nabla\psi_t, \mathbf{f}\rangle = -\frac{\sigma_t^2}{2}\Delta\psi_t \\ \partial_t p_t^* + \nabla\cdot(p_t^*(\mathbf{f} + \sigma_t^2\nabla\psi_t)) = \frac{\sigma_t^2}{2}\Delta p_t^* \end{array}\right. \quad \text{s.t.} \quad p_0^* = \pi_0, \; p_T^* = \pi_T \tag{HJB-FP System}$$

with optimal control:

$$\mathbf{u}^*(\mathbf{x}, t) = \sigma_t \nabla\psi_t(\mathbf{x}) \tag{2.61}$$

**In simple words:** Two coupled PDEs:

1. **The HJB equation** (backward in time, starts at $T$): The Lagrange multiplier $\psi_t$ satisfies a nonlinear PDE. This is the Hamilton-Jacobi-Bellman equation — the PDE that any optimal control must satisfy. It's backward because you compute it starting from the terminal condition (at $T$) and integrating backward.

2. **The Fokker-Planck equation** (forward in time, starts at 0): The optimal density $p_t^*$ satisfies the Fokker-Planck equation with the optimal control $\mathbf{u}^* = \sigma_t\nabla\psi_t$ plugged in.

3. **The optimal control** $\mathbf{u}^* = \sigma_t\nabla\psi_t$: the optimal drift is the gradient of the Lagrange multiplier, scaled by $\sigma_t$. This is elegant — the optimal control is just "follow the gradient of the potential $\psi_t$."

**Proof sketch (completing the square):** The Lagrangian for the control $\mathbf{u}$ is:

$$\frac{1}{2}\|\mathbf{u}\|^2 - \sigma_t \mathbf{u}^\top\nabla\psi_t$$

Completing the square: $\frac{1}{2}\|\mathbf{u} - \sigma_t\nabla\psi_t\|^2 - \frac{\sigma_t^2}{2}\|\nabla\psi_t\|^2$. The infimum over $\mathbf{u}$ is achieved at $\mathbf{u}^* = \sigma_t\nabla\psi_t$. Substituting back and requiring the remaining expression to vanish for all $p_t$ gives the HJB equation for $\psi_t$.

> **Note:** The optimal control $\mathbf{u}^* = \sigma_t\nabla\psi_t$ says the optimal drift is a *gradient field*. This is a profound structural result: the optimal SB control always steers the process in the direction of steepest ascent of some scalar potential $\psi_t$. It's conservative (irrotational) — no whirlpool-like circular dynamics. This will later connect to the Schrödinger potentials $\varphi_t$ via the Hopf-Cole transform.

**The challenge:** The HJB equation is *nonlinear* (the $\|\nabla\psi_t\|^2$ term couples to the gradient). Nonlinear PDEs are hard to solve. Section 2.8 fixes this with the Hopf-Cole transform.

### 7.3. Common Reference Processes

**Section gist:** The dynamic SB is a stochastic optimal control problem: minimize expected squared control effort to steer the process from $\pi_0$ to $\pi_T$. The optimality conditions give a coupled PDE system: a backward nonlinear HJB equation for a potential $\psi_t$ and a forward Fokker-Planck equation for the optimal density $p_t^*$. The optimal control is the gradient of this potential: $\mathbf{u}^* = \sigma_t\nabla\psi_t$. Different reference processes $\mathbb{Q}$ give different generative model families — DDPM uses VPSDE, NCSN uses VESDE, and SB-based models use arbitrary references. The HJB equation is nonlinear (hard); the next section linearizes it with Hopf-Cole.

---

The dynamic SB with different reference processes $\mathbb{Q}$ gives different generative modeling frameworks:

**Ornstein-Uhlenbeck (OU) process:**
$$d\mathbf{X}_t = -\beta\mathbf{X}_t dt + \sigma_t d\mathbf{B}_t \tag{OU SDE}$$
**In simple words:** Adds a mean-reverting drift $-\beta\mathbf{X}_t$ that pulls particles back toward the origin. Unlike Brownian motion (which wanders unboundedly), OU processes converge to a stationary Gaussian. Used in several SB papers as a reference that naturally "anchors" trajectories.

**Variance Exploding SDE (VESDE):** Reference for score-based models (Song et al. 2020):
$$d\mathbf{X}_t = \sqrt{\frac{d\sigma_t^2}{dt}} \, d\mathbf{B}_t, \qquad \mathbf{X}_0 \sim \pi_0 \tag{VESDE}$$
**In simple words:** No drift, just increasing variance. The marginal at time $t$ is $\mathcal{N}(\mathbf{0}, \beta_t\mathbf{I}_d)$ where $\beta_t = \int_0^t \sigma_s^2 ds$ grows over time. The variance "explodes" to infinity — hence the name.

**Variance Preserving SDE (VPSDE):** Reference for DDPM (Ho et al. 2020):
$$d\mathbf{X}_t = -\frac{1}{2}\beta_t \mathbf{X}_t dt + \sqrt{\beta_t} d\mathbf{B}_t, \qquad \mathbf{X}_0 \sim \pi_0 \tag{VPSDE}$$
**In simple words:** Balances drift and diffusion so total variance stays approximately 1. The marginal is always roughly $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$. This is why DDPM's forward process ends at approximately standard Gaussian noise — the VPSDE is designed to converge to $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$.

> **Note:** This is the clearest statement of why the SB framework unifies diffusion models. DDPM is just the dynamic SB with a VPSDE reference and the standard Gaussian as the "target" at time $T$. Score-based models (NCSN) use a VESDE reference. The SB framework makes this explicit: the choice of reference $\mathbb{Q}$ determines the model family, and the SB optimality conditions (HJB-FP system) determine the training objective. Different papers have been re-deriving the same framework with different reference process choices.

## 8. Hopf-Cole Transform and the Schrödinger Potentials

The HJB-FP system from Section 2.7 is nonlinear because of the term $\frac{\sigma_t^2}{2}\|\nabla\psi_t\|^2$. The Hopf-Cole transform eliminates this nonlinearity via a change of variables, converting the system to a pair of *linear* PDEs.

### 8.1. The Transform

**Key observation:** The quadratic term $\|\nabla\psi_t\|^2$ is the *only* nonlinear term. If we define $\psi_t = C\log\varphi_t$, then $\|\nabla\psi_t\|^2 = C^2\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}$ and $\Delta\psi_t = C\left(\frac{\Delta\varphi_t}{\varphi_t} - \frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}\right)$. The quadratic terms cancel when $C = 1$.

**Theorem 2.24 (Hopf-Cole Transform):** Define:

$$\psi_t(\mathbf{x}) = \log\varphi_t(\mathbf{x}), \qquad p_t^*(\mathbf{x}) = \varphi_t(\mathbf{x})\hat{\varphi}_t(\mathbf{x}) \tag{Hopf-Cole Transform}$$

Under this change of variables, the nonlinear HJB-FP system becomes the **linear** system:

$$\left\{\begin{array}{l} \partial_t\varphi_t + \langle\nabla\varphi_t, \mathbf{f}\rangle = -\frac{\sigma_t^2}{2}\Delta\varphi_t \\ \partial_t\hat{\varphi}_t + \nabla\cdot(\hat{\varphi}_t \mathbf{f}) = \frac{\sigma_t^2}{2}\Delta\hat{\varphi}_t \end{array}\right. \quad \text{s.t.} \quad \pi_0 = \varphi_0\hat{\varphi}_0, \; \pi_T = \varphi_T\hat{\varphi}_T \tag{Hopf-Cole PDEs}$$

And the **optimal control** becomes:

$$\mathbf{u}^*(\mathbf{x}, t) = \sigma_t\nabla\log\varphi_t(\mathbf{x}) \tag{Optimal Control with SB Potential}$$

**In simple words:** The substitution $\psi_t = \log\varphi_t$ exponentiates the potential. The quadratic term that made the HJB nonlinear exactly cancels with a cross-term from the Laplacian. What remains are two *linear* PDEs — one backward in time for $\varphi_t$, one forward in time for $\hat{\varphi}_t$. The optimal control is now $\sigma_t\nabla\log\varphi_t$ — the score of the forward potential.

**Why linear is better:** Linear PDEs have clean solutions via integral operators (convolutions with transition densities). The Feynman-Kac theorem gives you these solutions as expectations over the reference process $\mathbb{Q}$. You don't need to iterate or do gradient descent — the solution is a closed-form integral.

> **Note:** The Hopf-Cole transform is the mathematical magic trick of Chapter 2. A nonlinear PDE system with no obvious solution structure becomes a linear system with elegant Feynman-Kac representations. This kind of linearization via log-substitution appears throughout physics (Hopf-Cole was originally developed for the Burgers equation in fluid dynamics). Its appearance here is not a coincidence — the SDE structure of the problem naturally leads to log-linear potentials.

**Derivation of the $\hat{\varphi}_t$ equation:** Substitute $p_t^* = \varphi_t\hat{\varphi}_t$ into the Fokker-Planck equation. The FP equation has terms involving $\varphi_t$, $\hat{\varphi}_t$, and their derivatives. Using the first Hopf-Cole PDE (for $\varphi_t$) to substitute $\partial_t\varphi_t$, many terms cancel and one recovers the second linear PDE for $\hat{\varphi}_t$.

### 8.2. Schrödinger Potentials as Feynman-Kac Expectations

The linear PDEs have solutions via the Kolmogorov backward equation / Feynman-Kac:

**Corollary 2.25 (Forward-Backward Schrödinger Potentials):**

$$\varphi_t(\mathbf{x}) = \int_{\mathbb{R}^d} \mathbb{Q}_{T|t}(\mathbf{y}|\mathbf{x})\varphi_T(\mathbf{y}) \, d\mathbf{y} = \mathbb{E}_{\mathbb{Q}}[\varphi_T(\mathbf{X}_T) | \mathbf{X}_t = \mathbf{x}] \tag{Forward Potential}$$

$$\hat{\varphi}_t(\mathbf{x}) = \int_{\mathbb{R}^d} \mathbb{Q}_{t|0}(\mathbf{x}|\mathbf{y})\hat{\varphi}_0(\mathbf{y}) \, d\mathbf{y} = \mathbb{E}_{\mathbb{Q}}[\hat{\varphi}_0(\mathbf{X}_0) | \mathbf{X}_t = \mathbf{x}] \tag{Backward Potential}$$

subject to: $\pi_0 = \varphi_0\hat{\varphi}_0$ and $\pi_T = \varphi_T\hat{\varphi}_T$.

**In simple words:**
- $\varphi_t(\mathbf{x})$: the expected value of $\varphi_T$ at time $T$, given that the reference process starts at $\mathbf{x}$ at time $t$ — it propagates *backward* from the terminal constraint at $T$.
- $\hat{\varphi}_t(\mathbf{x})$: the expected value of $\hat{\varphi}_0$ at time 0, given that the reference process is at $\mathbf{x}$ at time $t$ — it propagates *forward* from the initial constraint at 0.

Both are averages over the reference process $\mathbb{Q}$. You don't need to solve any PDE directly — you can compute them by simulating the reference process and taking expectations.

**Proof:** The first Hopf-Cole PDE for $\varphi_t$ is exactly the Kolmogorov backward equation with $\Phi = \varphi_T$. By the Feynman-Kac formula (Corollary 2.16), its solution is the expectation of the terminal value $\varphi_T(\mathbf{X}_T)$ under the reference process. Similarly for $\hat{\varphi}_t$.

**Connection to static SB:** Recall from Chapter 1 that the static SB has optimal coupling $\pi_{0,T}^* = e^{\varphi(\mathbf{x})}\mathcal{K}(\mathbf{x},\mathbf{y})e^{\hat{\varphi}(\mathbf{y})}$ — the potentials $(\varphi, \hat{\varphi})$ appear in the exponent. The dynamic SB generalizes this: now $(\varphi_t, \hat{\varphi}_t)$ are *time-dependent* functions that evolve via the linear Hopf-Cole PDEs, and the optimal density at each time is their product: $p_t^* = \varphi_t\hat{\varphi}_t$.

> **Note:** The forward-backward structure here is beautiful. $\varphi_t$ "knows about the future" — it integrates the terminal constraint $\varphi_T$ forward to time $t$ using the reference dynamics. $\hat{\varphi}_t$ "knows about the past" — it integrates the initial constraint $\hat{\varphi}_0$ forward to time $t$. Together, their product $\varphi_t\hat{\varphi}_t$ encodes both constraints simultaneously, giving the optimal density at each time. This is why SBs have a natural forward-backward structure that mirrors diffusion models' forward (noising) and backward (denoising) processes.

---

## 9. Dynamic SB as Entropy-Regularized Dynamic OT

**Section gist:** The Hopf-Cole transform takes the nonlinear HJB-FP system and linearizes it via $\psi_t = \log\varphi_t$. The result is two linear PDEs whose solutions are expectations over the reference process — the forward potential $\varphi_t$ propagates backward from $\pi_T$, and the backward potential $\hat{\varphi}_t$ propagates forward from $\pi_0$. The optimal density is their product $p_t^* = \varphi_t\hat{\varphi}_t$ and the optimal control is $\sigma_t\nabla\log\varphi_t$. Separately, a reparameterization shows the SB objective equals OT kinetic energy plus Fisher information entropy penalty plus a drift interaction term — making precise the sense in which "dynamic SB = entropy-regularized dynamic OT."

---

The final result connects the dynamic SB back to dynamic OT — making explicit that SB is OT with an entropy regularization.

**Proposition 2.26:** Define $\mathbf{v}(\mathbf{x},t) := \mathbf{u}(\mathbf{x},t) - \frac{\sigma_t}{2}\nabla\log p_t(\mathbf{x})$. Then the dynamic SB objective is equivalent to:

$$\inf_{\mathbf{v}} \mathbb{E}_{p_t}\int_0^T \left[\underbrace{\frac{1}{2}\|\mathbf{v}(\mathbf{x},t)\|^2}_{\text{kinetic energy}} + \underbrace{\frac{\sigma_t^2}{8}\|\nabla\log p_t(\mathbf{x})\|^2}_{\text{Fisher information}} - \underbrace{\frac{1}{2}\langle\nabla\log p_t(\mathbf{x}), \mathbf{f}(\mathbf{x},t)\rangle}_{\text{drift interaction}}\right] dt \tag{Entropy-Regularized Dynamic OT}$$

subject to: $\partial_t p_t = -\nabla\cdot(p_t(\mathbf{f} + \sigma_t\mathbf{v}))$ (continuity equation), $p_0 = \pi_0$, $p_T = \pi_T$.

**In simple words:** The reparameterization $\mathbf{v} = \mathbf{u} - \frac{\sigma_t}{2}\nabla\log p_t$ absorbs the diffusion term $\frac{\sigma_t^2}{2}\Delta p_t$ from the Fokker-Planck constraint into the continuity equation — leaving a *deterministic* flow equation. The original stochastic objective decomposes into three interpretable terms:

1. **Kinetic energy** $\frac{1}{2}\|\mathbf{v}\|^2$: the cost of moving probability mass along the velocity field $\mathbf{v}$ — exactly the dynamic OT cost from Section 2.1.
2. **Fisher information** $\frac{\sigma_t^2}{8}\|\nabla\log p_t\|^2$: penalizes sharp, concentrated distributions. This came from the diffusion term in the FP equation — diffusion inherently spreads mass, and this term is the entropy regularization that quantifies that spreading. As $\sigma_t \to 0$, this vanishes.
3. **Drift interaction** $-\frac{1}{2}\langle\nabla\log p_t, \mathbf{f}\rangle$: measures whether the reference drift $\mathbf{f}$ is aligned with or against the density gradient. If the reference naturally pushes mass toward high-density regions, this term reduces the cost.

**Proof sketch:** 
- Step 1: Rewrite Fokker-Planck with $\mathbf{v}$: absorb $\frac{\sigma_t^2}{2}\Delta p_t = \frac{\sigma_t^2}{2}\nabla\cdot\nabla p_t = -\nabla\cdot(-\frac{\sigma_t^2}{2}\nabla p_t) = -\nabla\cdot(-\frac{\sigma_t^2}{2}p_t\nabla\log p_t)$ into the divergence term. The Fokker-Planck with $\mathbf{u}$ becomes a continuity equation with $\mathbf{v} = \mathbf{u} - \frac{\sigma_t}{2}\nabla\log p_t$.
- Step 2: Expand the cross-term $\frac{\sigma_t}{2}\langle\mathbf{v}, \nabla\log p_t\rangle p_t$ using the continuity equation and the entropy change formula $H(p_T) - H(p_0) = \int \langle\nabla\log p_t, p_t(\mathbf{f} + \sigma_t\mathbf{v})\rangle$. Since $H(p_0) = H(\pi_0)$ and $H(p_T) = H(\pi_T)$ are constants (fixed boundary conditions), the cross-term simplifies.

> **Note:** This equivalence is theoretically important but not always computationally useful. The entropy-regularized OT objective involves $\nabla\log p_t$ — the score function of the marginal at each time — which is generally unknown and must be estimated. In practice, SB algorithms work directly with the original KL objective (Section 2.6) rather than this reformulated version. But the connection clarifies *why* the SB generalizes OT and what the "entropy regularization" means concretely: it's the Fisher information penalty on the density.

**The $\sigma_t \to 0$ limit:** As diffusion vanishes, Fisher information $\to 0$, drift interaction $\to 0$, and the continuity equation constraint enforces deterministic transport. The full objective collapses to: minimize $\int\int\frac{1}{2}\|\mathbf{v}\|^2 p_t dt d\mathbf{x}$ subject to continuity + marginal constraints — exactly the Benamou-Brenier dynamic OT problem from Section 2.1.

## 10. Closing Remarks for Chapter 2

Chapter 2 built the complete mathematical machinery for the dynamic SB problem. The journey:

1. **Static → Dynamic OT (2.1):** Quadratic transport cost = kinetic energy of straight-line flow. Benamou-Brenier: minimize $\int\int\|\mathbf{v}_t\|^2 p_t dt d\mathbf{x}$ subject to continuity equation.

2. **Dynamic SB definition (2.2):** Add stochasticity to dynamic OT. Minimize $\text{KL}(\mathbb{P}\|\mathbb{Q})$ over path measures, subject to $p_0 = \pi_0$, $p_T = \pi_T$.

3. **Toolkit (2.3–2.4):** Itô processes, controlled SDEs, Itô's formula (stochastic chain rule), infinitesimal generators, path measures, Fokker-Planck (forward PDE), Feynman-Kac (backward expectation ↔ PDE).

4. **Girsanov + KL (2.5–2.6):** The KL divergence between path measures = expected squared control drift: $\text{KL}(\mathbb{P}^u\|\mathbb{Q}) = \frac{1}{2}\mathbb{E}[\int\|\mathbf{u}\|^2 dt]$.

5. **Optimality conditions (2.7):** Dynamic SB = SOC with quadratic cost. Optimal control $\mathbf{u}^* = \sigma_t\nabla\psi_t$. Satisfied by the nonlinear HJB-FP system.

6. **Hopf-Cole linearization (2.8):** $\psi_t = \log\varphi_t$ eliminates the nonlinearity. Linear PDEs for $(\varphi_t, \hat{\varphi}_t)$ have Feynman-Kac solutions. Optimal density: $p_t^* = \varphi_t\hat{\varphi}_t$.

7. **SB = Entropy-regularized OT (2.9):** Dynamic SB decomposes into kinetic energy + Fisher information + drift interaction. The $\sigma_t\to 0$ limit recovers deterministic dynamic OT.

**What Chapter 3 does:** Chapter 2 derived the optimality conditions (HJB-FP system) but didn't say *how* to compute the solution in practice. Chapter 3 reformulates the SB through Stochastic Optimal Control — introducing Bellman's principle and the value function — and develops practical training objectives. This is where the theory connects to learnable neural network objectives.

> **Note:** Looking back at the whole chapter, the thing that strikes me most is how much work went into computing a *single* formula: $\text{KL}(\mathbb{P}^u\|\mathbb{Q}) = \frac{1}{2}\mathbb{E}[\int\|\mathbf{u}\|^2 dt]$. This is the formula that makes everything tractable. Without Girsanov's theorem to compute the density ratio between path measures, the entire SB optimization would be intractable. Once you have this, the rest — the HJB equation, the Hopf-Cole transform, the Schrödinger potentials — all flow naturally from taking the variational conditions.

