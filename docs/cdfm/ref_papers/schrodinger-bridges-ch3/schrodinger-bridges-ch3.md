---
title: 'Foundations of Schrödinger Bridges for Generative Modeling — Chapter 3: Schrödinger Bridges as Stochastic Optimal Control'
slug: schrodinger-bridges-ch3
type: paper
year: 2026
venue: arXiv
tags:
- schrödinger-bridges
- stochastic-optimal-control
- diffusion-models
- score-based-models
- HJB-equation
- FBSDE
- generative-modeling
depth: 2.5
source_file: raw/schrodinger-bridges-ocr/schrodinger-bridges-sec3.md
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
## 3.1. Stochastic Optimal Control

Chapter 3 reframes the Schrödinger bridge from Chapter 2 as a problem in **stochastic optimal control (SOC)**. Where Chapter 2 approached SB as a constrained KL minimization (find the path measure closest to a reference that matches the endpoint marginals), this chapter asks the equivalent question from the other direction: given a particle starting at $\pi_0$, how should you *steer* it — through an additive control drift — so that it reaches $\pi_T$ at minimal cost?

The payoff is practical: SOC has decades of theory behind it (Bellman's principle, HJB equations, FBSDEs), and those tools translate directly into training objectives for generative models.

### 3.1.1. The SOC Objective, Cost Functional, Value Function, and HJB Equation

**The setup.** You have a reference SDE (the "prior dynamics"):

$$d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t, t)\,dt + \sigma_t\,d\mathbf{B}_t, \quad \mathbf{X}_0 \sim \pi_0$$

You add a **control drift** $\mathbf{u}(\mathbf{x}, t)$ that steers the process. The controlled SDE is:

$$d\mathbf{X}_t^u = (\mathbf{f}(\mathbf{X}_t^u, t) + \sigma_t \mathbf{u}(\mathbf{X}_t^u, t))\,dt + \sigma_t\,d\mathbf{B}_t, \quad \mathbf{X}_0^u \sim \pi_0$$

**In simple words:** Think of $\mathbf{f}$ as a river current — it has a natural flow. The control $\mathbf{u}$ is a paddle you use to steer the boat. You pay a cost proportional to how hard you paddle ($\frac{1}{2}\|\mathbf{u}\|^2$), and you want to arrive at a target distribution at time $T$ with a small terminal penalty.

**Definition 3.1 — SOC Objective.** Given a running cost $c(\mathbf{x},t)$ and terminal cost $\Phi(\mathbf{x})$, the objective is:

$$\inf_{\mathbf{u}}\,\mathbb{E}_{\mathbf{X}_{0:T}^u \sim \mathbb{P}^u}\left[\int_0^T \left(\frac{1}{2}\|\mathbf{u}(\mathbf{X}_t^u,t)\|^2 + c(\mathbf{X}_t^u,t)\right)dt + \Phi(\mathbf{X}_T^u)\right] \tag{SOC Objective}$$

**In simple words:** Minimize the total effort (how hard you paddle) plus any running penalty along the way, plus a penalty for ending up in the wrong place. The $\frac{1}{2}\|\mathbf{u}\|^2$ term is a kinetic energy — it prevents the control from taking absurdly large shortcuts.

> **Note:** This is the same structure as the KL divergence penalty in the SB problem — the $\frac{1}{2}\|\mathbf{u}\|^2$ term is exactly the log-Radon-Nikodym derivative between the controlled and reference path measures. So SOC and SB are secretly measuring "work done" in the same units. The bridge between them will be made explicit in Section 3.2.

**The cost-to-go.** For any fixed starting point $(\mathbf{x}, t)$, define the cost-to-go functional under control $\mathbf{u}$:

$$J(\mathbf{x},t;\mathbf{u}) := \mathbb{E}_{\mathbf{X}_{t:T}^u \sim \mathbb{P}^u}\left[\int_t^T \left(\frac{1}{2}\|\mathbf{u}(\mathbf{X}_s^u,s)\|^2 + c(\mathbf{X}_s^u,s)\right)ds + \Phi(\mathbf{X}_T^u)\,\bigg|\,\mathbf{X}_t^u = \mathbf{x}\right] \tag{Cost Functional}$$

**In simple words:** "If I'm at position $\mathbf{x}$ at time $t$, how much will I pay from here to the end under control $\mathbf{u}$?" This is conditional on where I am right now.

**The value function.** Optimize over all controls:

$$V_t(\mathbf{x}) := \inf_{\mathbf{u}} J(\mathbf{x},t;\mathbf{u}) \tag{Value Function}$$

**In simple words:** The value function is the cheapest possible cost-to-go from position $\mathbf{x}$ at time $t$. It's a surface over all of space and time — like a topographic map where the height tells you "how bad is my situation right now, if I steer optimally from here forward?"

> **Note:** The book notes that $V_t(\mathbf{x})$ plays the same role as the Lagrange multiplier $\psi_t(\mathbf{x})$ from Chapter 2's SB analysis. This is a big hint — the two formalisms are tracking the same object via different names.

**Definition 3.2 — Bellman's Principle of Optimality.** The value function satisfies: for any intermediate time $t \leq \tau \leq T$,

$$V_t(\mathbf{x}) = \inf_{\mathbf{u}}\,\mathbb{E}\left[\int_t^\tau \left(\frac{1}{2}\|\mathbf{u}\|^2 + c\right)ds + V_\tau(\mathbf{X}_\tau^u)\,\bigg|\,\mathbf{X}_t^u = \mathbf{x}\right] \tag{Bellman's Principle}$$

**In simple words:** The optimal strategy from $t$ to $T$ is the same as: (1) do your best from $t$ to $\tau$, then (2) do your best from $\tau$ onward. You don't need to plan the entire future at once — the future is captured in $V_\tau$. This is dynamic programming: the past doesn't matter, only where you are now.

**Lemma 3.3 — Hamilton-Jacobi-Bellman (HJB) Equation.** Taking the infinitesimal limit $\tau \to t$ of Bellman's principle yields the HJB equation. Define the infinitesimal generator of the *uncontrolled* SDE:

$$(\mathcal{A}_t V_t)(\mathbf{x}) := \langle \mathbf{f}(\mathbf{x},t), \nabla V_t(\mathbf{x})\rangle + \frac{\sigma_t^2}{2}\Delta V_t(\mathbf{x}) \tag{3.1}$$

**In simple words:** The generator $\mathcal{A}_t$ tells you how fast $V_t(\mathbf{x})$ changes along the uncontrolled drift. The first term is the directional derivative along the drift; the second is a diffusion-induced smoothing term (Laplacian).

Then $V_t(\mathbf{x})$ satisfies:

$$\partial_t V_t(\mathbf{x}) = -(\mathcal{A}_t V_t)(\mathbf{x}) + \frac{\sigma_t^2}{2}\|\nabla V_t(\mathbf{x})\|^2 - c(\mathbf{x},t), \quad V_T(\mathbf{x}) = \Phi(\mathbf{x}) \tag{Value HJB}$$

**In simple words:** How the value function changes over time is determined by three forces: (1) the natural drift of the uncontrolled process pushing value around ($-\mathcal{A}_t V_t$), (2) the benefit from having the freedom to steer optimally ($\frac{\sigma_t^2}{2}\|\nabla V_t\|^2$ — this is the "gain from control"), and (3) the running cost you pay right now. The HJB is a PDE that the value function must solve — it's the continuous-time analogue of the Bellman equation from discrete RL.

**Proof sketch.** Expand $V_{t+\Delta t}(\mathbf{X}_{t+\Delta t}^u)$ via Itô's formula, substitute into Bellman's principle, and complete the square over $\mathbf{u}$. The minimizer is:

$$\mathbf{u}^\star(\mathbf{x},t) = -\sigma_t \nabla V_t(\mathbf{x}) \tag{3.7}$$

**In simple words:** The optimal control points in the direction of *decreasing* value — downhill on the cost surface. This makes sense: if you're somewhere expensive, steer toward somewhere cheaper. The $\sigma_t$ factor scales the control with the noise level; more noise means you need stronger steering.

> **Note:** This has a beautiful interpretation: the optimal control is the gradient of the log-potential, which is exactly the score function in diffusion models. So "stochastic optimal control with KL cost" IS score-based generation, just viewed through a different lens.

**Corollary 3.4 — Hopf-Cole Transform for the Value Function.** The nonlinear HJB equation can be linearized via the substitution $V_t(\mathbf{x}) = -\log\varphi_t(\mathbf{x})$, or equivalently $\varphi_t(\mathbf{x}) = e^{-V_t(\mathbf{x})}$. Then $\varphi_t$ satisfies the linear PDE:

$$\partial_t \varphi_t(\mathbf{x}) + \langle \mathbf{f}(\mathbf{x},t), \nabla\varphi_t(\mathbf{x})\rangle + \frac{\sigma_t^2}{2}\Delta\varphi_t(\mathbf{x}) - c(\mathbf{x},t)\varphi_t(\mathbf{x}) = 0, \quad \varphi_T(\mathbf{x}) = e^{-\Phi(\mathbf{x})} \tag{Hopf-Cole Value PDE}$$

**In simple words:** The HJB is a nasty nonlinear PDE (the $\|\nabla V_t\|^2$ term is the source of nonlinearity). The Hopf-Cole substitution exponentiates the value function to get $\varphi_t$, and the nonlinear term miraculously cancels, leaving a linear PDE that's much easier to analyze. This is the same trick used in Chapter 2's analysis of the SB potentials.

> **Note:** The SOC has only *one* Hopf-Cole potential $\varphi_t$, whereas Chapter 2's SB analysis produced a *pair* $(\varphi_t, \tilde{\varphi}_t)$. The reason: SB has two endpoint constraints ($p_0 = \pi_0$ and $p_T = \pi_T$), while SOC has only one terminal constraint ($V_T = \Phi$). One constraint → one potential. This asymmetry will be resolved in Section 3.2 when SB is recast as SOC.

### 3.1.2. Remark 3.5 and Forward-Backward SDEs (Proposition 3.6)

**Remark 3.5 — SB is an SOC problem.** Even though the Schrödinger bridge imposes constraints on *both* endpoints, it can still be cast as an SOC problem: the initial distribution $\pi_0$ becomes the starting condition, and the terminal constraint $p_T = \pi_T$ is encoded as a terminal cost $\Phi$ that penalizes deviations from $\pi_T$. We will make this precise in Section 3.2.

**An alternative view: tracking $V_t$ along trajectories.** So far we've analyzed the value function as a PDE. There's a complementary picture: track $V_t(\mathbf{X}_t)$ along the actual stochastic trajectory. This yields a system of **forward-backward SDEs (FBSDEs)**.

The name captures the two-timescale structure: the *forward* SDE runs from $t=0$ to $T$ (the particle diffuses forward), while the *backward* SDE defines how the value function evolves backward in time along the trajectory (it's specified by its terminal condition $V_T = \Phi$ and propagated backward).

**Proposition 3.6 — FBSDEs.** Under the *uncontrolled* reference process $\mathbb{Q}$:

$$\begin{cases} d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t,t)\,dt + \sigma_t\,d\mathbf{B}_t \\[4pt] dV_t(\mathbf{X}_t) = \left(\frac{\sigma_t^2}{2}\|\nabla V_t(\mathbf{X}_t)\|^2 - c(\mathbf{X}_t,t)\right)dt + \nabla V_t(\mathbf{X}_t)^\top \sigma_t\,d\mathbf{B}_t \\[4pt] V_T(\mathbf{X}_T) = \Phi(\mathbf{X}_T) \end{cases} \tag{3.14}$$

**In simple words:** The top line is the particle diffusing freely under the reference dynamics. The middle line says: as you follow the particle along its path, the value function you carry with you evolves according to two forces — a deterministic drift (running cost and control cost) and a stochastic noise term (the value function gets kicked around by the same Brownian motion as the particle). The bottom line is the terminal condition: at the end, the value equals the penalty you specified.

Under the *controlled* process $\mathbb{P}^u$, the FBSDEs pick up an extra term from the control:

$$\begin{cases} d\mathbf{X}_t^u = (\mathbf{f}(\mathbf{X}_t^u,t) + \sigma_t\mathbf{u}(\mathbf{X}_t^u,t))\,dt + \sigma_t\,d\mathbf{B}_t \\[4pt] dV_t(\mathbf{X}_t^u) = \left(\frac{\sigma_t^2}{2}\|\nabla V_t(\mathbf{X}_t^u)\|^2 - c(\mathbf{X}_t^u,t) + \langle\sigma_t\mathbf{u}(\mathbf{X}_t^u,t),\nabla V_t(\mathbf{X}_t^u)\rangle\right)dt + \nabla V_t(\mathbf{X}_t^u)^\top \sigma_t\,d\mathbf{B}_t \\[4pt] V_T(\mathbf{X}_T^u) = \Phi(\mathbf{X}_T^u) \end{cases} \tag{3.15}$$

**In simple words:** Same structure, but now the drift of the value function has an extra term $\langle\sigma_t\mathbf{u}, \nabla V_t\rangle$ — the inner product of the control with the gradient of the value. Intuitively, applying control changes both *where you are* and *how much you're paying*, and the value function needs to account for both.

> **Note:** FBSDEs are one of the central tools used in FBSDE-based samplers (like DEM, CMCD, and various bridge-matching methods). The key insight is that if you could simulate the backward SDE, you'd have the value function — which is the score. The practical challenge is that the backward SDE requires the terminal condition to be known, which for generative modeling means you need to know $\pi_T$ explicitly. This is the obstacle that motivates the training objectives in Section 3.3.

### 3.1.3. Key Propositions: Cost Functional, Value Function Formula, and Optimal Path Measure

This subsection works through three important results that will be needed to connect SOC with SB and derive training objectives.

**Proof of Proposition 3.6 (FBSDE).** Apply Itô's formula to $V_t(\mathbf{X}_t)$ along the reference (uncontrolled) process:

$$dV_t(\mathbf{X}_t) = \partial_t V_t(\mathbf{X}_t)\,dt + (\mathcal{A}_t V_t)(\mathbf{X}_t)\,dt + \nabla V_t(\mathbf{X}_t)^\top \sigma_t\,d\mathbf{B}_t \tag{3.16}$$

Substitute the HJB relation $\partial_t V_t + \mathcal{A}_t V_t = \frac{\sigma_t^2}{2}\|\nabla V_t\|^2 - c$:

$$dV_t(\mathbf{X}_t) = \left(\frac{\sigma_t^2}{2}\|\nabla V_t(\mathbf{X}_t)\|^2 - c(\mathbf{X}_t,t)\right)dt + \nabla V_t(\mathbf{X}_t)^\top \sigma_t\,d\mathbf{B}_t \tag{3.17}$$

**In simple words:** The value function drifts deterministically according to a balance of "remaining control benefit" and "running cost", and gets a stochastic kick proportional to how sensitive the value is to the current position (the gradient).

---

**Proposition 3.7 — Cost Functional Decomposition.** For any control $\mathbf{u}$, the cost-to-go decomposes as:

$$J(\mathbf{x},t;\mathbf{u}) = V_t(\mathbf{x}) + \mathbb{E}_{\mathbb{P}^u}\left[\int_t^T \frac{1}{2}\|\sigma_s\nabla V_s(\mathbf{X}_s^u) + \mathbf{u}(\mathbf{X}_s^u,s)\|^2\,ds\,\bigg|\,\mathbf{X}_t^u = \mathbf{x}\right] \tag{Cost Functional}$$

and the optimal control is:

$$\mathbf{u}^\star(\mathbf{x},t) = -\sigma_t\nabla V_t(\mathbf{x}) \tag{3.25}$$

**In simple words:** The total cost under any control is the *optimal* cost (the value function) plus an extra term that measures how far your control $\mathbf{u}$ is from the optimal control $-\sigma_t\nabla V_t$. The extra term is always non-negative and vanishes only when $\mathbf{u} = \mathbf{u}^\star$. So the value function is a lower bound on the cost, tight exactly at the optimal control.

**Proof sketch.** Apply Itô to $V_t(\mathbf{X}_t^u)$ along the controlled process, integrate over $[t,T]$, complete the square in $\mathbf{u}$ and the gradient of $V$, take conditional expectations (the Itô integral vanishes), and rearrange. The key step is:

$$\partial_s V_s + \mathcal{A}_s V_s + \langle\sigma_s\mathbf{u}, \nabla V_s\rangle = \frac{1}{2}\|\sigma_s\nabla V_s + \mathbf{u}\|^2 - \frac{1}{2}\|\mathbf{u}\|^2 - c$$

which follows from expanding the squared norm and using the HJB equation. Setting $\|\sigma_s\nabla V_s + \mathbf{u}^\star\|^2 = 0$ gives $\mathbf{u}^\star = -\sigma_s\nabla V_s$.

> **Note:** This decomposition is important for practice. It says: any estimator of $V$ (or equivalently, the score $\nabla\log\varphi_t$) gives you a suboptimal control, and the gap is exactly the squared difference between your estimated and optimal control integrated over the path. This is exactly the structure exploited by the log-variance loss in Section 3.3.

---

**Proposition 3.8 — Closed-Form Value Function via Feynman-Kac.** The value function can be written explicitly as an expectation under the *reference* process $\mathbb{Q}$:

$$V_t(\mathbf{x}) = -\log\,\mathbb{E}_{\mathbf{X}_{0:T}\sim\mathbb{Q}}\left[\exp\left(-\int_t^T c(\mathbf{X}_s,s)\,ds - \Phi(\mathbf{X}_T)\right)\,\bigg|\,\mathbf{X}_t = \mathbf{x}\right] \tag{3.26}$$

**In simple words:** To find the optimal cost-to-go at $(x,t)$, simulate many trajectories forward from $x$ under the *uncontrolled* reference dynamics. For each trajectory, compute the exponentiated cumulative cost (running cost + terminal cost). Average those, then take $-\log$. No optimal control required — just reference simulations.

**Proof.** The Hopf-Cole transform gives $\varphi_t(\mathbf{x}) = e^{-V_t(\mathbf{x})}$ satisfying the linear PDE (Hopf-Cole Value PDE). Apply the Feynman-Kac formula to this PDE: the solution is an expectation over trajectories of the reference process. Rearranging gives equation (3.26).

> **Note:** This is a massive practical simplification — you don't need to solve the HJB PDE backward in time. You just need Monte Carlo samples from the reference process. The catch is that the expectation involves an exponential of a sum of costs along the trajectory, which can have extremely high variance when the costs are large (rare-event problem). This is why practical training objectives (Section 3.3) use log-derivative tricks rather than naive Monte Carlo.

---

**Proposition 3.9 — Radon-Nikodym Derivative of Optimal vs. Reference Path Measure.** The optimal controlled path measure $\mathbb{P}^\star$ is related to the reference $\mathbb{Q}$ by:

$$\frac{d\mathbb{P}^\star}{d\mathbb{Q}}(\mathbf{X}_{0:T}) = e^{-\Phi(\mathbf{X}_T) + V_0(\mathbf{X}_0) - \int_0^T c(\mathbf{X}_t,t)\,dt} \tag{Optimal Path RND}$$

giving the optimal path measure:

$$\mathbb{P}^\star(\mathbf{X}_{0:T}) = \frac{1}{Z}\,\mathbb{Q}(\mathbf{X}_{0:T})\,e^{-\Phi(\mathbf{X}_T) + V_0(\mathbf{X}_0) - \int_0^T c(\mathbf{X}_t,t)\,dt} \tag{Optimal Path Measure}$$

$$Z := \mathbb{E}_{\mathbb{Q}}\!\left[e^{-\Phi(\mathbf{X}_T) + V_0(\mathbf{X}_0) - \int_0^T c(\mathbf{X}_t,t)\,dt}\right] \tag{Normalization}$$

**In simple words:** The optimal controlled distribution is obtained by *tilting* the reference distribution: paths that end in low-penalty regions ($\Phi$ small) and that start from low initial-value regions ($V_0$ small, meaning the start was already "good") get upweighted. Paths that incur high running cost $c$ get downweighted.

**Proof sketch.** Apply the Girsanov Radon-Nikodym formula (Theorem 2.20 from Ch.2) to get the RND in terms of the optimal control:

$$\frac{d\mathbb{P}^\star}{d\mathbb{Q}} = \exp\!\left(-\frac{1}{2}\int_0^T\|\mathbf{u}^\star\|^2\,dt + \int_0^T (\mathbf{u}^\star)^\top d\mathbf{B}_t\right)$$

Substitute $\mathbf{u}^\star = -\sigma_t\nabla V_t$ and use the FBSDE (backward evolution of $V_t$ along the reference process) to simplify. The integral of $dV_t$ telescopes to $V_T(\mathbf{X}_T) - V_0(\mathbf{X}_0)$. Applying the terminal constraint $V_T = \Phi$ yields the expression (3.38).

**Key implication.** The optimal path measure is tilted by *both* the terminal value $V_T = \Phi$ and the **initial value function** $V_0(\mathbf{X}_0)$. This initial term is the sticking point: $V_0(\mathbf{X}_0)$ is itself an expectation over all future trajectories from $\mathbf{X}_0$ (Proposition 3.8), so it's **intractable** in general. This is the central obstacle motivating the memoryless reference process design (Section 3.1.4) and the SB-SOC reformulation (Section 3.2).

> **Note:** This is the exact same structure as the Schrödinger bridge Radon-Nikodym formula from Chapter 2 — the optimal SB path measure is also a tilting of the reference by products of forward and backward potentials. The SOC version makes the "intractability" issue crystal clear: $V_0(\mathbf{X}_0)$ is not a simple function you can evaluate, it requires solving the entire optimization problem from $\mathbf{X}_0$. The SB formulation resolves this by using an iterative Sinkhorn-like procedure instead.

### 3.1.4. Memoryless Reference Processes Eliminate the Initial Value Function Bias

**Section gist:** Section 3.1 builds the full SOC framework: define an optimal control problem over SDEs, derive the Bellman principle and HJB equation for the value function, show the optimal control is the negative score of the value function, express the value function as a log-partition function over reference trajectories, and characterize the optimal path measure as an exponential tilting of the reference. The main obstacle — the intractable initial value function $V_0(\mathbf{X}_0)$ — can be sidestepped for memoryless reference processes, which is exactly the class used by standard diffusion models.

---

**The problem.** Proposition 3.9 showed that the optimal path measure depends on both $\Phi(\mathbf{X}_T)$ (terminal cost — easy) and $V_0(\mathbf{X}_0)$ (initial value function — hard). Computing $V_0(\mathbf{X}_0)$ requires integrating over all future trajectories from $\mathbf{X}_0$, which is generally intractable.

**The trick.** Design the reference process $\mathbb{Q}$ so that its initial and terminal states are *independent*:

$$\mathbb{Q}(\mathbf{X}_0, \mathbf{X}_T) = q_0(\mathbf{X}_0)\,q_T(\mathbf{X}_T) \tag{3.42}$$

With this factorization, when you integrate out $\mathbf{X}_0$ from the optimal endpoint distribution (equation 3.43), the $V_0(\mathbf{X}_0)$ term becomes a constant normalizer:

$$p_T^\star(\mathbf{X}_T) = \int_{\mathbb{R}^d} q_0(\mathbf{X}_0)\,q_T(\mathbf{X}_T)\,e^{-\Phi(\mathbf{X}_T)}\,e^{V_0(\mathbf{X}_0)}\,d\mathbf{X}_0 = \frac{1}{Z}\,q_T(\mathbf{X}_T)\,e^{-\Phi(\mathbf{X}_T)} \tag{3.44}$$

**In simple words:** If the reference process has no memory between its start and end (the starting location and ending location are statistically independent), then the problematic $V_0(\mathbf{X}_0)$ factor just integrates into a constant you never need to evaluate explicitly. The terminal distribution is determined entirely by the terminal reference marginal $q_T$ and the terminal cost $\Phi$.

**Setting the terminal cost.** To make $p_T^\star = \pi_T$ (the target), solve for $\Phi$:

$$\Phi(\mathbf{X}_T) = \log\frac{q_T(\mathbf{X}_T)}{\pi_T(\mathbf{X}_T)} - \log Z \tag{3.45}$$

This is the KL divergence between the reference terminal marginal and the target — a tractable quantity whenever you can evaluate both $q_T$ and $\pi_T$.

**Examples of memoryless reference processes:**

1. **Variance-preserving SDE** (Song et al. 2020): $d\mathbf{X}_t = -\frac{1}{2}\beta_t\mathbf{X}_t\,dt + \sqrt{\beta_t}\,d\mathbf{B}_t$, $\mathbf{X}_0 \sim \mathcal{N}(\mathbf{0},\mathbf{I}_d)$. The noise grows enough over time that $\mathbf{X}_0$ and $\mathbf{X}_T$ become approximately independent.

2. **Brownian motion with Dirac start**: $d\mathbf{X}_t = \sigma_t\,d\mathbf{B}_t$, $\mathbf{X}_0 = \mathbf{0}$ (deterministic). Since the start is fixed, $q_0 = \delta_0$ factorizes trivially with any $q_T$.

**The limitation.** Memoryless reference processes are a restricted class — they must be uninformative enough that start and end are independent. This rules out expressive reference dynamics that encode meaningful prior structure (e.g., a reference that knows pairs of data points should be coupled). Section 3.2 will lift this restriction via the full SB-SOC reformulation.

> **Note:** The variance-preserving SDE is precisely the reference process used in standard DDPM/score-based generation (Song et al. 2020). So from this perspective, score-based diffusion models are just SOC with a memoryless reference process and a terminal cost equal to the log ratio of Gaussian to data distribution. The memoryless property is what makes naive diffusion tractable — and also what limits it compared to general Schrödinger bridges, which can handle more structured $\pi_0$.

## 3.2. Schrödinger Bridges with Stochastic Optimal Control

**Section gist:** Section 3.2 is the payoff of all the SOC machinery: the value function IS the log-Schrödinger potential, and substituting this correspondence transforms the general SOC problem into the SB-SOC problem that (a) doesn't require the intractable $V_0$ term, (b) works for arbitrary reference processes (not just memoryless ones), and (c) has a clean path measure factorization into endpoint potentials times reference kernel. This is the theoretical foundation for all practical SB-based generative model training.

---

This is the central section of Chapter 3: it explicitly connects the SOC formulation from Section 3.1 with the SB formulation from Chapter 2, and in doing so resolves the $V_0$ intractability issue for *arbitrary* reference processes (not just memoryless ones).

**Key observation.** From Chapter 2 (Theorem 2.24, Hopf-Cole transform), the optimal SB control and marginal density are:

$$\mathbf{u}^\star(\mathbf{x},t) = \sigma_t\nabla\log\varphi_t(\mathbf{x}), \quad p_t^\star(\mathbf{x}) = \varphi_t(\mathbf{x})\hat{\varphi}_t(\mathbf{x}) \tag{3.46}$$

From Section 3.1 (Proposition 3.7), the optimal SOC control is $\mathbf{u}^\star = -\sigma_t\nabla V_t$. Equating these two expressions:

$$-\sigma_t\nabla V_t(\mathbf{x}) = \sigma_t\nabla\log\varphi_t(\mathbf{x}) \implies V_t(\mathbf{x}) = -\log\varphi_t(\mathbf{x}) \tag{SB Value Function}$$

**In simple words:** The value function of the SOC problem is just the *negative log* of the forward Schrödinger potential. This is the bridge between the two formalisms — SOC's "optimal cost" is SB's "log-potential."

The terminal cost in terms of SB potentials becomes:

$$\Phi(\mathbf{x}) = V_T(\mathbf{x}) = -\log\varphi_T(\mathbf{x}) = \log\frac{\hat{\varphi}_T(\mathbf{x})}{\pi_T(\mathbf{x})} \tag{SB Terminal Cost}$$

where we use $\varphi_T(\mathbf{x}) = \pi_T(\mathbf{x})/\hat{\varphi}_T(\mathbf{x})$ from the Schrödinger boundary conditions.

> **Note:** This terminal cost has a beautiful interpretation: it's the log-ratio of the backward SB potential to the target density. When $\hat{\varphi}_T \approx \pi_T$, the cost is small — so the backward potential is essentially estimating the target density. This is exactly what the iterative Sinkhorn procedures of Chapter 2 are computing.

**Definition 3.10 — SB-SOC Objective.** Substituting the SB terminal cost, the SOC problem becomes:

$$\inf_{\mathbf{u}}\,\mathbb{E}_{\mathbb{P}^u}\!\left[\int_0^T \frac{1}{2}\|\mathbf{u}(\mathbf{X}_t^u,t)\|^2\,dt + \log\frac{\hat{\varphi}_T(\mathbf{X}_T^u)}{\pi_T(\mathbf{X}_T^u)}\right] \tag{SB-SOC Objective}$$

subject to $d\mathbf{X}_t^u = (\mathbf{f} + \sigma_t\mathbf{u})\,dt + \sigma_t\,d\mathbf{B}_t$, $\mathbf{X}_0^u\sim\pi_0$.

**In simple words:** Minimize the total control effort plus how far the endpoint lands from the target, measured by the log-ratio of the backward potential to the target density. This is the standard diffusion model training objective — with the terminal penalty being the log-density ratio.

**Proposition 3.11 — SB-SOC Eliminates the Initial Value Bias.** Unlike the general SOC (Proposition 3.9), the SB-SOC objective does not require $V_0(\mathbf{X}_0)$. Under the optimal control, $p_T^\star = \pi_T$ exactly, without any memoryless assumption on $\mathbb{Q}$.

**Proof sketch.** Start from the optimal SB-SOC path measure (equation 3.48). Integrate out $\mathbf{X}_0$:

$$p_T^\star(\mathbf{X}_T) = \frac{\pi_T(\mathbf{X}_T)}{\hat{\varphi}_T(\mathbf{X}_T)}\int \mathbb{Q}(\mathbf{X}_T|\mathbf{X}_0)\,\hat{\varphi}_0(\mathbf{X}_0)\,d\mathbf{X}_0 = \frac{\pi_T(\mathbf{X}_T)}{\hat{\varphi}_T(\mathbf{X}_T)}\cdot\hat{\varphi}_T(\mathbf{X}_T) = \pi_T(\mathbf{X}_T) \tag{3.51}$$

The integral in the middle evaluates to $\hat{\varphi}_T(\mathbf{X}_T)$ by definition of the backward Schrödinger potential (it's defined as exactly this integral). The initial value bias cancels algebraically through the SB boundary conditions.

> **Note:** This is remarkable — the SB framework "knows" how to account for the initial distribution via the backward potential $\hat{\varphi}_0$. Standard SOC with arbitrary $\mathbb{Q}$ doesn't have this cancellation, which is why memoryless processes were needed. The SB potentials are precisely engineered to cancel out the initial bias. This is one of the deeper insights of the chapter.

**Proposition 3.12 — Optimal SB-SOC Path Density.** The optimal path measure factorizes cleanly as:

$$\mathbb{P}^\star(\mathbf{X}_{0:T}) = \frac{1}{Z}\,\mathbb{Q}(\mathbf{X}_{0:T}|\mathbf{X}_0)\,\varphi_T(\mathbf{X}_T)\,\hat{\varphi}_0(\mathbf{X}_0) \tag{SB-SOC Path}$$

The marginal density at time $t$ is:

$$p_t^\star(\mathbf{x}) = \hat{\varphi}_t(\mathbf{x})\,\varphi_t(\mathbf{x}) \tag{SB-SOC Density}$$

And for $s \leq t$, the joint density is:

$$p_{s,t}^\star(\mathbf{y},\mathbf{x}) = \mathbb{Q}(\mathbf{X}_t=\mathbf{x}|\mathbf{X}_s=\mathbf{y})\,\hat{\varphi}_s(\mathbf{y})\,\varphi_t(\mathbf{x}) \tag{SB-SOC Joint Density}$$

**In simple words:** The optimal bridge path is just the reference process (conditioned on starting at $\mathbf{X}_0$), reweighted by the backward potential at the start and the forward potential at the end. Everything in between is governed by the reference dynamics — the potentials only touch the endpoints. This gives a beautiful simulation recipe: sample a reference trajectory, and reweight it by the endpoint potentials.

**Proof sketch.** Start from the general Proposition 3.9 result with $c\equiv 0$, substitute $V_T = -\log\varphi_T$ and $V_0 = -\log\varphi_0$, and use $\pi_0 = \varphi_0\hat{\varphi}_0$ to simplify. For the marginal density, apply the Markov property of $\mathbb{Q}$ and recognize the Schrödinger potential integral definitions.

> **Note:** The joint density formula $p_{s,t}^\star(\mathbf{y},\mathbf{x}) = \mathbb{Q}(\mathbf{X}_t|\mathbf{X}_s)\,\hat{\varphi}_s(\mathbf{y})\,\varphi_t(\mathbf{x})$ is central to bridge-matching training algorithms. It says: to sample pairs $(X_s, X_t)$ from the optimal bridge, you just need to (1) sample a starting point weighted by $\hat{\varphi}_s$, (2) propagate forward under the reference kernel $\mathbb{Q}$, (3) weight by $\varphi_t$. This separates into something you can Monte Carlo approximate.

## 3.3. Objectives for Solving the SOC Problem

Section 3.2 gave us the theoretical solution: the optimal control is $\mathbf{u}^\star = -\sigma_t\nabla V_t = \sigma_t\nabla\log\varphi_t$. But how do you *learn* it? The Schrödinger potentials aren't known in closed form — you need to train a neural network to approximate them. This section derives three families of loss functions that can be minimized to recover the optimal control.

The three losses all stem from the same idea: the optimal control is the one that makes the controlled path measure $\mathbb{P}^u$ equal to the optimal path measure $\mathbb{P}^\star$. Different divergences between path measures give different losses.

### 3.3.1. REINFORCE / Relative Entropy Loss and Cross-Entropy Loss

**The RE-CE setup.** The natural losses are the two KL divergences between $\mathbb{P}^u$ and $\mathbb{P}^\star$:

$$\mathrm{KL}(\mathbb{P}^u\|\mathbb{P}^\star) = \mathbb{E}_{\mathbb{P}^u}\!\left[\log\frac{d\mathbb{P}^u}{d\mathbb{P}^\star}\right], \quad \mathrm{KL}(\mathbb{P}^\star\|\mathbb{P}^u) = \mathbb{E}_{\mathbb{P}^\star}\!\left[\log\frac{d\mathbb{P}^\star}{d\mathbb{P}^u}\right] \tag{3.57}$$

Both are zero iff $\mathbb{P}^u = \mathbb{P}^\star$. The first gives the RE loss; the second gives the CE loss.

---

**Definition 3.13 — Relative Entropy (RE) Loss.** The RE loss is $\mathrm{KL}(\mathbb{P}^u\|\mathbb{P}^\star)$, which in path-integral form becomes:

$$\mathcal{L}_{\mathrm{RE}}(\mathbf{u}) = \mathbb{E}_{\mathbf{X}_{0:T}^u\sim\mathbb{P}^u}\!\left[\frac{1}{2}\int_0^T\|\mathbf{u}(\mathbf{X}_t^u,t)\|^2\,dt + \Phi(\mathbf{X}_T^u) + \int_0^T c(\mathbf{X}_t^u,t)\,dt\right] \tag{RE Loss}$$

**In simple words:** The RE loss says: simulate trajectories under your current control $\mathbf{u}$, then compute the average "total effort + terminal penalty + running cost." This is exactly the SOC objective — so minimizing the KL divergence from the controlled to the optimal path measure IS the same as minimizing the original control cost. They're the same objective.

**Derivation.** Expand $\mathrm{KL}(\mathbb{P}^u\|\mathbb{P}^\star)$ by inserting the reference $\mathbb{Q}$:

$$\mathbb{E}_{\mathbb{P}^u}\!\left[\log\frac{d\mathbb{P}^u}{d\mathbb{P}^\star}\right] = \mathbb{E}_{\mathbb{P}^u}\!\left[\log\frac{d\mathbb{P}^u}{d\mathbb{Q}} - \log\frac{d\mathbb{P}^\star}{d\mathbb{Q}}\right]$$

Apply Girsanov (the first term gives $-\frac{1}{2}\int\|\mathbf{u}\|^2\,dt + \int\mathbf{u}^\top d\mathbf{B}_t$) and the Optimal Path RND from Prop. 3.9 (the second gives $-V_T + V_0 - \int c\,dt$). The Itô integral $\int\mathbf{u}^\top d\mathbf{B}_t$ vanishes under expectation; $V_0(\mathbf{X}_0)$ is constant (fixed initial distribution); $V_T = \Phi$. What remains is equation (3.61) = the RE loss.

> **Note:** The RE loss is the on-policy gradient — you must simulate trajectories under your *current* $\mathbf{u}$ to evaluate it. This is the same structure as policy gradient RL (REINFORCE). It's unbiased but has high variance, especially early in training when $\mathbb{P}^u$ is far from $\mathbb{P}^\star$. Computing the gradient also requires backpropagating through the SDE solver, which means storing the full computational graph — very memory-intensive.

**Definition 3.14 — REINFORCE Relative Entropy (RERF) Loss.** To avoid backpropagating through the SDE, the REINFORCE trick rewrites the gradient using a `stopgrad` on the sampling distribution:

$$\mathcal{L}_{\mathrm{RERF}}(\mathbb{P}^u,\mathbb{P}^\star) := \mathbb{E}_{\hat{\mathbb{P}}^u}\!\left[\log\frac{d\mathbb{P}^u}{d\hat{\mathbb{P}}^u}\!\left(\log\frac{d\mathbb{P}^\star}{d\mathbb{P}^u} + C\right)\right] \tag{RERF Loss}$$

where $\hat{\mathbb{P}}^u = \mathrm{stopgrad}(\mathbb{P}^u)$ and $C$ is any baseline constant. This is a **surrogate** loss: its value doesn't equal the KL, but its gradient does: $\nabla_\mathbf{u}\mathcal{L}_{\mathrm{RERF}} = \nabla_\mathbf{u}\mathrm{KL}(\mathbb{P}^u\|\mathbb{P}^\star)$.

**In simple words:** You sample trajectories under your current control (no gradient tracking through the SDE), compute a reward signal for each trajectory (how close was this path to optimal?), and weight the gradient of the log-probability of that trajectory by the reward. This is classic REINFORCE — the same algorithm used in RL to learn policies without differentiating through the environment.

> **Note:** The baseline $C$ matters a lot in practice — it reduces variance without changing the gradient. Choosing $C$ as the mean reward (control variate) is standard but the optimal choice is the value function itself, which brings us full circle. The RERF loss makes the SDE tractable but comes with all the high-variance problems of REINFORCE. This is why the log-variance loss (next subsection) was developed.

---

**Definition 3.15 — Cross-Entropy (CE) Loss.** The CE loss is $\mathrm{KL}(\mathbb{P}^\star\|\mathbb{P}^u)$. Here, the expectation is under the *optimal* measure $\mathbb{P}^\star$ (or an arbitrary fixed reference policy $\mathbb{P}^v$), making this an **off-policy** objective. The path-integral form is:

$$\mathcal{L}_{\mathrm{CE}}(\mathbf{u}) = \frac{1}{Z}\,\mathbb{E}_{\mathbf{X}_{0:T}^v\sim\mathbb{P}^v}\!\left[e^{-g(\mathbf{X}_T^v) - \int_0^T c\,dt - \frac{1}{2}\int_0^T\|\mathbf{v}\|^2\,dt - \int_0^T\mathbf{v}^\top d\mathbf{B}_t^v}\!\cdot\!\left(\frac{1}{2}\int_0^T\|\mathbf{u}\|^2\,dt - \int_0^T(\mathbf{u}\cdot\mathbf{v})\,dt - \int_0^T\mathbf{u}^\top d\mathbf{B}_t^v - g(\mathbf{X}_T^v) - \int_0^T c\,dt\right)\right] + C$$

where $\mathbf{v} := \mathrm{stopgrad}(\mathbf{u})$ in practice.

**In simple words:** Instead of asking "how well does $\mathbf{u}$ match $\mathbb{P}^\star$?" by sampling from $\mathbb{P}^u$, you ask the same question by sampling from a fixed reference policy $\mathbb{P}^v$ and importance-weighting. The gradient no longer requires backpropagating through the SDE — you just compute the gradient of $\mathcal{L}_\mathrm{CE}$ with respect to $\mathbf{u}$ while holding the sampling paths fixed.

**Derivation sketch.** Use importance weighting to write $\mathbb{E}_{\mathbb{P}^\star}[\cdot] = \mathbb{E}_{\mathbb{P}^v}[\frac{d\mathbb{P}^\star}{d\mathbb{P}^v}\cdot]$, expand the Radon-Nikodym derivatives using Girsanov and the optimal path RND, and apply the Brownian motion change of measure $d\mathbf{B}_t^{\mathbb{Q}} = d\mathbf{B}_t^v + \mathbf{v}\,dt$.

**Remark 3.16 — Convexity of CE.** $\mathcal{L}_\mathrm{CE}$ is *convex* in $\mathbb{P}^u$ (because $\mathbb{P}^u\mapsto\log\mathbb{P}^u$ is convex with fixed $\mathbb{P}^\star$), while $\mathcal{L}_\mathrm{RE}$ is generally not convex. This gives CE a more favorable optimization landscape.

> **Note:** In practice, people use $\mathbf{v} := \mathrm{stopgrad}(\mathbf{u})$ — so the trajectories are sampled from the current control but without gradient tracking. This is the same trick as in DPO and other offline RL methods. The CE loss is much cheaper than RE (no graph through the SDE) and has lower variance because the sampling distribution is held fixed. The tradeoff: if $\mathbf{v}$ drifts far from optimal, the importance weights can explode.

**Variance and the importance-weighting perspective.** Before introducing the log-variance loss, the book motivates it via importance weights. For any control $\mathbf{u}$, you can reweight paths under $\mathbb{P}^u$ to match $\mathbb{P}^\star$:

$$\mathbb{P}^\star(\mathbf{X}_{0:T}^u) = \frac{d\mathbb{P}^\star}{d\mathbb{P}^u}(\mathbf{X}_{0:T}^u)\cdot\mathbb{P}^u(\mathbf{X}_{0:T}^u) \tag{3.67}$$

When $\mathbb{P}^u \neq \mathbb{P}^\star$, the importance weights vary wildly. The variance of the weights is:

$$\mathrm{Var}_{\mathbb{P}^u}\!\left(\frac{d\mathbb{P}^\star}{d\mathbb{P}^u}\right) = 0 \iff \frac{d\mathbb{P}^\star}{d\mathbb{P}^u} = \mathrm{const.} \iff \mathbb{P}^u = \mathbb{P}^\star \tag{3.68}$$

**In simple words:** The variance of the importance weights is a perfect indicator of how far you are from optimal — it's zero iff you've nailed it. This motivates minimizing the variance of the weights as a proxy for matching the distributions. The log-variance loss formalizes this idea.

### 3.3.2. Variance and Log-Variance Losses

**Section gist:** Section 3.3 derives three practical loss functions for learning the optimal control from the SOC objective. The RE loss (on-policy, high variance, requires backprop through SDE), the CE loss (off-policy, convex in $\mathbb{P}^u$, no SDE backprop needed), and the variance/log-variance losses (off-policy, variance-based, log-variance is the practical favorite for numerical stability). All three are minimized when the controlled path measure matches the optimal bridge.

---

**Definition 3.17 — Variance and Log-Variance (LV) Losses.** Sample paths under an arbitrary fixed control $\mathbf{v}$ generating $\mathbb{P}^v$. Define:

$$\mathcal{L}_{\mathrm{Var}}(\mathbf{u}) := \frac{1}{Z^2}\,\mathrm{Var}_{\mathbb{P}^v}\!\left(e^{\mathcal{F}_{u,v} - \Phi(\mathbf{X}_T^v)}\right), \quad \mathcal{L}_{\mathrm{Var}}^{\log}(\mathbf{u}) := \mathrm{Var}_{\mathbb{P}^v}\!\left(\mathcal{F}_{u,v} - \Phi(\mathbf{X}_T^v)\right) \tag{Variance Losses}$$

where the key quantity $\mathcal{F}_{u,v}$ along the path $\mathbf{X}_{0:T}^v$ is:

$$\mathcal{F}_{u,v} = \frac{1}{2}\int_0^T\|\mathbf{u}(\mathbf{X}_t^v,t)\|^2\,dt - \int_0^T(\mathbf{u}\cdot\mathbf{v})(\mathbf{X}_t^v,t)\,dt - \int_0^T\mathbf{u}(\mathbf{X}_t^v,t)^\top d\mathbf{B}_t - \int_0^T c(\mathbf{X}_t^v,t)\,dt \tag{3.70}$$

**In simple words:** 
- The **variance loss** minimizes the variance of the exponential of $(\mathcal{F}_{u,v} - \Phi)$, which is just the unnormalized importance weight $d\mathbb{P}^\star/d\mathbb{P}^u$ evaluated on reference paths.  
- The **log-variance loss** minimizes the variance of the *log* importance weight $\log(d\mathbb{P}^\star/d\mathbb{P}^u)$ instead. Taking the log before computing variance stabilizes the objective enormously — importance weights can vary by many orders of magnitude, but their logs are much more concentrated.

$\mathcal{F}_{u,v}$ combines: the cost of applying control $\mathbf{u}$ along paths sampled under $\mathbf{v}$ (the first two terms), a stochastic correction for the Brownian motion mismatch (the Itô integral), and the running cost.

**Derivation.** Factor the RND $d\mathbb{P}^\star/d\mathbb{P}^u = (d\mathbb{P}^\star/d\mathbb{Q})(d\mathbb{Q}/d\mathbb{P}^u)$. Apply Girsanov and the Brownian motion change of measure $d\mathbf{B}_t^\mathbb{Q} = d\mathbf{B}_t^v + \mathbf{v}\,dt$. The result is the $\mathcal{F}_{u,v}$ expression above.

> **Note:** The log-variance loss is the practical workhorse here. The variance loss has an exponential, which is numerically catastrophic when paths deviate from optimal. The log-variance loss avoids this and is what's actually used in methods like DEM (Denoising as Energy Matching) and related works. It's an elegant idea: instead of minimizing KL (which is an average), minimize the variance of the log-ratio (which penalizes inconsistency across paths).

**Remark 3.18 — Both Variance Losses Have the Right Minimizer.** Regardless of which $\mathbf{v}$ you use for sampling, both variance losses are zero iff $\mathbf{u} = \mathbf{u}^\star$:

$$\mathcal{L}_{\mathrm{Var}}(\mathbf{u}) = 0 \iff \mathbf{u} = \mathbf{u}^\star \quad \text{and} \quad \mathcal{L}_{\mathrm{Var}}^{\log}(\mathbf{u}) = 0 \iff \mathbf{u} = \mathbf{u}^\star \tag{3.73}$$

**Key distinction from CE.** Both CE and variance losses are off-policy (sample paths under fixed $\mathbf{v}$). But:
- The CE loss is *invariant* to the choice of $\mathbf{v}$ — importance weighting exactly compensates.
- The variance losses *depend* on $\mathbf{v}$ — the sampling distribution changes the variance, even if the minimizer stays the same.

> **Note:** This dependence on $\mathbf{v}$ is actually a feature for training: if you use $\mathbf{v} := \mathrm{stopgrad}(\mathbf{u})$ (your current estimate of the optimal control), then as training progresses, $\mathbf{v}$ gets closer to $\mathbf{u}^\star$, the paths improve, and the variance loss becomes an increasingly accurate signal. This self-improving sampling loop is why variance-based objectives tend to be better-behaved in practice than the RE loss with its noisy REINFORCE gradients.

## 3.4. Closing Remarks

Section 3 built the complete SOC-SB bridge in three steps:

1. **SOC framework (3.1):** Define the control problem, derive the HJB equation and its Hopf-Cole linearization, express the value function via Feynman-Kac as a log-partition function over reference trajectories, and characterize the optimal path measure as a tilting of the reference by endpoint costs. The obstacle: intractable initial value function $V_0(\mathbf{X}_0)$.

2. **SB-SOC connection (3.2):** Observe that $V_t = -\log\varphi_t$ (value = negative log of forward SB potential). This identification transforms the general SOC problem into the SB-SOC problem, which automatically eliminates the $V_0$ intractability for *any* reference process (not just memoryless ones). The Schrödinger boundary conditions do the cancellation algebraically.

3. **Training objectives (3.3):** Derive the RE, CE, and variance/log-variance losses from different path-measure divergences. All are off-policy-compatible, all are minimized exactly at $\mathbf{u} = \mathbf{u}^\star$.

**The quadratic control cost = KL divergence.** A thread running through the entire chapter: the $\frac{1}{2}\|\mathbf{u}\|^2$ term in SOC is exactly the KL divergence between the controlled and reference Itô processes (Corollary 2.21 from Chapter 2). This is why minimizing control effort and minimizing KL to the reference are the same thing — they measure work in the same units.

**What comes next (Chapter 4).** The chapter ends with a preview: even with the SB-SOC objectives derived here, we still need *algorithms* to build bridges. Chapter 4 covers: conditional bridge mixtures, time reversal and forward-backward SDEs, Doob's $h$-transform, Markovian/reciprocal projections, and stochastic interpolants. The SOC training objectives from Section 3.3 will underpin those algorithms.

> **Note:** The progression Static SB (Ch.1) → Dynamic SB (Ch.2) → SB-as-SOC (Ch.3) → Building SB in practice (Ch.4) is beautifully structured. Chapter 3 is the theoretical pinnacle — it shows why the whole framework is self-consistent and gives you the training losses. But it doesn't tell you *how* to initialize the potentials, how to alternate updates, or how to handle the Sinkhorn-like convergence. Those are Chapter 4's questions.

