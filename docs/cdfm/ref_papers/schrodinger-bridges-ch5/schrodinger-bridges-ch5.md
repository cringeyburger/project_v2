---
title: 'Foundations of Schrödinger Bridges for Generative Modeling — Chapter 5: Variations of the Schrödinger Bridge Problem'
slug: schrodinger-bridges-ch5
type: paper
year: 2026
venue: arXiv
tags:
- schrodinger-bridges
- optimal-transport
- diffusion-models
- generative-modeling
- gaussian-sb
- multi-marginal
- unbalanced-ot
- fractional-brownian-motion
depth: 2.5
source_file: raw/schrodinger-bridges-ocr/schrodinger-bridges-sec5.md
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
# Foundations of Schrödinger Bridges for Generative Modeling — Ch. 5: Variations of the Schrödinger Bridge Problem

**Authors:** Sophia Tang | **Year:** 2026 | **Venue:** arXiv

---

## 5.1. Gaussian Schrödinger Bridge Problem

The general Dynamic SB problem has no closed-form solution. But when both endpoint marginals are **Gaussian**, the full solution can be written down analytically. This is the Gaussian SB problem, and it's a beautiful case study: a hard infinite-dimensional stochastic optimization reduces to tracking the evolution of a mean vector and a covariance matrix along a well-defined Riemannian manifold.

### 5.1.1. Static Gaussian Optimal Transport (Lemma 5.1)

Before tackling the dynamic SB, we need the static Gaussian OT result — the closed-form optimal coupling between two Gaussians under entropy regularization.

**Lemma 5.1 (Static Entropy-Regularized Gaussian OT).** Let $\pi_0 = \mathcal{N}(\mathbf{\mu}_0, \mathbf{\Sigma}_0)$ and $\pi_T = \mathcal{N}(\mathbf{\mu}_T, \mathbf{\Sigma}_T)$ be Gaussian measures on $\mathbb{R}^d$. The entropy-regularized OT problem:

$$
\min_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \int \|\mathbf{x}_T - \mathbf{x}_0\|^2 \, d\pi(\mathbf{x}_0, \mathbf{x}_T) + 2\sigma^2 \mathrm{KL}(\pi_{0,T} \| \pi_0 \otimes \pi_T)
\tag{5.1}
$$

**In simple words:** Find the best way to pair up samples from two Gaussian clouds. The quadratic term wants pairs to be physically close. The KL term penalizes any correlation — it wants the pairing to look independent. The solution trades off between these two pressures.

has a unique optimal coupling that is itself **Gaussian**:

$$
\pi_{0,T}^* \sim \mathcal{N}\!\left(\begin{bmatrix} \mathbf{\mu}_0 \\ \mathbf{\mu}_T \end{bmatrix}, \begin{bmatrix} \mathbf{\Sigma}_0 & \mathbf{C}_\sigma \\ \mathbf{C}_\sigma^\top & \mathbf{\Sigma}_T \end{bmatrix}\right)
\tag{5.2}
$$

**In simple words:** The optimal joint distribution is Gaussian, and since the marginals $\pi_0, \pi_T$ are already fixed, the only free parameter is the **cross-covariance** $\mathbf{C}_\sigma$ — how correlated are $x_0$ and $x_T$ in the joint? That's what gets optimized.

where the optimal cross-covariance is:

$$
\mathbf{C}_\sigma := \frac{1}{2}\left(\mathbf{\Sigma}_0^{1/2} \mathbf{D}_\sigma \mathbf{\Sigma}_0^{-1/2} - \sigma^2 \mathbf{I}_d\right), \quad \mathbf{D}_\sigma := \left(4\mathbf{\Sigma}_0^{1/2} \mathbf{\Sigma}_T \mathbf{\Sigma}_0^{1/2} + \sigma^4 \mathbf{I}_d\right)^{1/2}
\tag{5.3}
$$

**In simple words:** The cross-covariance $\mathbf{C}_\sigma$ balances how much $x_0$ and $x_T$ should be correlated. When $\sigma = 0$ (no entropy regularization), you recover the classical Gaussian OT coupling — maximum correlation consistent with the marginals. As $\sigma$ grows, $\mathbf{C}_\sigma$ shrinks toward zero, meaning the coupling approaches independence.

> **Note:** This is a remarkable fact. Entropic OT between Gaussians stays Gaussian. It's not obvious at all that the regularization term wouldn't distort the structure. The key intuition is that entropy regularization of a Gaussian family stays within the Gaussian family because KL between Gaussians is a smooth function of mean and covariance — no heavy tails or multimodality can appear.

### 5.1.2. The Gaussian SB Problem (Definition 5.2)

**Definition 5.2 (Gaussian SB Problem).** Given Gaussian marginals $\pi_0 = \mathcal{N}(\mathbf{\mu}, \mathbf{\Sigma})$, $\pi_T = \mathcal{N}(\mathbf{\mu}', \mathbf{\Sigma}')$ and a reference path measure $\mathbb{Q}$, the Gaussian SB seeks:

$$
\mathbb{P}^\star = \underset{\mathbb{P} \in \mathcal{P}(C([0,T]; \mathbb{R}^d))}{\arg\min} \left\{ \mathrm{KL}(\mathbb{P} \| \mathbb{Q}) : \pi_0 = \mathcal{N}(\mathbf{\mu}, \mathbf{\Sigma}),\ \pi_T = \mathcal{N}(\mathbf{\mu}', \mathbf{\Sigma}') \right\}
\tag{Gaussian SB Problem}
$$

**In simple words:** Same as the general SB — minimize KL from a reference process, constrained to match given endpoint distributions — but now the endpoints are Gaussian. This constraint turns the problem tractable.

This can also be written as an entropy-regularized dynamic OT:

$$
\inf_{(p_t, \mathbf{v})} \int_0^T \mathbb{E}_{p_t}\left[\frac{1}{2}\|\mathbf{v}(\mathbf{x}, t)\|^2 + \frac{\sigma_t^4}{8}\|\nabla \log p_t(\mathbf{x})\|^2\right] dt
\quad \text{s.t.} \quad
\begin{cases}
\partial_t p_t = -\nabla \cdot (p_t \mathbf{v}) \\
p_0 = \mathcal{N}(\mathbf{\mu}, \mathbf{\Sigma}),\quad p_T = \mathcal{N}(\mathbf{\mu}', \mathbf{\Sigma}')
\end{cases}
\tag{5.4}
$$

**In simple words:** Minimize the total cost of moving particles (kinetic energy) plus the total information cost of the score field (the entropy regularization). The Fokker-Planck constraint ensures the flow is consistent with a real stochastic process.

Since Gaussian distributions are entirely characterized by their mean and covariance, the infinite-dimensional problem over path measures reduces to tracking $\mathbf{\mu}_t \in \mathbb{R}^d$ and $\mathbf{\Sigma}_t \in \mathbb{S}_{++}^d$ over time. Crucially, the evolution of covariance matrices lives on a **Riemannian manifold**.

### 5.1.3. Bures-Wasserstein Geometry (Definition 5.3)

The natural geometry for transporting covariance matrices under OT is the **Bures-Wasserstein manifold**. Its tangent space at $\mathbf{\Sigma}$ is the space of symmetric matrices:

$$
\mathcal{T}_\mathbf{\Sigma} \mathbb{S}_{++}^d := \{\mathbf{U} \in \mathbb{R}^{d \times d} : \mathbf{U}^\top = \mathbf{U}\}
\tag{5.5}
$$

**Definition 5.3 (Lyapunov Operator).** Given $\mathbf{\Sigma} \in \mathbb{S}_{++}^d$ and tangent direction $\mathbf{U}$, the **Lyapunov operator** $\mathcal{L}_\mathbf{\Sigma}[\mathbf{U}]$ returns the unique symmetric matrix $\mathbf{A}$ solving:

$$
\mathbf{\Sigma} \mathbf{A} + \mathbf{A} \mathbf{\Sigma} = \mathbf{U}
\tag{5.6}
$$

**In simple words:** This is a linear matrix equation. Given how the covariance $\mathbf{\Sigma}$ is oriented and a "velocity" $\mathbf{U}$ in covariance space, the Lyapunov operator tells you how much "effort" that velocity costs — accounting for the current geometry of the covariance.

The Riemannian metric on the Bures-Wasserstein manifold is then:

$$
\langle \mathbf{U}, \mathbf{V} \rangle_\mathbf{\Sigma} := \frac{1}{2} \mathrm{Tr}\left(\mathcal{L}_\mathbf{\Sigma}[\mathbf{U}] \mathbf{V}\right)
\tag{5.7}
$$

**In simple words:** This inner product tells you how far apart two directions in covariance space are, properly accounting for the curvature of the manifold at $\mathbf{\Sigma}$. It's analogous to how the Euclidean dot product gives distance in flat space, but here the space of covariance matrices is curved.

> **Note:** The Bures-Wasserstein metric is the "right" metric for comparing Gaussian distributions — it's induced by the Wasserstein-2 distance between the Gaussians. This is not an arbitrary choice of Riemannian structure but the one that makes OT natural.

### 5.1.4. Gaussian SB as Action Minimization (Proposition 5.4)

The main structural result: the Gaussian SB reduces to a **finite-dimensional action minimization** on the covariance manifold.

**Proposition 5.4.** When the reference measure is $\mathbb{Q}: d\mathbf{X}_t = \sigma_t d\mathbf{B}_t$ (pure Brownian motion), the Gaussian SB is equivalent to:

$$
\inf_{(\mathbf{\Sigma}_t)_{t \in [0,T]}} \int_0^T \left[\frac{1}{2}\|\dot{\mathbf{\Sigma}}_t\|_{\mathbf{\Sigma}_t}^2 + \mathcal{U}_\sigma(\mathbf{\Sigma}_t)\right] dt \quad \text{s.t.} \quad \mathbf{\Sigma}_0 = \mathbf{\Sigma},\quad \mathbf{\Sigma}_T = \mathbf{\Sigma}'
\tag{5.8}
$$

where $\mathcal{U}_\sigma(\mathbf{\Sigma}_t) := \frac{\sigma_t^4}{8}\mathrm{Tr}(\mathbf{\Sigma}_t^{-1})$ is the diffusion potential energy, and $\|\dot{\mathbf{\Sigma}}_t\|_{\mathbf{\Sigma}_t}^2 = \langle \dot{\mathbf{\Sigma}}_t, \dot{\mathbf{\Sigma}}_t \rangle_\mathbf{\Sigma}$ is the kinetic energy in the BW metric.

**In simple words:** The optimal covariance trajectory is the one that minimizes total "effort" — where effort is a combination of how fast the covariance is changing (kinetic energy in BW geometry) and a diffusion penalty from the Brownian noise in the reference process. The mean follows a simple straight-line interpolation between $\mathbf{\mu}_0$ and $\mathbf{\mu}_T$, so you only need to optimize over covariance paths.

The optimal covariance trajectory satisfies the **Euler-Lagrange equation** in BW geometry:

$$
\left\{ \begin{array}{l} \nabla_{\dot{\mathbf{\Sigma}}_t} \dot{\mathbf{\Sigma}}_t = -\mathrm{grad}\left(-\frac{\sigma_t^4}{8}\mathrm{Tr}\, \mathbf{\Sigma}_t^{-1}\right) \\ \mathbf{\Sigma}_0 = \mathbf{\Sigma},\quad \mathbf{\Sigma}_T = \mathbf{\Sigma}' \end{array} \right. \tag{Euler-Lagrange Equation}
$$

**In simple words:** This is Newton's law on the manifold of covariance matrices. The left side is the "acceleration" of the covariance trajectory; the right side is the "force" from the diffusion potential. The optimal covariance curve is one where these balance — it's a geodesic perturbed by the diffusion.

![[2603.18992v1_p120_1.jpeg|600]]
*Figure 9: The Gaussian SB reduces to action minimization on the Bures-Wasserstein manifold. The covariance trajectory $(\mathbf{\Sigma}_t)_{t \in [0,T]}$ balances kinetic energy (rate of covariance change in BW geometry) against a diffusion potential induced by the reference Brownian noise.*

**Proof Sketch (3 steps):**

**Step 1 — Define the Lyapunov Operator.** A key identity is that the Lyapunov operator along the covariance curve takes the form $\mathcal{L}_{\mathbf{\Sigma}_t}[\hat{\mathbf{\Sigma}}_t] = \tilde{S}_t^\top \mathbf{\Sigma}_t^{-1}$, where $\tilde{S}_t$ is a "linear velocity field" matrix encoding the optimal transport structure. This lets the kinetic energy term be rewritten as:

$$
\frac{1}{2}\|\dot{\mathbf{\Sigma}}_t\|_{\mathbf{\Sigma}_t}^2 = \frac{1}{2}\mathrm{Tr}\left(\tilde{\mathbf{S}}_t^\top \mathbf{\Sigma}_t^{-1} \tilde{\mathbf{S}}_t\right)
\tag{5.11}
$$

**In simple words:** The kinetic energy of moving the covariance reduces to how large the velocity matrix $\tilde{S}_t$ is, measured relative to the precision matrix $\mathbf{\Sigma}_t^{-1}$. Directions that are "rare" under the current distribution are more expensive to push.

**Step 2 — Continuity Equation Gives the Optimal Velocity.** Plugging the Gaussian form of $p_t$ into the continuity equation $\partial_t p_t = -\nabla \cdot (p_t \mathbf{v})$, matching both sides, the optimal velocity field must be **linear in $x$**:

$$
\mathbf{v}(\mathbf{x}, t) = \hat{\mathbf{S}}_t \mathbf{\Sigma}_t^{-1} \mathbf{x}
\tag{5.17}
$$

**In simple words:** The optimal velocity field that transports a Gaussian to another Gaussian is always a linear function of position. This makes intuitive sense — Gaussian distributions are symmetric, so the transport should not break that symmetry.

**Step 3 — Equivalence.** Computing the kinetic and score terms explicitly using the linear velocity and the Gaussian second-moment identity $\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{\Sigma}_t$, the objectives exactly match (equations 5.12 and 5.21 coincide). $\square$

> **Note:** The proof is elegant but notation-heavy. The core insight is simple: for Gaussians, everything reduces to matrix algebra. The infinite-dimensional path-measure optimization collapses to tracking a $d \times d$ matrix over time — a massive simplification.

### 5.1.5. Closed-Form Solution (Theorem 5.5)

**Section gist:** Section 5.1 shows that the SB problem between two Gaussians has a complete closed-form solution. The key steps are: (1) entropy-regularized OT between Gaussians stays Gaussian (Lemma 5.1), giving the optimal static coupling $\mathbf{C}_\sigma$; (2) the dynamic problem reduces to action minimization on the Bures-Wasserstein manifold of covariance matrices (Proposition 5.4); and (3) the full SDE solution is a Gaussian Markov process with an affine drift that splits neatly into mean interpolation and covariance shape-correction (Theorem 5.5). This Gaussian case is the only regime where everything is tractable analytically — it's both beautiful and practically useful.

---

**Theorem 5.5 (Closed-Form Gaussian SB).** The solution $\mathbb{P}^\star$ to the Gaussian SB with linear reference $\mathbb{Q}: d\mathbf{X}_t = (c_t \mathbf{X}_t + \mathbf{\alpha}_t)dt + \sigma_t d\mathbf{B}_t$ is a **Gaussian Markov process** with intermediate marginals $p_t = \mathcal{N}(\mathbf{\mu}_t^\star, \mathbf{\Sigma}_t^\star)$ where:

$$
\begin{cases}
\mathbf{\mu}_t^\star = \bar{r}_t \mathbf{\mu}_0 + r_t \mathbf{\mu}_T + \mathbf{\zeta}(t) - r_t \mathbf{\zeta}(T) \\[4pt]
\mathbf{\Sigma}_t^\star = \bar{r}_t^2 \mathbf{\Sigma}_0 + r_t^2 \mathbf{\Sigma}_T + r_t \bar{r}_t (\mathbf{C}_{\sigma^\star} + \mathbf{C}_{\sigma^\star}^\top) + \kappa(t,t)(1 - \rho_t) \mathbf{I}
\end{cases}
\tag{5.22}
$$

**In simple words:** The mean at time $t$ is simply a weighted average of the two endpoint means $\mathbf{\mu}_0$ and $\mathbf{\mu}_T$, with a deterministic correction $\mathbf{\zeta}(t)$ from the reference SDE's drift. The covariance is a quadratic blend of the endpoint covariances (weights $\bar{r}_t^2$ and $r_t^2$), a cross term involving the optimal static coupling $\mathbf{C}_{\sigma^\star}$, and a residual noise term $\kappa(t,t)(1-\rho_t)\mathbf{I}$ from the reference Brownian motion. At $t=0$ you get $\mathbf{\Sigma}_0$, at $t=T$ you get $\mathbf{\Sigma}_T$ — boundary conditions are satisfied by construction.

with auxiliary quantities:
$$
r_t := \frac{\kappa(t,T)}{\kappa(T,T)}, \quad \bar{r}_t := \tau_t - r_t \tau_T, \quad \sigma_\star := \sqrt{\tau_T^{-1} \kappa(T,T)}, \quad \rho_t := \frac{\int_0^t \tau_s^{-2}\sigma_s^2 \, ds}{\int_0^T \tau_s^{-2}\sigma_s^2 \, ds}
$$

The optimal process follows the **Gaussian SB SDE**:

$$
d\mathbf{X}_t = \mathbf{f}_\mathcal{N}(\mathbf{X}_t, t) \, dt + \sigma_t \, d\mathbf{B}_t
\tag{5.23}
$$

with the **Gaussian SB Drift**:

$$
\boxed{\mathbf{f}_\mathcal{N}(\mathbf{x}, t) := \underbrace{\mathbf{S}_t^\top \mathbf{\Sigma}_t^{-1}(\mathbf{x} - \mathbf{\mu}_t)}_{\text{shape-correcting term}} + \underbrace{\dot{\mathbf{\mu}}_t}_{\text{drift of mean}}}
\tag{Gaussian SB Drift}
$$

**In simple words:** The drift has two parts. The "mean drift" $\dot{\mathbf{\mu}}_t$ just pushes the whole cloud toward the target mean — straightforward interpolation. The "shape-correcting term" $\mathbf{S}_t^\top \mathbf{\Sigma}_t^{-1}(\mathbf{x} - \mathbf{\mu}_t)$ is what reshapes the covariance over time: it looks at how far a particle is from the current mean, scales by how rare that position is (via $\mathbf{\Sigma}_t^{-1}$), and applies a matrix $\mathbf{S}_t$ that encodes the direction of covariance change needed.

> **Note:** This is a beautiful result. The drift is affine in $x$ (linear up to a translation), which means the Gaussian structure is preserved at every time step — if you start Gaussian, you stay Gaussian. This is a self-consistency miracle. The full proof (Steps 1–4) shows this by: (1) solving the static Gaussian SB via Lemma 5.1, (2) deriving the endpoint-conditioned bridge distribution, (3) constructing the marginal distribution as a mixture of conditioned bridges, and (4) deriving the SDE generator by computing the infinitesimal transition moments.

**Proof overview (Step 4 — SDE derivation):**

The SDE drift is derived by showing that the process $\phi(\mathbf{X}_t, t)$ satisfies Itô's formula with generator $\mathcal{A}_t$ of the form (5.48). The key is computing the conditional moments:

- Conditional mean: $\mathbb{E}[\mathbf{X}_{t+\Delta t} | \mathbf{X}_t = \mathbf{x}] = \mathbf{x} + \Delta t \left(\mathbf{S}_t^\top \mathbf{\Sigma}_t^{-1}(\mathbf{x} - \mathbf{\mu}_t) + \dot{\mathbf{\mu}}_t\right) + o(\Delta t)$ — from (5.59)
- Conditional covariance: $\mathrm{Cov}(\mathbf{X}_{t+\Delta t} | \mathbf{X}_t) = \Delta t \, \sigma_t^2 \mathbf{I} + o(\Delta t)$ — from (5.62)

The first reveals the drift (that's $\mathbf{f}_\mathcal{N}$); the second confirms the diffusion coefficient is $\sigma_t$ — matching the reference SDE. Crucially, $\mathbf{S}_t^\top \mathbf{\Sigma}_t^{-1}$ is symmetric (proven via the gradient structure in (5.69)), confirming the drift is a gradient field $\mathbf{f}_\mathcal{N} = \nabla \psi_t(\mathbf{x})$, consistent with the general SB theory from Section 2.

> **Note:** The key computational miracle in the proof is equation (5.62): despite all the complex cross-covariance computations, the conditional variance of $\mathbf{X}_{t+\Delta t} | \mathbf{X}_t$ reduces to exactly $\sigma_t^2 \Delta t \mathbf{I}$ — the same as the reference Brownian motion. This means the Gaussian SB and the reference process have the same diffusion coefficient; only the drift differs. That's the defining feature of all Schrödinger bridges: they're Doob h-transforms of the reference process, changing the drift but not the noise.

## 5.2. Generalized Schrödinger Bridge Problem

*Prerequisites: Sections 2.7, 2.8, 4.3.*

So far every SB we've considered has particles acting independently — each follows its own optimal stochastic trajectory, and the constraint is just that the collective distribution matches the endpoints. But in many real settings, particles **interact**: a single agent's optimal strategy depends on what everyone else is doing. This leads to **Mean-Field Games (MFG)**, and the Generalized SB bridges MFG with the dynamic SB framework.

![[2603.18992v1_p131_1.jpeg|600]]
*Figure 10: The Generalized SB extends the dynamic SB by adding a mean-field interaction cost $\mathcal{I}(\mathbf{x}, p_t)$ that depends on the evolving marginal. The optimal dynamics transport particles between the marginals while accounting for collective interactions, yielding a coupled HJB-FP system.*

### 5.2.1. Mean-Field Games and the SB Connection

In an MFG, at equilibrium:
- Each particle follows the **individually optimal** control given the current population density $p_t$.
- The population density $p_t$ is **generated by** those optimally controlled particles.

This fixed-point structure is captured by a coupled HJB-FP PDE system. With interaction function $\mathcal{I}(\mathbf{x}, p_t)$ and Hamiltonian $\mathcal{H}(\mathbf{x}, \nabla\psi_t, p_t)$, the equilibrium PDEs are:

$$
\left\{ \begin{array}{ll}
\partial_t \psi_t + \mathcal{H}(\mathbf{x}, \nabla\psi_t, p_t^\star) + \frac{\sigma_t^2}{2}\Delta\psi_t = \mathcal{I}(\mathbf{x}, p_t^\star) & \psi_T(\mathbf{x}) = \Phi(\mathbf{x}) \\
\partial_t p_t^\star + \nabla \cdot \left(p_t^\star \nabla_{\nabla\psi_t} \mathcal{H}(\mathbf{x}, \nabla\psi_t, p_t^\star)\right) - \frac{\sigma_t^2}{2}\Delta p_t^\star = 0 & p_0 = \pi_0,\ p_T = \pi_T
\end{array} \right.
\tag{5.70}
$$

**In simple words:** The top equation is HJB — the value function $\psi_t$ (minimum cost-to-go) evolves backward in time, driven by the Hamiltonian and pushed by the interaction with the population. The bottom equation is Fokker-Planck — the population density $p_t$ evolves forward, driven by the optimal policy $\nabla_{\nabla\psi_t}\mathcal{H}$. These two equations are coupled: $\psi_t$ depends on $p_t^\star$ and vice versa. The terminal cost $\Phi(\mathbf{x})$ enforces the target distribution.

Given a solution $(\psi_t, p_t^\star)$, each particle evolves via:

$$
d\mathbf{X}_t = -\nabla_{\nabla\psi_t(\mathbf{X}_t)} \mathcal{H}(\mathbf{X}_t, \nabla\psi_t(\mathbf{X}_t), p_t)\, dt + \sigma_t\, d\mathbf{B}_t
\tag{5.71}
$$

**In simple words:** Each particle follows the gradient of the value function to minimize cost — but that cost includes how much the particle's presence affects the crowd around it.

### 5.2.2. Definition of Generalized SB (Definition 5.6)

The connection: (5.70) is exactly the HJB-FP system for the dynamic SB (Proposition 2.23) with the addition of the $\mathcal{I}$ interaction term on the right-hand side of the HJB equation. This motivates the formal definition.

**Definition 5.6 (Generalized Schrödinger Bridge Problem).** Given interaction cost $\mathcal{I}(\mathbf{x}, p_t)$, reference drift $\mathbf{f}(\mathbf{x},t)$, diffusion $\sigma_t$, and marginals $\pi_0, \pi_T$:

$$
\inf_{\mathbf{u}} \mathbb{E}_{\mathbf{X}_{0,T} \sim \mathbb{P}^u} \left[\int_0^T \left(\frac{1}{2}\|\mathbf{u}(\mathbf{X}_t, t)\|^2 + \mathcal{I}(\mathbf{X}_t, p_t, t)\right) dt\right]
\tag{Generalized SB Problem}
$$

$$
\text{s.t.} \quad d\mathbf{X}_t = (\mathbf{f}(\mathbf{X}_t, t) + \sigma_t \mathbf{u}(\mathbf{X}_t, t))\, dt + \sigma_t\, d\mathbf{B}_t, \quad \mathbf{X}_0 \sim \pi_0,\quad \mathbf{X}_T \sim \pi_T
\tag{5.72}
$$

**In simple words:** Same as the standard dynamic SB — minimize kinetic energy (control effort) subject to matching endpoint distributions — but now there's an extra running cost $\mathcal{I}(\mathbf{X}_t, p_t)$ that depends on where the whole crowd is at time $t$. Each particle pays a price both for how hard it works and for how much it disrupts the collective.

### 5.2.3. Optimality Conditions (Definition 5.7)

With Hamiltonian:
$$
\mathcal{H}(\mathbf{x}, \nabla\psi_t, p_t) := \frac{1}{2}\|\sigma_t \nabla\psi_t\|^2 - \nabla\psi_t^\top \mathbf{f}(\mathbf{x}, p_t, t)
\tag{5.75}
$$

the optimality conditions $(\psi_t, p_t^\star)$ satisfy the nonlinear HJB-FP system:

$$
\left\{ \begin{array}{l}
\partial_t \psi_t + \frac{\sigma_t^2}{2}\|\nabla\psi_t\|^2 + \langle \nabla\psi_t, \mathbf{f} \rangle + \frac{\sigma_t^2}{2}\Delta\psi_t = \mathcal{I}(\mathbf{x}, p_t^\star) \\
\partial_t p_t^\star + \nabla \cdot (p_t^\star (\mathbf{f} + \sigma_t^2 \nabla\psi_t)) - \frac{\sigma_t^2}{2}\Delta p_t^\star = 0
\end{array} \right. \quad \text{s.t.} \quad p_0 = \pi_0,\quad p_T = \pi_T
\tag{5.76}
$$

**In simple words:** Same HJB-FP structure as the standard dynamic SB, but the interaction $\mathcal{I}$ now appears as a source term on the right-hand side of the HJB equation. The Fokker-Planck equation is unchanged.

The **Hopf-Cole transform** $\psi_t = \log\varphi_t$, $p_t^\star = \varphi_t \hat{\varphi}_t$ linearizes this to:

$$
\left\{ \begin{array}{l}
\partial_t \varphi_t = -\langle \nabla\varphi_t, \mathbf{f} \rangle - \frac{\sigma_t^2}{2}\Delta\varphi_t + \mathcal{I}\varphi_t \\
\partial_t \hat{\varphi}_t = -\nabla \cdot (\hat{\varphi}_t \mathbf{f}) + \frac{\sigma_t^2}{2}\Delta\hat{\varphi}_t - \mathcal{I}\hat{\varphi}_t
\end{array} \right. \quad \text{s.t.} \quad \pi_0 = \varphi_0\hat{\varphi}_0,\quad \pi_T = \varphi_T\hat{\varphi}_T
\tag{5.78}
$$

**In simple words:** The Hopf-Cole trick still works. The only change from the standard SB linear PDEs is that the interaction $\mathcal{I}$ enters as a multiplicative perturbation: $+\mathcal{I}\varphi_t$ for the forward potential, $-\mathcal{I}\hat{\varphi}_t$ for the backward potential. This is elegant — $\mathcal{I}$ acts as a "modulating factor" on the Schrödinger potentials.

### 5.2.4. Generalized FBSDEs (Proposition 5.8)

**Section gist:** Section 5.2 extends the SB framework to mean-field settings where particles interact collectively through the population density $p_t$. The key insight is that this adds only an interaction term $\mathcal{I}(\mathbf{x}, p_t)$ to the HJB equation of the standard SB, while preserving the Hopf-Cole linearization, the FBSDE structure, and the overall optimality conditions. This modularity means the algorithmic machinery for standard SBs transfers almost directly to the generalized case.

---

Defining the log-potential processes $Y_t := \log\varphi_t(\mathbf{X}_t)$, $Z_t := \sigma_t \nabla\log\varphi_t(\mathbf{X}_t)$ and their backward counterparts $\hat{Y}_t, \hat{Z}_t$, the forward-time evolution is characterized by FBSDEs:

$$
\left\{ \begin{array}{l}
d\mathbf{X}_t = (\mathbf{f}(\mathbf{X}_t, p_t^\star) + \sigma_t Z_t)\, dt + \sigma_t\, d\mathbf{B}_t \\
dY_t = \left(\frac{1}{2}\|Z_t\|^2 + \mathcal{I}(\mathbf{X}_t, p_t^\star)\right) dt + Z_t^\top\, d\mathbf{B}_t \\
d\hat{Y}_t = \left(\frac{1}{2}\|\hat{Z}_t\|^2 + \nabla\cdot(\sigma_t\hat{Z}_t - \mathbf{f}(\mathbf{X}_t, p_t^\star)) - \hat{Z}_t^\top Z_t - \mathcal{I}(\mathbf{X}_t, p_t^\star)\right) dt + \hat{Z}_t^\top\, d\mathbf{B}_t
\end{array} \right.
\tag{5.81}
$$

**In simple words:** These are the same FBSDEs as in the standard dynamic SB (Section 4.3), with $\mathcal{I}$ appearing as an additive term in the $Y_t$ and $\hat{Y}_t$ equations. The forward process $\mathbf{X}_t$ is unchanged structurally — it still follows the reference drift plus the score-like correction $\sigma_t Z_t$. The interaction just modifies the cost processes $Y_t$ and $\hat{Y}_t$.

> **Note:** This is a surprisingly clean generalization. You'd expect that adding mean-field interactions would radically change the structure of the SB. But all the interaction does is add $\pm\mathcal{I}$ as a running cost in the $Y_t/\hat{Y}_t$ dynamics. This means all the computational machinery for solving the standard SB (e.g., IPFP, DSB) can be adapted for the generalized case with relatively minor modifications — you just need to handle the extra interaction term.

**Remark 5.9:** When $\mathcal{I} \equiv 0$ and $\mathbf{f}(\mathbf{x}, p_t, t) = \mathbf{f}(\mathbf{x}, t)$, the generalized SB reduces to the standard dynamic SB. So this is a genuine generalization to **McKean-Vlasov** settings where the drift itself can depend on the marginal distribution.

## 5.3. Multi-Marginal Schrödinger Bridge Problem

The standard dynamic SB bridges two distributions $\pi_0$ and $\pi_T$. A natural generalization is to match **multiple intermediate distributions** — snapshots of the evolving system at coarse time intervals. This is the **Multi-Marginal SB Problem**, which has direct applications to trajectory inference from discrete observations (e.g., single-cell RNA sequencing at multiple time points).

![[2603.18992v1_p134_1.jpeg|600]]
*Figure 11: The Multi-Marginal SB constructs an optimal process matching a sequence of prescribed marginals $\{\pi_{t_k}\}_{k=0}^K$ at intermediate times. Starting from reference $\mathbb{Q}$, the optimal path measure $\mathbb{P}^\star$ minimizes KL divergence while hitting all marginal constraints.*

### 5.3.1. Standard Multi-Marginal SB (Definition 5.10)

**Definition 5.10.** Given a reference $\mathbb{Q}$ and marginal constraints $\{\pi_{t_k}\}_{k=0}^K$ at times $0 = t_0 < \dots < t_K = T$, the multi-marginal SB finds the control $\mathbf{u}$ minimizing:

$$
\inf_{\mathbf{u}} \mathbb{E}_{\mathbf{X}_{0:T} \sim \mathbb{P}^u} \left[\int_0^T \frac{1}{2}\|\mathbf{u}(\mathbf{X}_t, t)\|^2 \, dt\right]
\tag{Multi-Marginal SB Problem}
$$

$$
\text{s.t.} \quad d\mathbf{X}_t = (\mathbf{f}(\mathbf{X}_t, t) + \sigma_t \mathbf{u}(\mathbf{X}_t, t))\, dt + \sigma_t\, d\mathbf{B}_t, \quad \mathbf{X}_{t_k} \sim \pi_{t_k},\ \forall k
\tag{5.85}
$$

**In simple words:** Same structure as the dynamic SB, but instead of two boundary conditions ($p_0 = \pi_0$, $p_T = \pi_T$), you now have $K+1$ marginal constraints pinning the distribution at multiple intermediate times. The process must match all of them simultaneously while minimizing the total control effort.

### 5.3.2. Momentum Multi-Marginal SB (Definition 5.11)

A richer variant lifts the problem to **phase space** $(\mathbf{x}, \mathbf{v}) \in \mathbb{R}^{2d}$, where $\mathbf{v}$ is velocity. This is useful when the intermediate marginals carry velocity information $\pi_{t_k}(\mathbf{x}, \mathbf{v}) \in \mathcal{P}(\mathbb{R}^{2d})$. The reference dynamics are second-order SDEs:

$$
\left\{ \begin{array}{l}
d\mathbf{x}_t = \mathbf{v}_t\, dt \\
d\mathbf{v}_t = \mathbf{a}_t\, dt + \sigma_t\, d\mathbf{B}_t
\end{array} \right.
\tag{5.88}
$$

**In simple words:** Instead of controlling the velocity directly, we control the **acceleration** $\mathbf{a}_t$. Particles move with inertia — position changes due to velocity, velocity changes due to acceleration plus noise. This models more realistic dynamics where particles don't teleport but follow smooth trajectories.

**Definition 5.11.** The optimal acceleration minimizes total squared acceleration subject to the phase-space Fokker-Planck constraints and intermediate marginals:

$$
\mathbf{a}_t^\star = \underset{\mathbf{a}_t}{\arg\min}\ \mathbb{E}_{p_t}\left[\int_0^T \frac{1}{2}\|\mathbf{a}_t\|^2 \, dt\right] \quad \text{s.t.} \quad (\mathbf{x}_{t_k}, \mathbf{v}_{t_k}) \sim \pi_{t_k},\ \forall k
\tag{5.89}
$$

**In simple words:** Minimize the total "effort" (squared acceleration) needed to steer the joint position-velocity distribution through prescribed snapshots. Like asking for the smoothest acceleration profile that hits all the waypoints.

### 5.3.3. Reformulation via Score Absorption

The diffusion term in the phase-space Fokker-Planck breaks the symmetry between forward and backward time. To handle this, we absorb the diffusion into the drift by defining:

$$
\hat{\mathbf{a}}_t := \mathbf{a}_t - \frac{\sigma_t^2}{2}\nabla_\mathbf{v} \log p_t
\tag{5.93 (implicit)}
$$

**In simple words:** The "effective acceleration" $\hat{\mathbf{a}}_t$ is the physical acceleration minus a score-function correction in velocity space. This removes the Laplacian term from the FP equation, turning a stochastic PDE into a deterministic continuity equation.

After this substitution, expanding the squared cost $\frac{1}{2}\|\mathbf{a}\|^2 = \frac{1}{2}\|\hat{\mathbf{a}} + \frac{\sigma_t^2}{2}\nabla_\mathbf{v}\log p_t\|^2$ and integrating over time and phase space yields three terms:

$$
\underbrace{\int_0^T \int \frac{1}{2}\|\hat{\mathbf{a}}_t\|^2 p_t\, d\mathbf{x}\, d\mathbf{v}\, dt}_{\text{transport cost}} + \underbrace{\int_0^T \int \frac{\sigma_t^2}{8}\|\nabla_\mathbf{v}\log p_t\|^2 p_t\, d\mathbf{x}\, d\mathbf{v}\, dt}_{\text{velocity Fisher information}} + \underbrace{\int_0^T \int \frac{1}{2}\langle \hat{\mathbf{a}}_t, \nabla_\mathbf{v}\log p_t\rangle p_t\, d\mathbf{x}\, d\mathbf{v}\, dt}_{\text{cross term}}
\tag{5.96}
$$

**In simple words:** The cost splits into three parts. (1) Transport cost: how much effort to steer the distribution. (2) Velocity Fisher information: a regularization term penalizing uncertainty in velocity — this is the price of diffusion. (3) Cross term: alignment between acceleration and velocity gradient of the density.

The cross term is handled elegantly via integration by parts and the phase-space continuity equation. Using the Fundamental Theorem of Calculus (equation 5.100), the cross term telescopes to boundary terms only:

$$
\int_0^T \int \frac{1}{2}\langle \hat{\mathbf{a}}_t, \nabla_\mathbf{v}\log p_t\rangle p_t\, d\mathbf{x}\, d\mathbf{v}\, dt = \int \frac{1}{2}(p_T \log p_T - p_0 \log p_0)\, d\mathbf{v}\, d\mathbf{x}
\tag{5.100}
$$

**In simple words:** The cross term evaluates to the difference in entropy between the terminal and initial distributions. Since $p_0 = \pi_0$ and $p_T = \pi_T$ are fixed by the marginal constraints, this is a constant — it doesn't affect the optimization. Drop it.

The final reformulation is:

$$
\mathbf{a}_t^\star = \arg\min_{\mathbf{a}_t} \int_0^T \int \left[\frac{1}{2}\|\mathbf{a}_t\|^2 p_t + \frac{\sigma_t^2}{8}\|\nabla_\mathbf{v}\log p_t\|^2 p_t\right] d\mathbf{x}\, d\mathbf{v}\, dt
\tag{5.102}
$$

**In simple words:** The momentum multi-marginal SB minimizes acceleration cost plus a Fisher information penalty in velocity space, subject to matching intermediate marginals. This is the phase-space analogue of the standard SB's velocity-cost-plus-score-penalty form — but acting on the velocity coordinate rather than position.

> **Note:** The "velocity Fisher information" term is the phase-space version of the entropy regularization we saw in the standard SB. It's the price you pay for diffusion: the noisier your reference dynamics ($\sigma_t$ large), the more the score function penalizes sharp velocity distributions. In the zero-noise limit, this term vanishes and you recover the deterministic problem.

### 5.3.4. Connection to Measure-Valued Splines

**Section gist:** Section 5.3 extends the SB to handle multiple intermediate marginal constraints. The standard version pins the distribution at $K+1$ time points; the momentum version lifts to phase space and controls acceleration rather than velocity. The reformulation (absorbing diffusion via score functions) shows the momentum multi-marginal SB is an entropy-regularized measure-valued spline — in the zero-noise limit, it recovers the classical problem of finding the smoothest evolution through prescribed distribution snapshots.

---

The variational **spline** minimizes squared acceleration along a curve:

$$
\min_{(\mathbf{x}_t)_{t \in [0,T]}} \int_0^T \|\ddot{\mathbf{x}}_t\|^2 \, dt \quad \text{s.t.} \quad \mathbf{x}_{t_k} = \bar{\mathbf{x}}_{t_k},\ \forall k
\tag{5.104}
$$

**In simple words:** Among all smooth curves through a set of waypoints, find the one that minimizes total bending energy. The solution is a cubic spline.

The **measure-valued spline** lifts this to probability distributions over phase space:

$$
\inf_{\mathbf{a}, p_t} \left\{\int_0^T \int_{\mathbb{R}^d} \int_{\mathbb{R}^d} \|\mathbf{a}(\mathbf{x}, \mathbf{v}, t)\|^2 p_t(\mathbf{x}, \mathbf{v})\, d\mathbf{x}\, d\mathbf{v}\, dt\right\}
\tag{Measure-Valued Spline Problem}
$$

subject to the phase-space continuity equation and marginal constraints $\int p_t(\mathbf{x}, \mathbf{v})\, d\mathbf{v} = \pi_{t_k}$.

**In simple words:** Instead of one particle following the smoothest path, find the smoothest evolution of an entire probability distribution through prescribed snapshots. The distribution at each time must match the given marginals, and particles must follow smooth position-velocity trajectories.

**Key insight:** The Momentum Multi-Marginal SB (5.102) is exactly the measure-valued spline problem but with $\sigma_t > 0$ — the Brownian diffusion introduces the velocity Fisher information as an entropy regularizer. In the zero-noise limit $\sigma_t \to 0$, the Fisher information term vanishes and the stochastic problem reduces exactly to the deterministic measure-valued spline.

> **Note:** This connection is genuinely illuminating. It explains what the multi-marginal SB is doing geometrically: it's finding the "smoothest" path through distribution space, where "smoothness" is measured in terms of acceleration in phase space, perturbed by diffusion noise. The classical spline is a special case. This gives a clean physical interpretation: the SB not only matches marginals but produces trajectories that look like natural physical motion — inertial, smooth, minimizing jerk.

## 5.4. Unbalanced Schrödinger Bridge Problem

All SB problems so far have been **balanced**: the total probability mass is conserved along the entire trajectory, i.e., $\int p_t(\mathbf{x})\, d\mathbf{x} = 1$ at all times. This is appropriate for many settings, but in biology — especially **single-cell dynamics** — cells divide, die, and change fate. The initial and terminal distributions can have genuinely different mass. The Unbalanced SB handles this by allowing mass to be created or destroyed.

![[2603.18992v1_p139_1.jpeg|600]]
*Figure 12: The Unbalanced SB allows mass to be created or removed along trajectories via a growth rate $g(\mathbf{x},t)$. The unbalanced FP equation augments the standard continuity equation with the mass-change term $gp_t$, while the objective adds a growth penalty $\Psi(g)$.*

### 5.4.1. Dynamic Unbalanced OT (Definition 5.12)

**Definition 5.12.** Let $\pi_0, \pi_T \in \mathcal{M}_+(\mathbb{R}^d)$ be non-negative measures (possibly with different total mass). The dynamic unbalanced OT problem introduces a growth rate $g(\mathbf{x},t): \mathbb{R}^d \times [0,T] \to \mathbb{R}$ and seeks:

$$
\inf_{p_t, \mathbf{v}, g} \int_0^T \int_{\mathbb{R}^d} \left\{\frac{1}{2}\|\mathbf{v}(\mathbf{x},t)\|^2 + \alpha\Psi(g(\mathbf{x},t))\right\} p_t(\mathbf{x})\, d\mathbf{x}\, dt
\tag{5.105}
$$

subject to the **unbalanced continuity equation**:

$$
\partial_t p_t(\mathbf{x}) = -\nabla \cdot (p_t(\mathbf{x})\mathbf{v}(\mathbf{x},t)) + g(\mathbf{x},t) p_t(\mathbf{x}), \quad p_0 = \pi_0,\quad p_T = \pi_T
\tag{5.106}
$$

**In simple words:** The standard continuity equation just redistributes mass. Here we add $g(\mathbf{x},t)p_t(\mathbf{x})$ — a local source/sink. Positive $g$ means mass is created at $\mathbf{x}$, negative $g$ means mass is destroyed. The penalty $\Psi(g)$ (typically quadratic: $\Psi(g) = |g|^2$) discourages large growth/decay rates, while $\alpha > 0$ controls the trade-off between transporting mass and creating/destroying it.

> **Note:** The biological motivation here is compelling. In single-cell RNA sequencing, you observe cells at a few time points, but cells are dying and dividing between observations. Balanced transport implicitly assumes all cells survive — which is wrong. The unbalanced SB allows the model to infer which cells are dividing and which are dying, jointly with the transport trajectories.

### 5.4.2. Unbalanced SB Problem (Definition 5.13)

Extending to SDE dynamics with drift $\mathbf{f}$, diffusion $\sigma_t$, and control $\mathbf{u}$:

**Definition 5.13 (Unbalanced SB Problem).** Find the optimal density $p_t^\star$, control $\mathbf{u}^\star$, and growth rate $g^\star$ solving:

$$
\inf_{p_t, \mathbf{u}, g} \int_0^T \int_{\mathbb{R}^d} \left[\frac{1}{2}\|\mathbf{u}(\mathbf{x},t)\|^2 + \alpha\Psi(g(\mathbf{x},t))\right] p_t(\mathbf{x})\, d\mathbf{x}\, dt
\tag{Unbalanced SB Problem}
$$

subject to $p_0 = \pi_0$, $p_T = \pi_T$, and the **unbalanced Fokker-Planck equation**:

$$
\partial_t p_t(\mathbf{x}) = -\nabla \cdot (p_t(\mathbf{x})(\mathbf{f}(\mathbf{x},t) + \sigma_t \mathbf{u}(\mathbf{x},t))) + \frac{\sigma_t^2}{2}\Delta p_t(\mathbf{x}) + g(\mathbf{x},t)p_t(\mathbf{x})
\tag{Unbalanced FP Equation}
$$

**In simple words:** Same as the standard dynamic SB, but the FP equation now has an extra $gp_t$ term allowing mass to appear or disappear locally. The optimization has three coupled unknowns — the density $p_t$, the control $\mathbf{u}$, and the growth rate $g$ — all linked through the unbalanced FP equation, making direct optimization difficult.

### 5.4.3. Entropy-Regularized Reformulation (Proposition 5.14)

**Section gist:** Section 5.4 extends the SB to settings with unequal mass — where particles can be created or destroyed. The unbalanced Fokker-Planck equation adds a local growth rate $g(\mathbf{x},t)$ to the standard continuity equation. The key result (Proposition 5.14) reparameterizes the problem to separate the transport velocity from the score function, yielding a tractable entropy-regularized objective where growth adds a clean extra term involving the local log-density. The biological application — inferring cell division and death from snapshot data — is a primary motivation.

---

The three-way coupling $(p_t, \mathbf{u}, g)$ in the unbalanced FP equation is computationally painful. The solution: absorb the score function into the velocity field (same trick as in the standard SB), giving a cleaner objective.

**Proposition 5.14.** The Unbalanced SB Problem is equivalent to:

$$
\inf_{(p_t, \mathbf{v}, g)} \int_0^T \int_{\mathbb{R}^d} \left[\frac{1}{2}\|\mathbf{v}\|^2 + \frac{\sigma_t^2}{8}\|\nabla\log p_t\|^2 - \frac{1}{2}\langle\nabla\log p_t, \mathbf{f}\rangle - \frac{1}{2}(1 + \log p_t)g + \alpha\Psi(g)\right] p_t\, d\mathbf{x}\, dt
\tag{Regularized Unbalanced OT}
$$

subject to $p_0 = \pi_0$, $p_T = \pi_T$, and the unbalanced continuity equation:

$$
\partial_t p_t = -\nabla \cdot (p_t(\mathbf{f} + \sigma_t \mathbf{v})) + g p_t
\tag{5.107}
$$

where $\mathbf{v} := \mathbf{u} - \frac{\sigma_t}{2}\nabla\log p_t$ is the reparameterized velocity.

**In simple words:** The change of variables $\mathbf{u} \to \mathbf{v}$ decouples the transport velocity from the score function. The resulting objective has four interpretable terms:
1. **Kinetic energy** $\frac{1}{2}\|\mathbf{v}\|^2$: cost of transporting mass.
2. **Fisher information** $\frac{\sigma_t^2}{8}\|\nabla\log p_t\|^2$: regularization from diffusion noise, penalizing sharp density gradients.
3. **Reference drift alignment** $-\frac{1}{2}\langle\nabla\log p_t, \mathbf{f}\rangle$: how the reference drift helps or hurts transport.
4. **Growth entropy coupling** $-\frac{1}{2}(1+\log p_t)g + \alpha\Psi(g)$: the cost of creating/destroying mass, modulated by the current entropy density $(1+\log p_t)$ at each point.

**Proof overview.** The key step is computing the cross term $\int_0^T \int \frac{\sigma_t}{2}\langle\nabla\log p_t, \mathbf{v}\rangle p_t\, d\mathbf{x}\, dt$ via integration by parts. In the standard SB, this collapses to boundary entropy terms using just the standard continuity equation. In the unbalanced case, the continuity equation has the extra $gp_t$ source term, which contributes an additional integral:

$$
\int_0^T \int \frac{1}{2}(1 + \log p_t)(g p_t)\, d\mathbf{x}\, dt
\tag{from 5.110}
$$

**In simple words:** When mass is created or destroyed at a point (growth $g \neq 0$), the information content of the distribution changes locally. The term $(1 + \log p_t)g$ captures this: it's the local entropy contribution weighted by the growth rate. Dense regions ($\log p_t$ large positive) gain relatively less entropy from mass creation; sparse regions gain more.

After dropping the fixed boundary entropy term $\frac{1}{2}(H(p_T) - H(p_0))$ (constant since marginals are fixed), we recover the Regularized Unbalanced OT form. $\square$

> **Note:** The reformulation decouples $\mathbf{v}$ from $\nabla\log p_t$ in the cross term, making this significantly more numerically stable than directly optimizing the coupled unbalanced FP system. This is the key insight that makes scalable algorithms (like Zhang et al., 2024) for unbalanced SB feasible in high dimensions.

> **Note:** Compare this to the standard SB reformulation from Section 2.9: the structure is identical except for the extra growth terms $-\frac{1}{2}(1+\log p_t)g + \alpha\Psi(g)$. The Fisher information and Fisher-reference cross terms are the same. This shows the unbalanced SB is a genuinely minimal extension — all you add is the growth mechanism.

## 5.5. Branched Schrödinger Bridge Problem

The multi-marginal SB (Section 5.3) addressed multiple time snapshots along a single evolution. This section addresses a different challenge: a **multi-modal terminal distribution** $\pi_T = \pi_{T,1} \oplus \dots \oplus \pi_{T,K}$. Standard SBs struggle here due to **mode collapse** — they tend to concentrate mass in one mode and ignore others. The **Branched SB** solves this by explicitly modeling the branching of trajectories into separate paths, each targeting a different terminal mode.

![[2603.18992v1_p142_1.jpeg|600]]
*Figure 13: The Branched SB transports a source $\pi_0$ to a multi-modal target $\pi_T$ via a primary branch that progressively splits mass into $K$ secondary branches, each controlled to reach a different terminal mode $\pi_{T,k}$.*

### 5.5.1. Motivation: Mode Collapse in Standard SBs

When the terminal $\pi_T$ has $K$ well-separated modes, standard SB simulation fails in two ways:
1. Particles from $\pi_0$ concentrate on the nearest or easiest mode, ignoring others.
2. Even with many particles, the optimal bridge finds a trajectory that is "averaged" across modes — unphysical for branching dynamics.

The Branched SB formalization: interpret branching as **mass flowing from a primary trajectory into diverging paths**. This is formally a sum of Unbalanced SBs — mass is depleted from the primary branch ($g_0 < 0$) and fed into secondary branches ($g_k > 0$, each targeting a different mode).

### 5.5.2. Branched SB Definition (Definition 5.15)

**Definition 5.15.** Given initial $\pi_0$, terminal $\pi_T = \pi_{T,1} \oplus \dots \oplus \pi_{T,K}$, and state cost $c(\mathbf{x},t)$, with controls $\{\mathbf{u}_k\}_{k=0}^K$, growth rates $\{g_k\}_{k=0}^K$, and branch weights $\{w_{t,k}\}_{k=0}^K$, the Branched SB problem is:

$$
\inf_{\{\mathbf{u}_k, g_k\}_{k=0}^K} \int_0^T \left\{\mathbb{E}_{p_{t,0}}\left[\frac{1}{2}\|\mathbf{u}_0\|^2 + c(\mathbf{X}_{t,0},t)\right]w_{t,0} + \sum_{k=1}^K \mathbb{E}_{p_{t,k}}\left[\frac{1}{2}\|\mathbf{u}_k\|^2 + c(\mathbf{X}_{t,k},t)\right]w_{t,k}\right\} dt
\tag{Branched SB Problem}
$$

with constraints:
- Dynamics: $d\mathbf{X}_{t,k} = (\mathbf{f}(\mathbf{X}_{t,k},t) + \sigma_t \mathbf{u}_k(\mathbf{X}_{t,k},t))\, dt + \sigma_t\, d\mathbf{B}_t$
- Boundary: $\mathbf{X}_0 \sim \pi_0$, $\mathbf{X}_{T,k} \sim \pi_{T,k}$
- Initial weights: $w_{0,k} = \delta_{k=0}$ (all mass starts in primary branch)
- Final weights: $w_{T,k} = w_{T,k}^\star$ (each branch ends with its target mass fraction)
- **Branch weights**: $w_{t,0} = 1 + \int_0^t g_0(\mathbf{X}_{s,0},s)\, ds$ and $w_{t,k} = \int_0^t g_k(\mathbf{X}_{s,k},s)\, ds$

**In simple words:** Start with all mass on the primary branch ($w_{0,0} = 1$, $w_{0,k} = 0$ for $k \geq 1$). As time progresses, the primary branch loses mass (negative growth $g_0 < 0$) while secondary branches gain mass (positive growth $g_k > 0$). Each branch follows its own SDE with its own control $\mathbf{u}_k$, targeting the appropriate mode $\pi_{T,k}$. The objective is the mass-weighted sum of kinetic energies and state costs across all branches — so branches that carry more mass pay proportionally more.

When mass is conserved globally: $\sum_{k=0}^K w_{t,k} = 1$ for all $t$, which forces $g_0(\mathbf{X}_{t,0},t) + \sum_{k=1}^K g_k(\mathbf{X}_{t,k},t) = 0$. Mass leaving the primary branch exactly enters the secondary branches.

> **Note:** This is the correct way to model cell differentiation. A stem cell population branches: some cells remain undifferentiated (primary branch), while others commit to specific lineages (secondary branches). The branching time and the mass transferred to each branch are optimized jointly with the trajectories. The branched SB recovers both.

### 5.5.3. Tractable Reformulation: Branched CondSOC (Proposition 5.16)

**Section gist:** Section 5.5 introduces the Branched SB for transporting one source distribution to a multi-modal target. Instead of one trajectory, the process has a primary branch that progressively transfers mass to $K$ secondary branches, each targeting a different terminal mode. This prevents mode collapse because every mode is explicitly modeled with its own control. Proposition 5.16 shows the global system satisfies the standard FP equation with a mass-weighted average drift — and the entire problem decomposes into $K+1$ independent unbalanced endpoint-conditioned SOC problems, making it computationally tractable.

---

The branched problem is hard to solve directly because of the global coupling across branches. The key reduction: condition each branch on its endpoints and solve independent Unbalanced CondSOC problems.

**Proposition 5.16.** Define the endpoint-conditioned density of each branch as:

$$
p_{t,k}(\mathbf{X}_{t,k}) := \mathbb{E}_{\pi_{0,T,k}}[p_{t,k}(\mathbf{X}_{t,k} | \mathbf{x}_0, \mathbf{x}_{T,k})]
$$

where $\pi_{0,T,k}$ is the coupling between $\pi_0$ and the $k$-th mode $\pi_{T,k}$. The optimal $\{\mathbf{u}_k^\star, g_k^\star\}_{k=0}^K$ solving the Branched SB problem is obtained by minimizing the sum of **Unbalanced Conditional SOC problems**:

$$
\inf_{\{\mathbf{u}_k, g_k\}_{k=0}^K}\ \mathbb{E}_{(\mathbf{x}_0, \mathbf{x}_{T,0}) \sim \pi_{0,T,0}} \int_0^T \mathbb{E}_{p_{t|0,T,0}}\left[\frac{1}{2}\|\mathbf{u}_0\|^2 + c\right] w_{t,0}\, dt
+ \sum_{k=1}^K \mathbb{E}_{(\mathbf{x}_0, \mathbf{x}_{T,k}) \sim \pi_{0,T,k}} \int_0^T \mathbb{E}_{p_{t|0,T,k}}\left[\frac{1}{2}\|\mathbf{u}_k\|^2 + c\right] w_{t,k}\, dt
\tag{5.115}
$$

with hard boundary conditions: $\mathbf{X}_0 = \mathbf{x}_0$, $\mathbf{X}_{T,k} = \mathbf{x}_{T,k}$.

**In simple words:** Instead of solving one global optimization across all branches simultaneously, we can solve $K+1$ separate unbalanced CondSOC problems (one per branch), conditioned on pairs of fixed endpoints. Each branch solves its own endpoint-conditioned unbalanced SB, independently. This is tractable given samples from the empirical marginals.

**Proof overview (key steps):**

1. **Decompose the global density:** Define $p_t(\mathbf{X}_t) := \sum_{k=0}^K w_{t,k} p_{t,k}(\mathbf{X}_t)$. This is the probability-mass-weighted mixture of all branch densities.

2. **Verify the divergence term:** By linearity of the divergence operator:
$$
\sum_{k=0}^K \left(-w_{t,k} \nabla \cdot ((\mathbf{f} + \sigma_t \mathbf{u}_k) p_{t,k})\right) = -\nabla \cdot \left((\mathbf{f} + \sigma_t \mathbf{u}) p_t\right)
\tag{5.120}
$$
where the **effective control** is the mass-weighted average: $\mathbf{u} := \frac{1}{p_t}\sum_{k=0}^K w_{t,k} \mathbf{u}_k p_{t,k}$.

**In simple words:** At any point in space, the total drift seen by the global density is just the weighted average of branch-specific drifts, weighted by how much probability mass each branch has at that point. This is physically natural: a particle at position $\mathbf{x}$ is being pulled by branch $k$ in proportion to $w_{t,k} p_{t,k}(\mathbf{x})$.

3. **Verify the Laplacian term:** By linearity of the Laplacian:
$$
\sum_{k=0}^K w_{t,k} \frac{\sigma_t^2}{2}\Delta p_{t,k} = \frac{\sigma_t^2}{2}\Delta p_t
\tag{5.121}
$$

4. **Growth term:** The growth contribution $\sum_{k=0}^K g_k p_{t,k}$ satisfies mass conservation when $g_0 + \sum_{k=1}^K g_k = 0$.

**All three terms satisfy the global FP equation (5.118).** $\square$

> **Note:** The proof is elegant. The most important equation is (5.120) — it shows that the branched system doesn't need any special global dynamics. The total control drift is simply the density-weighted average of branch controls. No discontinuities, no special branching mechanisms. The physics of mixing is already encoded in the Fokker-Planck equation. This is why branching is well-posed: it's just a structured mixture of unbalanced SBs.

> **Note:** The CondSOC formulation (Proposition 5.16) is crucial for algorithms. You fix pairs of source and target points $(\mathbf{x}_0, \mathbf{x}_{T,k})$ sampled from some coupling $\pi_{0,T,k}$, then solve independent endpoint-conditioned optimal control problems for each branch. This is exactly the same structure as the standard SB CondSOC (Section 4.5), just with an unbalanced extension. This suggests that existing CondSOC solvers can be directly adapted for branched SB with relatively minor modifications.

## 5.6. Fractional Schrödinger Bridge Problem

All SB problems so far have used **standard Brownian motion** as the reference process — a Markov process with independent increments. Real-world systems often exhibit **long-range temporal dependencies**: the current state depends on the distant past, not just the immediate previous step. The Fractional SB generalizes the reference process to **fractional Brownian motion (fBM)**, enabling modeling of memory-dependent dynamics.

### 5.6.1. Fractional Brownian Motion (Definition 5.17)

**Definition 5.17 (Fractional BM, Lévy 1963).** Given standard $d$-dimensional BM $(\mathbf{B}_t)_{t \geq 0}$, fractional BM (fBM) with Hurst index $H \in (0,1)$ is:

$$
\mathbf{B}_t^H := \frac{1}{\Gamma(H + \tfrac{1}{2})} \int_0^t (t-s)^{H - \frac{1}{2}} d\mathbf{B}_s, \quad t \geq 0
\tag{5.122}
$$

**In simple words:** fBM is BM with a memory kernel $(t-s)^{H-1/2}$. Instead of taking an independent noise step, each increment of fBM is a weighted average of all past BM increments — recent history counts more (weight close to 1 for $s \approx t$) and distant history counts less.

The Hurst index $H$ controls the nature of the memory:
- **$H > 1/2$**: positive correlations between increments → **smoother** trajectories (trends persist)
- **$H < 1/2$**: negative correlations → **rougher** trajectories (increments tend to reverse themselves)
- **$H = 1/2$**: kernel reduces to 1, recovering standard BM (independent increments)

> **Note:** The physical interpretation is powerful. $H > 1/2$ models systems like turbulent diffusion where a particle moving right tends to keep moving right — momentum. $H < 1/2$ models anti-persistent systems like financial volatility where a large move tends to be followed by a correction. Standard BM can't distinguish these at all. This makes fBM important for biology (anomalous diffusion in crowded cells), physics (turbulence), and finance.

**The key challenge:** fBM is **not Markov**. Knowing the current state $\mathbf{B}_t^H$ is not enough to predict $\mathbf{B}_{t+dt}^H$ — you also need the full history $\{\mathbf{B}_s^H\}_{s < t}$. This breaks all the SB machinery, which fundamentally relies on Markovian reference dynamics.

### 5.6.2. Markov Approximation of fBM (Definition 5.18)

**Definition 5.18 (Markov Approximation of fBM, Daems et al. 2023, Harms et al. 2019).** The fBM is approximated by a weighted sum of $K$ **Ornstein-Uhlenbeck (OU) processes**:

$$
\hat{\mathbf{B}}_t^H := \sum_{k=1}^K \omega_k \mathbf{Y}_t^k, \quad \omega_1, \ldots, \omega_K \in \mathbb{R}
\tag{5.123}
$$

where each OU process satisfies:

$$
\mathbf{Y}_t^k := \int_0^t e^{-\gamma_k(t-s)} d\mathbf{B}_s, \quad d\mathbf{Y}_t^k = -\gamma_k \mathbf{Y}_t^k\, dt + d\mathbf{B}_t
\tag{5.124}
$$

**In simple words:** Each OU process $\mathbf{Y}_t^k$ is like a "damped memory" at a specific timescale determined by $\gamma_k$ — the mean-reversion rate. A large $\gamma_k$ means the process forgets quickly (short memory), a small $\gamma_k$ means it forgets slowly (long memory). The fBM is approximated by combining $K$ such OU processes at different timescales, each individually Markov.

The mean-reversion coefficients are set as $\gamma_k := r^{k-n}$ for $r > 1$ and $n = \frac{K+1}{2}$, creating a **log-uniform grid** of timescales — some OU processes capture fast dynamics, others capture slow long-range correlations. The optimal weights $\{\omega_k\}$ are found by minimizing the expected squared approximation error:

$$
(\omega_1, \ldots, \omega_K) = \arg\min_{\omega_1, \ldots, \omega_K} \int_0^T \mathbb{E}\left[\left(\mathbf{B}_t^H - \hat{\mathbf{B}}_t^H\right)^2\right] dt
\tag{5.125}
$$

**In simple words:** Find the weights that make the sum of OU processes match the actual fBM as closely as possible in the $L^2$ sense over $[0,T]$.

**The Markov lift:** The individual process $\hat{\mathbf{X}}_t = \sqrt{\varepsilon}\hat{\mathbf{B}}_t^H$ is not Markov alone. But the **augmented state**:

$$
\mathbf{Z}_t := (\hat{\mathbf{X}}_t, \mathbf{Y}_t^1, \ldots, \mathbf{Y}_t^K) \in \mathbb{R}^{d(K+1)}
$$

IS Markov, and follows the linear SDE:

$$
\mathbb{Q}: \quad d\mathbf{Z}_t = \mathbf{F}\mathbf{Z}_t\, dt + \sigma_t\, d\mathbf{B}_t
\tag{5.126}
$$

where $\mathbf{F} \in \mathbb{R}^{d(K+1) \times d(K+1)}$ is a block matrix encoding the linear coupling between $\hat{\mathbf{X}}_t$ and the OU processes. This linear Markov reference process is exactly the form needed to apply the SB framework.

> **Note:** This is a beautiful trick. Non-Markovian dynamics are transformed into Markovian ones by augmenting the state space. Instead of working in $\mathbb{R}^d$, you work in $\mathbb{R}^{d(K+1)}$. The memory of fBM is "encoded" in the OU processes, which carry the necessary historical information forward in the augmented state. More OU processes (larger $K$) give better approximation of fBM but increase the computational cost quadratically.

### 5.6.3. Markov Approximation of Fractional Brownian Bridge

Using $\mathbb{Q}$ (the Markov-augmented reference) and conditioning on endpoints $\mathbf{X}_0 = \mathbf{x}_0$, $\mathbf{X}_T = \mathbf{x}_T$, we apply **Doob's h-transform** (Section 4.4) to derive the fractional Brownian bridge.

The tilting function is $h(\mathbf{z}, t) := \mathbb{S}_{T|t}(\mathbf{x}_T | \mathbf{Z}_{t|0,T} = \mathbf{z})$ — the probability of reaching $\mathbf{x}_T$ from the current augmented state $\mathbf{z}$.

**Verification of the Martingale Property** (equation 5.132): By expanding $\mathbb{S}_{t+\Delta t|t}(\tilde{\mathbf{z}}|\mathbf{z})$ via Bayes rule and the Markov property, one shows:

$$
h(\mathbf{z}, t) = \int_{\mathbb{R}^d} \mathbb{S}_{t+\Delta t|t}(\mathbf{Z}_{t+\Delta t} = \tilde{\mathbf{z}} | \mathbf{Z}_t = \mathbf{z})\, h(\tilde{\mathbf{z}}, t+\Delta t)\, d\tilde{\mathbf{z}} = h(\mathbf{z}, t) \cdot \underbrace{\int \mathbb{S}_{t+\Delta t|t,T}(\tilde{\mathbf{z}}|\mathbf{z}, \mathbf{x}_T)\, d\tilde{\mathbf{z}}}_{=1}
\tag{5.132}
$$

**In simple words:** The probability of hitting $\mathbf{x}_T$ from now is a martingale — it's consistent over time. This confirms $h$ is a valid tilting function for Doob's transform.

The **Fractional Brownian Bridge SDE** is then:

$$
d\mathbf{Z}_{t|0,T} = \left(\mathbf{F}\mathbf{Z}_{t|0,T} + \sigma_t^2 \nabla_\mathbf{z} \log \mathbb{S}_{T|t}(\mathbf{x}_T | \mathbf{Z}_{t|0,T} = \mathbf{z})\right) dt + \sigma_t\, d\mathbf{B}_t
\tag{5.128/5.133}
$$

**In simple words:** The bridge dynamics are the Markov reference dynamics $\mathbf{F}\mathbf{Z}$ plus a score correction $\sigma_t^2 \nabla_\mathbf{z} \log \mathbb{S}_{T|t}$ that steers the augmented state toward $\mathbf{x}_T$. This is exactly the standard Doob h-transform structure — the key insight is that we apply it in the augmented space $\mathbb{R}^{d(K+1)}$ rather than $\mathbb{R}^d$.

### 5.6.4. Closed-Form Gaussian Bridge (Lemma 5.20)

**Section gist:** Section 5.6 extends the SB to non-Markovian reference processes. Fractional Brownian motion with Hurst index $H \neq 1/2$ captures long-range temporal dependencies — smoother for $H > 1/2$, rougher for $H < 1/2$. Since fBM is non-Markov, the SB framework cannot be directly applied. The solution is a Markov approximation: replace fBM by a weighted sum of $K$ OU processes at different memory timescales. The augmented state $\mathbf{Z}_t = (\hat{\mathbf{X}}_t, \mathbf{Y}_t^1, \dots, \mathbf{Y}_t^K)$ is Markov. Doob's h-transform then gives the fractional bridge SDE in the augmented space. Since all OU processes are linear-Gaussian, the h-function and its gradient are available in closed form — making the fractional SB fully tractable.

---

Since all OU processes are linear-Gaussian, the conditional density is Gaussian — which gives a closed-form expression for the bridge drift.

**Lemma 5.20.** The conditional density is Gaussian: $\hat{\mathbf{X}}_T | (\mathbf{Z}_t = \mathbf{z}) \sim \mathcal{N}(\mathbf{\mu}_{T|t}(\mathbf{z}), \sigma_{T|t}^2)$ where:

$$
\mathbf{\mu}_{T|t}(\mathbf{z}) = \mathbf{x} + \sum_{k=1}^K \omega_k \mathbf{y}_k \zeta_k(t, T), \quad \sigma_{T|t}^2 = \varepsilon \sum_{k,\ell=1}^K \frac{\omega_k \omega_\ell}{\gamma_k + \gamma_\ell}\left(1 - e^{-(\gamma_k + \gamma_\ell)(T-t)}\right)
\tag{5.136}
$$

**In simple words:** The predicted terminal state $\hat{\mathbf{X}}_T$, given the current augmented state $\mathbf{z} = (\mathbf{x}, \mathbf{y}_1, \dots, \mathbf{y}_K)$, is Gaussian. The mean is the current position $\mathbf{x}$ plus weighted contributions from each OU process scaled by "how far they propagate" to time $T$ (the $\zeta_k(t,T)$ factors). The variance depends on the combined decay rates $\gamma_k + \gamma_\ell$ across all pairs of OU processes.

The **bridge drift** in closed form is (for each dimension $i$):

$$
\nabla_\mathbf{z} \log \mathbb{S}_{T|t}^i(\mathbf{x}_T | \mathbf{z}) = [1, \omega_1\zeta_1(t,T), \dots, \omega_K\zeta_K(t,T)]^\top \cdot \frac{\mathbf{x}_T^i - \mathbf{\mu}_{T|t}^i(\mathbf{z})}{\sigma_{T|t}^2}
\tag{5.135}
$$

**In simple words:** This is the gradient of the log-density of a Gaussian. The numerator $(\mathbf{x}_T^i - \mathbf{\mu}_{T|t}^i(\mathbf{z}))$ is the prediction error — how far off the current trajectory is from heading to $\mathbf{x}_T^i$. The denominator $\sigma_{T|t}^2$ normalizes by remaining uncertainty. The vector $[1, \omega_1\zeta_1, \dots, \omega_K\zeta_K]^\top$ projects this scalar correction onto the full augmented state space — telling each OU process component how much to adjust.

**Proof sketch (key derivation):** The main computation is propagating the OU process over $[t, t+\Delta t]$:

$$
\mathbf{Y}_r^k = e^{-\gamma_k(r-t)} \mathbf{Y}_t^k + \int_t^r e^{-\gamma_k(r-s)}\, d\mathbf{B}_s
\tag{5.141}
$$

This decomposes the future OU state into a deterministic decayed memory of the current state plus a new stochastic innovation. Integrating over $[t, T]$ via the Stochastic Fubini Theorem gives the explicit expression for $\hat{\mathbf{X}}_T$ in terms of $\mathbf{Z}_t$ (equation 5.142-5.143), from which the conditional mean and variance follow directly. Itô's isometry computes $\mathrm{Cov}(I_k, I_\ell)$ for the stochastic integrals as equation (5.146). The log-gradient follows from the Gaussian score formula $\nabla_\mathbf{z} \log p(\mathbf{x}_T|\mathbf{z}) = -(\mathbf{x}_T - \mathbf{\mu})^\top(\mathbf{\Sigma}^{-1})\nabla_\mathbf{z}\mathbf{\mu}$.

> **Note:** The entire point of this section is that the non-Markovian fBM bridge becomes tractable through state augmentation. The bridge drift (5.150) has a clean, closed-form expression — it's just a Gaussian score function evaluated in the augmented space. This is remarkable: despite all the complexity of fractional Brownian motion, the resulting bridge is computationally no harder than a linear Gaussian bridge (cf. Section 5.1 for the Gaussian SB). The augmented state dimension grows as $d(K+1)$, which is the only price you pay.

> **Note:** This is Nobis et al. (2025)'s contribution referenced in the text. It's a clever trick: the key insight is that the Markov augmentation ($\mathbf{Z}_t$) together with the Gaussian structure of OU processes gives you a closed-form h-function. This is not obvious — it relies on the OU-based MA-fBM being a *linear* SDE, which keeps everything Gaussian throughout. A nonlinear reference process would break this.

The **complete Fractional SB SDE** (substituting (5.149) into (5.133)) is:

$$
d\mathbf{Z}_{t|0,T} = (\mathbf{F}\mathbf{Z}_{t|0,T} + \sigma_t^2 \mathbf{u}(\mathbf{Z}_{t|0,T}, t))\, dt + \sigma_t\, d\mathbf{B}_t
\tag{5.150}
$$

where each dimension $i$ of the drift correction is:

$$
u_i(\mathbf{Z}_{t|0,T}, t) = [1, \omega_1\zeta_1(t,T), \dots, \omega_K\zeta_K(t,T)]^\top \frac{\mathbf{x}_T^i - \mathbf{\mu}_{T|t}^i(\mathbf{z})}{\sigma_{T|t}^2}
$$

**In simple words:** The full fractional SB is a Markov SDE on the augmented state space $\mathbb{R}^{d(K+1)}$. Simulate this SDE forward: $\mathbf{X}$-component gives the physical trajectory, the $\mathbf{Y}$-components track the memory. The bridge drift ensures the physical position $\hat{\mathbf{X}}_T$ hits the target $\mathbf{x}_T$ exactly. By projecting back to the $\mathbf{x}$ component alone, you get the fractional SB trajectory with memory effects fully encoded.

## 5.7. Closing Remarks

Chapter 5 surveyed six major variations of the SB problem, each extending the core dynamic SB framework in a different direction:

| Variation | Key Extension | Key Result |
|-----------|---------------|------------|
| **Gaussian SB** (5.1) | Gaussian endpoint marginals | Closed-form SDE with affine drift on Bures-Wasserstein manifold |
| **Generalized SB** (5.2) | Mean-field interactions $\mathcal{I}(\mathbf{x}, p_t)$ | Same HJB-FP structure + interaction term; same FBSDE machinery |
| **Multi-Marginal SB** (5.3) | Multiple intermediate marginals | Entropy-regularized measure-valued spline in phase space |
| **Unbalanced SB** (5.4) | Mass creation/destruction | Adds growth rate $g(\mathbf{x},t)$ and penalty $\Psi(g)$; entropy-regularized reformulation |
| **Branched SB** (5.5) | Multi-modal terminal distribution | Decomposes into $K+1$ unbalanced CondSOC problems; mass-weighted average drift |
| **Fractional SB** (5.6) | Non-Markovian fBM reference | Markov lift via OU processes; closed-form Gaussian bridge in augmented space |

> **Note:** The remarkable thing about all six variations is that the core SB structure — KL minimization, Hopf-Cole linearization, HJB-FP duality — survives each extension. None of these modifications require fundamentally new theory. They each add one new ingredient (interaction, mass variation, memory) on top of the existing framework, and that ingredient slots in cleanly. This suggests the SB framework is unusually robust as a theoretical foundation.

The chapter closes by noting that these extensions set up the next step: using the SB framework as the foundation for modern generative modeling algorithms. Chapter 6 will develop the connection between SB theory and score-based generative models, diffusion models, and flow matching — showing how all these can be unified under the SB umbrella.

---

