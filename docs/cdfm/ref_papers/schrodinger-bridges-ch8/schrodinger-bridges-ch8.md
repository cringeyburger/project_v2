---
title: 'Foundations of Schrödinger Bridges for Generative Modeling — Chapter 8: Applications of Generative Modeling with Schrödinger Bridges'
slug: schrodinger-bridges-ch8
type: paper
year: 2026
venue: arXiv
tags:
- schrödinger-bridges
- generative-modeling
- data-translation
- single-cell-biology
- boltzmann-sampling
- applications
depth: 0.5
source_file: raw/schrodinger-bridges-ocr/schrodinger-bridges-sec8.md
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
# Chapter 8: Applications of Generative Modeling with Schrödinger Bridges

## Overview

This final chapter shifts from theory to practice. Chapters 1–7 built the mathematical scaffold — static and dynamic SBs, SOC, IMF, simulation-free objectives, adjoint matching, discrete extensions. Chapter 8 asks: where does all of this actually matter?

Three application domains are covered, each matching a distinct structural advantage of the SB framework:

1. **Data translation** — unpaired domain-to-domain mapping (e.g., image-to-image) where SB provides the theoretically correct stochastic transport between distributions.
2. **Single-cell state dynamics** — inferring cellular trajectories from snapshot data, where SB's marginal-matching guarantee ensures the inferred path measure is consistent with measured cell populations at each time point.
3. **Boltzmann distribution sampling** — drawing samples from unnormalized energy-based distributions (molecules, proteins), where SB provides a principled way to transport from a simple prior to the target Boltzmann measure without knowing the normalizing constant.

> **Note:** This is a survey chapter, not a methods chapter. It describes what has been done with SBs in these domains, not new theory. The depth rating will be low (0.5 — systematic survey of applications, no new mechanistic insight). But the value is in understanding *where* to point the tools from the previous 7 chapters.

---

## 8.1. Data Translation

*Prerequisite: Section 6.1.*

### The Problem

**Data translation** means learning a mapping from a source distribution $\pi_0$ to a target distribution $\pi_T$ using paired or unpaired samples — without a known functional form for the mapping. Classic examples: deblurring (corrupted images → clean), inpainting (masked images → completed), image editing (sketches → photos). The key challenge is that the mapping is stochastic (many clean images are consistent with a given corrupted one) and both distributions are only accessible through samples.

![[2603.18992v1_p209_1.jpeg|600]]
*Figure 22: Image-to-image translation with Schrödinger Bridges. Instead of denoising from pure Gaussian noise (standard diffusion), the SB starts directly from the corrupted image distribution $\pi_0$ and progressively transports it to the clean image distribution $\pi_T$. The SB trajectories are interpretable restoration paths — each frame of the trajectory is a plausible partial restoration.*

### Why SBs Fit This Perfectly

Standard conditional diffusion models start from Gaussian noise and use the corrupted image only as conditioning input. This is wasteful: when the corrupted image is already close to the target (e.g., mild blur, small mask), the model spends most of its compute denoising from pure noise — most of which is irrelevant structure.

SBs fix this directly. By setting $\pi_0$ to the corrupted image distribution and $\pi_T$ to the clean image distribution, the SB learns the minimal stochastic transport between them. The generative trajectory starts at the corrupted image and progressively restores it — no wasted noise-to-signal steps.

> **Note:** This is one of the cleanest motivation stories for SBs over standard diffusion. The Gaussian denoising model is optimal when you have no structural information about the target. The moment you have *some* information — even a badly corrupted image — the SB is theoretically preferred. The surprising thing is that in practice this also shows up empirically: SB-based image restoration is more efficient and produces sharper results than denoising-from-noise counterparts. I2SB (Liu et al. 2023b) is the canonical paper here.

### The Data Translation SB Formulation

Given paired samples $(\mathbf{x}_0, \mathbf{x}_T) \sim \pi_0(\mathbf{x}_0) \pi_T(\mathbf{x}_T | \mathbf{x}_0)$, the SB bridge at intermediate times is Gaussian:

$$\mathbf{X}_t \sim p_t(\mathbf{X}_t | \mathbf{x}_0, \mathbf{x}_T) = \mathcal{N}(\mathbf{X}_t;\; \boldsymbol{\mu}_t(\mathbf{x}_0, \mathbf{x}_T),\; \boldsymbol{\Sigma}_t) \tag{8.2}$$

**In simple words:** Given a fixed corrupted image $\mathbf{x}_0$ and clean image $\mathbf{x}_T$, the SB specifies a Gaussian distribution at each intermediate time $t$ — a probability cloud that starts concentrated at $\mathbf{x}_0$, spreads out a bit in the middle, then converges toward $\mathbf{x}_T$.

With $\sigma_t^2 := \int_0^t \beta_s\, ds$ (forward accumulated variance) and $\bar{\sigma}_t^2 := \int_t^T \beta_s\, ds$ (reverse accumulated variance), the mean and covariance are:

$$\boldsymbol{\mu}_t = \frac{\bar{\sigma}_t^2}{\bar{\sigma}_t^2 + \sigma_t^2}\,\mathbf{x}_0 + \frac{\sigma_t^2}{\bar{\sigma}_t^2 + \sigma_t^2}\,\mathbf{x}_T, \qquad \boldsymbol{\Sigma}_t = \frac{\sigma_t^2 \bar{\sigma}_t^2}{\bar{\sigma}_t^2 + \sigma_t^2}\,\mathbf{I}_d \tag{8.3}$$

**In simple words:** The conditional mean $\boldsymbol{\mu}_t$ is a weighted blend of the start $\mathbf{x}_0$ and end $\mathbf{x}_T$: at $t=0$ it equals $\mathbf{x}_0$ (all weight on start), at $t=T$ it equals $\mathbf{x}_T$ (all weight on end), and in between it blends the two. The variance $\boldsymbol{\Sigma}_t$ is zero at both endpoints and peaks somewhere in the middle — the trajectory has genuine stochasticity but is pinned to both endpoints.

### Low-Noise Limit: Recovering Optimal Transport

When $\beta_t \equiv \beta$ is small and constant, the SB reduces to the deterministic **dynamic optimal transport** map between the pair:

$$\mathbf{v}_t(\mathbf{X}_t) = \frac{\mathbf{X}_t - \mathbf{x}_0}{t}, \qquad \boldsymbol{\mu}_t = \left(1 - \frac{t}{T}\right)\mathbf{x}_0 + \frac{t}{T}\,\mathbf{x}_T \tag{8.4}$$

**In simple words:** In the zero-noise limit, the SB trajectory is just a straight line from $\mathbf{x}_0$ to $\mathbf{x}_T$ in image space — linear interpolation. The velocity is constant and points directly from start to end. This is the classic interpolant / flow matching regime.

### Training Objective

**Section gist:** Section 8.1 shows that image-to-image translation is a natural fit for SBs: set the source distribution to corrupted images, target to clean images, and learn the SB between them. Unlike conditional diffusion models that start from pure noise, the SB starts from the corrupted image itself — leading to shorter, more interpretable generation trajectories. The training objective reduces to regression on Gaussian bridge conditionals, making it as cheap as standard flow matching.

---

To learn the bridge velocity $\mathbf{v}_\theta$:

$$\mathcal{L}(\theta) = \mathbb{E}_{(\mathbf{x}_0, \mathbf{x}_T)} \int_0^T \left\| \mathbf{v}_\theta(\mathbf{X}_t, t) - \frac{\mathbf{X}_t - \mathbf{x}_0}{\sigma_t} \right\|^2 dt \tag{8.5}$$

**In simple words:** Sample a corrupted/clean pair $(\mathbf{x}_0, \mathbf{x}_T)$, sample an intermediate time $t$ and a bridge point $\mathbf{X}_t$, then regress the network's velocity to the conditional score of the SB potential. This is structurally identical to the simulation-free [SF]²M training objective from Chapter 6 — the SB bridge just uses paired endpoints instead of an OT coupling. No simulation of the full SDE is needed.

> **Note:** The training target $\frac{\mathbf{X}_t - \mathbf{x}_0}{\sigma_t}$ is the conditional score function $\nabla \log p_t(\mathbf{X}_t | \mathbf{x}_0)$ — which is analytically available since the bridge is Gaussian. This is why data translation SBs are computationally efficient: no neural ODE simulation, no adjoint computation. Just bridge sampling + regression. The only prerequisite is paired data $(\mathbf{x}_0, \mathbf{x}_T)$ — which image restoration tasks naturally provide.

## 8.2. Modeling Single-Cell State Dynamics

*Prerequisites: Sections 5.2 (Generalized SB), 5.3 (Multi-Marginal SB), 5.4 (Unbalanced SB), 5.5 (Branched SB).*

### The Biology Problem

Modern single-cell RNA sequencing (scRNA-seq) can measure gene expression across thousands of genes in thousands of individual cells simultaneously. The catch: the measurement destroys the cell. This means we can only ever see **snapshots** — a cross-section of the cell population at each time point, not the continuous trajectory of any individual cell.

![[2603.18992v1_p210_2.jpeg|600]]
*Figure 23: Cellular dynamics as stochastic transport. scRNA-seq provides static population snapshots at discrete times. SBs infer the most likely stochastic process connecting these snapshots — recovering both the deterministic differentiation drift and the stochastic variability in cell fate decisions.*

The modeling challenge: given population snapshots $\{\pi_{t_k}\}_{k=1}^K$ in gene expression space $\mathbb{R}^d$, infer the underlying stochastic dynamics that generated these populations. This is an **inverse problem** — the process is hidden, only its marginals at discrete times are observable.

> **Note:** This is exactly the Schrödinger bridge problem, almost by definition. SB takes as input a reference process (representing the "prior" on cell dynamics) and a set of observed marginals (the measured cell populations), and finds the closest stochastic process consistent with both. The marginal-matching guarantee is the key structural property that makes SBs biologically meaningful here — any inferred trajectory is guaranteed to reproduce the measured cell populations at each observed time point.

### Three Biological Settings, Three SB Variants

Section 8.2 shows that three biologically distinct settings each correspond to a specific SB variant from Chapter 5.

**Setting 1 — Smooth state transitions (balanced, multi-marginal):**

$$\inf_{\mathbf{u}_\theta} \mathbb{E}_{\mathbf{X}_{0:T} \sim \mathbb{P}^u} \left[ \int_0^T \left( \frac{1}{2}\|\mathbf{u}_\theta(\mathbf{X},t)\|^2 + \mathcal{I}(\mathbf{X}, p_t, t) \right) dt \right] \tag{8.7}$$

subject to $d\mathbf{X}_t = (\mathbf{f}(\mathbf{x},t) + \sigma_t \mathbf{u}_\theta(\mathbf{X}_t, t))\,dt + \sigma_t\,d\mathbf{B}_t$, $\mathbf{X}_{t_k} \sim \pi_{t_k}$.

**In simple words:** The standard SB between multiple time-point snapshots, with an extra interaction cost $\mathcal{I}(\mathbf{X}, p_t, t)$ that penalizes individual cells for deviating from the population's collective behavior. This is the Generalized SB from Section 5.2 — it models cell-cell interactions and regulatory feedback.

**Setting 2 — Populations with cell birth/death (unbalanced):**

$$\inf_{p_t, \mathbf{u}_\theta, g_\phi} \int_0^T \int_{\mathbb{R}^d} \left[ \frac{1}{2}\|\mathbf{u}_\theta(\mathbf{x},t)\|^2 + \alpha\,\Psi(g_\phi(\mathbf{x},t)) \right] p_t(\mathbf{x})\,d\mathbf{x}\,dt \tag{8.8}$$

with $\partial_t p_t = -\nabla \cdot (p_t(\mathbf{f} + \sigma_t \mathbf{u})) + \frac{\sigma_t^2}{2}\Delta p_t + g\,p_t$, $p_{t_k} = \pi_{t_k}$.

**In simple words:** Standard SBs assume the total mass (total number of cells) is conserved — you start with as many cells as you end with. But cells divide (proliferate) and die. The Unbalanced SB (Section 5.4) adds a growth rate function $g_\phi(\mathbf{x}, t)$ that allows the cell population to grow or shrink. The penalty $\Psi(g_\phi)$ prevents arbitrary growth — it costs something to add or remove mass. This captures cell division and apoptosis (programmed cell death).

> **Note:** The unbalanced formulation is critical for realistic biology. A naive balanced SB applied to a growing tumor population would hallucinate transport paths that incorrectly try to conserve mass. The $g_\phi$ term directly encodes the proliferation advantage that cancer cells have — high $g_\phi$ in a region = those cells are dividing faster. Inferring $g_\phi$ from scRNA-seq data would be genuinely useful for identifying proliferating cell populations.

**Setting 3 — Branching lineages (differentiation/perturbation responses):**

$$\inf_{\{\mathbf{u}_{\theta,k}, g_{\phi,k}\}_{k=1}^K} \int_0^T \left\{ \mathbb{E}_{p_{t,0}}\left[\frac{1}{2}\|\mathbf{u}_{\theta,0}\|^2 + c\right] w_{t,0} + \sum_{k=1}^K \mathbb{E}_{p_{t,k}}\left[\frac{1}{2}\|\mathbf{u}_{\theta,k}\|^2 + c\right] w_{t,k} \right\} dt \tag{8.9}$$

**In simple words:** When cells differentiate into multiple distinct types (e.g., a stem cell becoming a neuron vs. a muscle cell), the population branches. The Branched SB (Section 5.5) learns one trajectory per branch $k$, with a primary shared source trajectory and $K$ distinct target branches. The weight $w_{t,k}$ tracks how much of the population is in each branch at each time — and the growth rates $g_{\phi,k}$ control when cells "peel off" from the main trajectory into branch $k$.

### What This Gives You

**Section gist:** Section 8.2 maps the three biological complexity regimes (smooth transitions, birth/death, branching lineages) to the three SB extensions from Chapter 5. The structured scRNA-seq problem — discrete time snapshots, no individual cell tracking — is almost precisely what SBs are designed to solve. The marginal-matching guarantee ensures biological consistency with measurements; the SB framework then fills in the unobserved dynamics between snapshots.

---

Together, these three SB variants cover the main biological scenarios:

| Setting | SB Variant | Key Biological Feature |
|---------|-----------|----------------------|
| Balanced state transitions | Multi-Marginal SB + Generalized SB | Cell-cell interactions, regulatory feedback |
| Proliferating/dying populations | Unbalanced SB | Cell division and apoptosis |
| Diverging lineages | Branched SB | Differentiation, perturbation responses |

The SB approach recovers not just the final cell states but the full **latent trajectory distribution** — you can ask "given that this cell ends up as a neuron, what trajectory did it most likely follow?" which is impossible with static OT approaches.

> **Note:** I find the single-cell application genuinely compelling — it's the first domain I've seen where the SB's marginal-matching guarantee has a direct experimental interpretation. Other generative modeling applications (image generation, text) don't have ground-truth marginals to match against. In single-cell, you DO — the scRNA-seq measurements at each time point are the marginals, and the SB's guarantee that it reproduces them is not just a mathematical nicety but a biological validity requirement. A trajectory model that doesn't reproduce the measured cell populations is simply wrong.

## 8.3. Sampling Boltzmann Distributions

### The Problem

A **Boltzmann distribution** is an energy-based probability distribution:

$$\pi_T(\mathbf{x}) := \frac{e^{-U(\mathbf{x})}}{Z}, \qquad Z := \int_{\mathbb{R}^d} e^{-U(\mathbf{x})}\, d\mathbf{x} \tag{8.10}$$

**In simple words:** You're given an energy function $U(\mathbf{x})$ (e.g., the potential energy of a molecule as a function of its atomic positions). High-energy configurations are unlikely; low-energy configurations are likely. The Boltzmann distribution assigns probability proportional to $e^{-U(\mathbf{x})}$ — a natural distribution in statistical mechanics and computational chemistry. The catch: $Z$ is the normalizing constant, and for high-dimensional systems it's completely intractable to compute.

![[2603.18992v1_p213_1.jpeg|600]]
*Figure 24: Sampling the Boltzmann distribution with SBs. A neural SDE is trained to transport samples from a simple Gaussian prior $\pi_0$ to the target Boltzmann distribution $\pi_T \propto e^{-U(\mathbf{x})}$. The optimal control drift is trained using only energy evaluations — $Z$ never needs to be computed.*

### Why Classical Methods Fail

Traditional samplers — MCMC (Metropolis-Hastings, HMC) and Sequential Monte Carlo — provably converge to $\pi_T$, but slowly. For molecular systems (proteins, ligand-binding, phase transitions), the energy landscape is multi-modal with deep basins separated by high barriers. MCMC gets trapped in local energy minima for exponentially long times before crossing barriers. For a molecule with 1000 atoms, you might need millions of simulation steps to get a single statistically independent sample.

> **Note:** This is the central computational bottleneck in structural biology and drug discovery. MCMC-based free energy calculations for protein-ligand binding affinity take days to weeks on HPC clusters. The SB approach is not just an academic exercise — if it works at scale, it could be transformative for drug discovery.

### The SB-SOC Formulation for Boltzmann Sampling

The SB-SOC framework (Chapter 3) gives a direct solution: learn a controlled SDE that transports $\pi_0$ (e.g., Gaussian) to $\pi_T$ (Boltzmann). The key: no samples from $\pi_T$ are needed — only evaluations of $U(\mathbf{x})$.

**Proposition 8.3 (Boltzmann Sampling via SB-SOC).** The optimal control $\mathbf{u}^\star(\mathbf{x},t)$ generating $\pi_T$ solves:

$$\inf_{\mathbf{u}} \mathbb{E}_{\mathbf{X}_{0:T} \sim \mathbb{P}^u} \left[ \int_0^T \frac{1}{2}\|\mathbf{u}_\theta(\mathbf{X}_t, t)\|^2\, dt + \log\hat{\varphi}_T(\mathbf{X}_T) + U(\mathbf{X}_T) + \log Z \right] \tag{8.13}$$

subject to $d\mathbf{X}_t = (\mathbf{f}(\mathbf{X}_t,t) + \sigma_t \mathbf{u}_\theta)\,dt + \sigma_t\,d\mathbf{B}_t$, $\mathbf{X}_0 \sim \pi_0$.

**In simple words:** Minimize the expected total control energy (how hard the SDE has to be pushed) plus the terminal cost $U(\mathbf{X}_T) + \log\hat{\varphi}_T(\mathbf{X}_T) + \log Z$. At optimality, the terminal distribution exactly equals the Boltzmann target $\pi_T$. The normalizing constant $Z$ is an additive constant in the objective and vanishes when you take gradients — it never needs to be computed.

**Proof sketch:** This follows directly from Proposition 3.11 (the SB-SOC RND result). The terminal value constraint $\log(\hat{\varphi}_T / \pi_T) = \log\hat{\varphi}_T + U + \log Z$ plugged into the optimal RND formula gives $p_T^\star = e^{-U(\mathbf{X}_T) - \log Z} = \pi_T$. The $\log Z$ term drops out of the terminal distribution because it's state-independent. $\square$

> **Note:** The $\log Z$ appearing in the objective is a major design headache in practice. Equation (8.13) includes $\log Z$ as part of the terminal cost — but $Z$ is intractable! The solution: $\log Z$ is constant w.r.t. $\theta$, so it doesn't affect the gradient $\nabla_\theta \mathcal{L}$. You never need to evaluate it. It still appears in the objective value (which affects the scale of log-variance losses), but practical implementations handle this through self-normalizing importance weights or the SB-SOC boundary condition trick from Chapter 3 that cancels it algebraically. This is the same "$V_0$ elimination" trick from Section 3.2.

### Practical Training via SB-AM + Corrector Matching

The practical algorithm uses two losses (Liu et al. 2025):

**SB-AM Loss** (trains the forward drift $\mathbf{u}_\theta$):
$$\mathcal{L}_{\text{SB-AM}}(\mathbf{u}) = \mathbb{E}_{p_{0,T}^{\tilde{u}}} \left[ \frac{1}{2} \int_0^T \mathbb{E}_{p_{t|0,T}^{\tilde{u}}} \left\| \mathbf{u}(\mathbf{X}_t, t) + \sigma_t \left(\nabla U(\mathbf{X}_T) + \nabla\log\hat{\varphi}_T(\mathbf{X}_T)\right) \right\|^2 dt \right] \tag{8.16}$$

**In simple words:** The training target for the forward drift is $-\sigma_t(\nabla U(\mathbf{X}_T) + \nabla\log\hat{\varphi}_T(\mathbf{X}_T))$ — minus the sum of the energy gradient and the backward potential gradient at the terminal point. This is exactly the adjoint state evaluated at the terminal — no SDE simulation through time needed, just energy gradient evaluations.

**Corrector Matching Loss** (trains the backward potential $\hat{\mathbf{Z}}_T$):
$$\mathcal{L}_{\text{SB-CM}}(\hat{\mathbf{Z}}_T) = \mathbb{E}_{p_{0,T}^{\tilde{u}}} \left\| \hat{\mathbf{Z}}_T(\mathbf{X}_T) - \nabla_{\mathbf{x}_T} \log \mathbb{Q}_{T|0}(\mathbf{X}_T|\mathbf{X}_0) \right\|^2 \tag{8.17}$$

**In simple words:** The backward potential gradient should match the score of the reference process conditioned on the starting point $\mathbf{X}_0$. For Brownian motion reference ($\mathbf{f} = 0$), this conditional score has a tractable Gaussian form — making the training target analytically available without simulating the full path.

> **Note:** The Brownian motion reference ($\mathbf{f} = 0$) is a deliberate choice here. Unlike in other SB applications where the reference process should encode domain knowledge (biology, physics), for Boltzmann sampling the energy function $U(\mathbf{x})$ already encodes all the physics. The SDE just needs to be a well-behaved transport; a simple Brownian motion reference is fine. The "physics" comes from the terminal cost $U(\mathbf{X}_T)$, not from the reference dynamics. This is the key design insight that makes the SB-AM approach practical.

### Why SBs Beat MCMC Here

**Section gist:** Section 8.3 shows that Boltzmann distribution sampling — a core bottleneck in computational chemistry and drug discovery — fits naturally into the SB-SOC framework. The normalizing constant $Z$ never needs to be computed (it drops out of gradients). Training uses only energy function evaluations $U(\mathbf{x})$ and the SB-AM + Corrector Matching objectives. The result is a learned SDE that generates independent Boltzmann samples in a single forward pass — fundamentally faster than MCMC which must explore the energy landscape step by step.

---

| Property | MCMC | SB-SOC |
|---|---|---|
| **Convergence** | Guaranteed (asymptotically) | Exact at optimality (Prop 8.3) |
| **Speed** | Slow: must cross energy barriers | Fast: SDE trajectory directly targets $\pi_T$ |
| **Multi-modality** | Trapped in local minima | Controlled drift guides to all modes |
| **Parallelism** | Sequential (each step depends on prev.) | Batch training + parallel sampling |
| **Energy evaluations** | $\sim 10^6$ per sample | $\sim 10^3$ during training; near-zero at test time |

The key difference: MCMC explores the energy landscape by random walking; SB-SOC learns a drift that guides particles toward the Boltzmann distribution in one forward pass. At test time, sampling from the trained SB requires only simulating the learned SDE — no energy evaluations.

## 8.4. Closing Remarks

The chapter closes with a unifying statement: across all three domains, the SB framework succeeds by learning **entropy-regularized stochastic paths** that respect both data structure and physical/statistical constraints. The three applications share a common template:

1. **Identify two distributions:** a tractable source ($\pi_0$) and an intractable or only implicitly-defined target ($\pi_T$).
2. **Choose an SB variant:** standard dynamic SB (data translation), multi-marginal/unbalanced/branched extensions (single-cell), SOC without target samples (Boltzmann).
3. **Train via bridge regression or SOC losses:** using the simulation-free objectives or SB-AM depending on whether target samples are available.
4. **Sample at test time:** simulate the learned SDE forward once — orders of magnitude faster than MCMC or per-image optimization.

> **Note:** What strikes me reading this chapter is how cleanly the three applications map to fundamentally different data regimes:
> - **Data translation:** paired samples from both $\pi_0$ and $\pi_T$ — use simulation-free [SF]²M
> - **Single-cell:** samples from both marginals (scRNA-seq) but no paired data — use multi-marginal/branched SB with unpaired marginal matching
> - **Boltzmann:** samples from $\pi_0$ (Gaussian) but NO samples from $\pi_T$ — use SB-SOC with energy evaluations only
>
> The SB framework handles all three cases under the same mathematical umbrella. The only thing that changes is which training objective you use. This is the real payoff of the theory — having one framework that degrades gracefully across data availability regimes.

---

