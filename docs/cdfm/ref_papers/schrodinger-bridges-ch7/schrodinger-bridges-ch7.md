---
title: 'Foundations of Schrödinger Bridges for Generative Modeling — Chapter 7: From Continuous to Discrete State Space'
slug: schrodinger-bridges-ch7
type: paper
year: 2026
venue: arXiv
tags:
- schrödinger-bridges
- discrete-diffusion
- CTMC
- stochastic-optimal-control
- generative-modeling
depth: 2.5
source_file: raw/schrodinger-bridges-ocr/schrodinger-bridges-sec7.md
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
# Chapter 7: From Continuous to Discrete State Space

## Overview

Chapters 1–6 lived entirely in continuous state space — Wiener process, SDEs, score functions, continuous-time flows. Chapter 7 asks: can we do all of that for **discrete** data — tokens, graphs, DNA sequences — where states are finite sets and the "diffusion" process is a series of discrete jumps?

The answer is yes, but it requires replacing the entire mathematical scaffolding. SDEs become **continuous-time Markov chains (CTMCs)**. The Fokker-Planck equation becomes the **Kolmogorov forward equation**. Score functions become **ratio functions** between jump rates. And the IPF algorithm becomes a discrete alternating projection procedure.

This chapter builds that scaffolding from scratch: defines CTMCs and their generators, formulates the discrete Schrödinger bridge problem, derives the discrete stochastic optimal control formulation, and finally assembles a practical training algorithm called **Discrete Diffusion Schrödinger Bridge Matching (DDSBM)**.

---

## 7.1. Continuous-Time Markov Chains

### The Setting: Discrete State Space

In continuous state space, our variables live in $\mathbb{R}^d$ and a diffusion is a cloud of particles drifting and jittering through that space. In discrete state space, we instead have a finite set of states $\mathcal{X} = \{1, \ldots, d\}$ — think of tokens in a vocabulary, nucleotides in DNA, or nodes in a graph. Probability distributions over these states live in the **probability simplex**:

$$\Delta^{d-1} = \left\{ \mathbf{x} = (x_1, \ldots, x_d) \in \mathbb{R}^d \;\Big|\; x_i \in [0,1],\; \sum_{i=1}^d x_i = 1 \right\} \tag{7.1}$$

**In simple words:** The probability simplex is just the set of all valid probability distributions over $d$ states — each entry is non-negative and they all sum to one. It's the discrete analog of the space where continuous probability densities live.

A stochastic process on $\mathcal{X}$ is defined on the path space $\Omega \in D([0,T], \mathcal{X})$ — the space of **càdlàg** paths (French: *continu à droite, limité à gauche* — right-continuous with left limits). This is the natural path space for jump processes: the process is continuous between jumps, but at a jump time $t_k$ it instantaneously leaps from one state to another, with the value after the jump being the "official" value at $t_k$.

![[2603.18992v1_p181_1.jpeg|600]]
*Figure 19: A càdlàg path of a CTMC. The filled markers show the actual state $X_t$ (right-continuous), open markers show the left limit $X_{t^-}$ just before a jump. Between jump times $t_1, \ldots, t_5$ the state is constant; at each jump it instantaneously changes.*

> **Note:** The càdlàg convention is more subtle than it first appears. The process is "officially" equal to its value after each jump, not before. This matters for defining conditional expectations and Markov properties precisely. For our purposes, the important thing is that between jumps the process is constant — it's piecewise constant, not smooth.

### The Generator (Rate Matrix)

A **continuous-time Markov chain (CTMC)** $\mathbf{X}_{0:T}$ is fully characterized by a time-dependent **generator** (or transition rate matrix) $\mathbf{Q}_t \in \mathbb{R}^{\mathcal{X} \times \mathcal{X}}$, defined as:

$$\mathbf{Q}_t(\mathbf{x}, \mathbf{y}) = \lim_{\Delta t \to 0} \frac{1}{\Delta t} \left( \mathrm{Pr}(\mathbf{X}_{t+\Delta t} = \mathbf{y} \mid \mathbf{X}_t = \mathbf{x}) - \mathbf{1}_{\mathbf{x}=\mathbf{y}} \right) \tag{7.2}$$

**In simple words:** The generator entry $\mathbf{Q}_t(\mathbf{x}, \mathbf{y})$ for $\mathbf{x} \neq \mathbf{y}$ is the instantaneous rate at which the chain jumps from state $\mathbf{x}$ to state $\mathbf{y}$ at time $t$. Think of it as a flow rate in units of "probability per unit time." A large $\mathbf{Q}_t(\mathbf{x}, \mathbf{y})$ means the chain tends to jump from $\mathbf{x}$ to $\mathbf{y}$ quickly; zero means no direct transitions between those states.

The generator must satisfy two structural constraints to keep the chain valid:

$$\forall \mathbf{x} \neq \mathbf{y},\quad \mathbf{Q}_t(\mathbf{x}, \mathbf{y}) \geq 0, \qquad \sum_{\mathbf{y} \in \mathcal{X}} \mathbf{Q}_t(\mathbf{x}, \mathbf{y}) = 0 \tag{7.3}$$

**In simple words:** Off-diagonal entries (jump rates from $\mathbf{x}$ to $\mathbf{y}$) are non-negative — you can't have a negative rate of jumping. Each row sums to zero, which forces the diagonal entry $\mathbf{Q}_t(\mathbf{x}, \mathbf{x})$ to be negative: it equals minus the total rate of leaving state $\mathbf{x}$. This ensures probabilities stay normalized.

> **Note:** The zero-row-sum condition is the discrete analog of the divergence-free constraint in continuous diffusions. It's what ensures the system conserves total probability. The diagonal entries are always negative — they act as "escape rates" from each state.

From the generator, the transition probability over a short discrete interval $[t, t+\Delta t]$ is:

$$\mathrm{Pr}(\mathbf{X}_{t+\Delta t} = \mathbf{y} \mid \mathbf{X}_t = \mathbf{x}) = \begin{cases} \Delta t\, \mathbf{Q}_t(\mathbf{x}, \mathbf{y}) + \mathcal{O}(\Delta t^2) & \mathbf{y} \neq \mathbf{x} \\ 1 - \Delta t \sum_{\mathbf{z} \neq \mathbf{x}} \mathbf{Q}_t(\mathbf{x}, \mathbf{z}) + \mathcal{O}(\Delta t^2) & \mathbf{y} = \mathbf{x} \end{cases} \tag{7.4}$$

**In simple words:** In a tiny time step $\Delta t$: the probability of jumping from $\mathbf{x}$ to $\mathbf{y}$ is proportional to the jump rate times the time step. The probability of staying put is one minus the total probability of leaving. The $\mathcal{O}(\Delta t^2)$ terms account for the (negligible) chance of two jumps in one tiny step.

![[2603.18992v1_p182_1.jpeg|600]]
*Figure 20: CTMC schematic. The rate matrix $\mathbf{Q}_t$ governs jump rates between states. At each jump time $t_k$, the process moves from $X_{t_k^-}$ to a new state according to rates $\mathbf{Q}_t(X_{t_k^-}, \cdot)$. The distribution $p_t(\mathbf{x})$ evolves according to the Kolmogorov forward equation, balancing incoming and outgoing probability flows.*

### Kolmogorov Forward Equation

A key structural result: the marginal distribution $p_t(\mathbf{x}) = \mathrm{Pr}(\mathbf{X}_t = \mathbf{x})$ evolves forward in time according to the **Kolmogorov forward equation**.

**Lemma 7.1 (Kolmogorov Forward Equation).** For a CTMC with generator $\mathbf{Q}_t$:

$$\forall \mathbf{x} \in \mathcal{X}, \quad \partial_t p_t(\mathbf{x}) = \sum_{\mathbf{y} \in \mathcal{X}} \mathbf{Q}_t(\mathbf{x}, \mathbf{y}) p_t(\mathbf{y}) = \sum_{\mathbf{x} \neq \mathbf{y}} \left( \mathbf{Q}_t(\mathbf{y}, \mathbf{x}) p_t(\mathbf{y}) - \mathbf{Q}_t(\mathbf{x}, \mathbf{y}) p_t(\mathbf{x}) \right) \tag{7.5}$$

**In simple words:** The rate of change of the probability of being in state $\mathbf{x}$ equals the total probability flowing in (from all other states $\mathbf{y}$, each carrying rate $\mathbf{Q}_t(\mathbf{y}, \mathbf{x})$) minus the total probability flowing out (from $\mathbf{x}$ to all other states, each at rate $\mathbf{Q}_t(\mathbf{x}, \mathbf{y})$). It's a continuity equation — conservation of probability — but discretized over states.

**Proof sketch:** Expand $p_{t+\Delta t}(\mathbf{x})$ using the law of total probability and the transition formula (7.4):

$$p_{t+\Delta t}(\mathbf{x}) = \sum_{\mathbf{y} \in \mathcal{X}} \left( \mathbf{1}_{\mathbf{x}=\mathbf{y}} + \Delta t\, \mathbf{Q}_t(\mathbf{x}, \mathbf{y}) + \mathcal{O}(\Delta t^2) \right) p_t(\mathbf{y}) = p_t(\mathbf{x}) + \Delta t \sum_{\mathbf{y} \in \mathcal{X}} \mathbf{Q}_t(\mathbf{y}, \mathbf{x}) p_t(\mathbf{y}) + \mathcal{O}(\Delta t^2) \tag{7.6}$$

Subtracting $p_t(\mathbf{x})$, dividing by $\Delta t$, and taking $\Delta t \to 0$ gives (7.5). The uniqueness follows because in vector form this is $\partial_t \mathbf{p}_t = \mathbf{Q}_t^\top \mathbf{p}_t$, a linear ODE with continuous coefficients — guaranteed a unique solution. $\square$

> **Note:** This is precisely the discrete analog of the Fokker-Planck equation from Chapter 2. In continuous space: $\partial_t p_t = -\nabla \cdot (f p_t) + \frac{\sigma^2}{2} \nabla^2 p_t$. In discrete space: $\partial_t p_t(\mathbf{x}) = \sum_\mathbf{y} \mathbf{Q}_t(\mathbf{y},\mathbf{x}) p_t(\mathbf{y})$. The generator $\mathbf{Q}_t$ plays exactly the role of the drift plus diffusion operator — it is the *infinitesimal generator* of the process.

### Kolmogorov Backward Equation

For solving the Schrödinger bridge, we also need to propagate information backward from terminal conditions. This is handled by the **Kolmogorov backward equation**.

**Lemma 7.2 (Kolmogorov Backward Equation).** Let $\phi_t(\mathbf{x}) := \mathbb{E}[\phi(\mathbf{X}_T) \mid \mathbf{X}_t = \mathbf{x}]$ for an arbitrary test function $\phi: \mathcal{X} \to \mathbb{R}$. Then:

$$\forall \mathbf{x} \in \mathcal{X}, \quad -\partial_t \phi_t(\mathbf{x}) = \sum_{\mathbf{y} \in \mathcal{X}} \phi_t(\mathbf{y})\, \mathbf{Q}_t(\mathbf{x}, \mathbf{y}) = \sum_{\mathbf{y} \neq \mathbf{x}} \left( \phi_t(\mathbf{y}) - \phi_t(\mathbf{x}) \right) \mathbf{Q}_t(\mathbf{x}, \mathbf{y}), \qquad \phi_T(\mathbf{x}) = \phi(\mathbf{x}) \tag{7.9}$$

**In simple words:** Think of $\phi_t(\mathbf{x})$ as "the expected reward at the end, given we're at state $\mathbf{x}$ now." The backward equation says: the rate at which this expected reward changes backward in time equals the expected jump in $\phi$ weighted by the jump rates. If $\phi$ is higher in neighboring states that we jump to quickly, $\phi_t(\mathbf{x})$ increases as we go forward (and decreases as we run backwards).

**Proof sketch:** Using iterated expectations: $\phi_t(\mathbf{x}) = \mathbb{E}[\phi_{t+\Delta t}(\mathbf{X}_{t+\Delta t}) \mid \mathbf{X}_t = \mathbf{x}]$. Applying the transition formula (7.4) and simplifying using the zero-row-sum constraint on $\mathbf{Q}_t$ gives the backward equation after taking $\Delta t \to 0$. The calculation mirrors the forward equation proof but transposes the role of $\mathbf{x}$ and $\mathbf{y}$. $\square$

> **Note:** The backward equation (7.9) is the discrete analog of the Hamilton-Jacobi-Bellman equation from Chapter 3, and the continuous analog of the backward Kolmogorov (Feynman-Kac) equation. The forward equation governs how *densities* propagate forward; the backward equation governs how *value functions* propagate backward. Both are needed to sandwich the Schrödinger bridge problem from both ends.

### CTMCs as the Discrete Analog of SDEs

**Section gist:** Section 7.1 sets up the mathematical vocabulary for discrete processes. A CTMC is a random process that lives on a finite set of states and jumps between them at rates governed by a generator matrix $\mathbf{Q}_t$. Two key equations govern its evolution: the Kolmogorov forward equation (how probabilities flow forward in time) and the backward equation (how expected values propagate backward). These are the discrete analogs of the Fokker-Planck and Feynman-Kac equations, and they set the stage for formulating the Schrödinger bridge problem in discrete space.

---

The chapter closes Section 7.1 with a key interpretive point: CTMCs are to discrete state space what SDEs are to continuous state space. The time-dependent generator $\mathbf{Q}_t(\mathbf{x}, \cdot)$ plays the role of the drift $\mathbf{u}(\mathbf{x}, t)$ in an SDE — it tells you which direction the process tends to move, at what rate. Just as specifying the drift (and diffusion coefficient) uniquely determines an SDE, specifying $\mathbf{Q}_t$ uniquely determines the path measure of a CTMC.

This analogy is the conceptual engine for the rest of the chapter: every result about SDEs and continuous SBs from Chapters 1–6 will have a discrete CTMC analog, built by replacing drifts with generators.

## 7.2. Discrete Schrödinger Bridge Problem

### Setup and Problem Statement

The discrete SB problem is the direct lift of Chapters 1–2 into CTMC space. We have:
- A **reference CTMC** $\mathbb{Q}$ with generator $\mathbf{Q}_t^0$ — this is our "prior" or "free" process.
- Two **endpoint distributions** $\pi_0, \pi_T \in \mathcal{P}(\mathcal{X})$ — the marginals we need to match.
- A **controlled CTMC** $\mathbb{P}^u$ with generator $\mathbf{Q}_t^u$ — this is what we optimize.

**Definition 7.3 (Discrete Schrödinger Bridge Problem).** Find the optimal CTMC path measure $\mathbb{P}^\star$:

$$\mathbb{P}^\star = \underset{\mathbb{P}^u \in \mathcal{P}(C([0,T], \mathcal{X}))}{\arg\min} \left\{ \mathrm{KL}(\mathbb{P}^u \| \mathbb{Q}) : p_0 = \pi_0,\; p_T = \pi_T \right\} \tag{Discrete SB}$$

where the KL divergence between two CTMCs is:

$$\mathrm{KL}(\mathbb{P}^u \| \mathbb{Q}) = \mathbb{E}_{\mathbf{X}_{0:T} \sim \mathbb{P}^u} \int_0^T \left[ \sum_{\mathbf{y} \neq \mathbf{X}_t} \left( \mathbf{Q}_t^u \log \frac{\mathbf{Q}_t^u}{\mathbf{Q}_t^0} + \mathbf{Q}_t^0 - \mathbf{Q}_t^u \right)(\mathbf{X}_t, \mathbf{y}) \right] dt \tag{7.13}$$

**In simple words:** This is the same as the continuous SB problem — find the process closest to a reference (in KL divergence) that has the right endpoints. The only difference is that "process" now means a jump process on discrete states, and KL divergence is measured by comparing the jump rates $\mathbf{Q}_t^u$ to the reference rates $\mathbf{Q}_t^0$ at every moment in time.

> **Note:** The structure of the CTMC KL divergence in (7.13) is beautiful. The integrand $\left(q \log \frac{q}{p} + p - q\right)$ is the **Bregman divergence** associated with the convex function $f(x) = x \log x$. It is always non-negative (like KL divergence) and equals zero iff $q = p$. So the continuous-time KL between CTMCs integrates this pointwise comparison over all jump rates and all time — penalizing deviations in the instantaneous jump structure.

### Radon-Nikodym Derivative Between CTMCs

To derive the KL formula (7.13), we need the Radon-Nikodym derivative (RND) between two CTMC path measures — the density ratio that tells you "how much more likely is path $\mathbf{X}_{0:T}$ under $\mathbb{P}'$ versus $\mathbb{P}$?"

**Proposition 7.4 (RND Between CTMCs).** For two CTMCs $\mathbb{P}$ and $\mathbb{P}'$ with generators $\mathbf{Q}_t$ and $\mathbf{Q}_t'$ (with $\mathbb{P}' \ll \mathbb{P}$):

$$\log \frac{d\mathbb{P}'}{d\mathbb{P}}(\mathbf{X}_{0:T}) = \log \frac{d\pi_0'}{d\pi_0}(\mathbf{X}_0) + \sum_{t:\, \mathbf{X}_{t^-} \neq \mathbf{X}_t} \log \frac{\mathbf{Q}_t'(\mathbf{X}_{t^-}, \mathbf{X}_t)}{\mathbf{Q}_t(\mathbf{X}_{t^-}, \mathbf{X}_t)} + \int_0^T \sum_{\mathbf{y} \neq \mathbf{X}_t} (\mathbf{Q}_t - \mathbf{Q}_t')(\mathbf{X}_t, \mathbf{y})\, dt \tag{7.14}$$

**In simple words:** The log-likelihood ratio of a path under two CTMCs has exactly three pieces:
1. **Initial term:** how different are the starting distributions $\pi_0'$ vs $\pi_0$ at the starting state $\mathbf{X}_0$?
2. **Jump log-ratio:** at every actual jump event (when $\mathbf{X}_{t^-} \neq \mathbf{X}_t$), how different were the jump rates? If $\mathbb{P}'$ jumps from $\mathbf{x}$ to $\mathbf{y}$ at rate 2 and $\mathbb{P}$ at rate 1, each such jump contributes $\log 2$.
3. **Survival correction:** a time-integrated penalty for the fact that the two processes also differ in how *fast* they leave each state. This accounts for all the "non-jump" intervals and ensures the RND integrates to 1.

**Proof sketch:** Discretize time into intervals of width $\Delta t$. At each step, two cases arise:
- **Jump occurs** ($\mathbf{X}_{t_{k+1}} \neq \mathbf{X}_{t_k}$): the probability ratio is $\mathbf{Q}_{t_k}'(\mathbf{X}_{t_k}, \mathbf{X}_{t_{k+1}}) / \mathbf{Q}_{t_k}(\mathbf{X}_{t_k}, \mathbf{X}_{t_{k+1}})$, since both probabilities are $\Delta t \cdot \text{rate} + \mathcal{O}(\Delta t^2)$ and the $\Delta t$'s cancel.
- **No jump** ($\mathbf{X}_{t_{k+1}} = \mathbf{X}_{t_k}$): the ratio involves "survival probabilities" $1 - \Delta t \cdot \text{total rate}$, which to first order gives $\exp\left(\Delta t \sum_\mathbf{y} (\mathbf{Q}_t - \mathbf{Q}_t')(\mathbf{X}_{t_k}, \mathbf{y})\right)$.

Taking $\Delta t \to 0$, the jump terms become a sum over actual jump events, and the no-jump terms become the integral in (7.14). $\square$

> **Note:** This three-term decomposition is the CTMC analog of the Girsanov theorem for SDEs. In the continuous case, the RND depends on the change-of-drift integrated along the path (Itô integral). Here, it depends on the log-ratio of jump rates summed over jump events plus a compensator integral. The structure is essentially the same — it's just that the "noise" is discrete jumps rather than a Wiener process.

### KL Divergence Between CTMCs

**Section gist:** Section 7.2 formulates the discrete SB problem: find the CTMC path measure that is closest (in KL divergence) to a reference CTMC while matching prescribed endpoint distributions. The key technical result is the Radon-Nikodym derivative between CTMCs (7.14), which decomposes the log-likelihood ratio into an initial term, a sum over jump events, and a survival correction integral. This gives an explicit formula for the KL divergence between two CTMCs (7.19) — a KL over initial distributions plus a time-integrated Bregman divergence between generator matrices. The structure is the direct discrete analog of the Girsanov-theorem-based formulation in continuous state space.

**Corollary 7.5 (KL Between CTMCs).** Taking the expectation of the log-RND:

$$\mathrm{KL}(\mathbb{P}' \| \mathbb{P}) = \mathrm{KL}(\pi_0' \| \pi_0) + \mathbb{E}_{\mathbf{X}_{0:T} \sim \mathbb{P}'} \int_0^T \left[ \sum_{\mathbf{y} \neq \mathbf{X}_t} \left( \mathbf{Q}_t' \log \frac{\mathbf{Q}_t'}{\mathbf{Q}_t} + \mathbf{Q}_t - \mathbf{Q}_t' \right)(\mathbf{X}_t, \mathbf{y}) \right] dt \tag{7.19}$$

**In simple words:** The KL between two CTMC processes decomposes into (1) the KL between their starting distributions and (2) a time-integrated comparison of their jump rates. The integrand $q \log(q/p) + p - q$ is non-negative and zero when $q = p$ — it's the discrete analog of the squared-difference penalty. So minimizing this KL means: (a) match the starting distribution, and (b) at each state and time, make the controlled jump rates as similar as possible to the reference rates.

The proof converts the second term in the RND from a sum over jump events into an integral using the **Dynkin formula**: the expected sum of anything over jump times of a CTMC equals its integral weighted by the jump rates. Specifically:

$$\mathbb{E}\left[\sum_{t:\mathbf{X}_{t^-} \neq \mathbf{X}_t} f(\mathbf{X}_{t^-}, \mathbf{X}_t)\right] = \mathbb{E}\left[\int_0^T \sum_{\mathbf{y} \neq \mathbf{X}_t} \mathbf{Q}_t'(\mathbf{X}_t, \mathbf{y}) f(\mathbf{X}_t, \mathbf{y})\, dt\right]$$

This converts the sum of log-ratios at jump events into the integral over time with $\mathbf{Q}_t' \log(\mathbf{Q}_t'/\mathbf{Q}_t)$ as integrand. Combined with the survival correction, this yields (7.19). The alternative form (7.20) rewrites the survival terms using the diagonal of $\mathbf{Q}_t$.

> **Note:** The key structural insight is that KL between path measures of CTMCs reduces to a **pointwise comparison of generator matrices** at each time and state visited. This is exactly what makes the discrete SB tractable — we don't need to compare entire path distributions; we just need to match local jump rates. This local structure is what allows IPF-type alternating projections to work in discrete space.

### 7.2b. Forms of the Reference Generator

Just as the choice of reference SDE (Brownian motion, OU process, pretrained diffusion) shapes the continuous SB solution, the choice of reference generator $\mathbf{Q}_t^0$ fundamentally determines the discrete SB outcome.

![[2603.18992v1_p187_1.jpeg|600]]
*Figure 21: Discrete Schrödinger Bridge Problem. Top: CTMC trajectories under a sub-optimal controlled generator $\mathbf{Q}^u$ — the process jumps around but fails to hit $\pi_T$. Bottom: CTMC trajectories under the optimal SB generator $\mathbf{Q}^\star$, which has been adjusted to match both $\pi_0$ and $\pi_T$ while staying as close as possible to the reference $\mathbf{Q}^0$.*

**Uniform Generator.** The simplest choice is a jump-to-any-state-uniformly process:

$$\mathbf{Q}_i^0(\mathbf{x}, \mathbf{y}) = \begin{cases} \frac{\gamma(t)}{|\mathcal{X}| - 1} & \mathbf{y} \neq \mathbf{x} \\ -\gamma(t) & \mathbf{y} = \mathbf{x} \end{cases} \quad \text{(Uniform Generator)}$$

**In simple words:** From any state, the process jumps to any other state equally likely, at a rate $\gamma(t)$ that can vary over time. The diagonal entry $-\gamma(t)$ is the escape rate — it's always negative, ensuring rows sum to zero. This is the discrete analog of pure Brownian motion: no directional preference, just random diffusion. The magnitude $\gamma(t)$ plays the role of diffusion coefficient $\sigma^2$.

**Baseline Transition Generator.** A more structured option: define $\mathbf{Q}_t^0$ from a **pretrained model** that already captures natural dynamics of the system (e.g., a language model that knows which token transitions are plausible). The discrete SB then acts as a minimal correction of that pretrained generator to match the prescribed endpoint distributions $\pi_0$ and $\pi_T$.

> **Note:** This is arguably the most important choice in practice. For discrete generative modeling (text, DNA, graphs), we almost always have strong prior knowledge about plausible token transitions. A pretrained reference generator lets us exploit that knowledge — the SB only needs to do a "small correction" rather than learning everything from scratch. It's the discrete analog of using a pretrained diffusion model as the SB reference process in Chapter 6.

The section closes by noting that two solution approaches will be developed for the discrete SB: (1) stochastic optimal control of CTMCs (Section 7.3), extending Chapter 3; and (2) discrete diffusion SB matching (Section 7.6), extending the projection-based approach of Chapter 6.

---

## 7.3. Stochastic Optimal Control of CTMCs

*Prerequisite: Chapter 3.*

### Setup: Cost Functional and SOC Problem

Section 7.3 re-derives the full SOC theory from Chapter 3, but now in discrete state space. The key shift: instead of optimizing a drift function $\mathbf{u}(\mathbf{x}, t) \in \mathbb{R}^d$, we optimize a generator $\mathbf{Q}_t^u(\mathbf{x}, \cdot)$ over the discrete state space.

The **cost-to-go functional** from state $\mathbf{x}$ at time $t$:

$$J(\mathbf{x}, t; \mathbf{u}) := \mathbb{E}_{\mathbf{X}^u_{t:T} \sim \mathbb{P}^u} \left[ \int_0^T \sum_{\mathbf{y} \neq \mathbf{X}^u_s} C_t(\mathbf{X}^u_s, \mathbf{y})\, ds + \Phi(\mathbf{X}^u_T) \;\Big|\; \mathbf{X}^u_t = \mathbf{x} \right] \tag{7.24}$$

**In simple words:** $J$ measures the total expected "effort" of the controlled process: a running cost accumulated over all time (integrated over jump events) plus a terminal penalty $\Phi(\mathbf{X}_T)$ for not hitting the right endpoint.

The **running cost** at each jump $(\mathbf{x} \to \mathbf{y})$ is the instantaneous KL between the controlled and reference generator:

$$C_t(\mathbf{x}, \mathbf{y}) := \left( \mathbf{Q}_t^u \log \frac{\mathbf{Q}_t^u}{\mathbf{Q}_t^0} - \mathbf{Q}_t^u + \mathbf{Q}_t^0 \right)(\mathbf{x}, \mathbf{y}) \tag{7.25}$$

**In simple words:** The running cost penalizes how different the controlled jump rate $\mathbf{Q}_t^u(\mathbf{x}, \mathbf{y})$ is from the reference rate $\mathbf{Q}_t^0(\mathbf{x}, \mathbf{y})$, at each moment and each potential jump. It's always non-negative (zero iff $\mathbf{Q}^u = \mathbf{Q}^0$). Integrating this over all time and all jumps is precisely the CTMC KL divergence.

The SOC objective: find $\mathbf{Q}_t^\star$ minimizing $J(\mathbf{x}, t; \mathbf{u})$ for all $(\mathbf{x}, t)$, giving the **value function** $V_t(\mathbf{x}) := J^\star(\mathbf{x}, t; \mathbf{u}^\star)$.

### Proposition 7.6: Optimal Generator

Via Bellman's principle and calculus of variations, the optimal generator takes a remarkably clean form:

$$\boxed{\mathbf{Q}_t^\star(\mathbf{x}, \mathbf{y}) = \mathbf{Q}_t^0(\mathbf{x}, \mathbf{y})\, e^{V_t(\mathbf{x}) - V_t(\mathbf{y})}} \tag{Optimal Generator}$$

**In simple words:** The optimal jump rate from $\mathbf{x}$ to $\mathbf{y}$ is the reference rate multiplied by $e^{V_t(\mathbf{x}) - V_t(\mathbf{y})}$. If the value function is lower at $\mathbf{y}$ than at $\mathbf{x}$ (i.e., jumping to $\mathbf{y}$ is "cheaper" in terms of future cost), then $V_t(\mathbf{x}) - V_t(\mathbf{y}) > 0$ and the exponential amplifies the jump rate toward $\mathbf{y}$. Conversely, jumps toward costly states are suppressed. The control is exactly an **exponential tilting** of the reference rates toward lower-cost states.

**Proof sketch:** Expand the Bellman recursion in $\Delta t$, differentiate with respect to $\mathbf{Q}^u(\mathbf{x}, \mathbf{y})$ to get:

$$f'(\mathbf{Q}_t^u) = \log \frac{\mathbf{Q}_t^u}{\mathbf{Q}_t^0}(\mathbf{x}, \mathbf{y}) + V_t(\mathbf{y}) - V_t(\mathbf{x}) = 0 \implies \mathbf{Q}_t^\star(\mathbf{x}, \mathbf{y}) = \mathbf{Q}_t^0(\mathbf{x}, \mathbf{y})\, e^{V_t(\mathbf{x}) - V_t(\mathbf{y})}$$

The optimality condition is that this first-order condition is zero — the running cost gradient plus the future cost gradient cancel. $\square$

**Remark 7.7 (Doob's $h$-Transform of CTMCs).** Setting $h(\mathbf{x}, t) := e^{-V_t(\mathbf{x})}$, the optimal generator becomes:

$$\mathbf{Q}_t^\star(\mathbf{x}, \mathbf{y}) = \mathbf{Q}_t^0(\mathbf{x}, \mathbf{y}) \frac{h(\mathbf{y}, t)}{h(\mathbf{x}, t)} \tag{7.36}$$

**In simple words:** This is exactly Doob's $h$-transform applied to the generator. In continuous space, Doob's transform tilts the SDE drift. Here, it tilts the jump rates. The $h$-function $e^{-V_t(\mathbf{x})}$ encodes how "desirable" state $\mathbf{x}$ is at time $t$ — states where $V_t$ is small (cheap future cost) have large $h$ and attract more jumps toward them.

> **Note:** The exponential form $\mathbf{Q}_t^\star = \mathbf{Q}_t^0 e^{V_t(\mathbf{x}) - V_t(\mathbf{y})}$ is strikingly clean. In continuous space, the optimal drift shifts by $\nabla V_t$ (additive). In discrete space, the optimal generator scales by $e^{\Delta V}$ (multiplicative). This multiplicative structure is the signature of discrete SOC — it arises because the "noise" in CTMCs is the jump process itself, not additive Gaussian noise.

### Corollary 7.8: Hamilton-Jacobi-Bellman Equation

The value function satisfies the discrete HJB equation:

$$\partial_t V_t(\mathbf{x}) = \sum_{\mathbf{y} \neq \mathbf{x}} \mathbf{Q}_t^0(\mathbf{x}, \mathbf{y}) \left( e^{V_t(\mathbf{x}) - V_t(\mathbf{y})} - 1 \right) \tag{7.37}$$

which is **nonlinear** in $V_t$ due to the exponential. However, substituting $h = e^{-V_t}$ linearizes it:

$$\partial_t e^{-V_t(\mathbf{x})} = \sum_{\mathbf{y} \neq \mathbf{x}} \mathbf{Q}_t^0(\mathbf{x}, \mathbf{y}) \left( e^{-V_t(\mathbf{y})} - e^{-V_t(\mathbf{x})} \right) \tag{7.38}$$

**In simple words:** The nonlinear HJB for $V_t$ becomes a **linear** equation for $h_t = e^{-V_t}$. Compare: the right-hand side of (7.38) looks exactly like the Kolmogorov *backward* equation for $h_t$ under the reference generator $\mathbf{Q}_t^0$ — but with the sign pattern of the backward equation reversed. This is the discrete analog of the Hopf-Cole transform from Chapter 2 (Section 2.8): transforming a nonlinear PDE into a linear one by exponentiation.

> **Note:** This is a profound connection. The Hopf-Cole transform in continuous space converts the nonlinear HJB into the linear Feynman-Kac equation via $V = -\log h$. The exact same move works here in discrete space. The resulting linear equation (7.38) is the Kolmogorov backward equation for $h_t = e^{-V_t}$ under the reference generator — and we already know how to solve that (Lemma 7.2). So the full SOC problem in discrete space reduces to solving a linear backward equation, which is tractable.

### Proposition 7.9: Optimal Path Measure

The optimal marginal distribution takes the form:

$$p_t^\star(\mathbf{x}) = \frac{1}{Z_t} q_t(\mathbf{x})\, e^{-V_t(\mathbf{x})}, \qquad Z_t := \mathbb{E}_{\mathbf{x} \sim q_t}\left[e^{-V_t(\mathbf{x})}\right] \tag{7.39}$$

**In simple words:** The optimal distribution at time $t$ is the reference distribution $q_t$ reweighted by the "desirability" $e^{-V_t(\mathbf{x})}$ of each state. States with low value (cheap future cost) get upweighted; states with high value get downweighted. This is the discrete Schrödinger factorization — the optimal distribution decomposes into a forward factor ($q_t$) and a backward factor ($e^{-V_t}$).

**Proof sketch:** Verify that $p_t^\star(\mathbf{x}) = \frac{1}{Z_t} q_t(\mathbf{x}) e^{-V_t(\mathbf{x})}$ satisfies the Kolmogorov forward equation for the optimal generator $\mathbf{Q}_t^\star = \mathbf{Q}_t^0 e^{V_t(\mathbf{x}) - V_t(\mathbf{y})}$. Apply the forward equation for $q_t$ (under $\mathbf{Q}_t^0$) and the backward equation for $e^{-V_t}$ (from HJB Corollary 7.8). The cross-terms cancel, yielding exactly the forward equation for $p_t^\star$ under $\mathbf{Q}_t^\star$. Uniqueness of solutions to the forward equation then gives us $p_t^\star$. $\square$

### Proposition 7.10: Radon-Nikodym Derivative of Optimal vs. Reference

The likelihood ratio between the optimal process and the reference:

$$\frac{d\mathbb{P}^\star}{d\mathbb{Q}}(\mathbf{X}_{0:T}) = \frac{1}{Z_0} e^{-\Phi(\mathbf{X}_T)} \tag{Optimal RND}$$

**In simple words:** The probability of any trajectory under the optimal process, relative to the reference, depends *only on the terminal state* $\mathbf{X}_T$. Paths that end near the target (low terminal cost $\Phi(\mathbf{X}_T)$) are exponentially more likely under the optimal process. Paths that end far from the target are exponentially suppressed. All the intermediate states wash out — only the endpoint matters.

**Proof sketch:** Start from the RND formula (7.14), substitute the optimal generator $\mathbf{Q}_t^\star = \mathbf{Q}_t^0 e^{V_t(\mathbf{x}) - V_t(\mathbf{y})}$ and the optimal initial distribution $p_0^\star = \frac{1}{Z_0} q_0 e^{-V_0}$. The generator log-ratio sum telescopes across jump times, and the integral term cancels with the HJB equation. Everything collapses to $-V_T(\mathbf{X}_T) - \log Z_0 = -\Phi(\mathbf{X}_T) - \log Z_0$. $\square$

> **Note:** This result is stunning. The Radon-Nikodym derivative depends only on the terminal cost — not on the entire path. It's the discrete analog of the same result in continuous space (Chapter 3, Proposition 3.4). This is what makes the SOC formulation computationally tractable: you don't need to evaluate the likelihood of every intermediate jump. You just need the terminal loss. This is the core of why DDPM-style training works — the "signal" for adjusting the process all comes from the endpoint, not from intermediate states.

### Summary of the SOC Structure

**Section gist:** Section 7.3 builds the full stochastic optimal control theory for CTMCs, paralleling Chapter 3 exactly but in discrete state space. The optimal generator exponentially tilts reference jump rates toward low-cost states — the discrete analog of the continuous drift correction $\nabla \log p$. The value function satisfies a discrete HJB equation that linearizes via the Hopf-Cole substitution $h = e^{-V_t}$. The resulting optimal path measure has a beautiful Schrödinger-factored form, and the likelihood ratio versus the reference depends only on the terminal cost. These structural results are the foundation for the practical training objectives in Section 7.4.

---

The four propositions in Section 7.3 give a complete picture of the discrete SOC solution:

| Result | Formula | Intuition |
|--------|---------|-----------|
| Optimal generator | $\mathbf{Q}_t^\star = \mathbf{Q}_t^0 e^{V_t(\mathbf{x}) - V_t(\mathbf{y})}$ | Exponential tilting toward low-cost states |
| HJB equation | $\partial_t V_t(\mathbf{x}) = \sum_\mathbf{y} \mathbf{Q}_t^0(\mathbf{x},\mathbf{y})(e^{V_t(\mathbf{x})-V_t(\mathbf{y})} - 1)$ | Nonlinear backward PDE for the value function |
| Linearized HJB | $\partial_t e^{-V_t(\mathbf{x})} = \sum_\mathbf{y} \mathbf{Q}_t^0(\mathbf{x},\mathbf{y})(e^{-V_t(\mathbf{y})} - e^{-V_t(\mathbf{x})})$ | Hopf-Cole transform — now linear! |
| Optimal measure | $p_t^\star = \frac{1}{Z_t} q_t e^{-V_t}$ | Schrödinger factorization |
| Optimal RND | $\frac{d\mathbb{P}^\star}{d\mathbb{Q}} = \frac{1}{Z_0} e^{-\Phi(\mathbf{X}_T)}$ | Likelihood ratio depends only on terminal cost |

## 7.4. Discrete Schrödinger Bridges with Stochastic Optimal Control

*Prerequisite: Section 3.3.*

Section 7.4 translates the abstract SOC theory from 7.3 into concrete, differentiable training losses — the discrete analogs of the RE, CE, and log-variance objectives from Chapter 3.

### SB-SOC Problem Formulation

**Definition 7.11 (Discrete SB-SOC Objective).** The discrete SB can be cast as an SOC problem:

$$\inf_{\mathbb{P}^u} \mathbb{E}_{\mathbf{X}_{0:T}^u \sim \mathbb{P}^u} \left[ \int_0^T \sum_{\mathbf{y} \neq \mathbf{X}_t^u} C_t(\mathbf{X}_t^u, \mathbf{y})\, dt + \Phi(\mathbf{X}_T^u) \right], \quad \mathbf{X}_0^u \sim \pi_0 \tag{Discrete SB-SOC}$$

with running cost $C_t(\mathbf{x}, \mathbf{y}) = \left(\mathbf{Q}_t^u \log \frac{\mathbf{Q}_t^u}{\mathbf{Q}_t^0} - \mathbf{Q}_t^u + \mathbf{Q}_t^0\right)(\mathbf{x}, \mathbf{y})$ (pointwise KL between generators) and terminal cost $\Phi(\mathbf{x}) = \log \frac{q_T(\mathbf{x})}{\pi_T(\mathbf{x})}$ (log-density ratio at $T$).

**In simple words:** The running cost penalizes the controlled generator for deviating from the reference at each moment; the terminal cost penalizes the process for ending with the wrong distribution. Minimizing both together gives the Schrödinger bridge.

### Training Objectives

All three objectives mirror Chapter 3 (Section 3.3) exactly, adapted for the CTMC setting:

**Definition 7.12 (Discrete Relative Entropy Loss).** Minimize the KL from the controlled to the optimal process:

$$\mathcal{L}_{\mathrm{RE}}(\mathbf{Q}^u) = \mathbb{E}_{\mathbf{X}_{0:T}^u \sim \mathbb{P}^u} \left[ \underbrace{\int_0^T \sum_{\mathbf{y} \neq \mathbf{X}_t^u} \left(\mathbf{Q}_t^u \log \frac{\mathbf{Q}_t^u}{\mathbf{Q}_t^0} + \mathbf{Q}_t^0 - \mathbf{Q}_t^u\right)(\mathbf{X}_t^u, \mathbf{y})\, dt}_{\log \frac{d\mathbb{P}^u}{d\mathbb{Q}}} + \underbrace{V_T(\mathbf{X}_T^u) + \log Z_0}_{-\log \frac{d\mathbb{P}^\star}{d\mathbb{Q}}} \right] \tag{Discrete RE Loss}$$

**In simple words:** Sample trajectories from the current controlled process $\mathbb{P}^u$. For each trajectory, compute the log-ratio of its probability under $\mathbb{P}^u$ vs. the reference $\mathbb{Q}$ (using the discretized running cost), then add the terminal value $V_T(\mathbf{X}_T)$. Minimizing the expectation of this sum pushes $\mathbb{P}^u$ toward $\mathbb{P}^\star$. Requires backpropagation through the trajectory.

**Definition 7.13 (Cross-Entropy Objective).** Minimize the reverse KL (expectation under $\mathbb{P}^\star$, estimated using an importance-weighted proposal $\mathbb{P}^v$):

$$\mathcal{L}_{\mathrm{CE}}(\mathbf{Q}^u) = \frac{1}{Z} \mathbb{E}_{\mathbf{X}_{0:T}^v \sim \mathbb{P}^v} \left[ e^{W(\mathbf{X}_{0:T}^v)} \cdot \int_0^T \sum_{\mathbf{y} \neq \mathbf{X}_t^v} \left(\mathbf{Q}_t^0 \log \frac{\mathbf{Q}_t^0}{\mathbf{Q}_t^u} + \mathbf{Q}_t^u - \mathbf{Q}_t^0\right)(\mathbf{X}_t, \mathbf{y})\, dt \right] + C \tag{7.52}$$

where the importance weight $W(\mathbf{X}_{0:T}^v) = \log \frac{d\mathbb{P}^\star}{d\mathbb{P}^v}(\mathbf{X}_{0:T}^v)$ reweights proposal trajectories to approximate the expectation under $\mathbb{P}^\star$.

**Definition 7.14 (Log-Variance Loss).** Minimize the variance of the log-RND between controlled and optimal process:

$$\mathcal{L}_{\mathrm{LV}}(\mathbf{Q}^u) = \mathrm{Var}_{\mathbf{X}_{0:T}^v \sim \mathbb{P}^v} \left( \int_0^T \sum_{\mathbf{y} \neq \mathbf{X}_t^v} \left(\mathbf{Q}_t^u \log \frac{\mathbf{Q}_t^u}{\mathbf{Q}_t^0} + \mathbf{Q}_t^0 - \mathbf{Q}_t^u\right)(\mathbf{X}_t^v, \mathbf{y})\, dt + V_T(\mathbf{X}_T^v) + \log Z_0 \right) \tag{7.55}$$

**In simple words:** The log-variance is zero iff the quantity inside is constant across all trajectories — which happens iff $\mathbb{P}^u = \mathbb{P}^\star$. So minimizing the variance drives the controlled process to match the optimal one. It's more stable than the raw variance loss (which can have exploding gradients).

> **Note:** All three losses require evaluating the **discretized log-RND** along simulated trajectories. The key computational object is:
> $$\log \frac{d\mathbb{P}^u}{d\mathbb{Q}} = \sum_{k=0}^{K-1} \Delta t \left(\mathbf{Q}_{t_k}^u \log \frac{\mathbf{Q}_{t_k}^u}{\mathbf{Q}_{t_k}^0} + \mathbf{Q}_{t_k}^0 - \mathbf{Q}_{t_k}^u\right)(\mathbf{X}_{t_k}, \mathbf{X}_{t_{k+1}}) + \mathcal{O}(\Delta t^2)$$
> This is entirely computable from the trajectory and the generator values at each step. Contrast with continuous SBs, where you need to evaluate stochastic integrals (Itô integrals) along Brownian paths. Discrete trajectories are much simpler: you just sum over discrete time steps.

### Training Procedure

**Section gist:** Section 7.4 converts the discrete SOC theory into practical training objectives: the relative entropy loss (forward KL, requires backpropagation through trajectories), the cross-entropy loss (reverse KL, uses importance weighting), and the log-variance loss (variance of log-RNDs, most stable). All three share the same inner computation: the discretized log-RND summed over trajectory time steps. Training iterates between sampling trajectories and gradient steps on the generator.

---

The **Discrete SB-SOC Training Framework** iterates:

1. **Sample** discretized trajectories $(\mathbf{X}_{t_k}^v)_{k=0}^K$ using the proposal generator $\mathbf{Q}^v$ (typically $= \texttt{stopgrad}(\mathbf{Q}^u)$), or replay from a buffer $\mathcal{B}$.
2. **Evaluate** transition rates $\mathbf{Q}_{t_k}^0(\mathbf{X}_{t_k}, \mathbf{X}_{t_{k+1}})$ and $\mathbf{Q}_{t_k}^u(\mathbf{X}_{t_k}, \mathbf{X}_{t_{k+1}})$ at each step.
3. **Compute** the discretized log-RND and the chosen SOC loss $\mathcal{L}(\mathbf{Q}^u)$.
4. **Update** the parameterized generator via $\nabla_u \mathcal{L}(\mathbf{Q}^u)$.
5. **Repeat.**

> **Note:** The SOC framework is suited for settings where we can *evaluate* the target likelihood $\pi_T(\mathbf{x})$ but don't have *paired samples* from $(x_0, x_T)$. If we do have paired samples (or an OT coupling), the Markovian/reciprocal projection approach of Section 7.6 is more natural. This is the same tradeoff as in Chapter 6 for continuous SBs.

## 7.5. Discrete Markov and Reciprocal Projections

*Prerequisite: Section 4.5.*

### Setup and Motivation

Section 7.5 extends the Markovian and reciprocal projection theory from Chapter 4 to discrete CTMC state spaces. The goal is to build the discrete analog of the Iterative Markovian Fitting (IMF) algorithm from Section 6.3 — an alternating projection scheme that doesn't require backpropagating through trajectories.

Recall from Section 4.5 that the continuous SB can be solved by alternating between:
- **Markovian projection**: find the closest Markov process to a reciprocal process (in KL)
- **Reciprocal projection**: condition a Markov process on endpoint distributions to get a reciprocal bridge

$$\mathbb{M}^\star := \mathrm{proj}_{\mathcal{M}}(\Pi) = \arg\min_{\mathbb{M} \in \mathcal{M}} \mathrm{KL}(\Pi \| \mathbb{M}) \tag{Markovian Proj.}$$

$$\Pi^\star := \mathrm{proj}_{\mathcal{R}(\mathbb{Q})}(\mathbb{P}) = \int \mathbb{Q}_{\cdot|0,T}(\cdot|\mathbf{x}_0, \mathbf{x}_T)\, d\mathbb{M}_{0,T}(\mathbf{x}_0, \mathbf{x}_T) \tag{Reciprocal Proj.}$$

The key challenge in discrete space: CTMCs are characterized by generator matrices, not drifts and diffusion coefficients. So we need explicit formulas for the generators of projected processes.

**Notation table for Sections 7.5–7.6:**

| Notation | Meaning |
|----------|---------|
| $\mathbb{Q}$, $\mathbf{Q}_t^0(\mathbf{x},\mathbf{y})$ | Reference CTMC and its generator |
| $\mathbb{M}$ | Markov CTMC path measure |
| $\Pi$ | Reciprocal CTMC path measure in $\mathcal{R}(\mathbb{Q})$ |
| $\mathbb{M}^\star$ | Markovian projection of $\Pi$ |
| $\mathbf{Q}_t^{\mathbb{M}^\star}(\mathbf{x},\mathbf{y})$ | Generator of Markovian projection |
| $\Pi^\star$ | Reciprocal projection of $\mathbb{M}$ |
| $\Pi^{|0=\mathbf{x}_0|}$ | Reciprocal bridge conditioned on initial state $X_0 = \mathbf{x}_0$ |
| $\mathbf{Q}_t^0(\mathbf{x},\mathbf{y};\mathbf{x}_T)$ | Reference generator conditioned on terminal state $X_T = \mathbf{x}_T$ |
| $\hat{\mathbf{Q}}_t^0(\mathbf{x},\mathbf{y};\mathbf{x}_0)$ | Reverse-time reference generator conditioned on $X_0 = \mathbf{x}_0$ |

### Lemma 7.16: Endpoint-Conditioned Generator

The first key building block: if we condition the reference CTMC $\mathbb{Q}$ on a fixed terminal state $X_T = \mathbf{x}_T$, what generator does the conditioned process have?

**Lemma 7.16 (Conditional Generator Given Terminal State).** The reference CTMC $\mathbb{Q}$ conditioned on $X_T = \mathbf{x}_T$ is still Markov, with generator:

$$\mathbf{Q}_t^0(\mathbf{x}, \mathbf{y}; \mathbf{x}_T) = \mathbf{Q}_t^0(\mathbf{x}, \mathbf{y}) \frac{\mathbb{Q}_{T|t}(\mathbf{x}_T|\mathbf{y})}{\mathbb{Q}_{T|t}(\mathbf{x}_T|\mathbf{x})} - \mathbf{1}_{\mathbf{x}=\mathbf{y}} \sum_{\mathbf{z} \in \mathcal{X}} \mathbf{Q}_t^0(\mathbf{x}, \mathbf{z}) \frac{\mathbb{Q}_{T|t}(\mathbf{x}_T|\mathbf{z})}{\mathbb{Q}_{T|t}(\mathbf{x}_T|\mathbf{x})} \tag{7.58}$$

**In simple words:** The conditioned generator does two things to the reference:
1. **Off-diagonal** ($\mathbf{x} \neq \mathbf{y}$): it multiplies the jump rate from $\mathbf{x}$ to $\mathbf{y}$ by $\frac{\mathbb{Q}_{T|t}(\mathbf{x}_T|\mathbf{y})}{\mathbb{Q}_{T|t}(\mathbf{x}_T|\mathbf{x})}$ — the ratio of "how likely is $\mathbf{x}_T$ to be reached from $\mathbf{y}$" over "from $\mathbf{x}$". Jumps toward states that are better positioned to reach $\mathbf{x}_T$ get amplified.
2. **Diagonal**: adjust so rows still sum to zero.

This is the discrete Doob $h$-transform (Remark 7.7), with $h(\mathbf{x}) = \mathbb{Q}_{T|t}(\mathbf{x}_T|\mathbf{x})$. It's beautiful — the conditioned generator simply tilts jump rates by the likelihood ratio of reaching the target from each state.

**Proof:** Apply Bayes' rule to the conditioned transition kernel: $\mathbb{Q}_{t|s}^{|T=\mathbf{x}_T|}(\mathbf{y}|\mathbf{x}) = \frac{\mathbb{Q}_{t|s}(\mathbf{y}|\mathbf{x})\mathbb{Q}_{T|t}(\mathbf{x}_T|\mathbf{y})}{\mathbb{Q}_{T|s}(\mathbf{x}_T|\mathbf{x})}$. The generator is the time derivative of this at $s=t$. Apply the Kolmogorov forward and backward equations to the two resulting terms (from product rule), simplify using the zero-row-sum constraint. $\square$

> **Note:** This formula (7.58) is the discrete analog of the Doob $h$-transform for SDEs: $\mathbf{u}^\star = \mathbf{u} + \sigma \nabla \log p_{T|t}(\mathbf{x}_T|\mathbf{x})$. In continuous space, you add a log-gradient to the drift. In discrete space, you multiply jump rates by a likelihood ratio. The structure is the same — condition on endpoint, scale by future likelihood.

### Lemma 7.17: Conditioning a Reciprocal Process Gives a Markov Process

**Lemma 7.17.** If $\Pi \in \mathcal{R}(\mathbb{Q})$ is a reciprocal process and we condition on $X_0 = \mathbf{x}_0$, the resulting process $\Pi^{|0=\mathbf{x}_0|}$ is **Markov** with generator:

$$\mathbf{Q}_t^{\Pi^{|0=\mathbf{x}_0|}}(\mathbf{x}, \mathbf{y}) = \mathbb{E}_{\mathbf{x}_T \sim \Pi_{T|0,t}} \left[ \mathbf{Q}_t^0(\mathbf{x}, \mathbf{y}; \mathbf{x}_T) \mid X_0 = \mathbf{x}_0, X_t = \mathbf{x} \right] \tag{7.61}$$

And the KL divergence between $\Pi$ and any Markov measure $\mathbb{M}$ (with $\mathbb{M}_0 = \Pi_0$) factors as:

$$\mathrm{KL}(\Pi \| \mathbb{M}) = \mathbb{E}_{\Pi_0} \left[ \mathrm{KL}\left(\Pi^{|0=\mathbf{x}_0|} \| \mathbb{M}^{|0=\mathbf{x}_0|}\right) \right] \tag{7.62}$$

**In simple words:** The pinned-down reciprocal process (fixing the starting point $\mathbf{x}_0$) is Markov — its generator is just the expected endpoint-conditioned generator, averaging over possible terminal states $\mathbf{x}_T$ under the current belief $\Pi_{T|0,t}$. And KL between a reciprocal process and a Markov process is just the average (over starting states) of the KL between the conditioned processes — a factorization that makes optimization tractable.

> **Note:** This lemma is the discrete version of Proposition 4.11 from Chapter 4. The proof uses the reciprocal property to show that conditioning on $X_0 = \mathbf{x}_0$ removes the dependence on the entire past beyond the current state — giving the Markov property. This is the key structural result that allows the KL to decompose over starting states.

### Lemma 7.18: Generator of the Markovian Projection

**Lemma 7.18.** The Markovian projection $\mathbb{M}^\star = \mathrm{proj}_{\mathcal{M}}(\Pi)$ has generator:

$$\mathbf{Q}_t^{\mathbb{M}^\star}(\mathbf{x}, \mathbf{y}) = \mathbb{E}_{\mathbf{x}_T \sim \Pi_{T|t}} \left[ \mathbf{Q}_t^0(\mathbf{x}, \mathbf{y}; \mathbf{x}_T) \mid X_t = \mathbf{x} \right] \tag{Generator of Markovian Projection}$$

**In simple words:** The optimal Markov generator at state $\mathbf{x}$ and time $t$ is simply the average of the endpoint-conditioned reference generators $\mathbf{Q}_t^0(\mathbf{x}, \mathbf{y}; \mathbf{x}_T)$, weighted by the current belief about where the process will end up (the marginal distribution over $\mathbf{x}_T$ given the current state $\mathbf{x}$). Since Markov processes can't depend on the future, you "average out" the future endpoint to get the best purely-present generator.

**Intuition from the proof:** Using the law of total expectation, the generator can be written as:
$$\mathbf{Q}_t^{\mathbb{M}^\star}(\mathbf{x}, \mathbf{y}) = \mathbb{E}_{\Pi_{0|t}}\left[ \mathbf{Q}_t^{\Pi^{|0=\mathbf{x}_0|}}(\mathbf{x}, \mathbf{y}) \mid X_t = \mathbf{x} \right]$$
— the Markov generator is the average of conditioned-reciprocal generators, averaging over possible initial states $\mathbf{x}_0$. Optimality is proved by showing $\mathrm{KL}(\Pi\|\mathbb{M}^\star) - \mathrm{KL}(\Pi\|\mathbb{M}) = \mathrm{KL}(\mathbb{M}\|\mathbb{M}^\star) \geq 0$ for any $\mathbb{M}$, so $\mathbb{M}^\star$ is indeed the minimizer.

> **Note:** The generator of the Markovian projection has an elegant simulation-based interpretation: to sample a transition from $\mathbf{x}$ at time $t$, (1) sample a terminal state $\mathbf{x}_T$ from the current belief $\Pi_{T|t}(\cdot|\mathbf{x})$, (2) use the endpoint-conditioned reference generator $\mathbf{Q}_t^0(\mathbf{x},\cdot;\mathbf{x}_T)$ to make the transition. This is the discrete analog of the "bridge matching" idea — draw a future endpoint, then transition toward it according to the reference bridge dynamics. This makes the Markovian projection directly implementable in practice.

### Definition 7.19: Reverse-Time Markovian Projection

**Section gist:** Section 7.5 derives the explicit generators for the Markovian and reciprocal projections in discrete CTMC space. The key result is Lemma 7.18: the Markovian projection of a reciprocal process has a generator that is simply the average endpoint-conditioned reference generator, weighted by the current belief about the terminal state. The proof uses Lemma 7.16 (conditioning the reference on a terminal state gives an $h$-transformed generator) and Lemma 7.17 (conditioning a reciprocal process on its start gives a Markov process, and the KL factors). The reverse-time version (Definition 7.19) works symmetrically. These generators are the building blocks of the DDSBM training algorithm in Section 7.6.

---

To reduce error accumulation during IMF (forward simulation can miss the target), Section 7.5 also defines the **reverse-time Markovian projection** $\hat{\mathbb{M}}^\star$ for CTMCs.

The reverse-time generator of the reference process conditioned on initial state $X_0 = \mathbf{x}_0$ is:

$$\hat{Q}_t^0(\mathbf{x}, \mathbf{y}; \mathbf{x}_0) = \mathbf{Q}_{T-t}^0(\mathbf{x}, \mathbf{y}) \frac{\mathbb{Q}_{T-t|0}(\mathbf{y}|\mathbf{x}_0)}{\mathbb{Q}_{T-t|0}(\mathbf{x}|\mathbf{x}_0)} - \mathbf{1}_{\mathbf{x}=\mathbf{y}} \sum_{\mathbf{z}} \mathbf{Q}_{T-t}^0(\mathbf{z}, \mathbf{x}) \frac{\mathbb{Q}_{T-t|0}(\mathbf{z}|\mathbf{x}_0)}{\mathbb{Q}_{T-t|0}(\mathbf{y}|\mathbf{x}_0)} \tag{7.77}$$

And the reverse-time Markovian projection generator averages this over initial states:

$$\hat{\mathbf{Q}}_t^{\mathbb{M}^\star}(\mathbf{x}, \mathbf{y}) = \mathbb{E}_{\mathbf{x}_0 \sim \mathbb{Q}_{0|t}(\cdot|\mathbf{x})} \left[ \hat{Q}_t^0(\mathbf{x}, \mathbf{y}; \mathbf{x}_0) \mid \tilde{X}_t = \mathbf{x} \right] \tag{Reverse-Time Markov Generator}$$

**In simple words:** The reverse-time projection does the same thing as the forward-time one, but in reverse: condition the reference generator on the *initial* state rather than the *terminal* state, and average out over possible initial states. This gives a process that runs from $T$ to $0$, matching $\pi_T$ at the start and $\pi_0$ at the end.

**Proof sketch:** The proof mirrors the forward-time case exactly (Lemmas 7.16–7.18), but on the time-reversed CTMC $\tilde{X}_t := X_{T-t}$. The probability of a path is the same under time reversal, so all the same KL structure applies. $\square$

> **Note:** The forward and reverse Markovian projections together form the two "legs" of the IMF algorithm for discrete space. The forward projection matches $\pi_0$ (by starting correctly) but may not hit $\pi_T$. The reverse projection matches $\pi_T$ (by ending correctly) but may not start at $\pi_0$. Alternating between them converges to the SB. This is exactly the structure of the DDSBM algorithm in Section 7.6.

## 7.6. Discrete Diffusion Schrödinger Bridge Matching (DDSBM)

*Prerequisite: Sections 4.5, 6.3.*

### The Algorithm

**Discrete Diffusion Schrödinger Bridge Matching (DDSBM)** [Kim et al., 2024] is the discrete analog of the continuous IMF algorithm from Section 6.3. It alternates between forward and backward Markovian projections, each followed by a reciprocal projection, converging to the discrete SB $\mathbb{P}^\star$.

Initialize: $\Pi^0 := \pi_{0,T} \mathbb{Q}_{\cdot|0,T}$ (sample endpoint pairs from data, connect with reference bridges).

**Each IMF iteration** (starting from reciprocal $\Pi^{2n}$):

**Step 1a — Forward Markovian Projection:** Find $\mathbb{M}^{2n+1} := \mathrm{proj}_{\mathcal{M}}(\Pi^{2n})$ by minimizing:

$$\mathcal{L}_{\mathrm{DDSBM}}(\theta) := \mathrm{KL}(\Pi^{2n} \| \mathbb{M}^\theta) = \int_0^T \mathbb{E}_{\Pi^{2n}_{t,T}} \left[ \sum_{\mathbf{y} \neq \mathbf{X}_t} \mathbf{Q}_t^{\mathbb{Q}_{|T}} \log \frac{\mathbf{Q}_t^{\mathbb{Q}_{|T}}}{\mathbf{Q}_t^{\mathbb{M}^\theta}}(\mathbf{X}_t, \mathbf{y}) + (\mathbf{Q}_t^{\mathbb{Q}_{|T}} - \mathbf{Q}_t^{\mathbb{M}^\theta})(\mathbf{X}_t, \mathbf{X}_t) \right] dt \tag{7.80}$$

*How to sample from $\Pi^{2n}$:* Simulate the reverse Markov generator $\mathbb{M}^\phi$ to get endpoints $(\mathbf{x}_0, \mathbf{x}_T) \sim \mathbb{M}^\phi_{0,T}$, then sample bridge paths $\mathbf{X}_t \sim \mathbb{Q}(\cdot | \mathbf{x}_0, \mathbf{x}_T)$ from the reference conditional.

*How to compute the generator target:* At each $\mathbf{X}_t$, condition the reference generator on the known endpoint $\mathbf{X}_T = \mathbf{x}_T$ (using Lemma 7.16):
$$\mathbf{Q}_t^{\mathbb{Q}_{|T}}(\mathbf{X}_t, \mathbf{y}) = \mathbb{E}_{X_T \sim \Pi_{T|0,t}} \left[ \mathbf{Q}_t^0(\mathbf{X}_t, \mathbf{y}; X_T) \mid \mathbf{X}_t, \mathbf{X}_0 \right] \tag{7.81}$$

**In simple words:** In each forward step, sample trajectories by (1) using the reverse model to generate endpoint pairs, (2) connecting them with reference bridge paths. For each sampled bridge, compute the "ground truth" generator (endpoint-conditioned reference generator) and train the forward model $\mathbb{M}^\theta$ to match it, minimizing the KL between generators.

**Step 1b — Forward Reciprocal Projection:** Define $\Pi^{2n+1} := \mathbb{M}^\theta_{0,T} \mathbb{Q}_{\cdot|0,T}$.

**In simple words:** Mix bridges from the reference under the endpoint distribution of the newly trained forward model. This re-establishes the reciprocal structure.

**Step 2a — Reverse Markovian Projection:** Find $\mathbb{M}^{2n+2} := \mathrm{proj}_{\mathcal{M}}(\Pi^{2n+1})$ by minimizing the analogous reverse-time KL:

$$\mathcal{L}_{\mathrm{DDSBM}}(\phi) := \mathrm{KL}(\Pi^{2n+1} \| \mathbb{M}^\phi) = \int_0^T \mathbb{E}_{\Pi^{2n+1}_{0,t}} \left[ \sum_{\mathbf{y} \neq \mathbf{X}_t} \tilde{\mathbf{Q}}_t^{\mathbb{Q}_{|0}} \log \frac{\tilde{\mathbf{Q}}_t^{\mathbb{Q}_{|0}}}{\tilde{\mathbf{Q}}_t^{\mathbb{M}^\phi}}(\mathbf{X}_t, \mathbf{y}) + (\tilde{\mathbf{Q}}_t^{\mathbb{Q}_{|0}} - \tilde{\mathbf{Q}}_t^{\mathbb{M}^\phi})(\mathbf{X}_t, \mathbf{X}_t) \right] dt \tag{7.83}$$

*How to sample from $\Pi^{2n+1}$:* Simulate the forward Markov generator $\mathbb{M}^\theta$ to get endpoints, then sample reference bridge paths. The reverse-time generator target conditions on $\mathbf{X}_0 = \mathbf{x}_0$ (using Definition 7.19).

**Step 2b — Reverse Reciprocal Projection:** Define $\Pi^{2n+2} := \mathbb{M}^\phi_{0,T} \mathbb{Q}_{\cdot|0,T}$.

> **Note:** The two-model structure (forward $\theta$ + reverse $\phi$) is the same as in continuous DSBM (Section 6.3). The forward model matches $\pi_0$ correctly but may drift from $\pi_T$; the reverse model matches $\pi_T$ correctly but may drift from $\pi_0$. Alternating between them forces both constraints to be satisfied simultaneously, with convergence proven by monotonically decreasing KL to $\mathbb{P}^\star$.

### Why Reference Bridges Are the Core Primitive

The entire DDSBM algorithm rests on one key subroutine: **sampling from the reference bridge** $\mathbb{Q}(\cdot|\mathbf{x}_0, \mathbf{x}_T)$. This is the conditional reference CTMC given both endpoints. For the uniform reference generator, this is computable in closed form (it's a CTMC conditioned to start at $\mathbf{x}_0$ and end at $\mathbf{x}_T$, with rates tilted by Lemma 7.16). For more structured reference generators (e.g., pretrained language models), efficient sampling from conditional bridges is the main computational bottleneck.

> **Note:** This is the discrete analog of the observation in Section 6.3 that continuous DSBM requires sampling from the reference SDE bridge $\mathbb{Q}(\cdot|\mathbf{x}_0, \mathbf{x}_T)$. For Brownian motion, this is just a Brownian bridge and is trivial to sample. For CTMCs with uniform generators, the discrete bridge is also tractable. This tractability of the reference bridge is what makes the whole IMF-style training feasible.

### Remark 7.20: DDSBM vs. Discrete SB-SOC

**Section gist:** DDSBM is the discrete analog of the continuous DSBM algorithm from Section 6.3. It alternates between learning a forward Markov generator (by training it to match the endpoint-conditioned reference generator along reference bridge paths) and a reverse Markov generator (symmetrically). Each step is a simple regression problem. Convergence follows by the same alternating projection argument as in the continuous case. The main primitive needed is sampling from the reference conditional bridge $\mathbb{Q}(\cdot|\mathbf{x}_0, \mathbf{x}_T)$.

---

| | **Discrete SB-SOC** (Section 7.4) | **DDSBM** (Section 7.6) |
|--|-----------------------------------|------------------------|
| **Data needed** | Can evaluate $\pi_T(\mathbf{x})$ (no samples needed) | Samples from both $\pi_0$ and $\pi_T$ |
| **Training signal** | Log-RND of simulated trajectories | KL between generators (bridge-based) |
| **Gradient** | Backpropagation through trajectories | Regression against generator target |
| **Reference bridge** | Not needed | Required |
| **Use case** | Reward-tilted or temperature-annealed targets | Paired data or OT-coupled samples |

> **Note:** The SOC approach is more general — it can handle targets defined only by a likelihood function, not paired samples. But it requires expensive trajectory simulation and backpropagation through stochastic processes. DDSBM is simpler to train (it's essentially just a regression problem for each generator), but it requires access to both marginal distributions as sample sets. In practice for discrete generative modeling (text, graphs), you typically have paired samples, so DDSBM is the more natural choice.

## 7.7. Closing Remarks

**Section gist:** Chapter 7 is essentially a translation guide: it takes every continuous-space SB concept (Chapters 1–6) and finds its discrete-space counterpart. CTMCs replace SDEs; the Kolmogorov equations replace Fokker-Planck/Feynman-Kac; multiplicative generator tilting replaces additive drift correction. The resulting theory is just as complete and principled as the continuous one, opening up Schrödinger bridge methods for text, graphs, and other discrete data.

---

Chapter 7 has shown that the Schrödinger bridge framework extends naturally from continuous diffusion processes to discrete jump processes on finite state spaces. The key conceptual replacements are:

| Continuous (Chapters 1–6) | Discrete (Chapter 7) |
|--------------------------|---------------------|
| SDE with drift $\mathbf{u}_t$ | CTMC with generator $\mathbf{Q}_t^u$ |
| Fokker-Planck equation | Kolmogorov forward equation |
| Feynman-Kac / backward heat equation | Kolmogorov backward equation |
| Score function $\nabla \log p_t$ | Jump rate ratio (discrete "score") |
| Girsanov theorem (log-RND via Itô integral) | CTMC Radon-Nikodym (log-ratio at jump events + compensator) |
| HJB equation (additive drift correction) | Discrete HJB (multiplicative generator tilting) |
| Doob $h$-transform for SDEs | Doob $h$-transform for CTMCs |
| DSBM (continuous IMF) | DDSBM (discrete IMF) |

Two complete solution frameworks were developed: **Discrete SB-SOC** (for unknown targets, needs likelihood evaluation) and **DDSBM** (for known paired samples, via alternating projections). Both converge to the same discrete Schrödinger bridge $\mathbb{P}^\star$.

With this chapter, all the core mathematical machinery of Schrödinger bridges has been built — in both continuous and discrete domains. Chapter 8 applies these ideas to three concrete scientific problems: data translation (unpaired domain-to-domain mapping), single-cell trajectory modeling, and sampling from Boltzmann distributions.

