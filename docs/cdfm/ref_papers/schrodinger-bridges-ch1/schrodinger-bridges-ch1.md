---
title: 'Foundations of Schrödinger Bridges for Generative Modeling — Chapter 1: The Static Schrödinger Bridge Problem'
slug: schrodinger-bridges-ch1
type: paper
year: 2026
venue: arXiv preprint
tags:
- schrodinger-bridges
- optimal-transport
- generative-modeling
- flow-matching
- diffusion-models
- stochastic-processes
depth: 2.5
source_file: raw/schrodinger-bridges-ocr/schrodinger-bridges-sec1.md
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
## 0. Overview and Context

**Section gist:** Modern generative models are really asking: "How do I transform random noise into a realistic image, smoothly and efficiently?" Schrödinger bridges answer this question with a beautiful mathematical framework borrowed from physics and optimal transport. Chapter 1 lays the static foundation — no time, no dynamics yet, just: given two snapshots of the world (two probability distributions), what is the most "natural" coupling between them?

---

![[2603.18992v1_p1_1.jpeg|600]]
*Cover figure: A visual representation of the Schrödinger bridge framework — connecting a source distribution (left) to a target distribution (right) through a cloud of stochastic trajectories, the central object of this book.*

This is Chapter 1 of a 220-page textbook/guide by Sophia Tang (UPenn) titled *Foundations of Schrödinger Bridges for Generative Modeling*. It is self-contained and requires no prior background in stochastic calculus or optimal transport — all necessary theory is built from scratch. The full guide covers 9 chapters, from the static Schrödinger bridge problem to discrete state spaces and applications like single-cell dynamics and Boltzmann sampling.

**The central unifying idea** of the entire guide: modern generative models — diffusion models, flow matching, score-based models — are all doing essentially the same thing: finding an *optimal stochastic path* between a simple source distribution (like Gaussian noise) and a complex target distribution (like real images). Schrödinger bridges are the mathematical framework that makes this precise. They say: among all stochastic processes that have the right starting and ending distributions, find the one that deviates *minimally* from some reference process. This is entropy-regularized optimal transport, and it turns out to unify a huge swath of the generative modeling literature.

**Why this matters:** The SB framework gives you a principled way to go beyond the standard "Gaussian noise → data" setup. You can bridge *any* two distributions, incorporate domain knowledge via the reference process, and get theoretically-grounded training objectives. This is the deep theory behind things like I2SB (image-to-image diffusion), OT-flow-matching, and DSBM.

**Chapter 1 road map:**
- 1.1: Start with the classical Monge/Kantorovich optimal transport problem — how do you move mass from one distribution to another as cheaply as possible?
- 1.2: Add entropy to the picture — what does KL divergence measure, and why is entropy regularization useful?
- 1.3: The entropic OT problem — regularize OT with entropy to get a unique, smooth solution
- 1.4: The static Schrödinger bridge — the main result of this chapter, connecting the EOT problem to its elegant dual form via Schrödinger potentials
- 1.5: Sinkhorn's algorithm — the practical iterative algorithm for actually *computing* the static SB
- 1.6: Closing remarks

## 1. Notation

**Section gist:** Notation is just bookkeeping. The two things to anchor on: (1) $Q$ is the reference process — nature's default dynamics; (2) $P^*$ is the optimal bridge — the most "natural" stochastic process connecting your source and target distributions. The entire guide is about characterizing $P^*$ and learning to compute it.

---

Before diving in, here are the key notational conventions used throughout the entire guide. This is a reference section — don't try to memorize it. Come back when you hit an unfamiliar symbol.

**Two key terms to keep straight from the start:**
- **Control drift** $\sigma_t \mathbf{u}(\mathbf{x}, t)$: an *added* term on top of the reference dynamics, scaled by the diffusion coefficient. Think of it as the "steering wheel" — how much you're pushing the process away from its natural (reference) behavior.
- **Velocity field** $\mathbf{v}(\mathbf{x}, t)$: the *entire* non-diffusion term in an SDE (reference drift + control drift combined). Think of it as the total force on a particle at position $\mathbf{x}$ and time $t$.

**Process notation:** When the guide wants to emphasize that a path was generated under a specific control drift $\mathbf{u}$, it writes $X_{0:T}^u = (X_t)_{t \in [0,T]}^u$. When the control is clear from context, the superscript is dropped.

**Key symbols to know:**

| Category | Symbol | What it means |
|---|---|---|
| **Divergence** | $\text{KL}(\cdot \| \cdot)$ | KL divergence — how different two distributions are |
| **Operators** | $\nabla$, $\nabla \cdot$, $\Delta$ | gradient, divergence, Laplacian |
| **State spaces** | $\mathcal{X}, \mathcal{Y}$ | source and target spaces; $\mathbb{R}^d$ is the $d$-dim real space |
| **Path space** | $C([0,T]; \mathbb{R}^d)$ | space of all continuous paths over time interval $[0,T]$ |
| **Marginals** | $p_t, p_0, p_T$ | density of the *controlled* process at time $t$, start, end |
| **Reference marginals** | $q_t, q_0, q_T$ | density of the *reference* (uncontrolled) process |
| **Constraints** | $\pi_0, \pi_T$ | the distributions we want to hit at start and end |
| **Coupling** | $\pi_{0,T}$ | joint distribution over (start, end) pairs |
| **Path measures** | $P, Q$ | $Q$ is the reference process; $P^*$ is the optimal SB process |
| **Bridges** | $\Pi$ | mixture of conditional bridges under the reference process |
| **Potentials** | $\varphi_t(x), \hat{\varphi}_t(x)$ | forward/backward Schrödinger potentials (time-dependent functions) |
| **Drift** | $u(x,t)$, $u^*(x,t)$ | control drift and its optimal version |
| **Value fn** | $V_t(x)$ | optimal cost-to-go in stochastic optimal control |
| **Diffusion** | $\sigma_t$ | scalar diffusion coefficient (how much randomness is injected) |
| **Transport cost** | $c(x,y)$ | cost of moving mass from $x$ to $y$ (Section 1 only) |

> **Note:** The distinction between $P$ (controlled path measure) and $Q$ (reference path measure) is *the* central distinction in this whole book. $Q$ is what your process does naturally — like Brownian motion. $P^*$ is what you *want* it to do — move from source to target. The Schrödinger bridge is the process that gets from $Q$ to $P^*$ with the least "effort" (measured by KL divergence). Everything else is built on this foundation.

## 2. The Static Schrödinger Bridge Problem

### 2.1. The Optimal Mass Transport Problem

**Section gist:** The OMT problem asks: what is the cheapest way to rearrange one probability distribution into another? Monge's version requires each point to go to exactly one destination (deterministic map), which sometimes has no solution. Kantorovich's version allows probabilistic assignments (couplings), which always has a solution, but the solution is still often too "spiky." To get smooth, probabilistic couplings good for generative modeling, we need to add entropy regularization — the topic of the next two sections.

---

The Schrödinger bridge problem has its intellectual roots in a much older question: the **Optimal Mass Transport (OMT)** problem. Before we can understand why Schrödinger bridges are interesting, we need to understand what OMT is, what its limitations are, and why entropy regularization fixes them.

**Setup:** You have two probability distributions, $\pi_0 \in \mathcal{P}(\mathcal{X})$ (a "source") and $\pi_T \in \mathcal{P}(\mathcal{Y})$ (a "target"), and a cost function $c(\mathbf{x}, \mathbf{y}): \mathcal{X} \times \mathcal{Y} \to \mathbb{R}$ that says how expensive it is to move a grain of mass from location $\mathbf{x}$ to location $\mathbf{y}$. The OMT problem asks: **what is the cheapest way to rearrange $\pi_0$ into $\pi_T$?**

**Monge's formulation (1781):** Find a deterministic map $M: \mathcal{X} \to \mathcal{Y}$ — a function that sends each point $\mathbf{x}$ in the source to a single destination $M(\mathbf{x})$ in the target — such that the mass is correctly transported (i.e., $M_\# \pi_0 = \pi_T$, the pushforward of $\pi_0$ through $M$ equals $\pi_T$) and the total cost is minimized.

The space of valid transport maps is:

$$\mathcal{T}(\pi_0, \pi_T) = \{M: \mathcal{X} \to \mathcal{Y} \mid M_\# \pi_0 = \pi_T\} \tag{1.1}$$

**In simple words:** $\mathcal{T}(\pi_0, \pi_T)$ is the set of all ways you could assign each grain of mass in $\pi_0$ to exactly one destination in $\pi_T$, such that the destinations collectively form $\pi_T$. Think of it like: every grain of sand in a pile (= $\pi_0$) gets exactly one destination on the beach (= $\pi_T$). The map $M$ tells each grain where to go.

**Definition 1.1 (Monge's OMT Problem):** Given $\pi_0 \in \mathcal{P}(\mathcal{X})$, $\pi_T \in \mathcal{P}(\mathcal{Y})$, and cost $c: \mathcal{X} \times \mathcal{Y} \to \mathbb{R}$, find:

$$\inf_{M \in \mathcal{T}(\pi_0, \pi_T)} \left\{ \int_\mathcal{X} c(\mathbf{x}, M(\mathbf{x})) \, d\pi_0(\mathbf{x}) \;\middle|\; M: \mathcal{X} \to \mathcal{Y},\; M_\# \pi_0 = \pi_T \right\} \tag{Monge's OMT}$$

**In simple words:** This integral computes the *average* cost of the map $M$ — for each source point $\mathbf{x}$ (weighted by how much mass is there, $d\pi_0(\mathbf{x})$), we pay $c(\mathbf{x}, M(\mathbf{x}))$ to ship it to its destination. We want to find the map $M$ that makes this total cost as small as possible.

> **Note:** This is a beautiful and ancient problem (Gaspard Monge posed it in 1781, originally about moving soil for earthworks). But it has a serious flaw: it *forces* each grain of mass to go to exactly one destination. This makes it **ill-posed** when the source is a point mass (Dirac delta at one location) and the target is spread across two locations — you simply cannot map one point to two destinations with a deterministic function. The space $\mathcal{T}(\pi_0, \pi_T)$ is *empty* in this case, and the infimum is over an empty set. Kantorovich's insight was to relax this.

**Kantorovich's formulation (1942):** Instead of a deterministic map, allow a *probabilistic coupling* $\pi_{0,T} \in \mathcal{P}(\mathcal{X} \times \mathcal{Y})$ — a joint distribution over (source, target) pairs. The constraints are just that the marginals match: the $\mathcal{X}$-marginal of $\pi_{0,T}$ equals $\pi_0$, and the $\mathcal{Y}$-marginal equals $\pi_T$.

$$\Pi(\pi_0, \pi_T) = \left\{ \pi_{0,T} \in \mathcal{P}(\mathcal{X} \times \mathcal{Y}) \;\middle|\; (\text{proj}_\mathcal{X})_\# \pi_{0,T} = \pi_0, \; (\text{proj}_\mathcal{Y})_\# \pi_{0,T} = \pi_T \right\} \tag{1.2}$$

**In simple words:** $\Pi(\pi_0, \pi_T)$ is the set of all *joint distributions* over (source point, destination point) pairs such that, if you marginalize out the destination, you get $\pi_0$; and if you marginalize out the source, you get $\pi_T$. Crucially, this space is *never empty* — the product measure $\pi_0 \otimes \pi_T$ always lives here (it just says "pick source and destination independently," which is valid but usually expensive).

**Definition 1.2 (Kantorovich's OMT Problem):** Find the optimal coupling $\pi_{0,T}^*$ minimizing:

$$\inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \left\{ \int_{\mathcal{X} \times \mathcal{Y}} c(\mathbf{x}, \mathbf{y}) \, d\pi_{0,T}(\mathbf{x}, \mathbf{y}) \right\} \tag{Kantorovich's OMT}$$

**In simple words:** Instead of assigning each grain of sand to exactly one destination, now each grain is allowed to "split" probabilistically across multiple destinations. The coupling $\pi_{0,T}(\mathbf{x}, \mathbf{y})$ tells you: given that a grain is at $\mathbf{x}$, what's the distribution over its possible destinations $\mathbf{y}$? We optimize over all such probabilistic assignments, finding the one that minimizes expected total cost. This is a *linear program* in $\pi_{0,T}$, so it always has a solution.

![[2603.18992v1_p12_1.jpeg|600]]
*Figure 1: Illustration of KL divergence $\text{KL}(p \| q)$ between two 1D distributions $p$ and $q$. The left shows the distributions separately; the right shows the signed pointwise contribution $p \log \frac{dp}{dq}$ — the integral of this yields the KL divergence. This figure is here as a preview of the entropy tools introduced in Section 1.2, which will be used to regularize the OMT problem.*

> **Note:** Although Figure 1 appears here in the book, it's really a preview of Section 1.2's content (KL divergence). The book is telling you: the next step is to take Kantorovich's OMT and add an entropy regularizer to it. That regularizer is the KL divergence.

**The remaining problem with Kantorovich:** While the Kantorovich formulation always has a solution (no ill-posedness), the solution tends to be *deterministic* and *sparse* — for each source point $\mathbf{x}$, the optimal coupling $\pi_{0,T}^*(\mathbf{x}, \cdot)$ concentrates on very few target points. This is fine for pure transport, but for generative modeling we want *smooth* couplings that look like proper probability distributions, not delta masses. This is exactly where entropy regularization enters — it will smooth the coupling by penalizing sharp, concentrated solutions.

### 2.2. Entropy on Probability Spaces

**Section gist:** KL divergence measures how "different" two probability distributions are — specifically, how surprised you'd be if you assumed the world followed $q$ but it actually follows $p$. It's asymmetric, always non-negative, and zero only when the two distributions match. The chain rule decomposes KL of a joint into marginal KL plus expected conditional KL. The data processing inequality says that passing two distributions through the same noisy channel can only bring them closer together, never further apart. These are the mathematical tools we'll use to regularize optimal transport and define the Schrödinger bridge.

---

Before we can regularize OMT, we need the main tool: KL divergence. This section establishes its definition and two key structural properties that will be used repeatedly throughout the book.

**Definition 1.3 (KL Divergence / Relative Entropy):** For two probability measures $p, q \in \mathcal{P}(\mathcal{X})$:

$$\text{KL}(p \| q) := \begin{cases} \mathbb{E}_p \left[ \log \frac{dp}{dq} \right] & \text{if } q \ll p \\ \infty & \text{if } q \not\ll p \end{cases} \tag{1.3}$$

**In simple words:** $\text{KL}(p \| q)$ measures "how surprised you'd be if you expected the world to follow $q$, but it actually follows $p$." More precisely, $\frac{dp}{dq}(\mathbf{x})$ is the ratio of the probability densities at each point $\mathbf{x}$ — a large ratio means $p$ assigns much more probability to $\mathbf{x}$ than $q$ does. Taking the log of this ratio and averaging over where $p$ actually puts its mass gives you the KL divergence. The condition $q \ll p$ ("$q$ is absolutely continuous with respect to $p$") means: anywhere $p$ is zero, $q$ must also be zero. If $q$ puts mass somewhere $p$ doesn't, you'd need to take $\log 0$, which is $-\infty$, and the whole expression blows up to $+\infty$.

**Three key properties to internalize:**
1. **Non-negative:** $\text{KL}(p \| q) \geq 0$, with equality iff $p = q$ everywhere.
2. **Asymmetric:** $\text{KL}(p \| q) \neq \text{KL}(q \| p)$ in general. "$\text{KL}(p \| q)$" = "how well does $q$ approximate $p$?" This is a *directed* divergence. The direction matters for what gets penalized.
3. **Zero iff equal:** It equals zero exactly when $p$ and $q$ are the same distribution.

> **Note:** The asymmetry of KL divergence is not a bug — it's a feature that will be crucial later. When we write $\text{KL}(P \| Q)$ for path measures (where $P$ is the controlled process and $Q$ is the reference), we're asking "how much does the optimal process deviate from the reference?" That's the quantity we want to minimize. The choice of direction encodes a specific optimization philosophy.

**Lemma 1.4 (Chain Rule of KL Divergences):** For joint measures $\pi_{X,Y}, \pi'_{X,Y} \in \mathcal{P}(\mathcal{X} \times \mathcal{Y})$ with $\mathcal{X}$-marginals $\pi_X, \pi'_X$ and conditional distributions $\pi_{Y|X}, \pi'_{Y|X}$:

$$\text{KL}(\pi_{X,Y} \| \pi'_{X,Y}) = \text{KL}(\pi_X \| \pi'_X) + \mathbb{E}_{\mathbf{x} \sim \pi_X}\left[ \text{KL}(\pi_{Y|X}(\cdot|\mathbf{x}) \| \pi'_{Y|X}(\cdot|\mathbf{x})) \right] \tag{1.4}$$

**In simple words:** The KL divergence of a joint distribution splits cleanly into two pieces: (1) how different are the two distributions' marginal views of $X$ (the first term), plus (2) on average over $X$, how different are the conditional distributions of $Y$ given $X$ (the second term). This is exactly analogous to the chain rule of probability: $\log P(X, Y) = \log P(X) + \log P(Y|X)$, but for KL divergences.

**Proof sketch:** Use the factorization $\frac{d\pi_{X,Y}}{d\pi'_{X,Y}} = \frac{d\pi_X}{d\pi'_X} \cdot \frac{d\pi_{Y|X}}{d\pi'_{Y|X}}$, take the log, and split the integral over $\mathcal{X} \times \mathcal{Y}$ into separate integrals over $\mathcal{X}$ and over $\mathcal{Y}$ given $\mathcal{X}$.

> **Note:** This chain rule will be used heavily in Chapter 2 when we decompose the KL divergence between *path* measures. A path from time 0 to time $T$ can be thought of as a joint measure over all time steps, and the chain rule lets us decompose it step-by-step — which is the key to deriving training objectives for diffusion and flow models.

**Lemma 1.5 (Data Processing Inequality):** Given $p, q \in \mathcal{P}(\mathcal{X})$ and a Markov kernel $\mathcal{K}: \mathcal{X} \to \mathcal{P}(\mathcal{Y})$ (a stochastic map that takes each point $\mathbf{x}$ and outputs a distribution over $\mathcal{Y}$), define:

$$\tilde{q}(\mathbf{y}) := \int_\mathcal{X} q(\mathbf{x}) \mathcal{K}(\mathbf{x}, \mathbf{y}) \, d\mathbf{x}, \qquad \tilde{p}(\mathbf{y}) := \int_\mathcal{X} p(\mathbf{x}) \mathcal{K}(\mathbf{x}, \mathbf{y}) \, d\mathbf{x} \tag{1.5}$$

Then: $\text{KL}(\tilde{p} \| \tilde{q}) \leq \text{KL}(p \| q)$.

**In simple words:** $\tilde{p}$ and $\tilde{q}$ are what you get after passing $p$ and $q$ through the same noisy channel $\mathcal{K}$ (e.g., adding noise, marginalizing out some variables). The data processing inequality says: **you can only lose information** by processing data — you can never increase the distinguishability between two distributions by applying the same operation to both. After passing through $\mathcal{K}$, $\tilde{p}$ and $\tilde{q}$ are at most as different as $p$ and $q$ were before.

**Proof:** Construct joint measures $P(d\mathbf{x}, d\mathbf{y}) := p(d\mathbf{x})\mathcal{K}(\mathbf{x}, d\mathbf{y})$ and $Q(d\mathbf{x}, d\mathbf{y}) := q(d\mathbf{x})\mathcal{K}(\mathbf{x}, d\mathbf{y})$.

Apply the chain rule (Lemma 1.4) to the joint measures, decomposing over $\mathcal{Y}$-marginals and $\mathcal{X}|\mathcal{Y}$ conditionals:

$$\text{KL}(P \| Q) = \text{KL}(\tilde{p} \| \tilde{q}) + \underbrace{\mathbb{E}_{\tilde{p}}[\text{KL}(P_{X|Y} \| Q_{X|Y})]}_{\geq 0} \geq \text{KL}(\tilde{p} \| \tilde{q}) \tag{1.8}$$

Then show that $\text{KL}(P \| Q) = \text{KL}(p \| q)$ because $P$ and $Q$ are built from the same kernel $\mathcal{K}$, which cancels in the ratio:

$$\frac{dP}{dQ}(\mathbf{x}, \mathbf{y}) = \frac{p(d\mathbf{x})}{q(d\mathbf{x})} \cdot \underbrace{\frac{\mathcal{K}(\mathbf{x}, d\mathbf{y})}{\mathcal{K}(\mathbf{x}, d\mathbf{y})}}_{= 1} = \frac{dp}{dq}(\mathbf{x}) \tag{1.9}$$

So $\text{KL}(P \| Q) = \text{KL}(p \| q)$. Combining with (1.8):

$$\boxed{\text{KL}(\tilde{p} \| \tilde{q}) \leq \text{KL}(p \| q)} \tag{1.10}$$

> **Note:** The data processing inequality is one of those results that is both obvious in hindsight and quietly profound. It says that information can only flow one way — forward through a channel, never backward. In the context of diffusion models: as you add noise to data, the noisy distributions become harder and harder to distinguish. The DPI quantifies this formally. It also underpins why entropy only increases along Markov chains, and why the KL divergence is a natural regularizer for optimal transport.

### 2.3. Entropic Optimal Transport Problem

**Section gist:** The Entropic OT problem adds a KL penalty to the standard OT cost function, keeping the optimal coupling close to some reference. The key algebraic insight is that by defining a "tilted" version of the reference (re-weighted by the cost), the entire EOT problem collapses to a single KL minimization — find the coupling that is closest to the tilted reference, subject to having the right marginals. This is the Schrödinger bridge problem. The entropy term buys you three things: smooth (stochastic) couplings, a unique solution, and a tunable interpolation between deterministic transport and reference-following.

---

Now we have both pieces: (1) the Kantorovich OT problem, which finds the cheapest coupling between two distributions, and (2) KL divergence, which measures how far a coupling is from some reference. Putting them together gives the **Entropic Optimal Transport (EOT) problem**.

**Definition 1.6 (EOT Problem):** Given $\pi_0 \in \mathcal{P}(\mathcal{X})$, $\pi_T \in \mathcal{P}(\mathcal{Y})$, cost $c(\mathbf{x},\mathbf{y})$, and a reference coupling $q \in \mathcal{P}(\mathcal{X} \times \mathcal{Y})$, find:

$$\inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \left\{ \int_{\mathcal{X} \times \mathcal{Y}} c(\mathbf{x}, \mathbf{y}) \, d\pi_{0,T}(\mathbf{x}, \mathbf{y}) + \alpha \, \text{KL}(\pi_{0,T} \| q) \right\} \tag{Entropic OT Problem}$$

**In simple words:** This is Kantorovich OT with an added *penalty* for straying too far from some reference coupling $q$. The first term says "be cheap to transport." The second term says "don't deviate too much from the reference $q$." The hyperparameter $\alpha$ balances these two goals: small $\alpha$ → transport cost dominates, solution can be spiky like standard OMT; large $\alpha$ → entropy regularization dominates, solution is forced to look like $q$.

> **Note:** The choice of reference $q$ is where a lot of the power of SBs comes from. In the simplest case $q = \pi_0 \otimes \pi_T$ (the product measure — independent coupling), this says "stay close to independent sampling." But later, $q$ will be a physical process like Brownian motion, which gives you a natural prior for how particles should move stochastically between two distributions.

**The key algebraic trick — reducing EOT to pure KL minimization:**

With reference $q = \pi_0 \otimes \pi_T$, the EOT functional is:

$$\mathcal{F}(\pi_{0,T}) := \int_{\mathcal{X} \times \mathcal{Y}} c(\mathbf{x},\mathbf{y}) \, d\pi_{0,T}(\mathbf{x},\mathbf{y}) + \text{KL}(\pi_{0,T} \| \pi_0 \otimes \pi_T) \tag{EOT Functional}$$

**In simple words:** We want to minimize this — find a coupling $\pi_{0,T}$ that is both cheap (low transport cost) and close to the independent coupling.

Now, define a **tilted reference measure** that bakes the cost function into the reference:

$$d\tilde{q} := \frac{e^{-c}}{\alpha} d(\pi_0 \otimes \pi_T), \qquad \alpha := \int_{\mathcal{X} \times \mathcal{Y}} e^{-c} \, d(\pi_0 \otimes \pi_T) \tag{1.11}$$

**In simple words:** $\tilde{q}$ is the product measure $\pi_0 \otimes \pi_T$, but re-weighted by $e^{-c(\mathbf{x},\mathbf{y})}$ — points $(\mathbf{x},\mathbf{y})$ with high transport cost are down-weighted exponentially, and points with low cost are up-weighted. The $\alpha$ is just a normalizing constant to make $\tilde{q}$ a proper probability distribution.

Now compute $\text{KL}(\pi_{0,T} \| \tilde{q})$, expanding the denominator using the definition of $\tilde{q}$:

$$\text{KL}(\pi_{0,T} \| \tilde{q}) = \int \log\left( \frac{d\pi_{0,T}}{\frac{e^{-c}}{\alpha} d(\pi_0 \otimes \pi_T)} \right) d\pi_{0,T}$$

$$= \int \left[ \log\frac{d\pi_{0,T}}{d(\pi_0 \otimes \pi_T)} + \log(\alpha e^c) \right] d\pi_{0,T}$$

$$= \underbrace{\text{KL}(\pi_{0,T} \| \pi_0 \otimes \pi_T)}_{\text{entropy term}} + \underbrace{\int c(\mathbf{x},\mathbf{y}) \, d\pi_{0,T}}_{\text{transport cost}} + \log \alpha \tag{1.12}$$

**In simple words:** Expanding the KL with the tilted reference $\tilde{q}$ gives us exactly the EOT functional, plus a constant $\log \alpha$. This means:

$$\mathcal{F}(\pi_{0,T}) = \text{KL}(\pi_{0,T} \| \tilde{q}) - \log \alpha \tag{1.13}$$

Since $\log \alpha$ is a constant (doesn't depend on $\pi_{0,T}$), minimizing $\mathcal{F}$ is equivalent to minimizing $\text{KL}(\pi_{0,T} \| \tilde{q})$:

$$\inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \mathcal{F}(\pi_{0,T}) = \inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \text{KL}(\pi_{0,T} \| \tilde{q}) \tag{1.14}$$

**This is the key result of Section 1.3.** The EOT problem is equivalent to finding the coupling in $\Pi(\pi_0, \pi_T)$ that is *closest* (in KL divergence) to the tilted reference measure $\tilde{q}$. This is a **KL projection** — the same operation as in variational inference or information geometry.

> **Note:** This reduction is what makes the Schrödinger bridge problem tractable. Instead of jointly optimizing a cost integral and an entropy term, you have a single clean objective: minimize KL divergence from a fixed target $\tilde{q}$, subject to marginal constraints. The structure of KL minimization subject to linear constraints (the marginal constraints) is what leads to the beautiful Sinkhorn algorithm in Section 1.5.

**Why entropy regularization? Three reasons:**

**(i) Stochastic coupling:** Standard OMT gives a sparse, deterministic coupling — each source point maps to one or a few target points. Entropy regularization forces the coupling to be smooth and spread out over $\mathcal{X} \times \mathcal{Y}$, because concentrating probability mass at a few points incurs high entropy cost. For generative modeling, this is essential: you want a smooth distribution over trajectories, not a single rigid mapping.

**(ii) Strict convexity and uniqueness:** The Kantorovich OT problem is *linear* in $\pi_{0,T}$, so it can have many equally good solutions (a whole convex polytope of minimizers). The entropy term $\text{KL}(\pi_{0,T} \| q)$ is *strictly convex* in $\pi_{0,T}$, which makes the sum strictly convex, guaranteeing a *unique* minimizer regardless of initialization.

**(iii) Generalization of OMT:** As the regularization strength $\varepsilon \to 0$, the EOT problem converges to the standard OMT problem (entropy term vanishes). As $\varepsilon \to \infty$, the transport cost becomes negligible and the solution converges to the reference coupling $q$. So EOT is a one-parameter family interpolating between "pure optimal transport" and "pure reference matching."

> **Note:** Point (iii) is important for the generative modeling connection. The "reference process" in SBs is typically Brownian motion (or some simple diffusion). As you increase entropy regularization, your generative model becomes more like just following the reference process (i.e., diffusion without guidance). As you decrease it, the model becomes more like a deterministic flow (OT-Flow). Flow matching and diffusion models are essentially operating at different points on this spectrum.

### 2.4. Static Schrödinger Bridge Problem

**Section gist:** The Static SB problem asks: find the coupling between $\pi_0$ and $\pi_T$ that is closest (in KL divergence) to some reference $q$. Its solution has a beautiful factored form: the optimal coupling is the reference $q$ multiplied by $e^{\varphi(\mathbf{x}) + \hat{\varphi}(\mathbf{y})}$, where $\varphi$ and $\hat{\varphi}$ are two scalar functions (the Schrödinger potentials) that enforce the marginal constraints. Finding the optimal coupling reduces to solving a coupled fixed-point system for these two functions — the Schrödinger system. The dual formulation makes this even cleaner: instead of optimizing over all couplings, just maximize over the two potentials. This dimensional reduction — from a joint distribution on $\mathcal{X} \times \mathcal{Y}$ to two functions on $\mathcal{X}$ and $\mathcal{Y}$ separately — is the key structural insight that makes the SB problem tractable.

---

This is the heart of Chapter 1. We formally define the Static SB problem, derive the structure of its solution (the Schrödinger potentials), and prove that the optimal coupling has a beautiful factored form. Then we derive the dual problem, which is what algorithms like Sinkhorn actually solve.

**Definition 1.7 (Static Schrödinger Bridge Problem):** Given marginals $\pi_0 \in \mathcal{P}(\mathcal{X})$, $\pi_T \in \mathcal{P}(\mathcal{Y})$, and a reference coupling $q \sim \pi_0 \otimes \pi_T$, the static SB problem finds:

$$\pi_{0,T}^* = \underset{\pi_{0,T} \in \Pi(\pi_0, \pi_T)}{\arg\min} \; \text{KL}(\pi_{0,T} \| q) \tag{Static SB Problem}$$

The minimizer $\pi_{0,T}^*$ is unique and is called the **static Schrödinger bridge** between $\pi_0$ and $\pi_T$.

**In simple words:** Out of all the ways you could pair up points from $\pi_0$ with points from $\pi_T$ (all couplings in $\Pi(\pi_0, \pi_T)$), find the one that is *most similar* to the reference coupling $q$ in terms of KL divergence. This is a projection problem: project $q$ onto the constraint set $\Pi(\pi_0, \pi_T)$.

**Connection to EOT:** When the reference takes the specific form:

$$q(\mathbf{x}, \mathbf{y}) := \frac{e^{-c(\mathbf{x}, \mathbf{y})}}{\alpha}(\pi_0 \otimes \pi_T)(\mathbf{x}, \mathbf{y}) \tag{1.15}$$

**In simple words:** The reference $q$ is the product measure $\pi_0 \otimes \pi_T$, but biased toward pairs $(\mathbf{x}, \mathbf{y})$ with *low transport cost* $c(\mathbf{x}, \mathbf{y})$. High-cost pairs are exponentially down-weighted. This is exactly the tilted reference $\tilde{q}$ from Section 1.3.

With this choice of $q$, the Static SB problem and the EOT problem become identical:

$$\pi_{0,T}^* = \underset{\pi_{0,T} \in \Pi(\pi_0, \pi_T)}{\arg\min} \left\{ \int_{\mathcal{X} \times \mathcal{Y}} c(\mathbf{x}, \mathbf{y}) \, d\pi_{0,T} + \alpha \, \text{KL}(\pi_{0,T} \| q) \right\} \tag{1.16}$$

So the static SB problem is a *generalization* of EOT — it's EOT with the cost function already baked into the reference $q$.

---

**The structure of the optimal solution — Schrödinger potentials:**

The elegant surprise is that the optimal coupling $\pi_{0,T}^*$ has a very structured form. It is *completely determined* by two scalar functions $\varphi: \mathcal{X} \to \mathbb{R}$ and $\hat{\varphi}: \mathcal{Y} \to \mathbb{R}$, called the **Schrödinger potentials**. These functions live on the low-dimensional marginal spaces, not on the high-dimensional product space $\mathcal{X} \times \mathcal{Y}$.

**Proposition 1.8 (Schrödinger Potentials):** Assume the reference satisfies $\frac{dq}{d(\pi_0 \otimes \pi_T)} = e^{-c(\mathbf{x}, \mathbf{y})}$. Then the unique optimal coupling is:

$$d\hat{\pi}_{0,T}(d\mathbf{x}, d\mathbf{y}) = e^{\varphi(\mathbf{x}) + \hat{\varphi}(\mathbf{y}) - c(\mathbf{x}, \mathbf{y})} \, d(\pi_0 \otimes \pi_T) \tag{1.18}$$

where $(\varphi, \hat{\varphi})$ are the unique pair (up to an additive constant) satisfying the **Schrödinger system**:

$$\left\{ \begin{aligned} \varphi(\mathbf{x}) &= -\log \int_\mathcal{Y} e^{\hat{\varphi}(\mathbf{y}) - c(\mathbf{x}, \mathbf{y})} \pi_T(d\mathbf{y}) \\ \hat{\varphi}(\mathbf{y}) &= -\log \int_\mathcal{X} e^{\varphi(\mathbf{x}) - c(\mathbf{x}, \mathbf{y})} \pi_0(d\mathbf{x}) \end{aligned} \right. \tag{Schrödinger System}$$

and the marginal constraints are exactly satisfied:

$$\hat{\pi}_0(d\mathbf{x}) = \pi_0(d\mathbf{x}), \qquad \hat{\pi}_T(d\mathbf{y}) = \pi_T(d\mathbf{y}) \tag{1.19}$$

**In simple words (the form of the optimal coupling 1.18):** The optimal coupling is the product measure $\pi_0 \otimes \pi_T$, multiplied pointwise by $e^{\varphi(\mathbf{x}) + \hat{\varphi}(\mathbf{y}) - c(\mathbf{x}, \mathbf{y})}$. The exponent has three components: $\varphi(\mathbf{x})$ re-weights based on where $\mathbf{x}$ is (source adjustment), $\hat{\varphi}(\mathbf{y})$ re-weights based on where $\mathbf{y}$ is (target adjustment), and $-c(\mathbf{x}, \mathbf{y})$ down-weights costly pairs. The potentials $\varphi$ and $\hat{\varphi}$ are the "correction factors" that jointly push the product measure to satisfy both marginal constraints.

**In simple words (the Schrödinger system):** Each equation in the system says: given the other potential, compute the new potential as a log-softmax-like operation over the other marginal. The first equation computes $\varphi(\mathbf{x})$ by "looking at all possible destinations $\mathbf{y}$" and summing up how much weight each destination gets (using $\hat{\varphi}(\mathbf{y}) - c(\mathbf{x}, \mathbf{y})$). The second equation does the same for $\hat{\varphi}(\mathbf{y})$ by looking at all sources $\mathbf{x}$. The system is a fixed-point equation — the solution is the pair $(\varphi, \hat{\varphi})$ where both equations hold simultaneously.

> **Note:** This is remarkably elegant. The entire optimal coupling — a joint distribution on an exponentially large space $\mathcal{X} \times \mathcal{Y}$ — is determined by two scalar-valued functions on the much smaller spaces $\mathcal{X}$ and $\mathcal{Y}$. This dimensional reduction is what makes the SB problem computationally tractable. The Sinkhorn algorithm (Section 1.5) is just iteratively solving this two-equation system.

**Derivation of the Schrödinger system (Step 1):**

The derivation starts from the Lagrangian of the Static SB problem. Add Lagrange multipliers $\varphi(\mathbf{x})$ and $\hat{\varphi}(\mathbf{y})$ to enforce the two marginal constraints:

$$\mathcal{L}(\hat{\pi}_{0,T}) := \underbrace{\int_{\mathcal{X} \times \mathcal{Y}} \log\frac{d\hat{\pi}_{0,T}}{dq} d\hat{\pi}_{0,T}}_{\text{KL term}} + \int_\mathcal{X} \varphi(\mathbf{x})(\pi_0 - \hat{\pi}_0)(d\mathbf{x}) + \int_\mathcal{Y} \hat{\varphi}(\mathbf{y})(\pi_T - \hat{\pi}_T)(d\mathbf{y}) \tag{1.21}$$

**In simple words:** We're doing constrained optimization. The KL term is what we want to minimize. The second and third terms are penalties: they're zero if the marginal constraints are satisfied, and nonzero otherwise. The Lagrange multipliers $\varphi(\mathbf{x})$ and $\hat{\varphi}(\mathbf{y})$ are the "prices" we pay per unit of constraint violation at each point.

Take the functional derivative $\frac{\delta \mathcal{L}}{\delta \hat{\pi}_{0,T}} = 0$ (set to zero for optimality):

$$\log\frac{d\hat{\pi}_{0,T}}{dq} + 1 - \varphi(\mathbf{x}) - \hat{\varphi}(\mathbf{y}) = 0$$

Exponentiating and using $dq = e^{-c(\mathbf{x},\mathbf{y})} d(\pi_0 \otimes \pi_T)$:

$$d\hat{\pi}_{0,T}(d\mathbf{x}, d\mathbf{y}) = e^{\varphi(\mathbf{x}) + \hat{\varphi}(\mathbf{y}) - c(\mathbf{x}, \mathbf{y})} \pi_0(d\mathbf{x})\pi_T(d\mathbf{y}) \tag{1.22}$$

**In simple words:** At the optimum, the log-ratio between the optimal coupling and the reference must equal $\varphi(\mathbf{x}) + \hat{\varphi}(\mathbf{y})$ minus a constant. Exponentiating both sides gives us the factored form (1.18). The Lagrange multipliers $\varphi$ and $\hat{\varphi}$ literally appear in the exponent — they are the functions that "tilt" the reference coupling to satisfy the marginal constraints.

Now enforce the first marginal constraint $\hat{\pi}_0 = \pi_0$ by integrating over $\mathbf{y}$:

$$\pi_0(d\mathbf{x}) = \int_\mathcal{Y} e^{\varphi(\mathbf{x}) + \hat{\varphi}(\mathbf{y}) - c(\mathbf{x}, \mathbf{y})} \pi_0(d\mathbf{x})\pi_T(d\mathbf{y}) = e^{\varphi(\mathbf{x})} \pi_0(d\mathbf{x}) \int_\mathcal{Y} e^{\hat{\varphi}(\mathbf{y}) - c(\mathbf{x}, \mathbf{y})} \pi_T(d\mathbf{y})$$

Dividing by $\pi_0(d\mathbf{x})$ and taking the log:

$$\varphi(\mathbf{x}) = -\log \int_\mathcal{Y} e^{\hat{\varphi}(\mathbf{y}) - c(\mathbf{x}, \mathbf{y})} \pi_T(d\mathbf{y}) \tag{1.23}$$

The same computation enforcing $\hat{\pi}_T = \pi_T$ gives:

$$\hat{\varphi}(\mathbf{y}) = -\log \int_\mathcal{X} e^{\varphi(\mathbf{x}) - c(\mathbf{x}, \mathbf{y})} \pi_0(d\mathbf{x}) \tag{1.24}$$

These are exactly the two equations of the Schrödinger system.

**In simple words (putting it together):** The Schrödinger potentials are the Lagrange multipliers that enforce the marginal constraints. They must satisfy a coupled fixed-point system: $\varphi$ depends on $\hat{\varphi}$ (via the first equation), and $\hat{\varphi}$ depends on $\varphi$ (via the second). To solve the system, you alternate: fix $\hat{\varphi}$, update $\varphi$; fix $\varphi$, update $\hat{\varphi}$; repeat. This is Sinkhorn's algorithm.

**Uniqueness of the potentials (Step 2):** Suppose there are two pairs $(\varphi, \hat{\varphi})$ and $(\varphi', \hat{\varphi}')$ both satisfying the optimality condition:

$$\varphi(\mathbf{x}) + \hat{\varphi}(\mathbf{y}) = \varphi'(\mathbf{x}) + \hat{\varphi}'(\mathbf{y}), \qquad q\text{-a.s.} \tag{1.26}$$

Rearranging: $\varphi(\mathbf{x}) - \varphi'(\mathbf{x}) = \hat{\varphi}'(\mathbf{y}) - \hat{\varphi}(\mathbf{y})$. The left side depends only on $\mathbf{x}$, the right side only on $\mathbf{y}$. For this to hold almost everywhere on $\mathcal{X} \times \mathcal{Y}$, both sides must be a constant $a$. Therefore:

$$\varphi(\mathbf{x}) = \varphi'(\mathbf{x}) + a, \qquad \hat{\varphi}(\mathbf{y}) = \hat{\varphi}'(\mathbf{y}) - a \tag{1.28}$$

**In simple words:** The potentials are unique up to a constant shift — you can add any constant to $\varphi$ if you subtract the same constant from $\hat{\varphi}$, and the coupling $\hat{\pi}_{0,T}$ is unchanged (since $e^{(\varphi+a) + (\hat{\varphi}-a)} = e^{\varphi + \hat{\varphi}}$). So the sum $\varphi + \hat{\varphi}$ is fully unique; only their individual "offset" is free.

---

**Proposition 1.9 (Solution to Static SB):** The coupling $\hat{\pi}_{0,T}$ with $\log \frac{d\hat{\pi}_{0,T}}{dq} = \varphi \oplus \hat{\varphi}$ is the *unique* minimizer of $\text{KL}(\pi_{0,T} \| q)$ over $\Pi(\pi_0, \pi_T)$.

The proof has two steps:
1. Show that the map $\pi_{0,T} \mapsto \mathbb{E}_{\pi_{0,T}}\left[\log \frac{d\pi_{0,T}^*}{dq}\right]$ is *constant* over all couplings in $\Pi(\pi_0, \pi_T)$ (because $\log \frac{d\pi_{0,T}^*}{dq} = \varphi(\mathbf{x}) + \hat{\varphi}(\mathbf{y})$ is separable in $\mathbf{x}$ and $\mathbf{y}$, and the marginals are fixed):

$$\mathbb{E}_{\pi_{0,T}}\left[\varphi(\mathbf{x}) + \hat{\varphi}(\mathbf{y})\right] = \int_\mathcal{X} \varphi(\mathbf{x})\pi_0(d\mathbf{x}) + \int_\mathcal{Y} \hat{\varphi}(\mathbf{y})\pi_T(d\mathbf{y}) = \text{constant} \tag{1.32}$$

2. Decompose $\text{KL}(\pi_{0,T} \| q)$ by inserting $\pi_{0,T}^*$ as an intermediate measure:

$$\text{KL}(\pi_{0,T} \| q) = \underbrace{\text{KL}(\pi_{0,T} \| \pi_{0,T}^*)}_{\geq 0} + \underbrace{\mathbb{E}_{\pi_{0,T}}\left[\log \frac{d\pi_{0,T}^*}{dq}\right]}_{= C \text{ (constant)}} \tag{1.34}$$

**In simple words:** The KL divergence from $\pi_{0,T}$ to $q$ splits into two parts: (1) how far $\pi_{0,T}$ is from $\pi_{0,T}^*$, plus (2) how far $\pi_{0,T}^*$ is from $q$ (a constant). Minimizing over $\pi_{0,T}$ means minimizing the first term, which is zero exactly when $\pi_{0,T} = \pi_{0,T}^*$. QED — $\pi_{0,T}^*$ is the unique minimizer.

> **Note:** This is a beautiful proof structure. It shows that the optimal coupling $\pi_{0,T}^*$ acts as a "hub" — every other coupling in $\Pi(\pi_0, \pi_T)$ is exactly $\text{KL}(\pi_{0,T} \| \pi_{0,T}^*)$ units away from $q$ more than $\pi_{0,T}^*$ is. The optimal coupling is the "geometric center" of $\Pi(\pi_0, \pi_T)$ with respect to $q$.

---

**Theorem 1.10 (Strong Duality — the Dual Formulation):**

The Static SB problem admits an equivalent dual formulation:

$$\underbrace{\inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \text{KL}(\pi_{0,T} \| q)}_{\text{primal problem}} = \underbrace{\sup_{\varphi, \hat{\varphi}} \left\{ \int_\mathcal{X} \varphi \, d\pi_0 + \int_\mathcal{Y} \hat{\varphi} \, d\pi_T - \int_{\mathcal{X} \times \mathcal{Y}} e^{\varphi \oplus \hat{\varphi}} \, dq + 1 \right\}}_{\text{dual problem}} \tag{Strong Duality}$$

**In simple words:** The primal problem optimizes over couplings $\pi_{0,T}$ (a huge space). The dual problem optimizes over two scalar functions $(\varphi, \hat{\varphi})$ (a much smaller space). Strong duality says these two have the *same optimal value* — you can solve either one and get the same answer. This is the key computational insight: instead of searching over all couplings, just find the two potentials.

The dual objective has a natural form: the first two terms encourage large values of $\varphi$ and $\hat{\varphi}$ (weighted by the marginals), while the third term $\int e^{\varphi \oplus \hat{\varphi}} dq$ penalizes the potentials from being too large. At optimality, the potentials balance these forces.

**Proof of weak duality:** Using Fenchel's inequality applied to $f(\alpha) = \alpha \log \alpha - \alpha$ (with Fenchel conjugate $f^*(\beta) = e^\beta$):

$$\alpha \log \alpha - \alpha \geq \beta\alpha - e^\beta, \quad \forall \alpha \geq 0, \beta \in \mathbb{R} \tag{1.37}$$

**In simple words:** Fenchel duality says: for a convex function $f(\alpha) = \alpha \log \alpha - \alpha$, any line $\beta \alpha - \gamma$ that is tangent to $f$ at some point gives the tightest lower bound: $f(\alpha) \geq \beta\alpha - f^*(\beta)$. The conjugate of $\alpha \log \alpha - \alpha$ is $e^\beta$, so $f(\alpha) \geq \beta\alpha - e^\beta$.

Substituting $\alpha := \frac{d\pi_{0,T}}{dq}$ and $\beta := \varphi \oplus \hat{\varphi}$, integrating over $q$, and using the marginal constraints:

$$\text{KL}(\pi_{0,T} \| q) \geq \int_\mathcal{X} \varphi \, d\pi_0 + \int_\mathcal{Y} \hat{\varphi} \, d\pi_T - \int_{\mathcal{X} \times \mathcal{Y}} e^{\varphi \oplus \hat{\varphi}} \, dq + 1 \tag{1.38}$$

This is weak duality — the primal is always $\geq$ the dual.

**Proof of strong duality:** At the optimal $(\varphi^*, \hat{\varphi}^*, \pi_{0,T}^*)$, the primal objective equals:

$$\text{KL}(\pi_{0,T}^* \| q) = \int_{\mathcal{X} \times \mathcal{Y}} (\varphi^* \oplus \hat{\varphi}^*) d\pi_{0,T}^* = \int_\mathcal{X} \varphi^* d\pi_0 + \int_\mathcal{Y} \hat{\varphi}^* d\pi_T \tag{1.41}$$

And the dual objective at $(\varphi^*, \hat{\varphi}^*)$ equals (using $d\pi_{0,T}^* = e^{\varphi^* \oplus \hat{\varphi}^*} dq$):

$$G(\varphi^*, \hat{\varphi}^*) = \int_\mathcal{X} \varphi^* d\pi_0 + \int_\mathcal{Y} \hat{\varphi}^* d\pi_T - \underbrace{\int e^{\varphi^* \oplus \hat{\varphi}^*} dq}_{= \int d\pi_{0,T}^* = 1} + 1 = \int_\mathcal{X} \varphi^* d\pi_0 + \int_\mathcal{Y} \hat{\varphi}^* d\pi_T \tag{1.42}$$

These are equal, so primal = dual at optimality:

$$\inf_{\pi_{0,T}} \text{KL}(\pi_{0,T} \| q) = \text{KL}(\pi_{0,T}^* \| q) = G(\varphi^*, \hat{\varphi}^*) = \sup_{\varphi, \hat{\varphi}} G(\varphi, \hat{\varphi}) \tag{1.43}$$

**In simple words:** At the optimal potentials, the dual exactly equals the primal. This means you can solve the dual (optimize over two scalar functions) instead of the primal (optimize over all couplings), and get the exact same answer. The Schrödinger potentials $(\varphi^*, \hat{\varphi}^*)$ are the dual variables.

![[2603.18992v1_p22_1.jpeg|600]]
*Figure 2: Sinkhorn's algorithm alternates updates of the dual potentials $\varphi_n$ and $\hat{\varphi}_n$ via log-integral transforms. Each step enforces one marginal constraint. The sequence converges to the optimal potentials $(\varphi^*, \hat{\varphi}^*)$ that uniquely define the static Schrödinger bridge $\pi_{0,T}^*$.*

> **Note:** The reduction from coupling-space optimization (Section 1.4 primal) to potential-space optimization (Section 1.4 dual) is one of the most important structural results in this chapter. It reduces an infinite-dimensional optimization over joint distributions to finding two scalar functions. What's more, the Schrödinger system gives explicit fixed-point equations for these functions — which is exactly what Sinkhorn iterates. So Section 1.5 is really just: "solve the Schrödinger system by alternating coordinate updates."

### 2.5. Sinkhorn's Algorithm

**Section gist:** Sinkhorn's algorithm solves the Schrödinger system by alternating: fix one potential, solve for the other, repeat. Each iteration satisfies one marginal constraint exactly while the other is adjusted. The potentials monotonically converge to the optimal Schrödinger potentials, and the induced coupling converges to the optimal SB coupling $\pi_{0,T}^*$. The convergence proof has a beautiful structure: the per-step KL divergences are bounded above by the initial gap to the reference, so they must shrink to zero. This is one of the rare cases where you get a clean global convergence guarantee for an iterative algorithm without any stepsize tuning.

---

We now have all the theory — the Schrödinger system gives us two equations whose solution yields the optimal coupling. But how do you actually *solve* the Schrödinger system? The answer is **Sinkhorn's algorithm**: a simple alternating iteration that solves one equation at a time.

**The algorithm:** Initialize $\varphi_0 := 0$. Then alternate:

1. **(Even step)** Fix $\varphi_n$, solve for $\hat{\varphi}_n$ using the second Schrödinger equation:
$$\hat{\varphi}_n(\mathbf{y}) = -\log \int_\mathcal{X} e^{\varphi_n(\mathbf{x}) - c(\mathbf{x}, \mathbf{y})} \pi_0(d\mathbf{x}) \tag{Second Potential}$$

2. **(Odd step)** Fix $\hat{\varphi}_n$, solve for $\varphi_{n+1}$ using the first Schrödinger equation:
$$\varphi_{n+1}(\mathbf{x}) = -\log \int_\mathcal{Y} e^{\hat{\varphi}_n(\mathbf{y}) - c(\mathbf{x}, \mathbf{y})} \pi_T(d\mathbf{y}) \tag{First Potential}$$

**In simple words:** Think of $\varphi$ and $\hat{\varphi}$ as two players in a game. Each player's best move depends on the other. So you take turns: player 1 plays optimally given player 2's current move, then player 2 plays optimally given player 1's new move, and so on. This is just coordinate ascent on the dual objective $G(\varphi, \hat{\varphi})$.

The intermediate coupling at each iteration is:

$$d\pi_{0,T}(\varphi, \hat{\varphi}) := e^{\varphi \oplus \hat{\varphi}} dq = e^{\varphi \oplus \hat{\varphi} - c} d(\pi_0 \otimes \pi_T) \tag{1.44}$$

> **Note:** Each half-step of Sinkhorn satisfies *exactly one* marginal constraint. After the even step (updating $\hat{\varphi}$), the $\pi_T$ marginal is correct but $\pi_0$ might be slightly off. After the odd step (updating $\varphi$), the $\pi_0$ marginal is correct but $\pi_T$ might drift. The algorithm alternates which marginal it "fixes," and the potentials converge to the point where *both* are simultaneously satisfied — the optimal SB solution. This is also why Sinkhorn can be interpreted as alternating KL projections: each step projects onto the constraint set for one marginal.

**Properties of the iterations (Lemma 1.11):**

**(i) KL steps equal potential differences:**

$$\text{KL}(\pi_{0,T}^{2n} \| \pi_{0,T}^{2n-1}) = \int_\mathcal{Y} (\hat{\varphi}_n - \hat{\varphi}_{n-1}) \pi_T(d\mathbf{y}), \qquad \text{KL}(\pi_{0,T}^{2n+1} \| \pi_{0,T}^{2n}) = \int_\mathcal{X} (\varphi_{n+1} - \varphi_n) \pi_0(d\mathbf{x})$$

**In simple words:** Each KL step (how much the coupling changed) equals the change in the potential, averaged over the marginal. Big steps in potential = big KL jumps = the algorithm is still far from convergence. Small steps = nearly converged.

*Proof:* The ratio $\frac{d\pi_{0,T}^{2n}}{d\pi_{0,T}^{2n-1}}$ simplifies beautifully because everything in the exponent ($\varphi_n$, the cost $c$) is shared between consecutive iterates — only the $\hat{\varphi}$ term changes:

$$\frac{d\pi_{0,T}^{2n}}{d\pi_{0,T}^{2n-1}} = \frac{e^{\varphi_n + \hat{\varphi}_n - c}}{e^{\varphi_n + \hat{\varphi}_{n-1} - c}} = e^{\hat{\varphi}_n - \hat{\varphi}_{n-1}} \tag{1.46}$$

So the log-ratio is just $\hat{\varphi}_n - \hat{\varphi}_{n-1}$, and the KL is just the $\pi_T$-average of this difference.

**(ii) Total potential = accumulated KL:**

$$\pi_T(\hat{\varphi}_n) = \sum_{k=0}^n \text{KL}(\pi_{0,T}^{(2k)} \| \pi_{0,T}^{(2k-1)}) \tag{1.50}$$

**In simple words:** The total accumulated KL across all even iterations equals the total potential $\hat{\varphi}_n$ integrated against $\pi_T$. This is a telescoping sum — intermediate terms cancel, leaving only the current and initial potentials (and the initialization $\hat{\varphi}_{-1} = 0$ absorbs the boundary). The same holds for $\pi_0(\varphi_n)$ and the odd iterations.

---

**Convergence of Sinkhorn's algorithm:**

**Proposition 1.12 (Marginal convergence):** At each step, the KL divergence between the Sinkhorn iterate and the *optimal* coupling decreases:

$$\text{KL}(\pi_{0,T}^* \| \pi_{0,T}^{(n)}) = \text{KL}(\pi_{0,T}^* \| q) - \sum_{k=0}^n \text{KL}(\pi_{0,T}^{(k)} \| \pi_{0,T}^{(k-1)}) \tag{1.52}$$

**In simple words:** The KL gap to the optimal solution equals the initial gap to the reference $q$, minus all the KL accumulated so far. Every iteration adds another positive term to the sum, so the left side strictly decreases. The algorithm monotonically approaches the optimal coupling.

*Proof sketch:* Expand $\text{KL}(\pi_{0,T}^* \| \pi_{0,T}^{2n})$ by inserting $q$ as an intermediate:

$$\text{KL}(\pi_{0,T}^* \| \pi_{0,T}^{2n}) = \underbrace{\text{KL}(\pi_{0,T}^* \| q)}_{\text{fixed}} - \mathbb{E}_{\pi_{0,T}^*}[\log \frac{d\pi_{0,T}^{2n}}{dq}]$$

Use the fact that $\log \frac{d\pi_{0,T}^{2n}}{dq} = \varphi_n(\mathbf{x}) + \hat{\varphi}_n(\mathbf{y})$ (the current potentials), telescope the sum to get the accumulated KL steps, and apply Lemma 1.11(ii) to convert potential integrals to KL sums.

**Corollary 1.13 (Convergence of marginals):** The marginal KL divergences are bounded above by the per-step KL:

$$\text{KL}(\pi_0^{(k)} \| \pi_0) + \text{KL}(\pi_T^{(k)} \| \pi_T) \leq \text{KL}(\pi_{0,T}^{(k)} \| \pi_{0,T}^{(k-1)}) \tag{1.55}$$

The sum of per-step KL is bounded by the initial gap to the optimal:

$$\sum_{k=1}^n \text{KL}(\pi_{0,T}^{(k)} \| \pi_{0,T}^{(k-1)}) \leq \text{KL}(\pi_{0,T}^* \| q) \tag{1.56}$$

Therefore as $n \to \infty$: $\text{KL}(\pi_{0,T}^{(k)} \| \pi_{0,T}^{(k-1)}) \to 0$ and $\pi_0^{(k)} \to \pi_0$, $\pi_T^{(k)} \to \pi_T$.

**In simple words:** The per-step KL is an upper bound on how wrong the current marginals are. Since the total accumulated per-step KL is bounded by a finite constant (the initial gap), the per-step KL terms must go to zero — meaning individual steps contribute less and less. Via the data processing inequality (the marginal KL ≤ the joint KL step), both marginals converge to the true constraints $\pi_0$ and $\pi_T$.

> **Note:** Corollary 1.13 only proves that the marginals converge — not that the full coupling converges to $\pi_{0,T}^*$. It's possible (in principle) for the marginals to be right but the coupling to be wrong. Strong convergence (the whole coupling) requires an additional condition.

**Theorem 1.14 (Strong convergence):** If the cost $c$ satisfies the exponential integrability condition:

$$\exists r > 1: \quad \int e^{rc(\mathbf{x}, \mathbf{y})} d(\pi_0 \otimes \pi_T) < \infty \tag{Integrability Condition}$$

then the Sinkhorn iterates converge strongly: $\varphi_n \to \varphi^*$, $\hat{\varphi}_n \to \hat{\varphi}^*$, $\text{KL}(\pi_{0,T}^* \| \pi_{0,T}^{(n)}) \to 0$, and $\pi_{0,T}^{(n)} \to \pi_{0,T}^*$ in total variation.

**In simple words:** The integrability condition says the cost function doesn't grow too fast — you can't have pairs $(\mathbf{x}, \mathbf{y})$ with astronomically high costs that dominate the optimization. Under this condition, the iterates stay "well-behaved" (uniformly integrable), which rules out the coupling collapsing or exploding. This is sufficient for full convergence of both the potentials and the coupling.

*Proof sketch:* Uniform integrability ensures that a subsequence of $e^{\varphi_n}$ converges weakly in $L^1$. This weak convergence passes through the log-integral in the Schrödinger update:

$$\int_\mathcal{X} e^{\varphi_n(\mathbf{x})} e^{-c(\mathbf{x},\mathbf{y})} d\pi_0(\mathbf{x}) \to \int_\mathcal{X} e^{\varphi^*(\mathbf{x})} e^{-c(\mathbf{x},\mathbf{y})} d\pi_0(\mathbf{x}) \tag{1.64}$$

Since the sum $\varphi \oplus \hat{\varphi}$ is unique (from Theorem 1.10), all convergent subsequences have the same limit, so the full sequence converges.

> **Note:** The integrability condition is mild — it essentially rules out costs that grow super-exponentially. For the typical squared-distance cost $c(\mathbf{x}, \mathbf{y}) = \|\mathbf{x} - \mathbf{y}\|^2$ with Gaussian marginals, this is satisfied easily. So Sinkhorn converges in basically all practical scenarios.

**Summary of Sinkhorn's algorithm:** Sinkhorn is alternating coordinate ascent on the dual objective $G(\varphi, \hat{\varphi})$. Each step strictly increases the dual objective and strictly decreases $\text{KL}(\pi_{0,T}^* \| \pi_{0,T}^{(n)})$, until the algorithm reaches the optimal potentials $(\varphi^*, \hat{\varphi}^*)$ and optimal coupling $\pi_{0,T}^*$. The algorithm has two equivalent interpretations:
- **Dual coordinate ascent:** each step maximizes $G(\varphi, \hat{\varphi})$ in one variable at a time
- **Alternating KL projections:** each step projects the current coupling onto the constraint set of one marginal

Both interpretations will recur in Chapter 4's discussion of Markovian and reciprocal projections, and in Chapter 6's discussion of diffusion SB matching.

### 2.6. Closing Remarks for Section 1

Chapter 1 built the static foundation of the Schrödinger bridge framework. The journey was:

1. **Monge / Kantorovich OMT** → cheapest deterministic (or probabilistic) coupling between distributions, but non-unique and spiky
2. **Entropy regularization (KL divergence)** → add a penalty that keeps the coupling close to a reference; this buys uniqueness and smoothness
3. **Entropic OT = KL minimization** → the algebraic trick of the tilted reference shows EOT is equivalent to minimizing KL to a cost-weighted reference
4. **Static Schrödinger bridge** → the EOT problem stated cleanly as: project the reference coupling onto the marginal constraint set
5. **Schrödinger potentials** → the optimal coupling factors as $e^{\varphi(\mathbf{x}) + \hat{\varphi}(\mathbf{y})} \times q(\mathbf{x}, \mathbf{y})$; the potentials are found by solving the Schrödinger system
6. **Dual formulation** → strong duality reduces the coupling-space problem to a potential-space problem (dramatically smaller)
7. **Sinkhorn's algorithm** → alternating coordinate ascent on the dual; converges to the optimal potentials and coupling

**What comes next (Chapter 2 preview):** The static SB is a *snapshot* — it tells you the optimal pairing of source and target points, but nothing about *how* the system evolves in time. To connect to generative modeling, we need to lift this to a *dynamic* problem: instead of a coupling $\pi_{0,T}$ on $\mathcal{X} \times \mathcal{Y}$, we want a path measure $P$ on the space of continuous trajectories $C([0,T]; \mathbb{R}^d)$. The dynamic SB finds the stochastic process (SDE) that:
- Starts with distribution $\pi_0$
- Ends with distribution $\pi_T$
- Deviates as little as possible from the reference process $Q$ (e.g., Brownian motion)

This is where the connection to diffusion models, score matching, and flow matching lives. The Fokker-Planck equation, Girsanov's theorem, and path-space KL divergences will be the main tools.

> **Note:** One thing I find particularly striking about this chapter: the Schrödinger bridge was originally a thought experiment by Erwin Schrödinger in 1932 about "Brownian motion with fixed endpoints" — he was thinking about quantum mechanics. The modern rediscovery as a tool for generative modeling is genuinely surprising. The fact that "optimal coupling with entropy regularization" and "most likely particle path between two boundary conditions" turn out to be the same object is beautiful. Physics intuition pointed at machine learning before anyone had the language to see it.

