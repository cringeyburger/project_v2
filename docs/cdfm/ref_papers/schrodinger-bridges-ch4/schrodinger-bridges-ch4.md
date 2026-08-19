---
title: 'Foundations of Schrödinger Bridges for Generative Modeling — Chapter 4: Building Schrödinger Bridges'
slug: schrodinger-bridges-ch4
type: paper
year: 2026
venue: arXiv
tags:
- schrödinger-bridges
- stochastic-optimal-control
- diffusion-models
- score-based-models
- time-reversal
- doob-h-transform
- stochastic-interpolants
- IMF
- generative-modeling
depth: 2.5
source_file: raw/schrodinger-bridges-ocr/schrodinger-bridges-sec4.md
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
## 4.1. Mixture of Conditional Bridges

Chapter 4 is the bridge from theory to algorithm. Chapters 1–3 showed *what* the optimal bridge is (a KL-minimizing path measure) and *what equations govern it* (HJB-FP, Hopf-Cole, SB-SOC). Chapter 4 shows *how to actually build it* — five complementary construction mechanisms, each giving a different algorithmic handle on the same object.

The first construction — and probably the most intuitively useful — is the **mixture of conditional bridges** view: instead of solving one giant path measure optimization, decompose it into a static coupling problem (solved by Sinkhorn) and then a mixture of pointwise-conditioned bridges (which can be simulated analytically for simple reference processes like Brownian motion).

### 4.1.1. Proposition 4.1 — Mixture of Endpoint-Conditioned Bridges

**The key insight.** The dynamic SB objective can be decomposed via the KL chain rule as:

$$\mathrm{KL}(\mathbb{P}^u\|\mathbb{Q}) = \underbrace{\mathrm{KL}(\pi_{0,T}\|\mathbb{Q}_{0,T})}_{\text{endpoint coupling cost}} + \underbrace{\mathbb{E}_{\pi_{0,T}}\!\left[\mathrm{KL}(\mathbb{P}(\cdot|\mathbf{x}_0,\mathbf{x}_T)\|\mathbb{Q}(\cdot|\mathbf{x}_0,\mathbf{x}_T))\right]}_{\text{conditional path cost}} \tag{4.5}$$

**In simple words:** The total "distance" from your path measure to the reference decomposes into two independent terms: (1) how far your *endpoint distribution* $\pi_{0,T}$ is from the reference endpoint law $\mathbb{Q}_{0,T}$, and (2) how far your *conditional paths* (given endpoints) are from the reference conditional paths. You can minimize each term independently.

The second term (conditional path cost) is minimized by setting $\mathbb{P}(\cdot|\mathbf{x}_0,\mathbf{x}_T) = \mathbb{Q}(\cdot|\mathbf{x}_0,\mathbf{x}_T)$ — use the reference bridge conditional on the endpoints. Then the problem reduces entirely to the first term: minimize $\mathrm{KL}(\pi_{0,T}\|\mathbb{Q}_{0,T})$ over couplings — which is exactly the **static SB problem** solved by Sinkhorn.

**Proposition 4.1.** The optimal dynamic SB path measure is:

$$\mathbb{P}^\star(\mathbf{X}_{0:T}) = \int \mathbb{Q}(\mathbf{X}_{0:T}|\mathbf{x}_0,\mathbf{x}_T)\,\pi_{0,T}^\star(d\mathbf{x}_0,d\mathbf{x}_T) \tag{Mixture of Bridges}$$

where $\pi_{0,T}^\star = \arg\min_{\pi_{0,T}\in\Pi(\pi_0,\pi_T)}\mathrm{KL}(\pi_{0,T}\|\mathbb{Q}_{0,T})$ is the static SB optimal coupling.

**In simple words:** To generate an optimal bridge sample: (1) draw a pair of endpoints $(\mathbf{x}_0,\mathbf{x}_T)$ from the optimal OT plan $\pi_{0,T}^\star$; (2) draw the bridge trajectory from $\mathbf{x}_0$ to $\mathbf{x}_T$ under the reference process $\mathbb{Q}$ conditioned on those endpoints. The collection of such trajectories IS the optimal SB.

**Proof sketch.** Factor $\mathrm{KL}(\mathbb{P}^u\|\mathbb{Q})$ via the chain rule (4.5). The conditional KL (second term) is zero iff $\mathbb{P}(\cdot|\mathbf{x}_0,\mathbf{x}_T) = \mathbb{Q}(\cdot|\mathbf{x}_0,\mathbf{x}_T)$. With this choice, only the endpoint KL (first term) remains, which is minimized at $\pi_{0,T}^\star$ — the static SB coupling. Uniqueness follows from uniqueness of the static SB (Proposition 1.9 from Ch.1).

> **Note:** This is a beautiful factorization. The dynamic SB problem splits into: (a) a static OT problem for the *endpoints* (Sinkhorn), and (b) trivial conditional simulation using the reference process. The hard part is just the endpoint coupling — once you have that, the path structure is essentially free. This is why bridge-matching methods (Section 6.x) are so effective: they exploit this structure to avoid ever solving the full path-space optimization.

**Corollary 4.2 — Mixture of Brownian Bridges.** For the special case of Brownian reference $d\mathbf{X}_t = \sigma_t d\mathbf{B}_t$: the optimal SB is a mixture of Brownian bridges weighted by the entropic OT plan with quadratic cost. This is the classical Föllmer (2006) result.

### 4.1.2. Proposition 4.3 — Conditional SOC Decomposition

**Section gist:** Section 4.1 gives the most intuitive picture of the SB: it's a weighted average of simple reference bridges, where the weights come from the optimal OT coupling between endpoints. The global path-space optimization decomposes into a static Sinkhorn problem (for endpoints) plus a family of conditional SOC problems (for paths between endpoint pairs). This factorization is the core structural insight enabling practical bridge-matching algorithms.

---

The mixture of bridges view leads directly to a practical training objective. Rather than optimizing a global control drift $\mathbf{u}(\mathbf{X}_t, t)$ over all paths, you can decompose into a mixture of **conditional SOC problems**, one for each endpoint pair $(\mathbf{x}_0, \mathbf{x}_T) \sim \pi_{0,T}^\star$.

**Proposition 4.3 (Liu et al. 2023a).** Given the optimal coupling $\pi_{0,T}^\star$, the dynamic SB objective decomposes as:

$$\inf_\mathbf{u}\,\mathbb{E}_{\pi_{0,T}^\star}\!\left[\int_0^T \mathbb{E}_{p_t(\cdot|\mathbf{x}_0,\mathbf{x}_T)}\!\left[\frac{1}{2}\|\mathbf{u}(\mathbf{X}_t,t|\mathbf{x}_0,\mathbf{x}_T)\|^2\right]dt\right] \tag{Conditional SOC}$$

subject to: $d\mathbf{X}_t = (\mathbf{f} + \sigma_t\mathbf{u}(\mathbf{X}_t,t|\mathbf{x}_0,\mathbf{x}_T))\,dt + \sigma_t\,d\mathbf{B}_t$, $\mathbf{X}_0=\mathbf{x}_0$, $\mathbf{X}_T=\mathbf{x}_T$.

**In simple words:** Once you've drawn a pair of endpoints from the optimal coupling, you have a *separate* control problem for each pair: "steer from $\mathbf{x}_0$ to $\mathbf{x}_T$ as efficiently as possible under the reference dynamics." Each of these endpoint-conditioned problems is a much simpler SOC problem than the full global one.

**Proof sketch.** Substitute the factorization $p_t(\mathbf{x}) = \int p_t(\mathbf{x}|\mathbf{x}_0,\mathbf{x}_T)\pi_{0,T}^\star(d\mathbf{x}_0,d\mathbf{x}_T)$ into the global objective and apply the law of total expectation + Fubini. The Fokker-Planck constraint also factorizes conditioned on endpoints (each conditional density satisfies its own FP equation).

**The resulting SDE:**

$$d\mathbf{X}_t = (\mathbf{f}(\mathbf{X}_t,t) + \sigma_t\mathbf{u}(\mathbf{X}_t,t|\mathbf{x}_0,\mathbf{x}_T))\,dt + \sigma_t\,d\mathbf{B}_t, \quad \mathbf{X}_0=\mathbf{x}_0,\;\mathbf{X}_T=\mathbf{x}_T \tag{4.14}$$

**In simple words:** Each bridge is a controlled SDE that starts at $\mathbf{x}_0$, ends at $\mathbf{x}_T$, and deviates from the reference drift $\mathbf{f}$ by the minimal amount needed to hit the target endpoint. The control $\mathbf{u}(\cdot|\mathbf{x}_0,\mathbf{x}_T)$ is what you train.

> **Note:** This decomposition is the theoretical backbone of the "bridge matching" family of algorithms (DSBM, I2SB, Adjoint Matching, etc. — all in Section 6.4). The two-stage structure is: (1) get pairs $(\mathbf{x}_0, \mathbf{x}_T)$ from the optimal coupling (either from Sinkhorn on training pairs or from a learned coupling); (2) fit the conditional control drift with a neural network using regression on those pairs. It converts an infinite-dimensional path-space optimization into a finite-dimensional neural regression problem.

![[2603.18992v1_p86_1.jpeg|600]]
*Figure 6: Time-reversal of SDEs. Left: forward SDE generates marginals $p_t(\mathbf{x})$ via Fokker-Planck. Right: reverse-time SDE traverses the same marginals backward with a score-correction drift $\sigma^2\nabla\log p_t(\mathbf{x})$ added to the reversed drift.*

## 4.2. Time Reversal

The second construction takes a completely different angle: instead of building the bridge *forward* from $\pi_0$ to $\pi_T$, ask "if I could observe trajectories going *backward* in time, what SDE would they follow?" The answer — the **time reversal formula** — reveals that the reverse drift is the negative forward drift *plus a score correction*. This is the theoretical foundation of score-based diffusion models.

### 4.2.1. Proposition 4.4 — Time Reversal Formula and Proof

**The setup.** Consider a forward SDE:

$$d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t,t)\,dt + \sigma_t\,d\mathbf{B}_t \tag{4.16}$$

Define the **time-reversed process** $\tilde{\mathbf{X}}_s := \mathbf{X}_{T-s}$ (run the path backward, re-parameterize time as $s = T-t$).

**Proposition 4.4 (Time Reversal Formula).** The time-reversed process satisfies:

$$d\tilde{\mathbf{X}}_s = \left[-\mathbf{f}(\tilde{\mathbf{X}}_s,T-s) + \sigma_{T-s}^2\nabla\log p(\tilde{\mathbf{X}}_s,T-s)\right]ds + \sigma_{T-s}\,d\tilde{\mathbf{B}}_s \tag{4.17}$$

Jointly:

$$\begin{cases} d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t,t)\,dt + \sigma_t\,d\mathbf{B}_t \\ d\tilde{\mathbf{X}}_s = \left[-\mathbf{f}(\tilde{\mathbf{X}}_s,T-s) + \sigma_{T-s}^2\nabla\log p(\tilde{\mathbf{X}}_s,T-s)\right]ds + \sigma_{T-s}\,d\tilde{\mathbf{B}}_s \end{cases} \tag{Time Reversal Formula}$$

**In simple words:** The reverse-time drift has two parts: (1) the negative forward drift ($-\mathbf{f}$) — you un-do what the forward SDE did; and (2) a **score correction** $\sigma^2\nabla\log p_t(\mathbf{x})$ — this compensates for the fact that diffusion spreads probability outward, so reversing the flow requires knowing the "gradient of the probability landscape" to push particles back toward high-density regions. Without the score, you'd just get noise; with the score, you exactly reverse the probability flow.

**Proof sketch (2 steps):**

*Step 1 — Reparameterize.* Write the Fokker-Planck equation of the forward process in terms of $s = T-t$. Under this change of variables, the density $\tilde{p}_s(\mathbf{x}) = p(\mathbf{x},T-s)$ evolves as:

$$\frac{\partial}{\partial s}\tilde{p}_s(\mathbf{x}) = \nabla\cdot(\mathbf{f}(\mathbf{x},T-s)\tilde{p}_s(\mathbf{x})) - \frac{\sigma_{T-s}^2}{2}\Delta\tilde{p}_s(\mathbf{x}) \tag{4.21}$$

**In simple words:** Reversing time flips the sign of the divergence term (the drift now "pushes inward" instead of "spreading out") and changes the sign of the diffusion term — the sign flip in diffusion is what makes the formula non-trivial.

*Step 2 — Match Fokker-Planck.* Write the Fokker-Planck of a general backward SDE $d\tilde{\mathbf{X}}_s = \mathbf{b}(\tilde{\mathbf{X}}_s,s)\,ds + \sigma_{T-s}\,d\tilde{\mathbf{B}}_s$ (equation 4.22–4.23). Set it equal to equation (4.21) and solve for $\mathbf{b}$ using an arbitrary test function (integration by parts). Result:

$$\mathbf{b}(\mathbf{x},s) = -\mathbf{f}(\mathbf{x},T-s) + \sigma_{T-s}^2\nabla\log\tilde{p}_s(\mathbf{x}) \tag{4.30}$$

**In simple words:** You can uniquely determine the backward drift by matching the probability flows. The score $\nabla\log p$ emerges naturally from this matching — it's the unique correction that makes the backward Fokker-Planck equation match the time-reversed forward equation.

> **Note:** This is one of those derivations that looks involved but tells you something deep: the score function isn't an arbitrary design choice in diffusion models — it's the *only* correction that can make a stochastic process run backward. If you don't include the score, the backward process doesn't match the forward marginals and you can't generate samples from the right distribution. This is why learning the score IS diffusion model training.

**Denoising diffusion as a special case.** For variance-exploding SDE with zero drift ($\mathbf{f}\equiv 0$, $d\mathbf{X}_t = \sigma_t\,d\mathbf{B}_t$), the time reversal becomes:

$$d\tilde{\mathbf{X}}_s = \sigma_{T-s}^2\nabla\log\tilde{p}_s(\mathbf{x})\,ds + \sigma_{T-s}\,d\tilde{\mathbf{B}}_s \tag{4.35}$$

For known starting point $\mathbf{x}_0$, the score has a closed form:

$$\nabla\log\tilde{p}_s(\mathbf{x}) = -\frac{\mathbf{x}-\mathbf{x}_0}{\beta_T - \beta_s} \tag{4.36}$$

giving the reverse SDE of a Brownian bridge (equation 4.37). This is exactly score-based generation — the forward process adds noise to data, and the reverse process removes it by following the learned score.

**Corollary 4.5 — Time Reversal for Controlled SDEs.** For a controlled forward SDE $d\mathbf{X}_t = (\mathbf{f}+\sigma_t\mathbf{u})\,dt+\sigma_t\,d\mathbf{B}_t$, the time-reversed process picks up an additional $-\sigma_{T-s}\mathbf{u}(\cdot,T-s)$ term in the drift:

$$d\tilde{\mathbf{X}}_s = \left[-\mathbf{f}(\tilde{\mathbf{X}}_s,T-s) - \sigma_{T-s}\mathbf{u}(\tilde{\mathbf{X}}_s,T-s) + \sigma_{T-s}^2\nabla\log p(\tilde{\mathbf{X}}_s,T-s)\right]ds + \sigma_{T-s}\,d\tilde{\mathbf{B}}_s \tag{4.39}$$

**In simple words:** The reverse of a controlled SDE must un-do both the reference drift and the control drift. The score correction still appears — it doesn't care whether the forward drift was reference or controlled.

> **Note:** The time reversal formula is used extensively in Section 6.1 to show that score-based generative models are a special case of SB with a memoryless reference. But notice the catch for general SBs: the score $\nabla\log p_t$ here is the marginal density score — not the forward SB potential score $\nabla\log\varphi_t$. For the full SB, these are different (they differ by $\nabla\log\hat{\varphi}_t$). This is why time reversal alone isn't enough for building general SBs — you need FBSDEs (Section 4.3).

### 4.2.2. SB Time Reversal and Figure 7

**Section gist:** Section 4.2 shows that any forward SDE has a unique time-reversed SDE, and the reverse drift requires the score function of the evolving marginal density. For simple diffusion (zero drift, Gaussian marginals), this gives score-based generation. For general SBs (with learned control drifts), reversing requires both SB potentials — forward for the forward SDE, backward for the reverse SDE. Time reversal is elegant but limited: it handles known forward processes, not the unknown optimal bridge drift.

---

![[2603.18992v1_p91_1.jpeg|600]]
*Figure 7: Time reversal vs. forward-backward SDE. Top: simple diffusion reversal requires the marginal score $\nabla\log p_t(\mathbf{x})$. Bottom: in the general SB setting, the forward control is $\mathbf{u} = \sigma_t\nabla\log\varphi_t$, and the backward control is $\sigma_t\nabla\log\hat{\varphi}_t$ — the Schrödinger potentials play the roles of the forward and backward scores respectively.*

The key message of Figure 7: for standard diffusion (uncontrolled forward SDE), time reversal adds one score term. For the full Schrödinger bridge (controlled forward SDE), reversing requires knowing *both* potentials $\varphi_t$ (forward, controlling the forward SDE) and $\hat{\varphi}_t$ (backward, controlling the backward SDE). These are the two halves of the SB potential pair.

The time reversal formula assumes the forward drift is known and fixed. But in the SB setting, the forward drift IS the thing you're trying to learn. This motivates moving to FBSDEs (Section 4.3), which directly couple the forward and backward dynamics without requiring the full marginal score.

## 4.3. Forward-Backward SDEs for the Dynamic Schrödinger Bridge

**Section gist:** Section 4.3 converts the SB PDE system into a simulation-friendly FBSDE system. The key variables are $\mathbf{Z}_t$ (forward control = score of forward potential) and $\hat{\mathbf{Z}}_t$ (backward control = score of backward potential). The forward SDE propagates the particle; the two backward SDEs track the log-potentials along the trajectory. Time reversal is the zero-control special case. The full FBSDE system is the theoretical foundation for likelihood-based SB training methods.

---

Time reversal (Section 4.2) assumed the forward SDE's drift is known. But in the SB setting, the optimal forward drift is *what you're solving for*. Section 4.3 answers: how do you convert the coupled HJB-FP PDEs (which define the SB solution) into SDEs that can actually be simulated?

The answer is **Forward-Backward SDE (FBSDE) theory**: the nonlinear PDE system is equivalent to a system of coupled SDEs, one for the state trajectory (forward) and one for the potential functions evaluated along that trajectory (backward). This converts the PDE problem into a simulation problem.

**General FBSDE theory (setup).** For any parabolic PDE:

$$\partial_t\psi_t + \frac{\sigma_t^2}{2}\Delta\psi_t + \langle\mathbf{f},\nabla\psi_t\rangle + \mathbf{h}(\mathbf{x},t,\psi_t,\sigma_t\nabla\psi_t) = 0, \quad \psi_T = \Phi \tag{4.42}$$

define $\mathbf{Y}_t := \psi_t(\mathbf{X}_t)$ and $\mathbf{Z}_t := \sigma_t\nabla\psi_t(\mathbf{X}_t)$ where $\mathbf{X}_t$ follows the forward SDE $d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t,t)\,dt + \sigma_t\,d\mathbf{B}_t$. Then $\mathbf{Y}_t$ satisfies the backward SDE:

$$d\mathbf{Y}_t = -\mathbf{h}(\mathbf{X}_t,t,\mathbf{Y}_t,\mathbf{Z}_t)\,dt + \mathbf{Z}_t^\top d\mathbf{B}_t, \quad \mathbf{Y}_T = \Phi(\mathbf{X}_T) \tag{4.44}$$

**In simple words:** Any PDE (like the ones in the SB optimality conditions) can be "lifted" to a stochastic system: instead of tracking the solution $\psi_t(\mathbf{x})$ at every point in space, you just track its value $\mathbf{Y}_t = \psi_t(\mathbf{X}_t)$ along one random trajectory. The backward SDE tells you how the function value evolves as the particle moves. This turns an infinite-dimensional PDE problem into a trajectory-level simulation.

**FBSDE system for the dynamic SB.** The SB problem is governed by two coupled linear PDEs (Hopf-Cole system, equation 4.45). Define the log-potential processes:

$$\mathbf{Y}_t := \log\varphi_t(\mathbf{X}_t), \quad \mathbf{Z}_t := \sigma_t\nabla\log\varphi_t(\mathbf{X}_t) \quad\text{(= optimal control)}$$
$$\hat{\mathbf{Y}}_t := \log\hat{\varphi}_t(\mathbf{X}_t), \quad \hat{\mathbf{Z}}_t := \sigma_t\nabla\log\hat{\varphi}_t(\mathbf{X}_t)$$

Note that $\log p_t^\star(\mathbf{X}_t) = \mathbf{Y}_t + \hat{\mathbf{Y}}_t$ (since $p_t^\star = \varphi_t\hat{\varphi}_t$) and $\mathbf{u}^\star(\mathbf{X}_t,t) = \mathbf{Z}_t$.

Applying Itô's formula + the Hopf-Cole PDEs, these processes satisfy the FBSDE system:

$$\begin{cases} d\mathbf{X}_t = (\mathbf{f}(\mathbf{X}_t,t) + \sigma_t\mathbf{Z}_t)\,dt + \sigma_t\,d\mathbf{B}_t \\[4pt] d\mathbf{Y}_t = \frac{1}{2}\|\mathbf{Z}_t\|^2\,dt + \mathbf{Z}_t^\top\,d\mathbf{B}_t \\[4pt] d\hat{\mathbf{Y}}_t = \left[\nabla\cdot(\sigma_t\hat{\mathbf{Z}}_t - \mathbf{f}) + \frac{1}{2}\|\hat{\mathbf{Z}}_t\|^2 + \mathbf{Z}_t^\top\hat{\mathbf{Z}}_t\right]dt + \hat{\mathbf{Z}}_t^\top\,d\mathbf{B}_t \end{cases} \tag{4.50, Forward-Backward SDEs}$$

with terminal constraints $\mathbf{Y}_T + \hat{\mathbf{Y}}_T = \log\pi_T(\mathbf{X}_T)$ and $\mathbf{u}^\star = \mathbf{Z}_t$.

**In simple words:** 
- The first SDE is the controlled forward process — the particle moves under the optimal bridge drift $\mathbf{Z}_t$.
- The second SDE tracks $\log\varphi_t$ (forward potential) along the path. Its drift is $\frac{1}{2}\|\mathbf{Z}_t\|^2$ — just the squared control magnitude — which is elegant and intuitive.
- The third SDE tracks $\log\hat{\varphi}_t$ (backward potential) along the path. Its drift is more complex because it involves the divergence of $\hat{\mathbf{Z}}_t$ and cross-terms between forward and backward controls.

**Derivation sketch.** Apply Itô's formula to $\log\varphi_t(\mathbf{X}_t)$. Substitute the Hopf-Cole PDE for $\partial_t\log\varphi_t$ to eliminate the time derivative. The result is equation (4.60) for $d\mathbf{Y}_t$ — all terms except $\frac{1}{2}\|\mathbf{Z}_t\|^2\,dt + \mathbf{Z}_t^\top\,d\mathbf{B}_t$ cancel. For $d\hat{\mathbf{Y}}_t$, the same approach but for the forward FP equation; the Laplacian term expands via $\Delta\log\hat{\varphi}_t = -\|\nabla\log\hat{\varphi}_t\|^2 + \Delta\hat{\varphi}_t/\hat{\varphi}_t$, eventually yielding equation (4.67).

> **Note:** The elegance of the forward-potential FBSDE (equation 4.60) is striking: $d\mathbf{Y}_t = \frac{1}{2}\|\mathbf{Z}_t\|^2\,dt + \mathbf{Z}_t^\top d\mathbf{B}_t$. This says the log-forward-potential changes only through the quadratic control cost (drift) and stochastic noise proportional to the score. Everything else cancels. This is a near-miracle of the Hopf-Cole substitution — it converts a complicated PDE into something almost trivially simple at the trajectory level.

**Remark 4.6 — FBSDE generalizes time reversal.** When $\mathbf{Z}_t \equiv 0$ (no control, pure reference diffusion), the system reduces to:

$$\hat{\mathbf{Z}}_t = \sigma_t\nabla\log\hat{\varphi}_t = \sigma_t\nabla\log p_t^\star$$

and the backward SDE becomes exactly the time reversal formula (4.70). So time reversal is the special case of FBSDEs with zero forward control — score-based generation IS the FBSDE system for uncontrolled diffusion.

> **Note:** This FBSDE formulation is what powers likelihood-based training of SBs (Section 6.2). Instead of directly solving the PDE system, you simulate trajectories under the current control, track the log-potentials $\mathbf{Y}_t$ and $\hat{\mathbf{Y}}_t$ along them, and train the control networks to minimize a loss based on the terminal conditions. It's the same idea as training diffusion models via score matching — but generalized to the two-potential SB setting.

## 4.4. Doob's $h$-Transform

**Section gist:** Section 4.4 shows that the SB is a multiplicative tilting of the reference process: weight reference paths by the forward potential $\varphi_T(\mathbf{X}_T)$ at the endpoint (normalized by the current potential $\varphi_t(\mathbf{X}_t)$). This yields a new Markov process — the optimal bridge — whose drift is the reference drift plus the score of the forward potential. Three characterizations of the same SB: KL minimization (Ch.1-2), SOC (Ch.3), and now $h$-transform tilt (Ch.4). Same object, three lenses.

---

A third way to construct the SB: directly **tilt** the reference transition kernel. Doob's $h$-transform is a change of measure on path space that modifies the reference dynamics by a multiplicative "tilting function" $h(\mathbf{x},t)$, producing a new Markov process whose drift is augmented by $\sigma_t^2\nabla\log h$.

The Schrödinger bridge turns out to be *exactly* the Doob $h$-transform of the reference process with $h = \varphi_t$ (the forward SB potential). This gives a third, purely measure-theoretic characterization of the SB.

**Proposition 4.7 — Doob's $h$-Transform.** Let $h(\mathbf{x},t)$ be a positive function satisfying the **martingale consistency property** (the $h$-function is a conditional expectation of its terminal value under $\mathbb{Q}$):

$$h(\mathbf{x},t) = \mathbb{E}_\mathbb{Q}[h(\mathbf{X}_\tau,\tau)|\mathbf{X}_t=\mathbf{x}] \quad \forall\, t\leq\tau \tag{$h$-Function}$$

Define the tilted transition kernel:

$$\mathbb{P}^h(\mathbf{X}_\tau=\mathbf{y}|\mathbf{X}_t=\mathbf{x}) = \mathbb{Q}(\mathbf{X}_\tau=\mathbf{y}|\mathbf{X}_t=\mathbf{x})\,\frac{h(\mathbf{y},\tau)}{h(\mathbf{x},t)} \tag{Doob's $h$-Transform}$$

Then $\mathbb{P}^h$ is Markov and satisfies the SDE:

$$d\mathbf{X}_t = \left[\mathbf{f}(\mathbf{x},t) + \sigma_t^2\nabla\log h(\mathbf{x},t)\right]dt + \sigma_t\,d\mathbf{B}_t \tag{Doob's $h$-Transform SDE}$$

**In simple words:** Multiply each reference transition by $h$ evaluated at the endpoint, normalized by $h$ at the starting point. This tilts the reference measure so that paths leading toward high-$h$ regions are upweighted. The SDE drift gets an extra "score of $h$" term — pushing particles toward regions where $h$ is large. If $h$ encodes "how likely are you to reach the target region?", this is exactly the right correction.

**Proof sketch.** Show $\mathbb{P}^h$ integrates to 1 (uses the martingale property of $h$). Then expand the generator $\mathcal{A}_t^h$ of the tilted process using the product rule and $\mathcal{A}_t h = 0$ (since $h$ is a martingale), recovering $\mathcal{A}_t^h\phi = (\mathbf{f} + \sigma_t^2\nabla\log h, \nabla\phi) + \frac{\sigma_t^2}{2}\Delta\phi$, which is the generator of the SDE with drift $\mathbf{f} + \sigma_t^2\nabla\log h$.

> **Note:** The martingale property of $h$ is crucial. It's what makes the tilted kernel integrate to 1 (equation 4.71) and what causes the $\mathcal{A}_t h$ term to vanish in the generator calculation. This isn't magic — it's exactly saying that $h$ encodes no additional information about which path to take beyond what the reference already knows. The $h$-function is "harmonic" in the probabilistic sense.

**Corollary 4.9 — Schrödinger Bridge is a Doob $h$-Transform.** Set $h(\mathbf{x},t) := \varphi_t(\mathbf{x})$ — the forward SB potential. Then:

1. $h$ satisfies the martingale consistency property: $\varphi_t(\mathbf{x}) = \mathbb{E}_\mathbb{Q}[\varphi_T(\mathbf{X}_T)|\mathbf{X}_t=\mathbf{x}]$ (this is exactly the Feynman-Kac representation of $\varphi_t$ from Chapter 2).

2. The tilted transition kernel is:
$$\mathbb{P}^\star(\mathbf{X}_\tau=\mathbf{y}|\mathbf{X}_t=\mathbf{x}) = \mathbb{Q}(\mathbf{X}_\tau=\mathbf{y}|\mathbf{X}_t=\mathbf{x})\,\frac{\varphi_\tau(\mathbf{y})}{\varphi_t(\mathbf{x})} \tag{Doob's $h$-Transform for SB}$$

3. The corresponding SDE is $d\mathbf{X}_t = [\mathbf{f} + \sigma_t^2\nabla\log\varphi_t]\,dt + \sigma_t\,d\mathbf{B}_t$ — which is exactly the optimal SB controlled SDE with $\mathbf{u}^\star = \sigma_t\nabla\log\varphi_t$.

**In simple words:** The Schrödinger bridge is what you get when you tilt the reference process so that paths are weighted by how well they contribute to reaching the terminal target. The forward potential $\varphi_t(\mathbf{x})$ measures "from position $\mathbf{x}$ at time $t$, what is the expected terminal potential value?" — it encodes the probability of reaching the target. Multiplying reference transitions by $\varphi_\tau(\mathbf{y})/\varphi_t(\mathbf{x})$ upweights paths that "enter good regions" and downweights paths that "wander away."

> **Note:** The Doob $h$-transform perspective is elegant because it's purely a *change of measure*, not a modification of the noise. You're not changing how stochastic the process is — you're changing which paths are selected. The SDE form ($d\mathbf{X}_t = [\mathbf{f} + \sigma_t^2\nabla\log\varphi_t]\,dt + \sigma_t\,d\mathbf{B}_t$) is the natural consequence. This perspective also connects to importance sampling: the Radon-Nikodym derivative $d\mathbb{P}^\star/d\mathbb{Q} = \hat{\varphi}_0(\mathbf{X}_0)\varphi_T(\mathbf{X}_T)$ (equation 4.78) is the product of endpoint potentials — exactly what makes MC estimation tractable.

## 4.5. Markovian and Reciprocal Projections

The fifth construction addresses a practical limitation: the optimal SB conditioned on both endpoints is a **non-Markov process** (the drift at time $t$ depends on where you end up at time $T$, which is future information). You can't simulate it without knowing the endpoint. 

Section 4.5 asks: what's the closest Markov process to a given bridge measure? The **Markovian projection** answers this by projecting onto the space of Markov measures (minimizing reverse KL). This is the theoretical foundation for the **Iterative Markovian Fitting (IMF)** algorithm — alternating Markovian and reciprocal projections converges to the SB.

### 4.5.1. Setup and Proposition 4.10 — Markovian Projection

**The space of Markov processes:** $\mathcal{M}$ = all path measures where future depends only on the present (equation 4.80). A bridge $\mathbb{P}(\cdot|\mathbf{x}_0,\mathbf{x}_T)$ conditioned on endpoints is NOT Markov — it needs to know $\mathbf{x}_T$ at every step.

**The bridge measure.** Given a coupling $\pi_{0,T}$, define the **mixture of bridges**:

$$\Pi = \pi_{0,T}\,\mathbb{Q}_{|0,T}$$

i.e., sample endpoints from $\pi_{0,T}$, then generate the reference process conditioned on those endpoints. The conditional bridge SDE is (from Doob's $h$-transform):

$$d\mathbf{X}_t = \left[\mathbf{f}(\mathbf{X}_t,t) + \sigma_t^2\nabla\log\mathbb{Q}_{T|t}(\mathbf{x}_T|\mathbf{X}_t)\right]dt + \sigma_t\,d\mathbf{B}_t \tag{Bridge SDE}$$

**In simple words:** To steer from $\mathbf{x}_0$ to $\mathbf{x}_T$, add a correction drift that points toward $\mathbf{x}_T$ using the reference process's own transition density. This is non-Markov because $\mathbf{x}_T$ (a future quantity) appears in the drift.

**Proposition 4.10 — Markovian Projection (Shi et al. 2023).** The Markovian projection of $\Pi$ is:

$$\mathbb{M}^\star = \mathrm{proj}_\mathcal{M}(\Pi) = \arg\min_{\mathbb{M}\in\mathcal{M}} \mathrm{KL}(\Pi\|\mathbb{M}) \tag{4.81}$$

with SDE:

$$d\mathbf{X}_t = \left[\mathbf{f}(\mathbf{X}_t,t) + \sigma_t\mathbf{u}^\star(\mathbf{X}_t,t)\right]dt + \sigma_t\,d\mathbf{B}_t$$

where the optimal control drift is:

$$\mathbf{u}^\star(\mathbf{x},t) = \sigma_t\,\mathbb{E}_{\Pi_{T|t}}\!\left[\nabla\log\mathbb{Q}_{T|t}(\mathbf{X}_T|\mathbf{X}_t)\,\big|\,\mathbf{X}_t=\mathbf{x}\right] \tag{Markovian Projection Drift}$$

Properties: (i) $\mathbb{M}^\star$ minimizes $\mathrm{KL}(\Pi\|\mathbb{M})$ over Markov measures; (ii) $\mathbb{M}^\star$ preserves all time marginals $\Pi_t$ of $\Pi$.

**In simple words:** The Markovian projection replaces the non-Markov endpoint-conditioned drift with its *conditional expectation* over the endpoint distribution given only the current state. You "marginalize out" the future endpoint, replacing the exact endpoint-conditioned score with its expected value over all possible endpoints weighted by how likely they are given the current state. The result is Markov because it only depends on $\mathbf{X}_t$.

> **Note:** The drift of the Markovian projection is $\sigma_t\mathbb{E}[\nabla\log\mathbb{Q}_{T|t}(\mathbf{X}_T|\mathbf{X}_t)|\mathbf{X}_t]$ — the expected log-transition-score averaged over the future. This is a form of "soft" endpoint conditioning: instead of aiming directly at $\mathbf{x}_T$, you aim at the *average* target weighted by how likely each target is from your current state. This is exactly what score-based models do when they sample: they use the marginal score, not a point-conditioned score.

**Proof sketch.** The bridge $\Pi$ conditioned on $\mathbf{X}_0 = \mathbf{x}_0$ is a Doob $h$-transform. Use Doob's generator result (Corollary 4.8) to show the non-Markov drift. Then show that $\nabla\log h(\mathbf{x},t)$ equals a conditional expectation of reference log-transition gradients (equations 4.87–4.92) — the key step uses Bayes' rule and the Markov property of $\mathbb{Q}$. The Markovian projection marginalizes the non-Markov drift over the conditioning on $\mathbf{X}_0$ (Step 2, equations 4.94–4.100) — this integrates out $\mathbf{x}_0$ from the drift, yielding the form above. Marginal preservation (Step 3) follows because the marginal distributions of $\Pi$ and $\mathbb{M}^\star$ satisfy the same Fokker-Planck equation with the same initial condition.

### 4.5.2. Reciprocal Projections, IMF, and Convergence

**Section gist:** Section 4.5 shows the SB is the unique path measure at the intersection of two constraint sets: Markov processes ($\mathcal{M}$) and processes in the reciprocal class of the reference ($\mathcal{R}(\mathbb{Q})$). The Markovian projection finds the closest Markov process to a given bridge; the reciprocal projection finds the closest member of $\mathcal{R}(\mathbb{Q})$ to a given process. Alternating these two projections (IMF) provably converges to the SB with monotonically decreasing KL. This is the theoretical foundation for the DSBM algorithm in Section 6.3.

---

**Reciprocal processes.** A process is *reciprocal* (Proposition 4.11) if the interior of any time interval is conditionally independent of everything outside that interval, given the two boundary states:

$$\mathbb{E}[\phi(\mathbf{X}_t)|\mathbf{X}_{0:s},\mathbf{X}_{\tau:T}] = \mathbb{E}[\phi(\mathbf{X}_t)|\mathbf{X}_s,\mathbf{X}_\tau] \tag{Reciprocal Property}$$

**In simple words:** A reciprocal process doesn't need its full history — it only needs the two nearest boundary points to predict the interior. This is weaker than Markov (which requires only the current state) but stronger than a fully general process. Crucially, a reciprocal process with one fixed endpoint IS Markov (the other endpoint serves as the "current state").

**Reciprocal class.** $\mathcal{R}(\mathbb{Q})$ = all path measures that share the *same bridge dynamics* as $\mathbb{Q}$ but may have a different endpoint distribution:

$$\mathcal{R}(\mathbb{Q}) := \{\Pi = \Pi_{0,T}\,\mathbb{Q}_{\cdot|0,T}\} \tag{4.101}$$

**In simple words:** Elements of $\mathcal{R}(\mathbb{Q})$ are just different weightings of the same endpoint pairs $(x_0, x_T)$ — but once you've fixed the endpoints, the path between them is always drawn from the reference bridge $\mathbb{Q}(\cdot|\mathbf{x}_0,\mathbf{x}_T)$.

**Proposition 4.13 — Reciprocal Projection.** The KL-closest element of $\mathcal{R}(\mathbb{Q})$ to a path measure $\mathbb{P}$ is:

$$\Pi^\star = \mathrm{proj}_{\mathcal{R}(\mathbb{Q})}(\mathbb{P}) = \mathbb{P}_{0,T}\,\mathbb{Q}_{\cdot|0,T} \tag{4.104}$$

Keep $\mathbb{P}$'s endpoint distribution, but replace the bridge dynamics with $\mathbb{Q}$'s.

**Proof.** Apply the KL chain rule: $\mathrm{KL}(\mathbb{P}\|\Pi) = \mathrm{KL}(\mathbb{P}_{0,T}\|\Pi_{0,T}) + \mathbb{E}[\mathrm{KL}(\mathbb{P}_{\cdot|0,T}\|\Pi_{\cdot|0,T})]$. Since all $\Pi\in\mathcal{R}(\mathbb{Q})$ share the same bridge $\mathbb{Q}_{\cdot|0,T}$, the bridge divergence is constant w.r.t. $\Pi$. Minimizing only the endpoint divergence gives $\Pi_{0,T}^\star = \mathbb{P}_{0,T}$.

**Proposition 4.14 — SB is the unique Markov member of $\mathcal{R}(\mathbb{Q})$ with right marginals.** There is exactly one Markov process in $\mathcal{R}(\mathbb{Q})$ with initial marginal $\pi_0$ and terminal marginal $\pi_T$: the optimal SB $\mathbb{P}^\star$.

**In simple words:** Being both Markov and in $\mathcal{R}(\mathbb{Q})$ with fixed marginals uniquely pins down the SB. Markovian processes have independent past and future; being in $\mathcal{R}(\mathbb{Q})$ means the RND factorizes over endpoints; together these force $\mathrm{d}\mathbb{M}/\mathrm{d}\mathbb{Q} = a(\mathbf{X}_0)b(\mathbf{X}_T)$ — exactly the Schrödinger factorization.

---

**Iterative Markovian Fitting (IMF).** Generate a sequence $(\mathbb{P}^n)_{n\in\mathbb{N}}$ by alternating:

$$\mathbb{P}^{2n+1} = \mathrm{proj}_\mathcal{M}(\mathbb{P}^{2n}), \quad \mathbb{P}^{2n+2} = \mathrm{proj}_{\mathcal{R}(\mathbb{Q})}(\mathbb{P}^{2n+1}) \tag{4.113}$$

starting from $\mathbb{P}^0 \in \mathcal{R}(\mathbb{Q})$ with correct marginals.

![[2603.18992v1_p106_1.jpeg|600]]
*Figure 8: IMF vs. IPF. IPF alternates projections onto the endpoint marginal constraint sets (loses the coupling). IMF alternates Markovian and reciprocal projections — preserving both marginals at every step and converging monotonically to $\mathbb{P}^\star$.*

**Three key results:**

**(i) Pythagorean Identity (Lemma 4.15).** For $\Pi\in\mathcal{R}(\mathbb{Q})$ and any Markov $\mathbb{M}$:
$$\mathrm{KL}(\Pi\|\mathbb{M}) = \mathrm{KL}(\Pi\|\mathrm{proj}_\mathcal{M}(\Pi)) + \mathrm{KL}(\mathrm{proj}_\mathcal{M}(\Pi)\|\mathbb{M})$$
Similarly for reciprocal projections. Like the Pythagorean theorem on manifolds — the "projection step" and the "remaining distance" are orthogonal.

**(ii) Monotone Improvement (Proposition 4.16).** $\mathrm{KL}(\mathbb{P}^{n+1}\|\mathbb{P}^\star) \leq \mathrm{KL}(\mathbb{P}^n\|\mathbb{P}^\star)$, and $\lim_{n\to\infty}\mathrm{KL}(\mathbb{P}^n\|\mathbb{P}^{n+1}) = 0$.

**Proof.** From the Pythagorean identity, $\mathrm{KL}(\mathbb{P}^n\|\mathbb{P}^\star) = \mathrm{KL}(\mathbb{P}^n\|\mathbb{P}^{n+1}) + \mathrm{KL}(\mathbb{P}^{n+1}\|\mathbb{P}^\star) \geq \mathrm{KL}(\mathbb{P}^{n+1}\|\mathbb{P}^\star)$ (since $\mathbb{P}^\star$ is both Markov and in $\mathcal{R}(\mathbb{Q})$). Telescoping the identity over $N$ iterations gives $\sum_n \mathrm{KL}(\mathbb{P}^n\|\mathbb{P}^{n+1}) \leq \mathrm{KL}(\mathbb{P}^0\|\mathbb{P}^\star) < \infty$, so individual terms must vanish.

**(iii) Convergence (Theorem 4.17).** $\lim_{n\to\infty}\mathrm{KL}(\mathbb{P}^n\|\mathbb{P}^\star) = 0$.

**Proof.** The sequence stays in a compact region (KL is bounded and non-negative). The Markovian and reciprocal subsequences converge to limits $\mathbb{M}^\star\in\mathcal{M}$ and $\Pi^\star\in\mathcal{R}(\mathbb{Q})$. Since $\mathrm{KL}(\mathbb{P}^n\|\mathbb{P}^{n+1})\to 0$, the two limits must coincide: $\mathbb{M}^\star = \Pi^\star$. But the unique measure that is both Markov and in $\mathcal{R}(\mathbb{Q})$ with right marginals is $\mathbb{P}^\star$ (Proposition 4.14). ∎

> **Note:** The IMF convergence proof is a beautiful example of "projection geometry" on the space of probability measures. The Pythagorean identity says the Markovian and reciprocal projections are "perpendicular" in the information-geometric sense — the KL distance to any target decomposes cleanly into the projection step and the remaining gap. This is the same structure as alternating least squares or Sinkhorn (which is IPF — alternating projections onto *endpoint marginal* constraints). IMF is the path-measure analogue of Sinkhorn.

## 4.6. Stochastic Interpolants to Schrödinger Bridges

**Section gist:** Section 4.6 provides the sixth characterization of the SB: as a stochastic interpolant, a parametric process that interpolates between two distributions with smooth deterministic paths plus Gaussian noise in the interior. The SB is the particular interpolant whose velocity field solves the HJB-FP system. Finding it is equivalent to a velocity regression problem, connecting SB to flow matching and score matching as special cases.

---

The sixth and final construction takes a completely different entry point: **stochastic interpolants** (Albergo et al. 2025). Instead of working directly with path measures, define a parametric family of stochastic processes that interpolate between two distributions at the *sample path level*, and then find the member of the family that solves the SB problem.

**Definition 4.18 — Stochastic Interpolant.** A stochastic interpolant between $\pi_0$ and $\pi_T$ is a process of the form:

$$\mathbf{x}_t = I(\mathbf{x}_0, \mathbf{x}_T, t) + \gamma(t)\mathbf{z}, \quad \mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d) \tag{4.136}$$

where:
- $I(\mathbf{x}_0,\mathbf{x}_T,t)$ is a smooth deterministic interpolation function with boundary conditions $I(\mathbf{x}_0,\mathbf{x}_T,0) = \mathbf{x}_0$ and $I(\mathbf{x}_0,\mathbf{x}_T,T) = \mathbf{x}_T$
- $\gamma(t) > 0$ for $t\in(0,T)$ and $\gamma(0)=\gamma(T)=0$ (noise vanishes at endpoints)
- $(\mathbf{x}_0,\mathbf{x}_T)\sim\pi_{0,T}$ with correct marginals $\pi_0$, $\pi_T$
- $\mathbf{z}$ is independent of $(\mathbf{x}_0,\mathbf{x}_T)$

**In simple words:** At time 0, you're at $\mathbf{x}_0$. At time $T$, you're at $\mathbf{x}_T$. In between, you follow a smooth deterministic path $I(\mathbf{x}_0,\mathbf{x}_T,t)$ with added Gaussian noise $\gamma(t)\mathbf{z}$. The noise is zero at the endpoints (exact boundary matching) but nonzero in the interior (stochastic interpolation). This is a very general family — you choose $I$ and $\gamma$.

**Theorem 4.19 — Stochastic Interpolants Satisfy the Continuity Equation.** The density $p_t$ of $\mathbf{x}_t$ satisfies $\partial_t p_t + \nabla\cdot(p_t\mathbf{v}) = 0$ where:

$$\mathbf{v}(\mathbf{x},t) = \mathbb{E}[\partial_t I(\mathbf{x}_0,\mathbf{x}_T,t) + \dot{\gamma}(t)\mathbf{z}\,|\,\mathbf{x}_t=\mathbf{x}] \tag{4.140}$$

**In simple words:** The instantaneous velocity of the density flow is the expected rate of change of the sample path, conditioned on the current position. The stochastic interpolant framework converts the SB's PDE problem into a regression problem: learn the velocity field by regressing the instantaneous sample path derivatives on the current position.

**Connecting to the SB problem.** The SB problem (equation 4.147) is:

$$\inf_{(\mathbf{u},p_t)}\int_0^T\int_{\mathbb{R}^d}\frac{1}{2}\|\mathbf{u}(\mathbf{x},t)\|^2 p_t(\mathbf{x})\,d\mathbf{x}\,dt \quad \text{s.t.}\quad \partial_t p_t = -\nabla\cdot(p_t\mathbf{u}) + \epsilon\Delta p_t,\quad p_0=\pi_0,\;p_T=\pi_T$$

**Lemma 4.21 (Albergo et al. 2025).** The optimal SB density $p_t^\star$ can be written as a stochastic interpolant:

$$\mathbf{x}_t = M(\alpha(t)M^{-1}(\mathbf{x}_0,0) + \beta(t)M^{-1}(\mathbf{x}_T,T), t) + \gamma(t)\mathbf{z} \tag{4.150}$$

where $M(\cdot,t)$ is an invertible map pushing a standard Gaussian to $p_t^\star$, and $\alpha^2+\beta^2+\gamma^2=1$.

**In simple words:** The SB density is just a linear interpolation of the source and target in "Gaussian space" (after transforming both endpoints by $M^{-1}$), mapped back to the original space by $M$. The normalization $\alpha^2+\beta^2+\gamma^2=1$ ensures the combination is still standard Gaussian, so $M$ maps it correctly.

**Proof sketch.** $M^{-1}(\mathbf{x}_0,0)\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ and $M^{-1}(\mathbf{x}_T,T)\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ (each is a standard Gaussian by definition of $M^{-1}$). A weighted sum of independent standard Gaussians with weights $(\alpha,\beta,\gamma)$ satisfying $\alpha^2+\beta^2+\gamma^2=1$ is again standard Gaussian. Applying $M(\cdot,t)$ to this sum gives $p_t^\star$.

**Proposition 4.22.** The optimal interpolant $I^\star$ can be found by solving a max-min problem (equation 4.155) whose optimality conditions recover the HJB-FP system of the SB. The optimal control satisfies $\mathbf{u}^\star = \nabla\psi_t$ and the effective velocity is:

$$\hat{\mathbf{v}}(\mathbf{x},t) = \mathbb{E}[\partial_t I(\mathbf{x}_0,\mathbf{x}_T,t) + (\dot{\gamma}(t) - \epsilon\gamma^{-1}(t))\mathbf{z}\,|\,\mathbf{x}_t=\mathbf{x}] \tag{4.161}$$

The $-\epsilon\gamma^{-1}(t)$ term corrects for the Gaussian perturbation: from the Gaussian score identity $\mathbb{E}[\mathbf{z}|\mathbf{x}_t=\mathbf{x}] = -\gamma(t)\nabla\log\hat{p}_t(\mathbf{x})$, this correction adds the score of $p_t$ to the effective velocity.

> **Note:** This is remarkable — the stochastic interpolant framework converts the SB PDE system into an optimization over a parametric family of paths. The velocity regression objective (learn $\hat{\mathbf{v}}$ by regressing on $\partial_t I + \dot{\gamma}\mathbf{z}$) is exactly what flow matching does. So flow matching is also a special case: it's stochastic interpolants without the Gaussian correction term (i.e., $\epsilon=0$, no diffusion, deterministic transport). Adding the $\epsilon\gamma^{-1}$ correction term is the key difference that makes it solve the full SB with diffusion.

> **Note:** The stochastic interpolants perspective is probably the most "implementation-friendly" of the five constructions. You don't need to solve the HJB PDE or simulate the Hopf-Cole system. You just: (1) sample pairs $(\mathbf{x}_0,\mathbf{x}_T)\sim\pi_{0,T}$, (2) compute the interpolant paths, (3) regress a neural network to predict the effective velocity. This is vanilla supervised learning on samples — which is why it scales well.

## 4.7. Closing Remarks

Section 4 introduced five complementary constructions of the Schrödinger bridge, each revealing a different structural insight:

| Construction | The SB is... | Key insight |
|---|---|---|
| **Mixture of Bridges (4.1)** | Weighted average of reference bridges over optimal OT coupling | Factorizes into static Sinkhorn + conditional SOC |
| **Time Reversal (4.2)** | Forward SDE with reversed-time dynamics corrected by marginal score | Backward drift = $-\mathbf{f} + \sigma^2\nabla\log p_t$; score-based generation is special case |
| **FBSDEs (4.3)** | System of coupled forward-backward SDEs for log-potentials | Converts HJB-FP PDEs to trajectory-level simulation; generalizes time reversal |
| **Doob $h$-Transform (4.4)** | Multiplicative tilting of reference by forward potential | $h(\mathbf{x},t) = \varphi_t(\mathbf{x})$; Markov and elegant |
| **Markovian/Reciprocal Projections (4.5)** | Equilibrium of alternating Markovian and reciprocal projections (IMF) | Provably converges with monotone KL; grounded in projection geometry |
| **Stochastic Interpolants (4.6)** | Optimal interpolant in a parametric family of deterministic + Gaussian processes | Connects to flow matching; velocity regression = supervised learning |

The unifying theme: the optimal correction to the reference drift is always a **gradient of a log-potential** — $\nabla\log\varphi_t$, $\nabla\log p_t$, $\nabla\log h_t$, $\nabla\psi_t$ — different names for the same function depending on which construction you use.

> **Note:** The richness of these five constructions is what makes the SB such a powerful framework. Different constructions are useful for different purposes: the mixture-of-bridges view motivates bridge-matching algorithms; the FBSDE view motivates likelihood-based training; the Doob $h$-transform view gives the cleanest measure-theoretic characterization; IMF gives the convergent iterative algorithm; stochastic interpolants give the most scalable implementation.

