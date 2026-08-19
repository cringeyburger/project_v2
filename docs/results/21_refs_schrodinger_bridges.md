# 21 · Schrödinger Bridges — theoretical background (8 chapters consolidated)

The Schrödinger Bridges textbook is **theoretical anchor**, not the actual machinery we use. We renamed CDSF → CDFM precisely because we use I²SB-style data coupling, not entropic OT.

Use this section as a **single background slide** if asked "what is the theoretical context?"

---

## What each chapter establishes (one bullet each)

- **Chapter 1.** Foundational KL-divergence framing of static OT and discrete-time Sinkhorn. The static Schrödinger problem as a KL-minimising coupling.
- **Chapter 2.** Extension to dynamic setting — KL-minimal **path distributions** transporting mass from $\pi_0$ to $\pi_T$ while staying close to a reference process. **Hopf-Cole transform** linearises the coupled HJB + Fokker-Planck PDEs.
- **Chapter 3.** SB as **stochastic optimal control**. Optimal control drift = score of the forward Schrödinger potential ($\mathbf u^\star = \sigma_t \nabla \log \varphi_t$). Training objectives (RE / CE / log-variance) derived from path-measure divergences. Value function $V_t = -\log \varphi_t$ unifies both formalisms.
- **Chapter 4.** Five complementary constructions of SB:
  1. Mixture of endpoint-conditioned bridges (static Sinkhorn + conditional SOC).
  2. Time reversal — backward SDE = reverse drift + score.
  3. FBSDEs (trajectory-level PDE solution).
  4. **Doob h-transform** (multiplicative tilting of reference by forward potential).
  5. **Iterative Markovian Fitting (IMF)** — alternating projections, monotone convergence, Pythagorean identity.
- **Chapter 5.** Extensions — generalised SB (state-dependent costs) · multi-marginal (>2 endpoints) · unbalanced transport (cell growth) · branched/multi-target SBs.
- **Chapter 6.** Four practical training algorithms:
  1. Likelihood training of FBSDEs with alternating forward/backward potentials.
  2. **DSBM** (diffusion SB matching = Sinkhorn on path space).
  3. **Simulation-free [SF]²M** — entropic OT coupling + Gaussian bridge conditionals.
  4. Adjoint matching for energy-only (Boltzmann) sampling without target samples.
- **Chapter 7.** Discrete-time analog — replaces SDEs with **CTMCs**, transition rate matrices replace drifts. Same KL minimisation and Sinkhorn machinery applies. **This is the foundation for language models / discrete state spaces.**
- **Chapter 8.** Three applications: data translation (corrupted → clean), single-cell biology (population snapshots → stochastic dynamics), Boltzmann sampling (no normalising constant required).

---

## Key concepts and formulae (the slide)

### Reference CTMC / Markov bridge
$$
d\mathbf X_t = \mathbf f(\mathbf X_t, t)\, dt + \sigma_t\, d\mathbf B_t \quad\text{(uncontrolled reference)}
$$
For Brownian motion ($\mathbf f \equiv 0$), bridges are **analytically tractable Gaussians**.

### Static Schrödinger problem (Ch. 1)
$$
\min_{\pi \in \Pi(\pi_0, \pi_T)} \mathrm{KL}(\pi \,\|\, \mathbb Q_{0,T})
$$
Solution via Sinkhorn — alternating updates $\pi^{n+1}(x_0, x_T) \propto \pi^n(x_0, x_T) \cdot a(x_0) \cdot b(x_T)$.

### Dynamic Schrödinger problem (Ch. 2)
$$
\min \mathrm{KL}(\mathbb P \,\|\, \mathbb Q) \ \ \text{s.t.}\ \mathbb E[\mathbf X_0] = \pi_0,\ \mathbb E[\mathbf X_T] = \pi_T
$$
Hopf-Cole potentials $\varphi_t, \hat\varphi_t$ satisfy linear PDEs · **optimal marginal density $p_t^\star = \varphi_t \hat\varphi_t$.**

### IMF / DDSBM (Ch. 4.5, 6.3)
- **Theorem 4.17:** IMF converges to optimal SB $\mathbb P^\star$ as the unique Markov member of the reciprocal class with correct marginals.
- DSBM (§ 6.3): NN parameterisation of forward/backward Markovian drifts; trains on reference bridge scores (Gaussian, closed form).

### I²SB simplification (Ch. 6.4, Prop 6.4)
**Gradient equivalence:** train with conditional bridge targets (analytically available), but learn the unconditional score.
- Use the entropic OT coupling $\pi_{0,T}^\star$ (not random pairing) so that conditional training recovers the marginal SB exactly.
- **No Sinkhorn simulation at training time** — only Gaussian bridge sampling.

### Connection to flow matching (Ch. 4.6, Prop 4.22)
Stochastic interpolants:
$$
\mathbf x_t = I(\mathbf x_0, \mathbf x_T, t) + \gamma(t)\, \mathbf z, \quad \gamma(\text{endpoints}) = 0
$$
- SB = the interpolant whose velocity satisfies HJB-FP optimality.
- Effective velocity: $\partial_t I + (\dot\gamma - \epsilon\gamma^{-1})\, \mathbf z$.
- **Flow matching ($\epsilon = 0$)** = deterministic transport.
- Add $\epsilon\gamma^{-1}$ score-correction → full diffusion SB.

---

## Cite-ready quotes (1–2 lines each)

> "**Score-based diffusion models are just SOC with a memoryless reference process** and a terminal cost equal to the log ratio of Gaussian to data distribution." (Ch. 3.1.4)

> "The **value function of the SOC problem is just the negative log of the forward Schrödinger potential.** This is the bridge between the two formalisms." (Ch. 3.2)

> "The dynamic SB problem splits into: (a) a static OT problem for the endpoints (Sinkhorn), and (b) trivial conditional simulation using the reference process. **The hard part is just the endpoint coupling — once you have that, the path structure is essentially free.**" (Ch. 4.1)

> "The Schrödinger bridge is what you get when you **tilt the reference process** so that paths are weighted by how well they contribute to reaching the terminal target." (Ch. 4.4, Doob h-transform)

> "Even though we're training with conditional bridge targets (which are easy to compute), the resulting network learns the correct unconditional fields (which are hard to compute). … the **gradient equivalence** ensures this conditional training learns the correct marginal fields." (Ch. 6.4)

---

## How it connects to V0 CDFM

### Why we use the masking bridge (per-cell Bernoulli, closed form)
- CDFM uses a discrete reference where each cell state $s_i$ is independently kept with prob. $1-t$ or resampled with prob. $t$.
- Conditional marginal: $p_t(s_i = s_i^\text{target}) = (1-t) + t \cdot \pi_T(s_i^\text{target})$.
- **Avoids needing the full Sinkhorn coupling** (intractable in high-dim discrete spaces).
- Per-cell Bernoulli = discrete analog of Brownian-bridge Gaussianity. **Our "simulable reference."**

### Why we DON'T use IMF / DDSBM in V0
- IMF requires alternating Markovian and reciprocal projections → train **forward and backward** networks to match reference bridge scores.
- For discrete spaces with thousands of cells, computing $\mathbb Q_{t \mid 0, T}(\mathbf s_t \mid \mathbf s_0, \mathbf s_T)$ is expensive — **not Gaussian**, but a product of per-cell Bernoullis with complex dependencies.
- V0 CDFM trades theoretical completeness (full SB via IMF) for **computational tractability** (one-pass masking-aware denoiser).

### What we'd gain by going to a full SB (deferred to V6)
- **V1–V5 stepping stones:** entropic OT Sinkhorn on discrete state pairs → bridge-matching via DSBM (alternating forward/backward) — recapitulates Ch. 6.3.
- **V6 full SB:** combine with **learned coupling** $\pi_{0,T}$ (not fixed masking), feed endpoint pairs through reference bridge sampler, converge via IMF.
- **Payoff:** Schrödinger optimality guarantee · automatic time-reversal symmetry · principled handling of rare rules (large prior-target divergence).
- **Cost:** higher complexity · GPU memory for alternating training · discrete Sinkhorn approximation errors.

---

## Summary slide for the talk

> The Schrödinger Bridges textbook gives a unified framework: **static entropy-regularised OT (Sinkhorn) → dynamic SOC dual → five algorithmic constructions (Markovian/reciprocal projections being the most useful) → four practical training algorithms.**
>
> Our V0 CDFM sits at a sweet spot: it adopts the **masking-bridge simplification** and **data-coupling principle**, but defers the full **IMF alternating optimisation** that would recover the true Schrödinger bridge.
>
> **Pragmatic now → optimal later.** V0 gets us interpretable, rule-inducible trajectories immediately, with a clear upgrade path to theoretical optimality once the infrastructure scales.
