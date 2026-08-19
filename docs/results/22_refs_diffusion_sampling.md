# 22 · Reference papers — diffusion alignment & sampling (2 papers)

These are not ARC-direct, but they're **methodological siblings** of CDFM — their machinery transfers if we ever pursue energy-based extensions or DPO-style preference alignment of CDFM.

---

## Beyond Reward Margin — *Likelihood Displacement in Diffusion Models via Video Generation*
**Reference.** ICLR 2026 (2025 preprint).

### One-line claim
DPO suffers from **likelihood displacement** in diffusion models due to two distinct failure modes:
1. **Optimisation conflict** at small reward margins.
2. **Suboptimal maximisation** at large margins.
Both fixed via adaptive mechanisms (ARS + IPR).

### Headline numbers
**Per-step advantage:** PG-DPO outperforms VideoDPO on **81.7 %** of steps on Wanx2.1-14B; **76.9 %** on VideoCrafter v2.

**Wanx2.1 (DiT-based):**
| Metric | Baseline | **PG-DPO** |
|---|---|---|
| CLIP | 0.2898 | **0.3156** |
| HPS | 0.2378 | **0.2551** |
| VideoAlign MQ | 0.8280 | **1.0231** |
| TA | 0.4592 | **0.6265** |
| Temporal Flickering | 0.9745 | **0.9919** |
| Aesthetic | 0.6729 | **0.6985** |
| VQA | 0.8681 | **0.8869** |

**VideoCrafter v2 (UNet):**
| Metric | Baseline | PG-DPO |
|---|---|---|
| CLIP | 0.2576 | 0.2947 |
| HPS | 0.2057 | 0.2494 |
| VideoAlign MQ | 0.5027 | 0.9949 |
| TA | 0.1379 | 0.5239 |
| Flickering | 0.9935 | 0.9997 |

**Ablation (Wanx2.1):** ARS alone → CLIP 0.2997, MQ 1.0195. IPR alone → 0.3078, 0.8770. **Both** → 0.3156, 1.0231.
**User study (30 participants):** PG-DPO dominated on VQ, MQ, TA, overall preference for both architectures.

### Mechanism
- **NTK analysis** decomposes DPO updates into 3 terms — shows how a chosen/rejected update affects predictions on similar samples.
- **Optimisation Conflict** (small margin): chosen and rejected samples are similar in latent space → DPO's corrective gradients spill over → both probabilities suppressed.
- **Suboptimal Maximisation** (large margin): the term $(1-a) \to 0$ → learning signal vanishes for already-good samples.
- **ARS — Adaptive Rejection Scaling.** Weight $\alpha(x_t^w, x_t^l) = \sigma\bigl[K_1 \cdot \frac{r_t^w - r_t^l}{r_t^l + \epsilon}\bigr]$ softens penalty on rejected for low-margin pairs.
- **IPR — Implicit Preference Regularisation.** Switch $\gamma$ from standard DPO (low margin) to reference-regularised likelihood max (high margin).
- **Stop-gradient training:** treat transported targets as frozen labels → simple least-squares.

### Cite-ready quotes
> "DPO suffers from **likelihood displacement**: the probabilities of chosen samples paradoxically decrease during training."

> "Two failure modes: **Optimization Conflict with Small Reward Margins** … and **Suboptimal Maximization with Large Reward Margins**."

> "The term $(1-a)$ is critical — when the model already separates the pair well (large margin, large $a$), updates shrink toward zero."

> "The Γ metric … shows PG-DPO wins on most individual updates, not just in aggregate."

### Connection to our project
- **Directly applicable** if we ever pursue preference alignment of CDFM (V7 explicit-energy direction).
- The **NTK toolkit** (reward margin → learning dynamics) is transferable to any diffusion-based alignment.
- **IPR's reference-regularised improvement** parallels fixed-point methods that need continuous refinement at high quality — same instinct as our acceleration halt.

---

## Boltzmann Drifting Sampler — *One-Step Sampler for Boltzmann Distributions via Drifting*
**Reference.** arXiv 2603.17579 (2026).

### One-line claim
Train a neural generator for **one-step amortised sampling** from Boltzmann distributions by regressing toward samples transported via Gaussian-smoothed score drift — **bypassing the intractable partition function entirely.**

### Headline numbers
| Target | $\ell_2$ mean error | Cov. Frobenius error | RBF MMD |
|---|---|---|---|
| 2D Gaussian mixture (4 modes) | 0.0754 | 0.0425 | 0.0020 |
| Double-well | 0.0308 | 0.0326 | 0.0014 |
| Banana | 0.0226 | — | 0.0019 |

- **Mode balance** (5000 samples): (1141, 1244, 1332, 1283) vs theoretical 1250 — near-perfect.
- Generated energy 1.0045 vs reference 1.0263 (4-mode Gaussian).
- **Training:** 10 K steps, batch 1024, LR 1e-3, $\sigma = \eta = 0.22$, $L = 256$ Monte Carlo perturbations / sample.

### Mechanism
- **Drifting framework.** Vector field $V_{p, q_\theta}(x)$ pointing samples from current generator distribution **toward** target. Minimise $\|V\|^2$ → train generator producing samples needing minimal transport.
- **Smoothed-score transport.** $V = \eta\bigl(\nabla_x \log(p * \phi_\sigma) - \nabla_x \log(q * \phi_\sigma)\bigr)$ — smoothing stabilises score in low-density regions.
- **Circumventing $Z$:** for Boltzmann $p(x) = Z^{-1} \exp(-E(x))$, the smoothed target score reduces to $\nabla_x \log(p * \phi_\sigma) = -\nabla_x \bar E_\sigma(x)$. **Constant $Z$ vanishes upon differentiation.**
- Two target-side strategies:
  - (a) **MC mean-shift:** $L$ Gaussian perturbations, weight by energy, weighted centroid.
  - (b) **Second-order curvature correction:** quasi-Newton drift $(I + \sigma^2 H)^{-1} \nabla E(x)$.
- Sampler-side score: **non-parametric per-batch Gaussian KDE** of $\nabla_x \log(q * \phi_\sigma)$ — no separate score net.
- **Stop-gradient:** $\tilde x = \text{sg}(x + \hat V(x))$ → minimise $\|f_\theta(z) - \tilde x\|^2$. No gradients through drift estimation.

### Cite-ready quotes
> "The key insight: the direction you need can be computed from **the energy alone**, without needing the intractable normalization constant."

> "The normalization constant $Z$ drops out entirely — it doesn't depend on $x$, so it vanishes when you differentiate."

> "The drift is a vector pointing from the current position $x$ toward the **center of mass of nearby low-energy points**."

> "The stop-gradient is doing a lot of work here. Without it, you'd be differentiating through the drift estimation, which involves the Hessian and importance weights."

> "**The problem is fundamentally local, not global**" — replacing global-partition intractability with tractable local importance sampling.

### Connection to our project
- **Energy-based direction (V7 deferral).** This is the recipe for making CDFM's iteration loop literally the gradient of a scalar energy.
- The **Gaussian-smoothed score operator** is structurally similar to our denoiser at intermediate $t$ — gradient-based transport.
- Smoothed scores **are well-defined on discrete spaces** via kernel smoothing → bridges to discrete diffusion / our masking bridge.
- **Stop-gradient training with frozen targets** parallels CDFM's "predict $x_1$, then advance bridge with that prediction as the target" structure — same instinct.
- The local-drift perspective (mean-shift toward low-energy neighbourhood) **transfers to discrete domains via finite-difference approximations** — could be the V7 implementation.
