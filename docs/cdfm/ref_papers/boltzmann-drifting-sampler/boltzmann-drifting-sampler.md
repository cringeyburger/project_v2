---
title: One-Step Sampler for Boltzmann Distributions via Drifting
slug: boltzmann-drifting-sampler
type: paper
year: 2026
venue: arXiv
tags:
- energy-based-models
- boltzmann-distributions
- amortized-sampling
- generative-models
- score-matching
- diffusion
depth: 1.5
source_file: raw/2603.17579v1.pdf
date_added: 2026-04-23
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
## 1. Introduction

**Section gist:** The paper asks: can we train a neural network to sample from a Boltzmann distribution (defined by an energy function) in a single forward pass, instead of running expensive MCMC at test time? The answer is yes, using a framework called "drifting" that turns the problem into regressing the generator toward samples that have been nudged in the direction the energy landscape points. The key trick is that the direction you need can be computed from the energy alone, without needing the intractable normalization constant.

The central problem here: how do you efficiently draw samples from a probability distribution when you only know it through its energy function — not its normalization constant?

Boltzmann distributions are defined by an energy function $E(x)$:

$$p(x) = \frac{1}{Z} \exp(-E(x))$$

**In simple words:** Think of the energy landscape like a mountainous terrain. Low-energy regions are valleys — the probable places. High-energy regions are mountaintops — unlikely places. The distribution $p(x)$ concentrates wherever the terrain dips lowest. The catch: we know the shape of the terrain (the energy function) but not the total "volume" of the landscape (the normalization constant $Z = \int \exp(-E(x))\,dx$), which makes exact sampling impossible.

The temperature-extended form $p(x) = \frac{1}{Z} \exp(-\frac{1}{\tau} E(x))$ lets you sharpen ($\tau \to 0$) or flatten ($\tau \to \infty$) the distribution; the authors absorb $\tau$ into $E$ and work at $\tau = 1$.

**The classical approach** is iterative MCMC: Langevin dynamics, Hamiltonian Monte Carlo. These work but are expensive at test time — they require many energy evaluations per sample and can get stuck in multi-modal landscapes.

**The amortized alternative**: train a neural generator $x = f_\theta(z), z \sim p_0$ once, then sample cheaply at test time with a single forward pass. The pushforward distribution $q_\theta$ approximates the target $p$. The hard part: training $f_\theta$ when you can't evaluate the normalization constant.

**The proposal**: use *drifting* (Deng et al., 2026) as the training framework. Drifting frames learning as a transport problem — define a vector field that moves samples from the current $q_\theta$ toward the target $p$, then regress the generator toward those transported samples. The key insight: the transport field can be expressed directly in terms of $E(x)$, bypassing the unknown $Z$ entirely.

The specific instantiation uses the **Gaussian-smoothed score operator**: the drift field is the difference between the smoothed target score and the smoothed sampler score. For Boltzmann targets, the smoothed target score can be rewritten in terms of a smoothed energy, interpretable as either a local posterior mean-shift or a locally averaged energy gradient.

Two approximations for the target-side drift are developed:
1. **Local importance-sampling mean-shift**: Gaussian perturbations around the current sample
2. **Second-order curvature-corrected approximation**: essentially a locally curvature-aware energy gradient — similar in spirit to score-based diffusion models

> **Note:** The framing as a transport problem is elegant. What makes it technically clean is that the normalization constant cancels — you can compute the *direction* you need to push samples without ever knowing $Z$. This is the same structural trick that makes score matching work: scores ($\nabla_x \log p(x)$) don't depend on $Z$ because it's constant in $x$.

**Contributions:**
1. Formulate Boltzmann sampling as a drifting problem with a smoothed-score transport objective
2. Characterize and approximate the target-side drift from the energy function
3. Derive a simple stop-gradient algorithm for stable one-step training

## 2. Preliminaries

### 2.1. Drifting

**The setup:** Let $p$ be the target distribution, $q_\theta$ the distribution of the neural generator $x = f_\theta(z), z \sim p_0$.

**Drifting introduces a vector field** $V_{p,q_\theta}(x)$ that tells you how to move a sample $x \sim q_\theta$ to better match $p$. The training loss is:

$$\mathcal{L}_{\text{Drift}}(\theta) = \mathbb{E}_{z \sim p_0} \left\| f_\theta(z) - \text{sg}\!\left(f_\theta(z) + V_{p,q_\theta}(f_\theta(z))\right) \right\|_2^2$$

**In simple words:** Generate a sample $x$ from the current network. Compute where $x$ *should* move to better match the target (the drift vector). Regress the network toward that moved point. The `sg` (stop-gradient) means: treat the target point as a fixed label — don't backpropagate through the drift direction, only through the network's output. This stabilizes training considerably.

At the objective level this simplifies to minimizing the squared magnitude of the drift field:

$$\mathcal{L}_{\text{Drift}}(\theta) = \mathbb{E}_{x \sim q_\theta} \left\| V_{p,q_\theta}(x) \right\|_2^2$$

**In simple words:** If the drift is large, your samples are far from where they should be. Minimizing this pushes the generator to produce samples that don't need to move much — i.e., already match the target.

**Anti-symmetry condition for correctness:** The vector field should vanish when $q_\theta = p$. A sufficient condition is:

$$V_{p,q}(x) = -V_{q,p}(x) \implies V_{p,p}(x) = 0$$

**In simple words:** If we flip which distribution is "target" and which is "current", the drift should flip direction. When both are the same, they cancel — drift is zero, training stops.

The natural construction satisfying anti-symmetry:

$$V_{p,q}(x) = \eta \left(T[p](x) - T[q](x)\right)$$

where $T$ is some operator applied to distributions and $\eta > 0$ is a step size. The key question is: what should $T$ be?

### 2.2. Smoothed-Score Drifting

The answer: use the **Gaussian-smoothed score operator**:

$$T_\sigma[p](x) = \nabla_x \log (p * \phi_\sigma)(x)$$

where $\phi_\sigma$ is a Gaussian kernel with bandwidth $\sigma$, and $*$ denotes convolution.

**In simple words:** Instead of computing the score (gradient of the log-density) of $p$ directly, first blur $p$ with a Gaussian — think of it as smearing out the distribution slightly — and then take the score of the blurred version. This smoothing makes the score well-behaved and numerically stable, especially in low-density regions where the true score can be enormous.

This gives the drift field:

$$V_{p,q}^{(\sigma)}(x) = \eta \Big(\nabla_x \log(p * \phi_\sigma)(x) - \nabla_x \log(q * \phi_\sigma)(x)\Big)$$

**In simple words:** Compute the smoothed score of the target ($p$) and the smoothed score of the current generator ($q_\theta$) at point $x$. The drift is just the vector difference — pointing from where the current sampler thinks you should go, toward where the target says you should go.

The training objective becomes:

$$\mathcal{L}_{\text{Drift}}(\theta) = \eta^2 \mathbb{E}_{x \sim q_\theta} \left\| \nabla_x \log(p * \phi_\sigma)(x) - \nabla_x \log(q_\theta * \phi_\sigma)(x) \right\|_2^2$$

**In simple words:** Penalize the gap between the target's smoothed score and the generator's smoothed score, averaged over samples from the generator. When the generator perfectly matches the target, both smoothed scores are identical at every point and the loss is zero.

This is a **reverse Fisher-type discrepancy** between the smoothed target and sampler — closely related to score matching losses used in diffusion models, but here applied to train a one-step generator rather than a denoising process.

> **Note:** This is the key structural bridge to diffusion/score-based models. Score matching has been known to work because scores don't require the normalization constant. The cleverness here is using *smoothed* scores — which can be estimated from finite samples — rather than exact scores, which would require density estimation anyway.

### 2.3. Problem Setup: Amortized Sampling for Boltzmann Distributions

**Section gist:** Section 2 lays the mathematical scaffolding. Drifting defines a vector field that nudges generator samples toward the target; the specific choice of Gaussian-smoothed scores makes this vector field computable from finite samples. The remaining problem — the one Section 3 solves — is how to evaluate the *target's* smoothed score when the target is only known up to an energy function with unknown normalization.

Target distribution:

$$p(x) = \frac{1}{Z} \exp(-E(x))$$

with energy function $E(x)$ and unknown partition function $Z$.

**Goal:** Train a generator $f_\theta$ so that $q_\theta \approx p$, replacing iterative MCMC at test time with a single forward pass.

Classical approaches to energy-based model training include contrastive divergence and noise-contrastive estimation, with modern variants like cooperative training and short-run MCMC. This work takes the amortization route — the cost is paid once at training time, not per sample at inference time.

**The central technical problem** reduces to computing the target-side smoothed score:

$$\nabla_x \log(p * \phi_\sigma)(x)$$

from the energy function alone — without evaluating $Z$. The rest of the paper is about how to do this efficiently.

## 3. Method

### 3.1. Target-Side Drift for Boltzmann Distributions

This is the technical heart of the paper. How do you compute the target-side smoothed score $\nabla_x \log(p * \phi_\sigma)(x)$ when $p$ is only known through its energy function?

Start with the Gaussian-smoothed density:

$$p_\sigma(x) := (p * \phi_\sigma)(x) = \frac{1}{Z} \int \exp(-E(u))\, \phi_\sigma(x-u)\, du$$

**In simple words:** Convolving the Boltzmann distribution with a Gaussian kernel smears out the distribution. The result $p_\sigma(x)$ is the probability of landing near $x$ if you first draw from $p$ then add Gaussian noise.

For a Gaussian kernel $\phi_\sigma(x - u) = (2\pi\sigma^2)^{-d/2} \exp\!\left(-\frac{\|u-x\|^2}{2\sigma^2}\right)$, the log-smoothed-density can be written as:

$$\log p_\sigma(x) = -\bar{E}_\sigma(x) + C$$

where the **smoothed energy** is defined as:

$$\bar{E}_\sigma(x) := -\log \int \exp\!\left(-E(u) - \frac{\|u-x\|^2}{2\sigma^2}\right) du$$

**In simple words:** The smoothed energy $\bar{E}_\sigma(x)$ is essentially a log-sum-exp over all points $u$, weighted by how close they are to $x$ (via the Gaussian penalty) and how low their energy is. Points $u$ near $x$ with low energy contribute most. It's a soft "what's the best nearby energy" function.

Therefore:

$$\nabla_x \log(p * \phi_\sigma)(x) = -\nabla_x \bar{E}_\sigma(x)$$

**In simple words:** The score of the smoothed target is just the negative gradient of the smoothed energy. The normalization constant $Z$ drops out entirely — it doesn't depend on $x$, so it vanishes when you differentiate.

This gives the **Boltzmann drift**:

$$V_{E,q}^{(\sigma)}(x) = \eta\Big(-\nabla_x \bar{E}_\sigma(x) - \nabla_x \log(q * \phi_\sigma)(x)\Big)$$

And the training objective:

$$\mathcal{L}_{E\text{-Drift}}(\theta) = \eta^2 \mathbb{E}_{x \sim q_\theta} \left\| -\nabla_x \bar{E}_\sigma(x) - \nabla_x \log(q_\theta * \phi_\sigma)(x) \right\|_2^2$$

**In simple words:** Train the generator so that, at every point it produces, the direction the generator's smoothed score points matches the direction the smoothed energy gradient points. When this loss is zero, the generator has learned to produce samples distributed like the Boltzmann target.

> **Note:** The elegant result here is that $Z$ cancels completely. The smoothed energy $\bar{E}_\sigma(x)$ is still an intractable integral — but at least it's a *finite* one over $\mathbb{R}^d$ that doesn't blow up the way $Z$ does. The next two subsections are about approximating $\nabla_x \bar{E}_\sigma(x)$ efficiently.

### 3.2. Interpreting the Smoothed Energy Gradient

Define the local partition function:

$$Z_\sigma(x) := \int \exp\!\left(-E(u) - \frac{\|u-x\|^2}{2\sigma^2}\right) du$$

so that $\bar{E}_\sigma(x) = -\log Z_\sigma(x)$. Differentiating gives two equivalent interpretations of the target-side drift:

**Interpretation 1 — Local mean-shift:**

$$-\nabla_x \bar{E}_\sigma(x) = \frac{1}{\sigma^2}\left(\mathbb{E}_{u \sim \pi_\sigma(\cdot|x)}[u] - x\right)$$

where the local posterior is:

$$\pi_\sigma(u | x) := \frac{\exp\!\left(-E(u) - \frac{\|u-x\|^2}{2\sigma^2}\right)}{Z_\sigma(x)}$$

**In simple words:** The drift is a vector pointing from the current position $x$ toward the center of mass of nearby low-energy points. Think of it as "where should I go if I weight all nearby points by their probability under the Boltzmann distribution?" The $\sigma$ controls the neighborhood radius — larger $\sigma$ means you look farther afield.

**Interpretation 2 — Locally averaged energy gradient:**

$$-\nabla_x \bar{E}_\sigma(x) = -\mathbb{E}_{u \sim \pi_\sigma(\cdot|x)}\!\left[\nabla_u E(u)\right]$$

**In simple words:** Average the raw energy gradient over the local neighborhood, weighted by how probable those neighbors are under the Boltzmann distribution. Instead of following the gradient at a single point (which can be noisy), you follow the average gradient over a soft neighborhood.

These two interpretations are mathematically equivalent (via integration by parts), but they suggest different approximation strategies. The mean-shift form connects naturally to importance sampling; the averaged gradient form connects to local gradient estimation.

> **Note:** This is a genuinely useful decomposition. The global intractability of $Z$ has been replaced by a *local* intractability — sampling from $\pi_\sigma(\cdot | x)$, a distribution over a Gaussian neighborhood of $x$. This is much more tractable because you only need to sample points near $x$, not globally. The key insight is that the problem is fundamentally local, not global.

### 3.3. Approximating the Target-Side Drift

Two practical estimators for $-\nabla_x \bar{E}_\sigma(x)$:

#### Monte Carlo (Importance-Sampling Mean-Shift)

Draw $L$ Gaussian perturbations around $x$:

$$u_\ell = x + \sigma \varepsilon_\ell, \quad \varepsilon_\ell \sim \mathcal{N}(0, I), \quad \ell = 1, \ldots, L$$

Compute unnormalized and normalized weights:

$$w_\ell = \exp(-E(u_\ell)), \quad \bar{w}_\ell = \frac{w_\ell}{\sum_m w_m}$$

Estimated drift:

$$-\nabla_x \bar{E}_\sigma(x) \approx \frac{1}{\sigma^2}\left(\sum_{\ell=1}^L \bar{w}_\ell u_\ell - x\right)$$

**In simple words:** Scatter $L$ random points in a Gaussian cloud around your current sample. Weight each by how low its energy is (lower energy = higher weight). Compute the weighted center of mass. The drift points from $x$ toward that center of mass — i.e., "move toward the average low-energy neighbor." This is local importance-weighted mean-shift.

> **Note:** The Monte Carlo estimator is intuitive but has two potential problems: (1) variance grows in high dimensions because a fixed $L$ samples cover a shrinking fraction of the neighborhood, and (2) for sharp energy landscapes, most $u_\ell$ will have $w_\ell \approx 0$, causing weight collapse. The second-order approximation avoids both at the cost of needing the Hessian.

#### Second-Order Curvature-Corrected Approximation

Using a quadratic Taylor expansion of the energy around $x$:

$$E(u) \approx E(x) + g(x)^\top(u - x) + \frac{1}{2}(u-x)^\top H(x)(u-x)$$

where $g(x) = \nabla E(x)$ is the gradient and $H(x) = \nabla^2 E(x)$ is the Hessian. Under this approximation, the local posterior $\pi_\sigma(\cdot | x)$ becomes a Gaussian, and the mean-shift has a closed form:

$$\mathbb{E}[u - x \mid x] \approx -\sigma^2 (I + \sigma^2 H(x))^{-1} g(x)$$

Therefore:

$$-\nabla_x \bar{E}_\sigma(x) \approx -(I + \sigma^2 H(x))^{-1} \nabla E(x)$$

**In simple words:** Instead of sampling random neighbors, use the local curvature of the energy landscape. The Hessian $H(x)$ describes how the energy curves around $x$ — flat directions vs. steep ones. The term $(I + \sigma^2 H(x))^{-1}$ is a curvature correction that dampens the gradient in steep directions and amplifies it in flat ones. Without the Hessian, this reduces to $-\nabla E(x)$ — just the raw energy gradient.

> **Note:** The second-order approximation is essentially a quasi-Newton step on the energy, scaled by $\sigma^2$. When the energy is locally quadratic (which it is everywhere to first order), this is exact. The approximation only breaks down when the energy has significant third-order and higher terms within the Gaussian neighborhood of radius $\sigma$. In practice, if $\sigma$ is small, this should be accurate.

**Section 3.4 — Estimating the sampler-side smoothed score:**

The other term in the drift, $\nabla_x \log(q_\theta * \phi_\sigma)(x)$, also needs to be estimated. Given a mini-batch of samples $\{x_j\}_{j=1}^N$, define Gaussian kernel weights:

$$K_\sigma(x_j, x_i) = \exp\!\left(-\frac{\|x_j - x_i\|^2}{2\sigma^2}\right)$$

Estimated sampler-side score at sample $x_i$:

$$\hat{s}_{q,\sigma}(x_i) = \frac{1}{\sigma^2}\left(\frac{\sum_j K_\sigma(x_j, x_i) x_j}{\sum_j K_\sigma(x_j, x_i)} - x_i\right)$$

**In simple words:** Look at all other samples in your mini-batch. Weight each by how close it is to $x_i$ (Gaussian kernel). The smoothed score at $x_i$ points from $x_i$ toward the weighted average of its nearby batch neighbors. This is a non-parametric kernel density estimate of the generator's smoothed score — no density model needed, just the raw samples.

### 3.5. Training Objective

Everything comes together here. For a latent $z \sim p_0$, generate $x = f_\theta(z)$. Estimate the total drift:

$$\hat{V}(x) = \eta\Big(\hat{g}_{E,\sigma}(x) - \hat{s}_{q,\sigma}(x)\Big)$$

where $\hat{g}_{E,\sigma}(x)$ is the target-side drift (Monte Carlo or second-order approximation) and $\hat{s}_{q,\sigma}(x)$ is the sampler-side smoothed score from the mini-batch estimator.

Construct the **frozen transported target**:

$$\tilde{x} = \text{sg}(x + \hat{V}(x))$$

Then minimize:

$$\mathcal{L}^{\text{sg}}_{E\text{-Drift}}(\theta) = \mathbb{E}_{z \sim p_0} \|f_\theta(z) - \tilde{x}\|_2^2$$

**In simple words:** Take a sample from the generator. Compute where it *should* move using the estimated drift. That moved point becomes the training target. Train the generator to predict that target from the same noise $z$. Crucially, the target $\tilde{x}$ is treated as a fixed label (stop-gradient) — no gradients flow through the drift computation. This makes the loss a simple squared error, easy to optimize.

The loop: generate → estimate drift → move sample → regress generator toward moved sample → repeat.

> **Note:** The stop-gradient is doing a lot of work here. Without it, you'd be differentiating through the drift estimation, which involves the Hessian and importance weights — a second-order-in-parameters mess. By treating the target as fixed, the whole thing becomes a simple least-squares regression step. This is the same trick that makes target networks in RL (like DQN) work: don't backprop through the target, just chase it.

### 3.6. Mini-Batch Implementation

The complete per-step algorithm for a batch of size $N$:

1. Sample latents $z_i \sim p_0$, generate $x_i = f_\theta(z_i)$ for $i = 1, \ldots, N$
2. Estimate sampler-side smoothed score $\hat{s}_{q,\sigma}(x_i)$ via Gaussian mean-shift over the batch
3. Estimate target-side drift $\hat{g}_{E,\sigma}(x_i)$ via Monte Carlo or second-order approximation
4. Compute drift $\hat{V}_t = \eta(\hat{g}_{E,\sigma}(x_i) - \hat{s}_{q,\sigma}(x_i))$
5. Construct frozen targets $\tilde{x}_i = \text{sg}(x_i + \hat{V}_t)$
6. Update $\theta$ by minimizing $\frac{1}{N}\sum_i \|x_i - \tilde{x}_i\|_2^2$

**In simple words:** Each training step is: generate a batch, compute where each sample should move (the drift), treat those moved points as supervised labels, do gradient descent. Clean, simple, stable.

> **Note:** There's no separate replay buffer, no MCMC inner loop, no critic network. The whole thing is just a generator plus a per-step drift estimation. The computational cost per step is $O(N^2)$ for the batch mean-shift (all pairwise kernel evaluations) plus $O(NL)$ for the Monte Carlo target drift. This could get expensive at large $N$, but for the scale of experiments here (small-dimensional Boltzmann targets), it's not an issue.

## 4. Experiments

### 4.1. Experimental Setup

**Target:** 2D Gaussian-mixture Boltzmann with four symmetric modes. The experiment tests (a) whether the sampler recovers each mode's shape, and (b) whether it balances probability mass across all four modes.

**No external baselines** in this draft — the focus is on understanding the method's own behavior.

**Generator architecture:** Residual MLP, latent dim 32, hidden width 256, 3 hidden layers.

**Training:** 10,000 gradient steps, batch size 1024, learning rate $10^{-3}$, $\sigma = \eta = 0.22$, Monte Carlo target drift with $L = 256$ perturbations per sample.

**Evaluation:** 5000 generated vs. 5000 reference samples (seed 42). Metrics: $\ell_2$ mean error, Frobenius covariance error, RBF MMD, mean energy.

> **Note:** No baseline comparisons is a notable omission for a published paper. The experiments are essentially proof-of-concept — they show the method works on toy 2D targets but say nothing about how it compares to e.g. flow matching, FAB, or neural MCMC methods. This is clearly an early-stage preprint.

### 4.2. Quantitative Summary

| Method | Mean $\ell_2$ ↓ | Cov. Fro. ↓ | RBF MMD ↓ | Gen. Energy | Ref. Energy |
|---|---|---|---|---|---|
| Gaussian kernel drifting | 0.0754 | 0.0425 | 0.0020 | 1.0045 | 1.0263 |

The low MMD (0.0020) and close mean energy match indicate the generator has learned to place samples in the correct low-energy regions. First- and second-order statistics of the generated distribution match the target well.

### 4.3. Qualitative Analysis

**Section gist:** The experiments are small-scale (2D targets) but validate the core idea: one-step drifting works. The sampler learns to cover all modes correctly, with quantitative metrics close to reference. The method also handles nonconvex geometries (double-well, banana), suggesting robustness beyond Gaussian mixtures. The main caveat is no comparison to baselines — this is early-stage work.

![[2603.17579v1_p6_1.jpeg|600]]
*Figure 1: Generated samples from the learned one-step sampler on the four-mode Gaussian-mixture Boltzmann target. All four modes are captured with approximately correct geometry.*

Mode balance counts (out of 5000): (1141, 1244, 1332, 1283) — nearly balanced against the ideal 1250 per mode. The main failure mode is a small amount of leakage between neighboring modes, consistent with a smooth transport map. Despite this, the quantitative metrics remain strong.

![[2603.17579v1_p7_1.jpeg|600]]
*Figure 2: Double-well (left) and banana (right) targets. The sampler captures the two-basin structure of the double-well and the curved manifold of the banana target.*

Results extend beyond Gaussian mixtures:
- **Double-well:** mean error 0.0308, covariance error 0.0326, MMD 0.0014
- **Banana:** mean error 0.0226, MMD 0.0019

These non-convex, non-Gaussian targets demonstrate that the drifting objective adapts to curved low-energy manifolds, not just near-Gaussian modes.

> **Note:** The banana target is a nice test case — it has a highly curved support that would cause vanilla Langevin to mix slowly. A smooth transport map can capture it cleanly as long as the latent-to-data mapping has enough expressivity. The fact that it works here is encouraging, but 2D curved targets are still much simpler than molecular geometry or high-dimensional Bayesian posteriors where this method would need to scale.

## 5. Conclusion

The paper proposes drifting as a framework for amortized Boltzmann sampling, training a one-step neural generator via Gaussian-smoothed score transport. The key technical contributions:

1. Deriving the Boltzmann drift from the smoothed energy function (circumventing the normalization constant)
2. Two approximation strategies for the target-side drift (Monte Carlo mean-shift and second-order curvature correction)
3. A mini-batch estimator for the sampler-side smoothed score
4. A stop-gradient training objective that keeps the whole thing simple and stable

Empirical validation on 2D toy targets (Gaussian mixture, double-well, banana) shows the method works: mode coverage is good, quantitative errors are low, and non-Gaussian geometries are handled.

**Future directions:** higher-dimensional image Boltzmann distributions, comparison to iterative samplers under matched compute, adaptive bandwidths, lower-variance target-side estimators.

> **Note:** This paper reads like a clean theoretical/methodological preprint that's doing the right thing in the right direction, but it's very early. The 2D experiments aren't convincing evidence that this will scale — Boltzmann distributions in molecular dynamics or high-dimensional Bayesian inference are vastly harder. The honest future work section acknowledges this. I'd be watching for a follow-up on higher-dimensional targets and a proper comparison to FAB or normalizing flow-based samplers.

