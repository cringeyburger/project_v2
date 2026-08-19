---
title: 'Foundations of Schrödinger Bridges for Generative Modeling — Chapter 6: Generative Modeling with Schrödinger Bridges'
slug: schrodinger-bridges-ch6
type: paper
year: 2026
venue: arXiv
tags:
- schrodinger-bridges
- generative-modeling
- score-matching
- flow-matching
- diffusion-models
- adjoint-matching
- simulation-free
depth: 2.5
source_file: raw/schrodinger-bridges-ocr/schrodinger-bridges-sec6.md
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
# Foundations of Schrödinger Bridges for Generative Modeling — Ch. 6: Generative Modeling with Schrödinger Bridges

**Authors:** Sophia Tang | **Year:** 2026 | **Venue:** arXiv

---

## 6.1. A Primer on Score-Based Generative Modeling

**Section gist:** Score-based generative models learn to reverse a noise-adding process by estimating the score function $\nabla\log p_t$. Training is simulation-free because Gaussian forward processes give a closed-form conditional score $(x_0 - \tilde{x}_t)/\sigma_t^2$. The limitation: everything assumes a Gaussian prior and linear forward dynamics — which means you can't transport between two structured non-Gaussian distributions.

---

This chapter connects the SB theory developed in Chapters 1–5 to the practical generative modeling frameworks you may already know: score-based models, diffusion models, and flow matching. The key insight is that all of these are special cases of the SB framework — and understanding the SB perspective reveals both their unifying structure and their limitations.

**The core idea of score-based generation.** The forward process corrupts clean data $\mathbf{x}_0 \sim p_{\text{data}}$ with a forward SDE:

$$
d\mathbf{X}_t = \mathbf{f}(\mathbf{X}_t, t)\, dt + \sigma_t\, d\mathbf{B}_t, \quad \mathbf{X}_0 \sim \pi_0 := p_{\text{data}}
\tag{6.1}
$$

**In simple words:** A forward process gradually corrupts clean data into noise — like progressively blurring an image until it looks like pure static.

The backward (generative) SDE runs this in reverse using the **time reversal formula**:

$$
d\tilde{\mathbf{X}}_s = \left[-\mathbf{f}(\tilde{\mathbf{X}}_s, T-s) + \sigma_{T-s}^2 \nabla\log\tilde{p}_s(\tilde{\mathbf{X}}_s)\right] ds + \sigma_{T-s}\, d\tilde{\mathbf{B}}_s, \quad \tilde{\mathbf{X}}_0 \sim p_{\text{prior}}
\tag{6.2}
$$

**In simple words:** To reverse the corruption, you need the **score function** $\nabla\log\tilde{p}_s$ — the gradient of the log-density at time $s$. This score tells the reverse SDE which direction makes the noisy sample "more likely" under the current distribution. Run from noise ($p_{\text{prior}}$, e.g. Gaussian), the reverse SDE ends at data ($p_{\text{data}}$).

**Parameterizing the score.** A neural network $\mathbf{s}_\theta(\mathbf{x}, s) \approx \nabla\log\tilde{p}_s(\mathbf{x})$ approximates the score. The learned backward SDE becomes:

$$
d\tilde{\mathbf{X}}_s = \left[-\mathbf{f}(\tilde{\mathbf{X}}_s, T-s) + \sigma_{T-s}^2 \mathbf{s}_\theta(\tilde{\mathbf{X}}_s, s)\right] ds + \sigma_{T-s}\, d\tilde{\mathbf{B}}_s
\tag{6.3}
$$

**The score matching loss.** The canonical training objective minimizes the weighted squared difference between the learned and true scores:

$$
\mathcal{L}_{\text{SM}}(\theta) := \frac{1}{2} \int_0^T \mathbb{E}_{\tilde{p}_s}\left[\lambda(t)\|\nabla\log\tilde{p}_s(\mathbf{x}) - \mathbf{s}_\theta(\mathbf{x}, s)\|^2\right] ds
\tag{Score Matching Loss}
$$

**In simple words:** This says: "at every time step and every point in space, how wrong is your score estimate?" Minimize the average error. This is the loss that trains DDPM, NCSN, and virtually all diffusion models.

**The tractable score formula.** For a Gaussian forward process $p_t(\tilde{\mathbf{x}}_t | \mathbf{x}_0) = \mathcal{N}(\tilde{\mathbf{x}}_t; \mathbf{x}_0, \sigma_t^2 \mathbf{I})$, the conditional score has a closed form:

$$
\nabla\log q_t(\tilde{\mathbf{x}}_t | \mathbf{x}_0) = \boxed{\frac{\mathbf{x}_0 - \tilde{\mathbf{x}}_t}{\sigma_t^2}}
\tag{6.4}
$$

**In simple words:** The score at a noisy point $\tilde{\mathbf{x}}_t$ points directly toward the clean data $\mathbf{x}_0$ — it's just the displacement from noisy to clean, scaled by the noise variance. This is why you can train on individual data-noise pairs without ever computing the true score of the marginal $p_t(\tilde{\mathbf{x}}_t)$.

This yields the practical training objective:

$$
\mathcal{L}_{\text{SM}}(\theta) = \frac{1}{2}\int_0^T \mathbb{E}_{p_t(\tilde{\mathbf{x}}_t|\mathbf{x}_0), p_{\text{data}}(\mathbf{x}_0)}\left[\left\|\frac{\mathbf{x}_0 - \tilde{\mathbf{x}}_t}{\sigma_t^2} - \mathbf{s}_\theta(\mathbf{x}, t)\right\|^2\right] dt
\tag{6.5}
$$

**In simple words:** For each training pair (noisy image, clean image), compute the true conditional score analytically (just $(x_0 - \tilde{x}_t)/\sigma_t^2$), and penalize the network for deviating from it. This is simulation-free — no SDE rollout needed during training.

![[2603.18992v1_p153_1.jpeg|600]]
*Figure 14: Score-based generative models learn the score function $\nabla\log p_t(\mathbf{x})$ of a forward diffusion process. A network $s_\theta(\mathbf{x},t)$ trained via score matching then drives the reverse-time SDE to denoise samples.*

> **Note:** The standard score matching framework is elegant and powerful, but it has a critical hidden assumption: the forward process is a **simple, analytically tractable diffusion** (Gaussian with known mean and variance). This means the prior must be a standard Gaussian (or similar) and the forward dynamics can't depend on the data beyond Gaussian corruption. The rest of Ch. 6 is about what you can do when you break these assumptions — which is exactly what the SB framework enables.

## 6.2. Likelihood Training of Forward-Backward SDEs

*Prerequisites: Section 4.3 (FBSDEs).*

Score matching works beautifully for standard diffusion — but only because the Gaussian forward process makes the score analytically available. For general SBs, the score $\nabla\log\varphi_t$ is not known analytically. This section shows how to train SBs using a **log-likelihood lower bound** derived directly from the FBSDE system.

![[2603.18992v1_p154_1.jpeg|600]]
*Figure 15: Likelihood training of forward and backward Schrödinger potentials. Networks $\mathbf{Z}_t^\theta$ and $\hat{\mathbf{Z}}_t^\phi$ parameterize the forward and backward drifts; the joint SB likelihood loss couples them through alternating training.*

### 6.2.1. The Log-Likelihood in Terms of FBSDEs

Recall from Section 4.3 that the SB solution has log-density $\log p_t^\star(\mathbf{X}_t) = Y_t + \hat{Y}_t$ where $Y_t = \log\varphi_t(\mathbf{X}_t)$ and $\hat{Y}_t = \log\hat{\varphi}_t(\mathbf{X}_t)$. At $t=0$:

$$
\log p_0^\star(\mathbf{x}_0) = \mathbb{E}[Y_0 + \hat{Y}_0 | \mathbf{X}_0 = \mathbf{x}_0]
\tag{6.6}
$$

**In simple words:** The log-probability of a data point under the optimal SB is just the sum of the two log-potentials evaluated at that point. We know the FBSDEs that govern how $Y_t$ and $\hat{Y}_t$ evolve — so we can write out $Y_0$ and $\hat{Y}_0$ by integrating backward.

The FBSDE system (from Ch. 4.3) is:

$$
\left\{ \begin{array}{l}
d\mathbf{X}_t = (\mathbf{f}(\mathbf{X}_t,t) + \sigma_t \mathbf{Z}_t)\, dt + \sigma_t\, d\mathbf{B}_t \\
dY_t = \frac{1}{2}\|\mathbf{Z}_t\|^2\, dt + \mathbf{Z}_t^\top\, d\mathbf{B}_t \\
d\hat{Y}_t = \left(\nabla\cdot(\sigma_t\hat{\mathbf{Z}}_t - \mathbf{f}) + \frac{1}{2}\|\hat{\mathbf{Z}}_t\|^2 + \sigma_t^2 \mathbf{Z}_t^\top\hat{\mathbf{Z}}_t\right) dt + \hat{\mathbf{Z}}_t^\top\, d\mathbf{B}_t
\end{array} \right.
\tag{6.7}
$$

**In simple words:** Three coupled SDEs evolve simultaneously: (1) the particles $\mathbf{X}_t$ driven by the forward potential drift $\mathbf{Z}_t = \sigma_t\nabla\log\varphi_t$; (2) the log forward potential $Y_t$ accumulates kinetic cost $\frac{1}{2}\|\mathbf{Z}_t\|^2$; (3) the log backward potential $\hat{Y}_t$ accumulates a more complex interaction term involving both forward and backward drifts and their divergence.

Rearranging to express $Y_0$ and $\hat{Y}_0$ in terms of terminal values integrated backward:

$$
Y_0 = Y_T - \int_0^T \frac{1}{2}\|\mathbf{Z}_t\|^2\, dt - \int_0^T \mathbf{Z}_t^\top\, d\mathbf{B}_t
\tag{6.10}
$$

$$
\hat{Y}_0 = \hat{Y}_T - \int_0^T \left[\nabla\cdot(\sigma_t\hat{\mathbf{Z}}_t - \mathbf{f}) + \frac{1}{2}\|\hat{\mathbf{Z}}_t\|^2 + \sigma_t^2\mathbf{Z}_t^\top\hat{\mathbf{Z}}_t\right] dt - \int_0^T \hat{\mathbf{Z}}_t^\top\, d\mathbf{B}_t
\tag{6.11}
$$

**In simple words:** The log-likelihood at $t=0$ equals the log-likelihood at $t=T$ (which is known from the terminal distribution) minus the accumulated costs along the trajectory. The Itô stochastic integrals $\int \mathbf{Z}_t^\top d\mathbf{B}_t$ have zero expectation and drop out.

### 6.2.2. The SB Log-Likelihood Formula

Substituting into (6.6) and using $Y_T + \hat{Y}_T = \log p_T^\star(\mathbf{X}_T)$, the zero-mean Itô integrals vanish, leaving:

$$
\log p_0^\star(\mathbf{x}_0) = \mathbb{E}\left[\underbrace{\log p_T^\star(\mathbf{X}_T)}_{\text{(i)}} - \int_0^T \left(\underbrace{\frac{1}{2}\|\mathbf{Z}_t\|^2}_{\text{(ii)}} + \underbrace{\frac{1}{2}\|\hat{\mathbf{Z}}_t\|^2}_{\text{(iii)}} + \underbrace{\nabla\cdot(\sigma_t\hat{\mathbf{Z}}_t - \mathbf{f})}_{\text{(iv)}} + \underbrace{\sigma_t^2\mathbf{Z}_t^\top\hat{\mathbf{Z}}_t}_{\text{(v)}}\right) dt\right]
\tag{6.14}
$$

**In simple words:** The log-likelihood of a data point equals:
- **(i)** How well the forward trajectory ends at the target distribution — the "match reward"
- **(ii)** Minus the forward drift's kinetic cost — penalizes high control effort
- **(iii)** Minus the backward drift's kinetic cost — penalizes high backward control effort
- **(iv)** Minus a divergence consistency term — ensures the drift is compatible with the evolving density
- **(v)** Minus a forward-backward consistency term — $\mathbf{Z}_t \cdot \hat{\mathbf{Z}}_t$ is negative when they point in opposite directions (as they should), so this term rewards drifts that are genuinely time-reversed of each other

> **Note:** Term (v) is the subtle one. The dot product $\mathbf{Z}_t^\top\hat{\mathbf{Z}}_t$ is most negative when the forward and backward drifts are exactly opposite — which is precisely the SB optimality condition. Maximizing the log-likelihood therefore automatically pushes the learned drifts toward being time-reversed mirrors of each other. This is beautiful — the likelihood objective encodes the SB consistency condition without explicitly enforcing it.

### 6.2.3. The SB Loss and Training Scheme

**Section gist:** Section 6.2 shows how to train a Schrödinger bridge by maximizing a log-likelihood lower bound derived from the FBSDE system. The log-likelihood of a data point decomposes into five interpretable terms (terminal match reward minus four cost terms). Training alternates between optimizing the forward and backward drift networks while keeping the other frozen — an analogue of Sinkhorn's algorithm on path measures. Trajectories are stored in a replay buffer to avoid backpropagating through the SDE.

---

Parameterize $\mathbf{Z}_t \approx \mathbf{Z}_t^\theta$ and $\hat{\mathbf{Z}}_t \approx \hat{\mathbf{Z}}_t^\phi$. The **SB likelihood lower bound** is:

$$
\mathcal{L}_{\text{SB}}(\theta,\phi) = \mathbb{E}\left[\log p_T^\star(\mathbf{X}_T)\right] - \int_0^T \mathbb{E}\left[\frac{1}{2}\|\mathbf{Z}_t^\theta\|^2 + \frac{1}{2}\|\hat{\mathbf{Z}}_t^\phi\|^2 + \nabla\cdot(\sigma_t\hat{\mathbf{Z}}_t^\phi - \mathbf{f}) + \sigma_t^2 (\mathbf{Z}_t^\theta)^\top\hat{\mathbf{Z}}_t^\phi\right] dt
\tag{6.16}
$$

**In simple words:** This is the likelihood objective you actually maximize during training. It's a lower bound because we're parameterizing the potentials approximately. Maximizing it makes the forward and backward drifts consistent with both endpoint distributions.

**The problem:** Jointly training $\theta$ and $\phi$ requires backpropagating through the SDE — maintaining the entire computational graph of the trajectory. This is computationally explosive for high-dimensional data.

**The solution — symmetric alternating training:**

SBs have a key symmetry: the forward SB and the backward SB are each other's time-reversed counterparts. This allows alternating optimization:

1. **Train $\phi$ (backward drift) given frozen $\theta$**: Generate trajectories with $\mathbf{Z}_t^{\bar{\theta}}$ (stopgrad on $\theta$), then maximize the backward objective:

$$
\hat{\mathcal{L}}_{\text{SB}}(\phi) = -\int_0^T \mathbb{E}_{\mathbf{X}_{0:T} \sim \mathbb{P}^{\bar{\theta}}}\left[\frac{1}{2}\|\hat{\mathbf{Z}}_t^\phi\|^2 + \nabla\cdot(\sigma_t\hat{\mathbf{Z}}_t^\phi - \mathbf{f}) + \sigma_t^2(\mathbf{Z}_t^{\bar{\theta}})^\top\hat{\mathbf{Z}}_t^\phi\right] dt
\tag{6.17}
$$

2. **Train $\theta$ (forward drift) given frozen $\phi$**: Generate trajectories with $\hat{\mathbf{Z}}_t^{\bar{\phi}}$ (from prior $\pi_T$ backward), then maximize the symmetric forward objective.

**In simple words:** Alternate between two steps. First, fix the forward model and train the backward model to match the forward trajectories. Then, fix the backward model and train the forward model to match the backward trajectories. Keep alternating — this is Sinkhorn's algorithm applied to path measures instead of discrete couplings.

Crucially, trajectories can be stored in a **replay buffer** — you don't need to backprop through the SDE solver. You generate trajectories once, store the states, and then do multiple gradient updates on $\phi$ (or $\theta$) using those stored states. This makes the algorithm tractable for high-dimensional data.

> **Note:** The replay buffer trick is clever but introduces an approximation: the stored trajectories are generated by the old model, not the current one. This means each gradient step is slightly off-policy. The bias is controlled by refreshing the buffer frequently. Chen et al. (2021) show this still converges in practice — but there's no theoretical convergence guarantee for the approximate version, which is an open problem.

> **Note:** The structure here mirrors DDPM training almost perfectly. DDPM fixes the forward process analytically, trains the backward network. The SB version fixes the forward network temporarily (via stopgrad), trains the backward, then switches. The SB version is more general because the forward process is also learned — not fixed to Gaussian.

## 6.3. Diffusion Schrödinger Bridge Matching (DSBM)

*Prerequisites: Section 4.5 (IMF).*

Section 6.2's likelihood approach requires simulating full SDE trajectories with gradient tracking — computationally brutal for images. Section 6.3 takes a different path: reformulate the IMF algorithm as a neural network training problem, giving **Diffusion Schrödinger Bridge Matching (DSBM)** (Shi et al., 2023).

### 6.3.1. From IMF to DSBM

Recall from Section 4.5 that IMF alternates:
1. **Markovian projection** $\mathbb{M} = \text{proj}_\mathcal{M}(\Pi)$: find the nearest Markov process to $\Pi$
2. **Reciprocal projection** $\Pi = \mathbb{M}\mathbb{Q}_{|0,T}$: fix the endpoint coupling, recondition on bridges

DSBM makes this concrete by parameterizing both the forward and reverse Markovian projections as SDEs.

**Proposition 6.1 (Forward and Reverse Markovian Projection SDEs).** Given a mixture of bridges $\Pi \in \mathcal{R}(\mathbb{Q})$, the Markovian projection admits both forward and backward SDE forms:

$$
d\mathbf{X}_t = \left(\mathbf{f}(\mathbf{X}_t,t) + \sigma_t^2 \mathbb{E}_{\Pi_{T|t}}\left[\nabla\log\mathbb{Q}_{T|t}(\mathbf{X}_T|\mathbf{X}_t) | \mathbf{X}_t\right]\right) dt + \sigma_t\, d\mathbf{B}_t
\tag{6.21}
$$

$$
d\hat{\mathbf{X}}_s = \left(-\mathbf{f}(\mathbf{X}_s, T-s) + \sigma_{T-s}^2 \mathbb{E}_{\Pi_{0|T-s}}\left[\nabla\log\mathbb{Q}_{T-s|0}(\hat{\mathbf{X}}_s|\hat{\mathbf{X}}_T) | \hat{\mathbf{X}}_s\right]\right) dt + \sigma_{T-s}\, d\hat{\mathbf{B}}_s
\tag{6.22}
$$

**In simple words:** The forward Markovian projection SDE has a drift that points toward the terminal state $\mathbf{X}_T$ — specifically, it's the average score of $\mathbb{Q}_{T|t}$ (the reference bridge conditional), conditioned on the current state $\mathbf{X}_t$ and weighted over where $\mathbf{X}_T$ might be under the current mixture. The reverse SDE is the time-reversed mirror. Crucially, these SDEs have the reference bridge's conditional score $\nabla\log\mathbb{Q}_{T|t}$ baked in — and for Gaussian references, this is analytically tractable.

### 6.3.2. The DSBM Algorithm

Parameterize the forward drift with $\mathbf{u}_\theta(\mathbf{x},t)$ and the reverse drift with $\mathbf{u}_\phi(\mathbf{x},t)$. DSBM alternates:

**(1a)** Solve the forward Markovian projection by minimizing:

$$
\mathcal{L}_{\text{DSBM}}(\theta) = \int_0^T \mathbb{E}_{\Pi_{t,T}}\left[\left\|\sigma_t\nabla\log\mathbb{Q}_{T|t}(\mathbf{X}_T|\mathbf{X}_t) - \mathbf{u}_\theta(\mathbf{X}_t, t)\right\|^2\right] dt
\tag{Forward DSBM Loss}
$$

**(1b)** Reciprocal projection: sample endpoint pairs $(\mathbf{x}_0, \mathbf{x}_T)$ from the forward SDE, then resample intermediate states $\mathbf{X}_t \sim \mathbb{Q}_{t|0,T}(\cdot|\mathbf{x}_0, \mathbf{x}_T)$ from the reference bridge.

**(2a)** Solve the reverse Markovian projection:

$$
\mathcal{L}_{\text{DSBM}}(\phi) = \int_0^T \mathbb{E}_{\Pi_{t,0}}\left[\left\|\sigma_t\nabla\log\mathbb{Q}_{t|0}(\mathbf{X}_t|\mathbf{X}_0) - \mathbf{u}_\phi(\mathbf{X}_t, t)\right\|^2\right] dt
\tag{Reverse DSBM Loss}
$$

**(2b)** Reciprocal projection using the reverse SDE's endpoint pairs.

**In simple words:** At each step, sample endpoint pairs $(x_0, x_T)$ from the current model, resample intermediate states $x_t$ from the reference bridge conditional (this is the reciprocal projection — it re-anchors the distribution to reference bridges), and then regress the drift network to match the target score $\sigma_t\nabla\log\mathbb{Q}_{T|t}$. The key computational advantage: evaluating $\nabla\log\mathbb{Q}_{T|t}$ doesn't require a neural network — it's the score of the reference bridge, which is available in closed form for Gaussian references.

The optimal solutions satisfy:

$$
\mathbf{u}_{\theta^\star}(\mathbf{x},t) = \sigma_t\mathbb{E}_{\Pi_{T|t}}\left[\nabla\log\mathbb{Q}_{T|t}(\mathbf{X}_T|\mathbf{X}_t) | \mathbf{X}_t=\mathbf{x}\right]
\tag{6.23}
$$

$$
\mathbf{u}_{\phi^\star}(\mathbf{x},t) = \sigma_t\mathbb{E}_{\Pi_{0|t}}\left[\nabla\log\mathbb{Q}_{t|0}(\mathbf{X}_t|\mathbf{X}_0) | \mathbf{X}_t=\mathbf{x}\right]
\tag{6.24}
$$

**Convergence:** By Theorem 4.17 (IMF convergence), the DSBM fixed point is the optimal SB $\mathbb{P}^\star$.

### 6.3.3. Joint Training with Consistency Loss

**Section gist:** DSBM turns the abstract IMF algorithm into neural network training: parameterize forward and backward control drifts, alternate between regressing them to match reference bridge scores, and resample intermediate states from the reference bridge (the reciprocal projection). A consistency loss enforces that forward and backward drifts are time-reversed mirrors of each other. Joint training with all three losses converges to the optimal SB. The limitation: still requires SDE simulation to generate endpoint pairs.

---

To avoid running alternating forward/backward updates separately, Shi et al. (2023) show both objectives can be trained simultaneously. The forward and backward SDEs after training:

$$
\mathbb{M}_f^{n+1}: d\mathbf{X}_t = [\mathbf{f}(\mathbf{X}_t,t) + \sigma_t\mathbf{u}_\theta(\mathbf{X}_t,t)]\, dt + \sigma_t\, d\mathbf{B}_t, \quad \mathbf{X}_0 \sim \pi_0
\tag{6.25}
$$

$$
\mathbb{M}_b^{n+1}: d\tilde{\mathbf{X}}_s = [-\mathbf{f}(\tilde{\mathbf{X}}, T-s) + \sigma_{T-s}\mathbf{u}_\phi(\tilde{\mathbf{X}}_s, T-s)]\, ds + \sigma_{T-s}\, d\mathbf{B}_s, \quad \tilde{\mathbf{X}}_0 \sim \pi_T
\tag{6.26}
$$

At equilibrium, reversing $\mathbb{M}_f$ should give $\mathbb{M}_b$. Using the time reversal formula, the reversed backward drift should satisfy $\mathbf{u}_\theta + \mathbf{u}_\phi = \sigma_t\nabla\log\Pi_t$ — which motivates the **consistency loss**:

$$
\mathcal{L}_{\text{cons}}(\theta,\phi) = \int_0^T \mathbb{E}_{\Pi_t}\left[\left\|\mathbf{u}_\theta(\mathbf{X}_t,t) + \mathbf{u}_\phi(\mathbf{X}_t,t) - \sigma_t\nabla\log\Pi_t(\mathbf{X}_t)\right\|^2\right] dt
\tag{Consistency Loss}
$$

The marginal score decomposes as:

$$
\nabla\log\Pi_t(\mathbf{x}) = \mathbb{E}_{\Pi_{T|t}}\left[\nabla\log\mathbb{Q}_{T|t}|\mathbf{X}_t=\mathbf{x}\right] + \mathbb{E}_{\Pi_{0|t}}\left[\nabla\log\mathbb{Q}_{t|0}|\mathbf{X}_t=\mathbf{x}\right]
\tag{6.28}
$$

**In simple words:** The score of the current distribution at time $t$ splits into two parts: "how much does the future endpoint contribute?" and "how much does the past endpoint contribute?" This splitting makes the consistency loss fully computable from the reference bridge scores — no extra neural network needed.

The total training loss is:

$$
\mathcal{L}_{\text{DSBM}}(\theta,\phi) = \mathcal{L}_{\text{DSBM}}(\theta) + \mathcal{L}_{\text{DSBM}}(\phi) + \lambda\mathcal{L}_{\text{cons}}(\theta,\phi)
\tag{6.29}
$$

![[2603.18992v1_p159_1.jpeg|600]]
*Figure 16: DSBM alternates between forward and backward Markovian projections (updating $\mathbf{u}_\theta$ and $\mathbf{u}_\phi$ respectively) and reciprocal projections (resampling intermediate states from the reference bridge). Convergence gives the optimal SB.*

![[2603.18992v1_p160_1.jpeg|600]]
*Figure 17: Conditional score and flow matching learn bridge dynamics by conditioning on endpoint pairs $(x_0, x_T)$. The learned drifts produce the SB when the coupling $\pi_{0,T}$ is chosen to be the entropic OT coupling $\pi_{0,T}^\star$.*

> **Note:** DSBM is conceptually beautiful — it's literally "Sinkhorn on path measures." But it still requires simulating SDEs for the reciprocal projection step. The resampling of $\mathbf{X}_t \sim \mathbb{Q}_{t|0,T}(\cdot|x_0,x_T)$ can be done analytically for Gaussian references (it's just a Gaussian bridge sample), which avoids SDE simulation for that step. But you still need to simulate the full forward/backward SDEs to get the endpoint pairs. This is what makes DSBM more expensive than score/flow matching (Section 6.4).

> **Note:** The consistency loss (6.28) is clever. It avoids computing $\nabla\log\Pi_t$ directly (which would require density estimation) by decomposing it into forward and backward endpoint scores — both analytically available from the reference bridge. This is a key insight from Shi et al. (2023).

## 6.4. Simulation-Free Score and Flow Matching ([SF]²M)

*Prerequisites: Sections 4.1, 4.2.*

DSBM (Section 6.3) still requires SDE simulation to generate training trajectories. The key insight of [SF]²M (Tong et al., 2023) is: **you don't need to simulate the SDE at all during training**. If you have the optimal coupling $\pi_{0,T}^\star$, you can sample intermediate states $\mathbf{x}_t$ directly from the reference bridge conditional — no SDE rollout required.

### 6.4.1. Setup: SB as a Mixture of Brownian Bridges

From Section 4.1 (Corollary 4.2): the SB solution $\mathbb{P}^\star$ with pure Brownian reference $\sigma\mathbb{B}$ is exactly the mixture of Brownian bridges weighted by the entropic OT coupling $\pi_{0,T}^\star$:

$$
\mathbb{P}^\star = \int \mathbb{Q}(\cdot|\mathbf{x}_0, \mathbf{x}_T)\, d\pi_{0,T}^\star(\mathbf{x}_0, \mathbf{x}_T)
$$

**In simple words:** The optimal SB path measure is just a weighted average of reference bridges between all pairs of source-target points. Given $\pi_{0,T}^\star$, you can generate SB samples by: (1) sample a pair $(x_0, x_T) \sim \pi_{0,T}^\star$; (2) sample a Brownian bridge intermediate $x_t \sim \mathbb{Q}_{t|0,T}(\cdot|x_0,x_T)$ — this is a Gaussian, analytically available. No simulation needed.

The forward-backward SDE system from Section 4.2:

$$
\begin{cases}
d\mathbf{X}_t = \sigma_t \mathbf{u}(\mathbf{X}_t, t)\, dt + \sigma_t\, d\mathbf{B}_t \\
d\tilde{\mathbf{X}}_s = \left[-\sigma_t\mathbf{u}(\tilde{\mathbf{X}}_s, T-s) + \sigma_{T-s}^2\nabla\log p(\tilde{\mathbf{X}}_s, T-s)\right] ds + \sigma_{T-s}\, d\tilde{\mathbf{B}}_s
\end{cases}
\tag{6.30}
$$

**In simple words:** The reverse SDE needs both the control $\mathbf{u}$ (which steers samples toward the target) and the score $\nabla\log p_t$ (which corrects for the entropy produced by the forward diffusion). [SF]²M learns both simultaneously.

### 6.4.2. Conditional Score and Flow Matching (Proposition 6.3)

**Definition 6.2 (Unconditional Objective).** Match control drift $\mathbf{u}_\theta$ and score $\mathbf{s}_\theta$ to the SB's true velocity and score:

$$
\mathcal{L}_{\text{U[SF]²M}}(\theta) := \int_0^T \mathbb{E}_{p_t}\left[\|\mathbf{u}_\theta(\mathbf{x},t) - \mathbf{u}(\mathbf{x},t)\|^2 + \lambda(t)^2\|\mathbf{s}_\theta(\mathbf{x},t) - \nabla\log p_t^\star(\mathbf{x})\|^2\right] dt
\tag{Unconditional Objective}
$$

**In simple words:** Train two networks jointly — one for the velocity field and one for the score — both targeting the true SB's fields. Problem: $\mathbf{u}(\mathbf{x},t)$ and $\nabla\log p_t^\star(\mathbf{x})$ are intractable for general distributions.

**Solution:** Replace marginal targets with conditional targets from the bridge conditional $(x_0, x_T)$.

For a Brownian bridge between $(x_0, x_T)$, the conditional velocity and score are **analytically available**:

$$
\mathbf{u}(\mathbf{x}, t | \mathbf{x}_0, \mathbf{x}_T) = \frac{1-2t}{t(1-t)}\left(\mathbf{x} - (t\mathbf{x}_T + (1-t)\mathbf{x}_0)\right) + (\mathbf{x}_T - \mathbf{x}_0)
$$

$$
\nabla\log p_t(\mathbf{x}|\mathbf{x}_0, \mathbf{x}_T) = \frac{t\mathbf{x}_T + (1-t)\mathbf{x}_0 - \mathbf{x}}{\sigma_t^2 t(1-t)}
\tag{6.31}
$$

**In simple words:** Given two endpoints, the Brownian bridge conditional is Gaussian. The conditional velocity is determined by the bridge's mean and how far the current point deviates from it. The conditional score points from the current point toward the bridge's mean, scaled by the bridge variance. Both are formulas — no neural networks, no simulation.

**Proposition 6.3 (Conditional = Unconditional Gradients).** The conditional objective:

$$
\mathcal{L}_{[\text{SF}]^2\text{M}}(\theta) := \int_0^T \mathbb{E}_{p_{t|0,T},\pi_{0,T}}\left[\|\mathbf{v}_\theta(\mathbf{x},t) - \mathbf{u}(\mathbf{x},t|\mathbf{x}_0,\mathbf{x}_T)\|^2 + \lambda(t)^2\|\mathbf{s}_\theta(\mathbf{x},t) - \nabla\log p_t(\mathbf{x}|\mathbf{x}_0,\mathbf{x}_T)\|^2\right] dt
\tag{Conditional Objective}
$$

has the same gradient as the unconditional objective:

$$
\nabla_\theta \mathcal{L}_{[\text{SF}]^2\text{M}}(\theta) = \nabla_\theta \mathcal{L}_{\text{U[SF]²M}}(\theta)
$$

**In simple words:** Even though we're training with conditional bridge targets (which are easy to compute), the resulting network learns the correct unconditional fields (which are hard to compute). This is because the cross-term in the expanded loss — $\langle\mathbf{w}_\theta, \mathbf{w}_{cond}\rangle$ — has the same gradient under expectation over $(x_0, x_T)$ as $\langle\mathbf{w}_\theta, \mathbf{w}_{uncond}\rangle$ under the marginal expectation over $x$. The proof uses Fubini's theorem to swap integration order.

**Proof sketch (key step):** Expand $\|\mathbf{w}_\theta - \mathbf{w}_{cond}\|^2 = \|\mathbf{w}_\theta\|^2 - 2\langle\mathbf{w}_\theta, \mathbf{w}_{cond}\rangle + \|\mathbf{w}_{cond}\|^2$. The first term doesn't depend on $(x_0, x_T)$. The last term doesn't depend on $\theta$. The middle cross-term:

$$
\mathbb{E}_{p_{t|0,T},\pi_{0,T}}\left[\langle\mathbf{w}_\theta(\mathbf{x},t), \mathbf{w}(\mathbf{x},t|\mathbf{x}_0,\mathbf{x}_T)\rangle\right] = \mathbb{E}_{p_t}\left[\langle\mathbf{w}_\theta(\mathbf{x},t), \mathbf{w}(\mathbf{x},t)\rangle\right]
\tag{6.37}
$$

This equality follows by substituting the definition of $\mathbf{w}(\mathbf{x},t) = \mathbb{E}_{p_{0,T|t}}\left[\mathbf{w}(\mathbf{x},t|\cdot)\right]$ and applying Fubini. $\square$

### 6.4.3. Score and Flow Matching Recovers the SB (Proposition 6.4)

**Section gist:** [SF]²M is the simulation-free SB training algorithm: solve static entropic OT first (Sinkhorn) to get the optimal coupling, then train velocity and score networks by regressing to analytically-available Brownian bridge conditionals. The gradient equivalence theorem (Proposition 6.3) ensures this conditional training learns the correct marginal fields. Proposition 6.4 establishes that using the entropic OT coupling exactly recovers the SB — the missing link between static and dynamic SB theory.

---

**Proposition 6.4.** If networks $\mathbf{v}_\theta^\star$ and $\mathbf{s}_\theta^\star$ globally minimize the Conditional Objective under the **entropic OT coupling** $\pi_{0,T}^\star$ (equation 6.38), then the resulting SDE:

$$
d\mathbf{X}_t = \left[\mathbf{v}_\theta^\star(\mathbf{X}_t, t) + \sigma_t^2 \mathbf{s}_\theta^\star(\mathbf{X}_t, t)\right] dt + \sigma_t\, d\mathbf{B}_t, \quad \mathbf{X}_0 \sim \pi_0
\tag{6.39}
$$

generates the **Schrödinger bridge** $\mathbb{P}^\star$.

**In simple words:** The critical piece is the coupling. If you train with the random coupling $\pi_0 \otimes \pi_T$ (i.e., randomly pair source and target samples), you get something, but not the SB. You need to first solve the static SB / entropic OT problem (using Sinkhorn) to get the optimal coupling $\pi_{0,T}^\star$, then use those optimally-paired $(x_0, x_T)$ pairs for training. The coupling is the bridge between static OT theory and dynamic flow matching.

**The two-stage algorithm:**
1. Solve static entropic OT → get optimal coupling $\pi_{0,T}^\star$ (use Sinkhorn)
2. Train $(\mathbf{v}_\theta, \mathbf{s}_\theta)$ on the Conditional Objective using $(x_0, x_T) \sim \pi_{0,T}^\star$ and $x_t \sim \mathbb{Q}_{t|0,T}(\cdot|x_0,x_T)$

No SDE simulation at training time. Only Gaussian bridge samples.

> **Note:** This is the cleanest result in Ch. 6. The connection between static SB (Sinkhorn) and dynamic SB (SDE generation) is made explicit: solve Sinkhorn once, train the velocity/score network on the resulting pairs, and you get the full SB. The simulation-free training means no backprop through ODE/SDE solvers — which is a major practical win.

> **Note:** The key limitation: you need samples from **both** $\pi_0$ and $\pi_T$. This works for image translation (samples from source domain + samples from target domain). But if $\pi_T$ is only known through an energy function (as in molecular dynamics or Boltzmann sampling), you can't directly sample from it. This is the gap addressed by Section 6.5 (Adjoint Matching).

## 6.5. Schrödinger Bridge with Adjoint Matching

*Prerequisites: Chapter 3 (SB as SOC).*

[SF]²M (Section 6.4) is simulation-free and elegant — but requires samples from both $\pi_0$ **and** $\pi_T$. If $\pi_T$ is only known through an energy function (e.g. Boltzmann distribution $\pi_T \propto e^{-E(x)}$), you can't directly sample from it. **Adjoint Matching (AM)** solves the SB using only the energy function, without explicit target samples.

The core idea: instead of matching the score/velocity to analytically-known targets, AM learns the optimal control by matching it to the gradient of the accumulated future cost — the **adjoint state** — which can be estimated by simulating forward and evaluating the cost along trajectories.

![[2603.18992v1_p171_1.jpeg|600]]
*Figure 18: Schrödinger bridge with adjoint matching alternates between optimizing the forward half-bridge (SB-AM loss for $\mathbf{u}(\mathbf{x},t)$) and the backward half-bridge (corrector matching loss for $\tilde{\mathbf{Z}}_T(\mathbf{X}_T)$).*

### 6.5.1. The Adjoint State (Definition 6.5)

Recall from Chapter 3 that the optimal SB control satisfies $\mathbf{u}^\star(\mathbf{x},t) = -\sigma_t\nabla V_t(\mathbf{x})$ where $V_t$ is the SOC value function. The **adjoint state** is the path-dependent gradient of the cost-to-go:

$$
\mathbf{a}(\mathbf{X}_{t:T}, t) = \nabla\left(\int_t^T \left(\frac{1}{2}\|\mathbf{u}(\mathbf{X}_s,s)\|^2 + c(\mathbf{X}_s,s)\right) ds + \Phi(\mathbf{X}_T)\right)
\tag{6.43}
$$

**In simple words:** The adjoint state at time $t$ is the gradient (with respect to the current position $\mathbf{X}_t$) of all future costs along the trajectory from $t$ to $T$: the kinetic energy of the remaining control effort plus the terminal cost. It encodes "if I'm at position $x$ at time $t$, how does the remaining cost change if I move slightly in direction $v$?" This is exactly what you need to find the optimal control — you want to set $u = -\sigma_t \cdot (\text{this gradient})$.

The expectation of the adjoint state gives the value function gradient:

$$
\nabla J(\mathbf{x},t;\mathbf{u}) = \mathbb{E}_{\mathbf{X}_{t:T} \sim \mathbb{P}^u}\left[\mathbf{a}(\mathbf{X}_{t:T},t) | \mathbf{X}_t = \mathbf{x}\right]
\tag{6.44}
$$

The adjoint state evolves backward in time from terminal condition $\mathbf{a}(\mathbf{X},T) = \nabla_{\mathbf{x}_T}\Phi(\mathbf{X}_T)$:

$$
\frac{d}{dt}\mathbf{a}(\mathbf{X}_{t:T},t;\mathbf{u}) = -\left[\mathbf{a}^\top\nabla(\mathbf{f} + \sigma_t\mathbf{u}) + \nabla\left(c + \frac{1}{2}\|\mathbf{u}\|^2\right)\right]
\tag{6.45}
$$

**In simple words:** The adjoint state flows backward in time — terminal conditions flow backward like a reverse-time ODE. At time $T$ you know the cost gradient exactly ($\nabla\Phi(X_T)$), and you integrate backward to get the cost gradient at earlier times.

### 6.5.2. Basic Adjoint Matching (Proposition 6.6)

Instead of minimizing the SOC objective directly (which requires importance weighting), AM minimizes a simpler **self-consistency** loss:

$$
\mathcal{L}_{\text{basic-AM}}(\mathbf{u}) := \mathbb{E}_{\mathbf{X}_{0:T} \sim \mathbb{P}^{\bar{u}}}\left[\frac{1}{2}\int_0^T \|\mathbf{u}(\mathbf{X}_t,t) + \sigma_t\mathbf{a}(\mathbf{X}_{t:T},t;\bar{\mathbf{u}})\|^2\, dt\right], \quad \bar{\mathbf{u}} = \text{stopgrad}(\mathbf{u})
\tag{6.47}
$$

**In simple words:** At the optimum, the control $\mathbf{u}$ should equal $-\sigma_t \mathbb{E}[\mathbf{a}|\mathbf{X}_t]$. This loss penalizes deviations from that self-consistency condition — squeezing $\mathbf{u}$ toward $-\sigma_t \cdot \text{adjoint}$. The stopgrad means trajectories are generated with the frozen control $\bar{\mathbf{u}}$; only the prediction head $\mathbf{u}(\mathbf{X}_t,t)$ is differentiated through.

**Proposition 6.6:** The unique minimizer of $\mathcal{L}_{\text{basic-AM}}$ is the optimal control $\mathbf{u}^\star$.

**Proof sketch:** Computing the functional derivative (first variation with respect to $\mathbf{u}$) and setting it to zero gives $\mathbf{u}(\mathbf{x},t) = -\sigma_t\mathbb{E}[\mathbf{a}|\mathbf{X}_t=\mathbf{x}] = -\sigma_t\nabla J(\mathbf{x},t;\mathbf{u})$. This is exactly the HJB fixed-point condition — any control satisfying this is optimal (proven via Proposition 6.7: the HJB has a unique solution).

> **Note:** The beauty here is the stopgrad. You don't differentiate through the SDE that generates trajectories — you just differentiate through the regression head that predicts $\mathbf{u}(\mathbf{x},t)$ from position. This avoids memory-expensive backprop through ODE/SDE solvers.

### 6.5.3. Lean Adjoint Matching (Definition 6.8, Proposition 6.9)

The basic adjoint $\mathbf{a}$ requires computing the Jacobian $\nabla\mathbf{u}(\mathbf{x},t)$ — expensive. Domingo-Enrich et al. (2024) show that at optimality, the $\mathbf{u}$-dependent terms in the adjoint ODE vanish. This motivates the **lean adjoint** $\tilde{\mathbf{a}}$, which drops these terms:

$$
\frac{d}{dt}\tilde{\mathbf{a}}(\mathbf{X}_{t:T},t) = -\left[\tilde{\mathbf{a}}^\top\nabla\mathbf{f}(\mathbf{X}_t,t) + \nabla c(\mathbf{X}_t,t)\right], \quad \tilde{\mathbf{a}}(\mathbf{X},T) = \nabla\Phi(\mathbf{X}_T)
\tag{6.62}
$$

**In simple words:** The lean adjoint doesn't need the Jacobian of the control at all. It only depends on the Jacobian of the reference drift $\nabla\mathbf{f}$ and the gradient of the running cost $\nabla c$ — both fixed, not learned. This dramatically reduces computational cost.

**Proposition 6.9:** The lean AM objective $\mathcal{L}_{\text{AM}}(\mathbf{u}) = \mathbb{E}\left[\frac{1}{2}\int_0^T \|\mathbf{u}(\mathbf{X}_t,t) + \sigma_t\tilde{\mathbf{a}}(\mathbf{X}_{t:T},t)\|^2\, dt\right]$ has the same unique minimizer $\mathbf{u}^\star$ as the basic AM.

**Proof sketch (key step):** Show that any critical point $\hat{\mathbf{u}}$ of $\mathcal{L}_{\text{AM}}$ satisfies $\hat{\mathbf{u}} = -\sigma_t\mathbb{E}[\tilde{\mathbf{a}}|\mathbf{X}_t]$, and that this is also a critical point of $\mathcal{L}_{\text{basic-AM}}$. The key identity: adding the "zero-expectation balancing condition" (6.67) to the lean adjoint equation recovers the basic adjoint. $\square$

### 6.5.4. Simplified AM for Pure Brownian Reference

When $\mathbf{f} \equiv 0$ (pure Brownian motion) and $c \equiv 0$ (no running cost), the lean adjoint ODE has zero right-hand side — the lean adjoint is **constant in time**:

$$
\tilde{\mathbf{a}}(\mathbf{X}_{t:T},t) = \nabla_{\mathbf{x}_T}\Phi(\mathbf{X}_T) \quad \text{for all } t \in [0,T]
$$

**In simple words:** When there's no running cost and no reference drift, the adjoint is just the terminal gradient — the gradient of the terminal cost evaluated at $X_T$. This is the simplest possible case: run forward, evaluate $\nabla\Phi(X_T)$ at the endpoint, regress the drift to match it.

This gives the **Simplified AM Objective**:

$$
\mathcal{L}_{\text{simple-AM}}(\mathbf{u}) := \mathbb{E}_{\mathbf{X}_{0:T} \sim \mathbb{P}^{\bar{u}}}\left[\frac{1}{2}\int_0^T \|\mathbf{u}(\mathbf{X}_t,t) + \sigma_t\nabla_{\mathbf{x}_T}\Phi(\mathbf{X}_T)\|^2\, dt\right]
\tag{Simplified AM Objective}
$$

### 6.5.5. Reciprocal AM and Adjoint Sampling

The simplified AM still requires simulating full trajectories to get $X_T$. Havens et al. (2025) exploit the reciprocal class property: the SB $\mathbb{P}^\star$ is in $\mathcal{R}(\mathbb{Q})$, so the conditional distribution of $X_t$ given $X_T$ under $\mathbb{P}^\star$ equals the reference bridge conditional $\mathbb{Q}_{t|T}$ — a Gaussian, available analytically:

$$
\mathbb{P}^\star(\mathbf{X}_t, \mathbf{X}_T) = \pi_T(\mathbf{X}_T)\,\mathbb{Q}_{t|T}(\mathbf{X}_t|\mathbf{X}_T)
\tag{6.71}
$$

This gives the **Reciprocal AM Loss**:

$$
\mathcal{L}_{\text{RAM}}(\mathbf{u}) := \mathbb{E}_{\mathbf{X}_t \sim \mathbb{Q}_{t|T}^{\bar{u}},\, \mathbf{X}_T \sim p_T^{\bar{u}}}\left[\frac{1}{2}\int_0^T \|\mathbf{u}(\mathbf{X}_t,t) + \sigma_t\nabla_{\mathbf{x}_T}\Phi(\mathbf{X}_T)\|^2\, dt\right]
\tag{Reciprocal AM Loss}
$$

**In simple words:** Sample terminal states $X_T$ from the current model's terminal distribution $p_T^{\bar{u}}$, evaluate $\nabla\Phi(X_T)$, and store them. Then, given each $X_T$, generate arbitrarily many intermediate states $X_t \sim \mathbb{Q}_{t|T}(\cdot|X_T)$ from the Gaussian bridge conditional — no SDE simulation needed for the intermediate states. This massively reduces compute: one forward SDE pass gives many training pairs.

**The Adjoint Sampling Algorithm** (Havens et al., 2025):
1. Simulate forward SDE with $\bar{\mathbf{u}}$ to get terminal samples $\{X_T^i, \nabla_{x_T^i}\Phi(X_T^i)\}$ → store in replay buffer $\mathcal{B}$
2. Sample intermediate states $X_t \sim \mathbb{Q}_{t|T}(\cdot|X_T)$ from the buffer, optimize the Reciprocal AM Loss

Repeat until convergence.

**Proposition 6.10:** Adjoint sampling is equivalent to alternating reciprocal and Markovian projections. The unique fixed point is $\mathbf{u}^\star$.

> **Note:** The Reciprocal AM is a beautiful application of the reciprocal class theory from Ch. 4. The key insight: conditional on an endpoint $X_T$, the distribution of $X_t$ under the optimal SB is exactly the reference bridge conditional. So you can generate unlimited training data for the intermediate states — just sample from a Gaussian — without any extra model evaluation.

### 6.5.6. SB Adjoint Matching and Corrector Matching

**Limitation of basic adjoint matching:** Requires a **memoryless** reference (Dirac delta prior $\pi_0 = \delta_0$) to avoid the initial value bias (Section 3). This restricts to sampling from $\pi_T$ (not transport between $\pi_0$ and $\pi_T$).

**The fix:** Use the SB-SOC formulation from Chapter 3. Replace the terminal cost with $\Phi(\mathbf{x}) = \log\hat\varphi_T(\mathbf{x}) - \log\pi_T(\mathbf{x})$, which encodes both the target distribution and the SB boundary condition. This gives:

**Definition 6.11 (SB-AM Objective):**

$$
\mathcal{L}_{\text{SB-AM}}(\mathbf{u}) := \mathbb{E}_{\mathbf{X}_{0:T} \sim \mathbb{P}^{\bar{u}}}\left[\frac{1}{2}\int_0^T \|\mathbf{u}(\mathbf{X}_t,t) + \sigma_t(\nabla_{\mathbf{x}_T}\log\hat\varphi_T(\mathbf{X}_T) - \nabla_{\mathbf{x}_T}\log\pi_T(\mathbf{X}_T))\|^2\, dt\right]
\tag{SB-AM Objective}
$$

**In simple words:** The terminal cost gradient has two parts. $-\nabla\log\pi_T(X_T)$: how far are we from the target? $+\nabla\log\hat\varphi_T(X_T)$: what's the backward SB potential telling us about how to correct? Together, they define the optimal terminal cost for the full SB (not just sampling from $\pi_T$).

**Problem:** $\nabla\log\hat\varphi_T(\mathbf{x})$ is unknown. We need to learn it too.

**Proposition 6.12 (Corrector Matching Objective):** The backward log-potential $\nabla\log\hat\varphi_T(\mathbf{x})$ is the minimizer of:

$$
\mathcal{L}_{\text{SB-CM}}(\hat{\mathbf{Z}}_T) := \mathbb{E}_{p_{0,T}^\star}\left[\|\hat{\mathbf{Z}}_T(\mathbf{X}_T) - \nabla_{\mathbf{x}_T}\log\mathbb{Q}_{T|0}(\mathbf{X}_T|\mathbf{X}_0)\|^2\right]
\tag{Corrector Matching Objective}
$$

**In simple words:** Regress a network $\hat{Z}_T(X_T)$ to predict the score of the reference bridge from source to terminal — a Gaussian, analytically computable. The minimizer of this regression is exactly the backward SB potential gradient $\nabla\log\hat\varphi_T$. This is just score regression, but with reference bridge scores as targets.

**Proof sketch:** The backward potential satisfies $\nabla\log\hat\varphi_t(\mathbf{x}) = \mathbb{E}_{p_{0|t}^\star}[\nabla\log\mathbb{Q}_{t|0}(\mathbf{X}_t|\mathbf{X}_0)|\mathbf{X}_t=\mathbf{x}]$ — the conditional mean of the reference score given the current state under the optimal SB joint. Regressing to the conditional target $\nabla\log\mathbb{Q}_{T|0}(X_T|X_0)$ achieves this conditional mean by the usual regression-to-conditional argument. $\square$

### 6.5.7. The Full Alternating Algorithm

**Section gist:** Adjoint matching learns SBs by alternating between a forward half-bridge (SB-AM loss: control drift $\mathbf{u}$ regresses to the negative of terminal cost gradient) and a backward half-bridge (corrector matching loss: backward potential gradient $\hat{Z}_T$ regresses to reference bridge scores). The lean adjoint eliminates the expensive Jacobian computation, and the reciprocal class property lets you generate cheap intermediate training samples from Gaussian bridge conditionals. Crucially, the algorithm never needs explicit samples from $\pi_T$ — only the energy gradient $\nabla\log\pi_T$ — making it the method of choice for Boltzmann sampling applications.

---

Optimize $\mathbf{u}$ and $\hat{Z}_T$ alternately:

- **(Forward half-bridge, Proposition 6.13):** Optimize $\mathcal{L}_{\text{SB-AM}}(\mathbf{u})$ with frozen $\hat{Z}_T$. This solves the **forward half-bridge** — the process closest in KL to the backward SDE defined by $\hat{Z}_T$, subject to $\mathbf{X}_0 \sim \pi_0$.

- **(Backward half-bridge, Proposition 6.14):** Optimize $\mathcal{L}_{\text{SB-CM}}(\hat{Z}_T)$ with frozen $\mathbf{u}$. This solves the **backward half-bridge** — the reverse-time process closest in KL to the forward SDE, subject to $\hat{X}_0 \sim \pi_T$.

**Convergence:** Alternating SB-AM + CM is equivalent to alternating Markovian and reciprocal projections (Sinkhorn on path measures). The fixed point is the optimal SB $\mathbb{P}^\star$.

**Key advantage — Remark 6.15:** Optimizing both objectives **does not require explicit samples from $\pi_T$**. The dependence on $\pi_T$ is only through evaluating $\nabla\log\pi_T(\mathbf{X}_T)$ — which can be done from an energy function $\pi_T \propto e^{-E(\mathbf{x})}$ via $\nabla\log\pi_T = -\nabla E$. This makes the SB-AM algorithm applicable to Boltzmann distributions in molecular dynamics and physics.

> **Note:** The adjoint matching framework is the most flexible of the four approaches in Ch. 6. DSBM requires SDE simulation. [SF]²M requires target samples. SB-AM requires neither. The cost is conceptual complexity: you need to understand the adjoint state machinery and the SB-SOC connection. But the payoff is a training algorithm that works whenever you have access to the energy gradient — which covers essentially all of physics and chemistry.

> **Note:** The corrector $\hat{Z}_T$ plays the same role as $\hat\varphi_T$ in the SB theory — it parameterizes the backward potential at the terminal time. The name "corrector" comes from its role: it corrects the forward half-bridge's terminal distribution to match $\pi_T$. Without it, you'd get a process that starts at $\pi_0$ but ends somewhere close to $\pi_T$, not exactly at it. The CM objective enforces the terminal constraint.

## 6.6. Closing Remarks

Chapter 6 surveyed four generative modeling frameworks through the SB lens:

| Method | Section | Key Idea | Simulation-Free? | Needs Target Samples? |
|--------|---------|----------|------------------|-----------------------|
| Score-based models | 6.1 | Learn backward SDE via score matching; Gaussian forward process gives tractable targets | ✅ | ✅ (as training data) |
| Likelihood training (FBSDE) | 6.2 | Lower-bound log-likelihood from FBSDE potentials; alternating forward/backward optimization | ❌ (SDE rollout) | ✅ |
| DSBM | 6.3 | IMF as SDE parameterization; alternate Markovian + reciprocal projections | ❌ | ✅ |
| [SF]²M | 6.4 | Simulation-free with Sinkhorn coupling + bridge conditional sampling | ✅ | ✅ (both marginals) |
| SB Adjoint Matching | 6.5 | Alternating forward/backward half-bridges via adjoint and corrector matching | Partial (terminal samples) | ❌ (energy only) |

**The progression:** from standard diffusion (restrictive Gaussian prior, fixed forward process) → FBSDE likelihood (flexible but expensive SDE simulation) → DSBM (IMF tractable via parameterization) → [SF]²M (simulation-free, but needs target samples) → Adjoint Matching (no target samples, just energy).

> **Note:** The chapter omits adjoint matching in the corrector step. In practice, all methods eventually face the same bottleneck at high dimensions: efficient estimation of the score or the backward potential. The theoretical clarity of Ch. 6 is impressive, but there are still major gaps in understanding why these methods work well or fail in practice — convergence rates, sensitivity to coupling quality, effect of network architecture.

**What's next:** Ch. 7 extends the SB framework to **discrete state spaces** — replacing SDEs with continuous-time Markov chains (CTMCs) and transition rate matrices. This is where SB theory connects to language models and other discrete generative models.

---

