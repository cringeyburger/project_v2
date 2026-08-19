---
title: 'Beyond Reward Margin: Rethinking and Resolving Likelihood Displacement in Diffusion Models via Video Generation'
slug: beyond-reward-margin-likelihood-displacement-diffusion
type: paper
year: 2025
venue: ICLR 2026
tags:
- diffusion-models
- direct-preference-optimization
- video-generation
- alignment
- likelihood-displacement
- preference-optimization
depth: 2
source_file: raw/2511.19049.pdf
date_added: 2026-05-03
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
## Abstract

**Section gist:** DPO is supposed to make models prefer "good" outputs over "bad" ones, but it sometimes makes *both* worse — a bug called likelihood displacement. This paper explains why that happens in diffusion models (two specific failure modes) and proposes PG-DPO, which adds two adaptive mechanisms to fix both problems. Tested on video generation, it works better than existing approaches.

---

Direct Preference Optimization (DPO) has shown promising results in aligning generative outputs with human preferences by distinguishing between chosen and rejected samples. However, a critical limitation of DPO is **likelihood displacement** — where the probabilities of *chosen* samples paradoxically *decrease* during training, undermining generation quality. This issue has been studied in autoregressive models but remains largely unexplored in diffusion-based models, leading to suboptimal video generation performance.

This paper conducts a formal analysis of DPO's updating policy within the diffusion framework, decomposing how updates on specific training samples influence predictions on other samples. Two main failure modes are identified: (1) **Optimization Conflict** from small reward margins between chosen and rejected samples, and (2) **Suboptimal Maximization** from large reward margins where gradients vanish. The proposed solution, **Policy-Guided DPO (PG-DPO)**, combines Adaptive Rejection Scaling (ARS) and Implicit Preference Regularization (IPR) to mitigate both failure modes. PG-DPO outperforms existing methods on video generation tasks in both quantitative metrics and qualitative evaluations.

## 1. Introduction

**Section gist:** Video generation models are getting good, but hard to align with human preferences because building reward models for video is expensive and difficult. DPO avoids reward models but has a bug where it accidentally makes "good" outputs less likely. This paper explains why that happens (two specific mechanisms) and proposes PG-DPO as a fix, tested on video generation.

---

Generative diffusion models have made remarkable progress in video generation, but aligning them with human preferences for visual quality and text-to-video fidelity remains a significant challenge. Model-based alignment methods like RLHF and GRPO rely on explicit pre-trained reward models, which are exceptionally difficult to develop for video due to its high dimensionality and temporal complexity. The scarcity of effective reward models, combined with extreme computational demands, makes model-free alignment techniques critical.

**Direct Preference Optimization (DPO)** emerges as a compelling alternative — learning preferences directly from paired data without an explicit reward model. However, DPO suffers from **likelihood displacement**: the probabilities of chosen samples paradoxically decrease during training. This has been explored in autoregressive language models, but lacks formal analysis in diffusion models or solutions tailored to high-dimensional data like video.

This paper fills that gap by:
1. Conducting a formal analysis of DPO's updating dynamics within the diffusion framework, decomposing prediction changes into three distinct terms.
2. Identifying two primary failure modes: **Optimization Conflict with Small Reward Margins** (chosen and rejected samples receive nearly identical updates, suppressing both) and **Suboptimal Maximization with Large Reward Margins** (vanishing gradients prevent further improvement on high-quality samples).
3. Proposing **PG-DPO**, combining Adaptive Rejection Scaling (ARS) to resolve optimization conflict and Implicit Preference Regularization (IPR) to overcome suboptimal maximization.

> **Note:** The framing here is clever — they're not just proposing another DPO variant; they're building a theoretical framework first, then deriving the algorithm from it. This "theory-first" approach is more credible than most empirical tweaks in this space. The claim that likelihood displacement happens at *both* extremes of reward margin (too small AND too large) is an interesting dual diagnosis.

## 2. Related Work

### 2.1 Video Diffusion Models

Video generation aims to produce visually coherent videos aligned with user intent — applications range from story animation to interactive game development to embodied AI. The field has shifted from early U-Net-based approaches (VDM) to Transformer-based architectures extending text-to-image backbones with temporal attention. **Diffusion Transformer (DiT)** models now represent the state-of-the-art, achieving significant gains in generation quality and consistency. Despite this progress, aligning these powerful models with nuanced human preferences remains unresolved.

### 2.2 Aligning Generative Models with Human Preferences

Preference alignment originated in LLM development. **RLHF** uses a two-stage process: training an explicit reward model, then optimizing the policy via reinforcement learning. **DPO** simplified this by reframing alignment as direct supervised learning on preference pairs, avoiding both explicit reward modeling and RL training instabilities. DPO's simplicity has spurred a family of related methods in NLP aimed at improving feedback efficiency and scalability (IPO, SLiC, ORPO, etc.).

### 2.3 Aligning Diffusion Models with Human Preferences

**Section gist:** Video diffusion models are powerful but hard to align. RLHF needs expensive reward models; DPO avoids that but has bugs in diffusion settings. Most existing work still uses reward models. This paper sits at the intersection of DPO theory and video generation.

---

Four paradigms exist for aligning diffusion models:
1. **DPO-style objectives** — e.g., Diffusion-DPO formulates DPO loss using ELBO as a log-likelihood proxy.
2. **Policy gradients (RLHF-like)** — e.g., DDPO and DPOK, but inherit training instability.
3. **Explicit reward models** — the most common paradigm, using direct gradient backpropagation (DRaFT, VADER) or advanced optimization (FlowGRPO, DanceGRPO).
4. **Unsupervised alignment** — e.g., SPIN-Diffusion uses self-play to generate preference data, reducing human annotation dependency.

> **Note:** The taxonomy is clean but the fourth paradigm (unsupervised) seems underdeveloped compared to the others. Also notable: most diffusion alignment work still relies on explicit reward models despite their known difficulties for video — suggesting DPO-style methods have real potential here if the likelihood displacement problem can be solved.

## 3. PG-DPO: Discovery, Formulation and Analysis

### 3.1 Preliminary

#### Diffusion Model

Stable Diffusion is a latent diffusion model mapping random noise $z_t$ and text prompt $\mathcal{P}$ to output video $I_0$. The training objective is:

$$\min_{\theta}\ \mathbf{E}_{z_0,\epsilon\sim N(0,I),t\sim Uniform(1,T)}\lVert\epsilon-\epsilon_{\theta}(z_t,t,c_{\text{text}},c_{\text{img}})\rVert_2^2$$

In simple words: The model learns to predict the noise $\epsilon$ added at each timestep $t$, given the noisy latent $z_t$ and conditioning (text + reference image). By predicting noise correctly, it can reverse the diffusion process and generate clean outputs.

#### Reinforcement Learning from Human Feedback (RLHF)

RLHF maximizes reward while regularizing KL-divergence from a reference model:

$$\max_{\theta}\ \mathbf{E}_{c,x}[r(c,x)]-\beta\ \mathbf{D}_{KL}[p_{\theta}(x|c)\|p_{\text{ref}}(x|c)]$$

In simple words: Push the model toward high-reward outputs while keeping it close to the original (reference) model to avoid catastrophic forgetting. The hyperparameter $\beta$ controls how strongly we penalize deviation from the reference.

#### Direct Preference Optimization (DPO)

DPO simplifies RLHF by training directly from preference pairs:

$$-\min_{\theta}\ \left[\log\sigma\left(\beta T\log\left(\frac{p_{\theta}(x_{t-1}^{w}|x_{t}^{w},c)}{p_{ref}(x_{t-1}^{w}|x_{t}^{w},c)}\right)-\beta T\log\left(\frac{p_{\theta}(x_{t-1}^{l}|x_{t}^{l},c)}{p_{ref}(x_{t-1}^{l}|x_{t}^{l},c)}\right)\right)\right]$$

In simple words: DPO takes a "chosen" sample $x^w$ and a "rejected" sample $x^l$, and tries to increase the probability ratio of chosen vs. rejected (relative to a reference model). The sigmoid $\sigma(\cdot)$ converts this into a classification-like loss. In diffusion models, this operates at each denoising timestep $t$.

### 3.2 Updating Policy of Finetune Algorithm

**Updating policy** answers: After one gradient descent step on a preference pair $(x^w, x^l)$, how does the model's prediction on *any* sample $x_0$ change? This extends concepts like "stiffness" and "local elasticity" from neural network theory to diffusion models.

The one-step updating policy decomposes as:

$$\begin{split}\Delta\log p_{\theta^{\tau+1}}(x_{t-1}^{o}|x_{t}^{o})&\propto\eta T\beta(1-a)\mathcal{G}_{\theta}(x_{t}^{o})\cdot(\mathcal{K}_{\theta}(x_{t}^{o},x_{t}^{w})\mathcal{G}_{\theta}^{T}(x_{t}^{w})-\\
&\mathcal{K}_{\theta}(x_{t}^{o},x_{t}^{l})\mathcal{G}_{\theta}^{T}(x_{t}^{l}))+\mathcal{O}(\eta^{2}\|\nabla\mathcal{L}_{DPO}\|^{2}).\end{split}$$

In simple words: The change in log-probability of any observation $x^o$ depends on three factors: (1) the learning rate and regularization strength ($\eta T\beta(1-a)$), (2) how similar $x^o$ is to the chosen sample (via the Neural Tangent Kernel $\mathcal{K}$), minus (3) how similar $x^o$ is to the rejected sample. The term $(1-a)$ is critical — when the model already separates the pair well (large margin, large $a$), updates shrink toward zero.

The analysis reveals **two failure modes** at opposite ends of the reward margin spectrum:

**Suboptimal Maximization with Large Margins:** When the model already distinguishes a preference pair well, the DPO gradient norm plummets toward zero. The learning signal for "easy" pairs disappears, disincentivizing further improvement on even exemplary chosen samples. The process stagnates prematurely.

![[2511.19049_p5_1.jpeg|600]]
*Figure 1a: Suboptimal Maximization — DPO gradient norm vanishes for large reward margins, stifling further optimization of chosen samples.*

**Optimization Conflict with Small Margins:** When the model struggles to differentiate a pair (small margin), DPO applies maximum corrective force. However, the Neural Tangent Kernel shows that updates for chosen and rejected samples become nearly identical — the suppressive gradient from the rejected sample "spills over" and penalizes the similar chosen sample too. This creates direct optimization conflict.

![[2511.19049_p5_2.jpeg|600]]
*Figure 1b: Optimization Conflict — strong positive correlation between reward margin and similarity factor. At small margins, updates for chosen and rejected samples become nearly identical.*

> **Note:** This is the key theoretical insight of the paper. The NTK-based analysis showing that "similar samples get similar updates" explains why DPO's aggressive push-pull mechanism backfires when chosen and rejected samples are close in latent space — the model can't selectively suppress one without affecting the other. This is a genuinely useful diagnostic framework, not just an ad-hoc observation.

### 3.3 PG-DPO

Motivated by the analysis above, PG-DPO integrates two components to address both failure modes.

#### Adaptive Rejection Scaling (ARS)

ARS resolves optimization conflict by dynamically adjusting the penalty on rejected samples based on reward margin. It introduces an adaptive weight:

$$\alpha(x_{t}^{w},x_{t}^{l})=\sigma\left[K_{1}\cdot\frac{r_{t}^{w}-r_{t}^{l}}{r_{t}^{l}+\epsilon}\right]$$

In simple words: $\alpha$ scales between 0 and 1 based on how clearly the model separates chosen from rejected. When the margin is small (hard pair), $\alpha \to 0$, which down-weights the rejected sample's penalty. This prevents the "spill-over" effect where punishing the rejected sample also hurts the similar chosen sample. $K_1$ is a hyperparameter controlling sensitivity.

The mechanism works by gracefully shifting optimization focus for low-margin pairs: instead of aggressively separating nearly indistinguishable samples (which backfires), it moderates the push from rejected samples and prioritizes reinforcing the chosen one.

#### Implicit Preference Regularization (IPR)

IPR addresses suboptimal maximization by ensuring continuous improvement on high-quality samples even when DPO's gradient vanishes. It introduces:

$$\gamma(x_{t}^{w},x_{t}^{l})=\sigma\left[-K_{2}\cdot\left(\frac{r_{t}^{w}-r_{t}^{l}}{r_{t}^{l}+\epsilon}\right)\right]$$

In simple words: $\gamma$ acts as a switch between DPO mode and IPR mode. When the margin is large (easy pair), $\gamma \to 0$, smoothly transitioning from standard DPO to a secondary objective that maximizes the implicit reward $r_t^w = \log(p_\theta(x^w|c)/p_{\text{ref}}(x^w|c))$ — essentially encouraging the model to keep improving chosen samples relative to the reference, even when DPO's own gradient has vanished.

> **Note:** The IPR term is clever because it's not naive SFT — it's "reference-regularized," meaning it improves chosen samples while staying anchored to the reference model. This prevents the common pitfall where aggressive optimization on chosen samples causes distribution shift or mode collapse.

#### Full Objective

Combining ARS and IPR:

$$\mathcal{L}_{\text{ours}}= -\min\left[\gamma(x_{t}^{w},x_{t}^{l})\log\sigma\Bigg{(}\beta T\log\left(\frac{p_{\theta}(x_{t-1}^{w}|x_{t}^{w},c)}{p_{\text{ref}}(x_{t-1}^{w}|x_{t}^{w},c)}\right)\right.$$
$$\left.\hskip 14pt-\alpha(x_{t}^{w},x_{t}^{l})\beta T\log\left(\frac{p_{\theta}(x_{t-1}^{l}|x_{t}^{l},c)}{p_{\text{ref}}(x_{t-1}^{l}|x_{t}^{l},c)}\right)\right)+(1-\gamma(x_{t}^{w},x_{t}^{l}))\log\left(\frac{p_{\theta}(x_{t-1}^{w}|x_{t}^{w},c)}{p_{\text{ref}}(x_{t-1}^{w}|x_{t}^{w},c)}\right)\Bigg{]}.$$

In simple words: The loss is a weighted blend. For small-margin pairs ($\gamma \approx 1$), it uses ARS-modified DPO (softened penalty on rejected). For large-margin pairs ($\gamma \approx 0$), it switches to IPR (directly maximize chosen sample likelihood relative to reference).

#### Analysis

**Section gist:** The paper derives a mathematical framework for understanding how DPO updates affect diffusion model predictions. It finds two problems: (1) when chosen/rejected are similar, DPO hurts both; (2) when they're clearly different, DPO stops learning. PG-DPO fixes both by adaptively softening the penalty on rejected samples (ARS) and adding a regularization term that keeps pushing chosen samples even when DPO's gradient vanishes (IPR).

---

The paper defines a per-step log-likelihood advantage metric:

$$\Gamma(\theta,\tau+1)= \log p_{\theta^{\tau+1}}^{\text{Ours}}(x_{t}^{w}|c)-\log p_{\theta^{\tau+1}}^{\text{VideoDPO}}(x_{t}^{w}|c)$$

In simple words: $\Gamma$ measures how much *more* PG-DPO increases the probability of chosen samples compared to VideoDPO, at each training step. Positive $\Gamma$ means PG-DPO is doing better.

Empirical results show $\Gamma > 0$ for **81.7%** of steps on Wanx2.1-14B and **76.9%** on VideoCrafter v2 — strong evidence that PG-DPO consistently outperforms the baseline at the micro-level.

![[2511.19049_p7_1.jpeg|600]]
*Figure 2a: VideoDPO suffers from likelihood displacement — both chosen and rejected sample probabilities degrade over training.*

![[2511.19049_p7_2.jpeg|600]]
*Figure 2b: PG-DPO maintains consistent upward trend for chosen samples, resolving the displacement problem.*

> **Note:** The $\Gamma$ metric is a nice analytical tool — it's not just an end-of-training comparison but a per-step diagnostic. The 81.7%/76.9% statistics are compelling because they show PG-DPO wins on most individual updates, not just in aggregate. This suggests the fix addresses the root cause rather than providing marginal gains through better hyperparameters.

## 4. Experiments

### 4.1 Setup

**Baselines:** VideoCrafter-v2 (VC2, UNet-based) for text-to-video and Wanx2.1-14B (DiT-based) for image-to-video. Compared against: baseline (no fine-tuning), SFT, and VideoDPO.

**Metrics:** CLIP-score (text-video semantic alignment), HPS-v2 (human preference prediction), VideoAlign (multi-dimensional quality: VQ, MQ, TA), Temporal Flickering (temporal stability), Aesthetic Quality (visual appeal), VQA scores (content fidelity), plus a user study with 30 participants.

**Training Details:** 3000 steps, batch size 16, Adam optimizer at $1 \times 10^{-6}$ learning rate. Hyperparameters: $K_1 = 10$, $K_2 = 10$, $\beta = 100$. For each prompt, 4 videos generated; highest and lowest VideoAlign scores labeled as chosen/rejected, yielding 3000 training pairs. All experiments on 32 NVIDIA H20 GPUs.

### 4.2 Main Results

**Quantitative Comparison:** PG-DPO achieves consistent gains across all metrics on both architectures:

| Model | Method | CLIP↑ | HPS↑ | VideoAlign VQ↑ | MQ↑ | TA↑ | Temporal Flickering↑ | Aesthetic Quality↑ | VQA↑ |
|-------|--------|-------|------|----------------|-----|-----|---------------------|-------------------|------|
| Wanx2.1 | baseline | 0.2898 | 0.2378 | 0.1601 | 0.8280 | 0.4592 | 0.9745 | 0.6729 | 0.8681 |
| Wanx2.1 | SFT | 0.2998 | 0.2314 | 0.2603 | 0.8769 | 0.5518 | 0.9827 | 0.6610 | 0.8668 |
| Wanx2.1 | VideoDPO | 0.2952 | 0.2333 | 0.2124 | 0.8551 | 0.4826 | 0.9810 | 0.6829 | 0.8709 |
| Wanx2.1 | **Ours** | **0.3156** | **0.2551** | **0.2937** | **1.0231** | **0.6265** | **0.9919** | **0.6985** | **0.8869** |
| VC2 | baseline | 0.2576 | 0.2057 | -0.1723 | 0.5027 | 0.1379 | 0.9935 | 0.5469 | 0.7717 |
| VC2 | SFT | 0.2815 | 0.2143 | -0.8116 | 0.0966 | 0.4462 | 0.9919 | 0.5301 | 0.7444 |
| VC2 | VideoDPO | 0.2631 | 0.2334 | -0.0345 | 0.7034 | 0.1555 | 0.9990 | 0.5511 | 0.7842 |
| VC2 | **Ours** | **0.2947** | **0.2494** | **-0.0012** | **0.9949** | **0.5239** | **0.9997** | **0.5722** | **0.8009** |

![[2511.19049_p8_1.jpeg|600]]
*Figure 3: Qualitative comparison on VideoCrafter (VC2) — PG-DPO produces more realistic subjects and better text-video alignment.*

![[2511.19049_p8_2.jpeg|600]]
*Figure 4: Qualitative comparison on Wanx2.1 — PG-DPO generates more coherent spatial layouts (e.g., food and chopsticks positioning).*

Key observations:
- **SFT sometimes hurts performance** (especially VC2's MQ drops from 0.50 to 0.10) — fine-tuning on only chosen samples can degrade motion quality.
- **VideoDPO shows erratic behavior**, sometimes regressing below baseline — confirming the likelihood displacement problem in practice.
- **PG-DPO consistently wins** across both architectures and all metrics.

> **Note:** The fact that SFT degrades VC2's motion quality is concerning and suggests that preference alignment for video needs more than just "train on good examples." VideoDPO's regression below baseline on some metrics confirms that vanilla DPO can actively hurt video generation — making PG-DPO's consistent improvements more impressive.

**Qualitative Comparison:** PG-DPO enables better spatial coherence (Wanx2.1 food/chopsticks example), more realistic subjects (VC2), and superior text-video alignment ("hold a balloon" prompt).

### 4.3 Ablation Analysis

**Section gist:** PG-DPO beats all baselines (no fine-tuning, SFT, VideoDPO) on every metric for both UNet and DiT video models. The ablation shows ARS mainly fixes motion/temporal quality while IPR mainly fixes visual/aesthetic quality — both are needed together for the full benefit.

---

To isolate component contributions, PG-DPO is evaluated against variants with only ARS or only IPR:

| Model | Method | CLIP↑ | HPS↑ | VQ↑ | MQ↑ | TA↑ | Flickering↑ | Aesthetic↑ | VQA↑ |
|-------|--------|-------|------|-----|-----|-----|-------------|-----------|------|
| Wanx2.1 | baseline | 0.2952 | 0.2333 | 0.2124 | 0.8551 | 0.4826 | 0.9810 | 0.6829 | 0.8709 |
| Wanx2.1 | +ARS | 0.2997 | 0.2427 | 0.2237 | 1.0195 | 0.4969 | 0.9844 | 0.6839 | 0.8745 |
| Wanx2.1 | +IPR | 0.3078 | 0.2376 | 0.2747 | 0.8770 | 0.6183 | 0.9818 | 0.6846 | 0.8850 |
| Wanx2.1 | **Ours** | **0.3156** | **0.2551** | **0.2937** | **1.0231** | **0.6265** | **0.9919** | **0.6985** | **0.8869** |

![[2511.19049_p9_1.jpeg|600]]
*Figure 5: Ablation results on Wanx2.1 — full PG-DPO produces highest quality across prompts.*

![[2511.19049_p9_2.jpeg|600]]
*Figure 6: Ablation results on VC2 — ARS improves text-video alignment, IPR improves visual quality.*

**Effect of ARS:** Mitigates generation degradation from likelihood displacement. Enhances text-video alignment (correctly generates "woman in green dress", "person standing in front"). Most significant improvements in MQ and temporal flickering.

**Effect of IPR:** Substantial improvements in VQ, Aesthetic Quality, and VQA. Generates more accurate descriptions ("wipe tears with one hand") and superior visual quality overall.

> **Note:** The ablation shows both components are necessary for optimal performance — ARS primarily helps motion/temporal quality while IPR primarily helps visual/aesthetic quality. Their combination achieves the best of both worlds, confirming the theoretical prediction that they address distinct failure modes.

## 5. Conclusion

**Section gist:** The updating policy framework provides a unified way to diagnose alignment issues in diffusion models. PG-DPO validates this framework by fixing the two identified problems and achieving state-of-the-art results on video generation preference alignment.

---

The paper presents a formal updating policy framework for analyzing fine-tuning dynamics in diffusion models, broadly applicable to understanding various alignment algorithms. Through this lens, two root causes of likelihood displacement were identified: optimization conflicts on low-margin data and suboptimal maximization on high-margin data. PG-DPO addresses both via ARS (resolving optimization conflicts) and IPR (ensuring continuous improvement on high-quality samples). Results on both U-Net and DiT-based video generation models demonstrate consistent improvements over existing methods in quantitative metrics and qualitative evaluations.

## 6. Appendix Summary

### A.1 Discussion, Limitations, and Acknowledgements

**Discussion:** The updating policy framework unifies and interprets preference alignment methods by deconstructing loss functions into core update dynamics. It reveals an inherent asymmetry in DPO's update mechanism that, combined with the NTK similarity effect, explains likelihood displacement. PG-DPO's two parameters ($\alpha$ and $\gamma$) explicitly manage the update strength trade-off and apply adaptive regularization.

**Limitations:** PG-DPO introduces two hyperparameters ($K_1$ and $K_2$) requiring careful tuning. Future work should develop adaptive mechanisms to automate selection. The framework is currently centered on DPO-style methods; extending it to RL-based techniques like PPO is a key direction. The framework could also be leveraged as a blueprint for designing novel alignment algorithms from first principles.

**Acknowledgements:** Thanks to Gemini for language refinement and anonymous reviewers for constructive comments.

### A.2 Use of LLMs

LLMs were used only for language polishing and proofreading — not for conceptual ideas or code. Authors assume full responsibility.

> **Note:** Worth flagging: using an LLM (Gemini) for language polishing is increasingly common but should be transparently disclosed, which the authors do here.

### A.3 Updating Policy of Finetune Algorithm (Detailed Derivations)

This section provides full mathematical derivations of updating policies for SFT, DPO, IPO, and SLiC within the diffusion framework. Key highlights:

- **SFT update policy:** $\Delta\log p \propto -\eta\ \mathcal{G}_{\theta}(x^{o}_{t})\cdot\mathcal{K}_{\theta}(x^{o}_{t},x^{u}_{t})\cdot\mathcal{G}_{\theta}^{T}(x^{u}_{t})$. Updates are proportional to the NTK similarity between observation and update sample.

- **DPO update policy:** Extends SFT with a $(1-a)$ scaling factor where $a = \sigma(\text{reward margin})$. Large margins → small updates; small margins → large updates but with optimization conflict risk.

- **IPO and SLiC:** Both can be expressed within the same updating policy framework, with different formulations of the scalar control parameter $a$.

- **Inherent asymmetry in DPO:** The partial derivative analysis ($\partial\mathcal{L}_{DPO}/\partial x_1$ vs. $\partial\mathcal{L}_{DPO}/\partial x_2$) reveals that DPO creates a stronger gradient to *suppress* rejected samples than to *amplify* chosen ones. This asymmetry, combined with the NTK similarity effect, is the root cause of likelihood displacement — the model exploits this by reducing both probabilities simultaneously while still increasing their ratio.

> **Note:** The asymmetry finding is important and underappreciated in the DPO literature. It means DPO is inherently biased toward "pushing down" rather than "pulling up," which explains why likelihood displacement happens even when the algorithm appears to be converging on the loss.

### A.4 Analysis of Chosen Probabilities Enhancement

Formal derivation of $\Gamma(\theta, \tau+1)$ using first-order Taylor expansion. A positive $\Gamma$ means PG-DPO provides a stronger "push" to increase chosen sample probability than VideoDPO on a per-step basis. The 81.7%/76.9% statistics represent step-by-step validation — not averaged end-of-training metrics.

### A.5 Implementation Details

**Metric Details:**
- **CLIP Score:** Average CLIP score across frames for text-video semantic alignment.
- **HPS-v2:** Human preference prediction from large-scale preference data.
- **VideoAlign:** Multi-dimensional assessment (VQ, MQ, TA).
- **Temporal Flickering:** Temporal stability and color consistency across frames.
- **Aesthetic Quality:** LAION-trained aesthetic predictor.
- **VQA Score:** Visual quality and content fidelity via VQA model.
- **User Study:** 30 participants evaluating 18 videos per method across VQ, MQ, TA, and Overall. PG-DPO outperforms all baselines with a large margin.

![[2511.19049_p21_1.jpeg|600]]
*Figure 7a: User study results for VideoCrafter2 (VC2) — PG-DPO wins across all evaluation aspects.*

![[2511.19049_p21_2.jpeg|600]]
*Figure 7b: User study results for Wanx2.1 — PG-DPO dominates in user preference.*

**Hyperparameter Analysis:**
- **$K_1$:** Controls $\alpha$ range. Too small → overly aggressive rejection suppression; too large → insufficient rejection penalty. Recommended range: $\alpha \in [0.5, 0.8)$.

![[2511.19049_p22_1.jpeg|600]]
*Figure 8a: $K_1 = 2$, $\alpha \in [0.5, 0.6)$ — overly aggressive suppression.*

![[2511.19049_p22_2.jpeg|600]]
*Figure 8b: $K_1 = 10$, $\alpha \in [0.5, 0.8)$ — stable separation (recommended).*

![[2511.19049_p22_3.jpeg|600]]
*Figure 8c: $K_1 = 20$, $\alpha \in [0.5, 1)$ — insufficient rejection penalty.*

- **$K_2$:** Controls $\gamma$ range. Too large → IPR term has minimal impact; too small → degenerates to SFT. Recommended range: $\gamma \in (0, 0.5)$.

![[2511.19049_p23_1.jpeg|600]]
*Figure 9a: $K_2 = 10$, $\gamma \in [0.2, 0.5)$ — insufficient regularization impact.*

![[2511.19049_p23_2.jpeg|600]]
*Figure 9b: $K_2 = 5$, $\gamma \in (0, 0.5)$ — balanced preference optimization and regularization.*

- **$\beta$:** Controls trade-off between preference maximization and reference fidelity. Higher values prioritize reference fidelity and mitigate instability. Effective range: [100, 2000].

**Core Code:** The paper provides a PyTorch implementation of the PG-DPO loss function showing the computation of $\alpha$, $\gamma$, the DPO term modulated by $\alpha$, the IPR term, and the final blended loss.

### A.6 More Results

**Section gist:** The appendix provides full mathematical derivations confirming the theoretical framework, detailed hyperparameter sensitivity analysis showing that both $K_1$ and $K_2$ need careful tuning, user study results confirming human preference for PG-DPO outputs, and additional qualitative examples. The core code is provided as a PyTorch implementation.

---

Additional qualitative comparison results on VC2 and Wanx2.1 are provided in the appendix, further demonstrating PG-DPO's consistent improvements across diverse prompts and scenarios.

![[2511.19049_p24_1.jpeg|600]]
*Figure 10: Additional comparison results on VideoCrafter (VC2).*

![[2511.19049_p24_2.jpeg|600]]
*Figure 11: Additional comparison results on Wanx2.1.*

