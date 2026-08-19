---
title: Action-to-Action Flow Matching
slug: action-to-action-flow-matching
type: paper
year: 2026
venue: arXiv
tags:
- flow-matching
- robotic-policy
- diffusion-policy
- proprioception
- imitation-learning
depth: 1.5
source_file: raw/2602.07322.pdf
url: https://arxiv.org/abs/2602.07322
date_added: 2026-05-04
date_critiqued: 2026-05-04
date_prepared: 2026-05-04
extracted_claims:
- "[[action-to-action-single-step-policy-generation]]"
- "[[proprioceptive-history-grounding-improves-visual-robustness]]"
extracted_concepts:
- "[[action-to-action-transport]]"
extracted_questions:
- "[[flow-matching-vs-architectural-efficiency-attribution]]"
- "[[long-horizon-sensor-error-recovery-action-to-action]]"
extracted_passive_ideas:
- "[[adaptive-noise-injection-proprioceptive-uncertainty]]"
contributed_to_topics: []
---
## Abstract

**Section gist:** This paper introduces A2A, a new approach to robotic policy generation that replaces the standard "start from random noise" method with "start from the robot's recent actions." The core insight is that robots have rich sensor data about their own state and movement history, making random noise initialization wasteful. By using past actions as the starting point for generating future actions through flow matching, A2A achieves dramatically faster inference (single-step generation in 0.56ms) while improving generalization and robustness.

Diffusion-based policies have recently achieved remarkable success in robotics by formulating action prediction as a conditional denoising process. However, the standard practice of sampling from random Gaussian noise often requires multiple iterative steps to produce clean actions, leading to high inference latency that incurs a major bottleneck for real-time control. In this paper, we challenge the necessity of uninformed noise sampling and propose **Action-to-Action flow matching (A2A)**, a novel policy paradigm that shifts from random sampling to initialization informed by the previous action.

Unlike existing methods that treat proprioceptive action feedback as static conditions, A2A leverages historical proprioceptive sequences, embedding them into a high-dimensional latent space as the starting point for action generation. This design bypasses costly iterative denoising while effectively capturing the robot's physical dynamics and temporal continuity.

Extensive experiments demonstrate that A2A exhibits:
- **High training efficiency** — up to 20x faster than vanilla diffusion, 5x faster than flow matching
- **Fast inference speed** — single-step generation at 0.56ms latency
- **Improved generalization** — better performance on unseen configurations and visual perturbations

> **Note:** The 0.56ms single-step latency claim is striking — most diffusion policies require 10-50 denoising steps taking 50-200ms. If this holds, it fundamentally changes the deployment constraints for generative policies in real-time control loops.

---

## 1. Introduction

**Section gist:** The introduction establishes the motivation: diffusion-based robotic policies are powerful but slow because they denoise from random noise, which was designed for image generation where you have no prior information. Robots, however, have continuous proprioceptive feedback — a strong prior that existing methods underutilize. A2A exploits this by treating action generation as a flow between past and future actions rather than noise-to-action.

Recent advances in imitation learning architectures have significantly expanded the capabilities of robotic systems operating in complex and unstructured environments. Among these, **diffusion-based policies** have emerged as a powerful paradigm for modeling the intrinsic multi-modality of human demonstrations. These methods formulate action generation as a conditional denoising process: during training, a neural network learns to predict injected noise, while at inference time, control actions are obtained by iteratively denoising samples initialized from random noise into executable trajectories.

Despite their strong empirical performance on high-precision and multi-modal tasks, diffusion models suffer from a well-known limitation: the "denoise-from-scratch" paradigm incurs substantial inference latency. Generating a single action typically requires dozens of iterative denoising steps, creating a major bottleneck for real-time robotic control, where low cycle time and rapid feedback are essential for stable execution.

### Prior attempts to speed up diffusion initialization

Prior work has explored improving the initialization of the diffusion process to accelerate inference:
- **Wagenmaker et al. (2025)** — RL-trained policy to steer the initial sampling distribution
- **Scholz and Turner (2025)** — warm-start strategies to identify more informative starting points

These approaches replace uninformed Gaussian noise with priors closer to the data distribution, often through auxiliary models that predict distributional statistics conditioned on the current observation. While effective, such approaches still rely on stochastic noise initialization and inevitably introduce additional modeling complexity.

### The core question

This observation raises a more fundamental question: **do robotic policies truly need to be generated by sampling from random noise?**

Diffusion models were originally developed for high-fidelity image synthesis and video generation, where generation typically begins from uninformed noise due to the absence of meaningful priors. Robot control, however, operates under a fundamentally different regime. Modern robots are equipped with rich proprioceptive and state sensors that provide continuous, low-latency feedback about the system's configuration and dynamics. This structured feedback constitutes a strong and reliable prior, naturally encoding both the robot's current physical state and recent execution history.

![[2602.07322_p2_1.jpeg|600]]
*Figure 1a: Regression Policy — Deterministic mapping from multi-modal inputs to actions.*

![[2602.07322_p2_2.jpeg|600]]
*Figure 1b: Diffusion Policy — Generative modeling via iterative denoising from Gaussian noise.*

![[2602.07322_p2_3.jpeg|600]]
*Figure 1c: A2A Policy — Informed action generation through a structured flow between historical and future actions. Action-to-action allows for more efficient transport than noise-to-action, enabling one-step flow mapping feasible even with a lightweight MLP architecture.*

![[2602.07322_p2_4.jpeg|600]]
*Action-to-action transition visualization showing the flow from historical to future actions.*

### The A2A proposal

Most existing approaches adhere to either regression- or diffusion-based paradigms that condition action generation on a simple concatenation of the current proprioceptive state and visual observations. Such designs:
1. **Overlook temporal continuity** intrinsic to robotic motion
2. **Dilute low-dimensional proprioceptive signals** when fused directly with high-dimensional visual representations
3. Can **adversely affect spatial generalization** when explicitly conditioning on instantaneous proprioceptive states (Zhao et al., 2025a)

A2A addresses this by learning a flow that transports historical action distributions to future actions, bypassing the costly iterative denoising process from Gaussian noise entirely.

### Key empirical results

We evaluate A2A extensively in both simulated environments and real-world robotic systems:
- **Training efficiency**: up to 20x faster convergence than vanilla diffusion, 5x faster than flow matching methods
- **Inference speed**: high-quality action generation in a single inference step
- **Robustness**: substantially improved robustness to visual perturbations
- **Generalization**: enhanced generalization to unseen configurations by enforcing physical consistency over time

> **Note:** The paper also extends A2A to video generation, suggesting the action-to-action paradigm has broader applicability beyond robotics for any temporal sequence modeling task. This is an interesting direction that hints at a more general principle about leveraging sequential priors in generative models.

## 2. Related Work

**Section gist:** This section surveys the landscape of robotic policy learning, highlighting two key areas: (1) visuomotor policies that map sensory inputs to actions, tracing the evolution from action chunking through diffusion policies to flow matching; and (2) noise optimization techniques in diffusion models that attempt to improve initialization. The section establishes that while significant progress has been made in both areas, no existing approach fully exploits the temporal continuity of robotic motion for single-step generation — which is precisely what A2A aims to do.

### 2.1 Visuomotor Policy

**Section gist:** Visuomotor policies have evolved from deterministic mappings (action chunking) through generative approaches (diffusion, flow matching). Each step improved multi-modal action modeling but retained the core limitation: either slow iterative inference or vulnerability to visual noise. The section surveys ACT, Diffusion Policy, VLA models using flow matching, and minimalist approaches like VITA.

Visuomotor policy is a robot learning framework that maps raw sensory observations — typically high-dimensional visual inputs and low-dimensional robotic states — directly into low-level control actions. The field has evolved through several key paradigms:

**Action Chunking (ACT)** — Early approaches utilized a conditional variational autoencoder with Transformers to learn fine-grained bimanual manipulation by predicting future action sequences. While effective for precision tasks, ACT struggles to capture highly complex and multi-modal distributions.

**Diffusion Policy** — Introduced a diffusion generative paradigm by modeling the action distribution as a score-based gradient field, significantly improving stability in multi-modal environments where multiple valid actions exist for the same observation.

**Flow Matching in VLA Models** — The $\pi$ family of Vision-Language-Action models sought to simplify the generative process by learning straight-line probability paths between noise and action distributions, reducing the complexity compared to curved diffusion trajectories.

$$\text{Flow matching learns: } \mathbf{x}_t = (1-t)\epsilon + t\mathbf{x} \tag{1}$$

**In simple words:** Imagine you're drawing a straight line from a random starting point (noise) to your destination (the action). Flow matching teaches the model to follow this direct path rather than wandering around like in traditional diffusion. At time t=0, you're at pure noise; at t=1, you reach the clean action. The model learns exactly which direction to move at every point along this line.

**VITA (Vision-to-Action)** — Pursues architectural minimalism with a lightweight MLP backbone for direct vision-to-action mapping. However, VITA relies completely on visual inputs and still requires 6-step iterative inference.

> **Note:** The observation that one-step inference is widely explored in image generation but "significantly underexplored in robotics" is telling. It suggests the robotics community has been accepting multi-step inference as a necessary cost of quality, when the temporal structure of action sequences might make single-step generation much more feasible than in image synthesis.

### 2.2 Noise Optimization of Diffusion

**Section gist:** This subsection reviews techniques that improve diffusion model initialization by replacing random noise with "smarter" starting points — learned noise mappings, warm-start strategies using deterministic models, and RL-optimized latent spaces. While effective, all these methods remain within the noise-to-data paradigm, requiring long transport paths. A2A breaks from this entirely by using clean historical actions as the starting distribution.

In image and video synthesis, optimizing initial noise is a key strategy for enhancing generation quality and speed:

**Learned Noise Mapping** — Methods like Ahn et al. (2024) eliminate computationally expensive guidance techniques by learning to map standard Gaussian noise to a guidance-free noise space through a lightweight LoRA module.

**Warm-Start Diffusion** — Utilizes a deterministic model to provide an informed mean and variance of the initial Gaussian distribution based on context, reducing the sampling path length.

**RL-Optimized Latent Space** — Wagenmaker et al. (2025) adapt behavioral cloning policies by running reinforcement learning over the latent-noise space, allowing the agent to steer robot actions without altering the base policy weights.

Unlike these methods tethered to the noise-to-data paradigm, A2A introduces an **action-to-action transport mechanism**. By directly employing clean historical data as the initial distribution, it leverages the physical continuity of robotic motion to place the starting point much closer to the target in the high-dimensional latent space. This reduced distributional gap bypasses the need for multi-step refinement.

> **Note:** The key insight here is that all prior noise optimization methods are still solving the wrong problem — they're trying to make the starting noise "smarter" rather than questioning why we start from noise at all when we have rich temporal priors available.

## 3. Action-to-Action Flow Matching

**Section gist:** This is the core technical section that defines how A2A works. It introduces three components: (1) the flow matching foundation — learning vector fields to transport one distribution to another via ODEs; (2) the action-to-action formulation — using historical actions as the source distribution instead of noise, embedded in a shared latent space with visual conditioning; and (3) the multi-task learning objectives that combine flow matching, autoencoder reconstruction, and inference consistency losses. Together these enable single-step generation by making the transport path between past and future actions short enough for a lightweight MLP to learn directly.

### 3.1 Flow Matching

**Section gist:** This subsection establishes the mathematical foundation of flow matching — a simulation-free generative model that learns to transform a simple source distribution into a complex target distribution by learning a time-dependent vector field governed by an ODE. The optimal transport path creates straight-line interpolations between source and target, which are easier to learn than curved diffusion trajectories.

We adopt flow matching as the algorithmic foundation, given its widespread adoption in the robotics field. Flow matching is a simulation-free generative model that learns to transform a Gaussian distribution $\mathbf{x}_0\sim \mathcal{N}(0,\mathbf{I})$ into a complex target distribution $\mathbf{x}_1\sim \mathcal{X}_1$.

Consider a time-dependent probability density $\mathbf{p}_{\tau}:\mathcal{X}\to \mathbb{R}_{>0}$ for $\tau \in [0,1]$ that defines a probability path. This path describes how a source distribution $\mathbf{p}_0$ evolves into a target distribution $\mathbf{p}_1$. This evolution is governed by a time-dependent vector field $\mathbf{v}_{\tau}:\mathcal{X}\rightarrow \mathcal{X}$ through the following ordinary differential equation (ODE):

$$\frac{d\mathbf{x}_{\tau}}{d\tau} = \mathbf{v}_{\tau}(\mathbf{x}_{\tau}) \tag{1}$$

**In simple words:** Think of $\mathbf{x}_{\tau}$ as a particle moving through space over time. The vector field $\mathbf{v}_{\tau}$ tells the particle exactly which direction and speed to move at each moment. By following these instructions continuously from $\tau=0$ to $\tau=1$, the particle travels from the source distribution to the target distribution.

The optimal transport displacement map is adopted, formalized as:

$$\mathbf{x}_{\tau} = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1 \tag{2}$$

**In simple words:** The particle takes the most direct route — a straight line — from its starting point $\mathbf{x}_0$ to its destination $\mathbf{x}_1$. At time $\tau=0$, it's at the start; at $\tau=1$, it arrives at the destination. At any intermediate time, it's just the weighted average of start and end points.

The goal is to train a neural network $f_{\theta}(\mathbf{x}_{\tau},\tau,\mathbf{c})$ parameterized by $\theta$ to approximate the conditional vector field, where $\mathbf{c}$ represents external conditioning (e.g., visual observations and proprioceptive states). The flow matching loss is defined as:

$$\mathcal{L}_{FM} = \mathbb{E}_{\tau\sim\mathcal{U}[0,1], q(\mathbf{x}_0,\mathbf{x}_1)} \|f_{\theta}(\mathbf{x}_{\tau},\tau,\mathbf{c}) - \mathbf{v}_{\tau}(\mathbf{x}_{\tau})\|^2 \tag{3}$$

**In simple words:** The training objective measures how well the neural network's predicted direction matches the true optimal transport direction at random points along the path. We sample random times $\tau$ and random pairs of (source, target), then check if the network correctly predicts which way to move. The squared error is averaged over all these samples.

With the learned vector field, sampling in the inference phase is usually conducted via discretized Euler integration — stepping forward through time using the predicted vector field at each step.

![[2602.07322_p4_1.jpeg|600]]
*Figure 2: Overview of A2A architecture showing three main components — (1) condition path encoding visual observations via ResNet-18 + linear projector into global condition c, (2) source path using CNN to compress n-frame history actions into latent starting point z₀, and (3) flow-based generation where AdaLN-MLP blocks predict the vector field transporting z₀ to target latent z₁ in a unified 512-dimensional space, followed by residual MLP decoder producing future action sequence.*

### 3.2 Action-to-Action Flow

**Section gist:** This subsection defines the core innovation: replacing Gaussian noise with historical actions as the source distribution for flow matching. Historical actions are encoded into a latent space using a CNN autoencoder, while visual observations provide conditioning through a separate encoder. The key insight is that consecutive action chunks in robot motion are physically similar, so the transport path between them is short — enabling single-step generation with a lightweight MLP instead of complex architectures requiring dozens of steps.

Different from previous diffusion-based policies that denoise from Gaussian distributions, A2A aims to learn a policy from a historical action space to a future action space. The action $\mathbf{a}$ is user-defined and can represent joint angles, end-effector states, or their respective velocities. We chose joint angles in simulation and end-effector states in real-world experiments.

Given:
- Historical actions: $\mathbf{a}_{\leq t} = \{\mathbf{a}_{t-n+1}, \dots, \mathbf{a}_t\}$
- Visual observations: $\mathbf{I}_{\leq t} = \{\mathbf{I}_{t-m+1}, \dots, \mathbf{I}_t\}$
- Next actions: $\mathbf{a}_{>t} = \{\mathbf{a}_{t+1}, \dots, \mathbf{a}_{t+n}\}$

where $n$ and $m$ represent the action and observation horizons respectively. The A2A framework transforms the distribution of historical actions directly into the distribution of future actions via a conditional flow in a shared latent space $\mathcal{Z}$.

**Architecture components:**

1. **Action encoder/decoder ($E_a/D_a$):** A CNN-based autoencoder maps action trajectories into compact latent representations: $\mathbf{z}_0 = E_a(\mathbf{a}_{\leq t})$ and reconstructs actions as $\hat{\mathbf{a}}_{>t} = D_a(\mathbf{z}_1)$.

2. **Visual encoder ($E_I$):** Extracts features from multi-modal image streams, projected via MLP to form global conditioning vector: $\mathbf{c} = \text{MLP}(E_I(\mathbf{I}_{\leq t}))$.

3. **Flow network:** Defines the action-to-action flow in $\mathcal{Z}$ via time-dependent vector field $\mathbf{v}_{\tau}$ satisfying $d\mathbf{z}_{\tau}/d\tau = \mathbf{v}_{\tau}(\mathbf{z}_{\tau})$ for $\tau \in [0,1]$.

Due to the physical consistency of sequential robot motions, adjacent action chunks exhibit inherent similarity. By embedding these segments into a high-dimensional latent space and training with flow matching, the distribution of the starting point $\mathbf{z}_0$ is well aligned with the target $\mathbf{z}_1$. This reduction in distributional distance drastically simplifies the transport mapping, enabling a lightweight MLP architecture to attain strong performance even with single-step inference.

> **Note:** The claim that "distributional distance is drastically reduced" is the central theoretical contribution here. If true, it means the fundamental bottleneck of diffusion policies isn't the model architecture or training procedure — it's the arbitrary choice of Gaussian noise as the starting point. Using historical actions exploits a prior that's been available all along but largely ignored in favor of treating proprioception as static conditioning rather than dynamic transport source.

Historical actions $\mathbf{a}_{\leq t}$ can also be corrupted with subtle noise to introduce stochasticity. In the presence of action-level uncertainties, A2A's performance is compromised due to its inherent dependence on preceding action sequences. Injecting subtle stochastic perturbations into historical actions prior to encoding can substantially enhance generalization against such uncertainties (empirically validated in Section 4.3.2).

### 3.3 Learning Objectives

**Section gist:** The training combines three complementary losses: flow matching loss learns the transport vector field, autoencoder reconstruction loss preserves the action space topology in the latent representation, and inference consistency loss ensures generated latents decode to physically executable actions. The weighted combination prevents latent space collapse while maintaining generation accuracy.

The total training objective $\mathcal{L}_{total}$ is formulated as a multi-task loss:

**Flow Matching Loss** — Primary objective for regressing the time-dependent vector field $f_{\theta}(\mathbf{z}_{\tau},\tau,\mathbf{c})$ in latent space $\mathcal{Z}$, ensuring the model learns the optimal transport path between $\mathbf{z}_0$ and $\mathbf{z}_1$:

$$\mathcal{L}_{FM} = \mathbb{E}_{\tau\sim\mathcal{U}[0,1], \mathbf{z}_0,\mathbf{z}_1} \|f_{\theta}(\mathbf{z}_{\tau},\tau,\mathbf{c}) - \mathbf{v}_{\tau}(\mathbf{z}_{\tau},\tau,\mathbf{c})\|^2 \tag{3}$$

**In simple words:** Same as Equation 1 but now operating in the latent space. The network learns to predict the correct direction to move from historical action embeddings toward future action embeddings at any point along the transport path.

**Autoencoder Reconstruction Loss** — Ensures the latent space $\mathcal{Z}$ preserves the topological structure of the action space using $\ell_1$ reconstruction:

$$\mathcal{L}_{AE} = \mathbb{E}_{\mathbf{a}_{>t}} \|\mathbf{a}_{>t} - D_a(E_a(\mathbf{a}_{>t}))\|_1 \tag{4}$$

**In simple words:** This forces the autoencoder to be able to perfectly reconstruct actions from their latent representations. If the encoder squashes important information or the decoder can't recover it, this loss increases. It acts as a quality control mechanism for the latent space.

**Inference Consistency Loss** — Bridges abstract latent generation and physical execution by aligning ODE-inferred and ground truth actions in both latent and action spaces:

$$\mathcal{L}_{IC} = \mathbb{E}_{\hat{\mathbf{z}}_1,\mathbf{a}_{>t}} \|\hat{\mathbf{z}}_1 - E_a(\mathbf{a}_{>t})\|_1 + \lambda_0 \mathbb{E}_{\hat{\mathbf{z}}_1,\mathbf{a}_{>t}} \|D_a(\hat{\mathbf{z}}_1) - \mathbf{a}_{>t}\|_1 \tag{5}$$

**In simple words:** After generating a latent action $\hat{\mathbf{z}}_1$ through the flow process, we check two things: (1) does it match where the real future actions live in latent space? (2) when decoded back to action space, does it produce physically valid movements? The parameter $\lambda_0$ balances these two checks. This prevents the model from learning a "shortcut" that generates latents looking right but decoding to nonsense movements.

The total training objective combines all three with weighting coefficients $\lambda_1, \lambda_2, \lambda_3 \in \mathbb{R}_{>0}$:

$$\mathcal{L}_{total} = \lambda_1\mathcal{L}_{FM} + \lambda_2\mathcal{L}_{AE} + \lambda_3\mathcal{L}_{IC} \tag{6}$$

**In simple words:** The final training loss is just a weighted sum of the three objectives. The weights let you prioritize different aspects — more flow matching accuracy, better reconstruction fidelity, or stronger physical consistency — depending on your application needs.

> **Note:** The inference consistency loss is borrowed from VITA (Gao et al., 2025) and noted as "critical for avoiding latent space collapse." This suggests that without it, the autoencoder might learn to compress all actions into a narrow region of latent space where flow matching becomes trivial but useless — a known failure mode in generative models with learned representations.

## 4. Evaluation

**Section gist:** This section presents comprehensive experiments validating A2A across five simulated manipulation tasks and two real-world robotic tasks using a Franka robot. The evaluation benchmarks against eight state-of-the-art baselines spanning diffusion (DDPM), flow matching (FM), score-based, and regression (ACT) policies. Three dimensions are assessed: training efficiency (convergence speed and data requirements), inference cost (latency and step count), and generalization performance (robustness to visual perturbations and novel configurations). A2A consistently achieves the highest success rates while requiring fewer training epochs and demonstrations than baselines.

We conduct a comprehensive evaluation across 5 simulated tasks:
- **Stack Cube** and **Pick Cube** from ManiSkill
- **Close Box** from RLBench
- **Open Drawer** and **Pick-Place Bowl** from LIBERO

Simulations run on the Roboverse platform. Real-world evaluation uses a Franka robot on Pick Cube and Open Drawer tasks. Performance is benchmarked against eight baselines: DDPM-UNet, DDPM-DiT, DDIM-UNet, FM-UNet, FM-DiT, Score-UNet, ACT, and VITA. Hyperparameters (chunk size, batch size) and network scales are standardized across all methods for fair comparison.

![[2602.07322_p6_1.jpeg|600]]
*Figure 3: Simulated manipulation tasks including Stack Cube, Pick Cube, Close Box, Open Printer, and Pick-Place Bowl. The last two tasks use repositioned cameras further back, degrading visual input clarity to increase difficulty.*

**Table 1: Success rates across 5 simulation tasks (100 demonstrations, 30 epochs)**

| Method | Steps | Close Box (%) | Pick Cube (%) | Stack Cube (%) | Open Drawer (%) | Pick-Place Bowl (%) |
|--------|-------|---------------|---------------|----------------|-----------------|---------------------|
| **A2A** | 6 | **92** | **92** | **86** | **92** | 90 |
| VITA | 6 | 88 | 88 | 80 | 90 | **92** |
| FM-UNet | 10 | 82 | 70 | 28 | 34 | 68 |
| FM-DiT | 10 | 58 | 88 | 26 | 28 | 84 |
| DDPM-UNet | 100 | 72 | 60 | 36 | 64 | 66 |
| DDPM-DiT | 100 | 58 | 58 | 16 | 14 | 68 |
| DDIM-UNet | 40 | 70 | 56 | 36 | 64 | 82 |
| Score-UNet | 100 | 36 | 36 | 12 | 0 | 4 |
| ACT | 1 | 82 | 86 | 32 | 80 | 60 |

> **Note:** The performance gap between A2A (92% average) and the next-best generative method VITA (87.6%) is substantial, especially on complex tasks like Stack Cube where A2A achieves 86% vs VITA's 80%. More striking is that both significantly outperform pure diffusion/flow matching baselines — FM-UNet gets only 45.6% average, suggesting the action-to-action formulation provides genuine algorithmic advantages beyond architectural choices.

### 4.1 Training Efficiency

**Section gist:** A2A converges dramatically faster than diffusion and flow matching baselines — reaching stable performance in 40 epochs where competitors need 100+. It also requires fewer demonstrations to reach high success rates, maintaining stability as training data diversity increases. Real-world experiments confirm this: with just 30 trajectories, A2A achieves 100% in-distribution success while baselines show hesitation and lower performance. Even with only 10 demonstrations on novel pickup locations, A2A adapts rapidly.

We analyze performance across different training data sizes and epoch numbers:

**Convergence speed (Figure 4, Left):** A2A demonstrates superior convergence compared to DDPM-UNet and FM-UNet, achieving stable 100% success rate within significantly limited 40 training epochs on the Close Box task. Baselines require substantially more epochs to reach comparable performance.

**Sampling efficiency (Figure 4, Right):** As the number of demonstrations increases, A2A quickly reaches and maintains a high performance ceiling. In contrast, DDPM-UNet and FM-UNet exhibit noticeable fluctuations and lower stability — likely due to increasing trajectory diversity requiring higher model capacity or extended training. When given more epochs, baselines do eventually converge (Figure S3), confirming the issue is data efficiency rather than final capacity.

![[2602.07322_p6_2.jpeg|600]]
*Figure 4: Training efficiency — Left: Success rates across varying training epochs (100 demonstrations, Close Box). Right: Success rates across varying demonstration numbers (100 epochs, Stack Cube). A2A converges faster and more stably than baselines.*

![[2602.07322_p6_3.jpeg|600]]
*Additional training efficiency visualization showing convergence patterns across methods.*

**Real-world validation:** With only 30 training trajectories, A2A-Flow achieves 100% in-distribution success rate on the Franka robot, outperforming DDPM-UNet and FM-UNet. In the Open Printer task, A2A achieves shorter completion times while baselines exhibit significant hesitation during operation.

**Novel location adaptation test:** Two additional pickup locations were added with only 10 demonstrations each. A2A demonstrated rapid adaptation and high success rates, even at field-of-view edges where visual inputs are suboptimal — underscoring robustness to challenging visual conditions.

> **Note:** The claim of "up to 20x faster training than vanilla diffusion" from the abstract is backed by these results — A2A reaches stable performance in ~40 epochs while DDPM-UNet needs 100+ and still fluctuates. For real-world deployment where collecting demonstrations is expensive, this data efficiency could be transformative.

### 4.2 Inference Cost

**Section gist:** A2A achieves dramatically faster inference than diffusion baselines by requiring far fewer sampling steps — performance saturates after just 4 steps, and single-step inference reaches 90%+ success rate after 32 training epochs. The latent space visualization (t-SNE) shows historical and future action embeddings converging into parallel flow paths during training, empirically validating that the transport mapping becomes nearly linear. On an RTX 5090, A2A achieves 0.56ms latency per step in single-step mode — over 100x faster than DDPM's 100-step pipeline — making it viable for high-frequency real-time control loops.

Capitalizing on the inherent efficiency of flow matching, we examine the extreme inference speed achievable by A2A:

**Impact of sampling steps (Figure 7, Left):** Increasing inference steps leads to rapid improvement in success rates initially, but marginal gains diminish significantly beyond 4 steps. This confirms that the action-to-action transport path is short enough that additional refinement steps provide minimal benefit.

**Single-step performance over training (Figure 7, Middle):** When restricted to only one inference step, success rate begins rising substantially above 90% after 32 training epochs — demonstrating that single-step generation isn't a severe compromise but becomes highly effective with adequate training.

![[2602.07322_p7_3.jpeg|600]]
*Figure 6: Open Printer task results on Franka robot (30 trajectories, 300 epochs). Time cost shows total completion time; success rate evaluated over 10 trials. A2A completes tasks faster with higher success than baselines.*

![[2602.07322_p8_1.jpeg|600]]
*Figure 7: Inference cost analysis — Left: Success rate vs inference steps (30 epochs, Close Box). Middle: Success rate vs training epochs (single-step only). Right: Mean inference time per step across all models on identical hardware (RTX 5090).*

**Latent space convergence visualization (Figure 8):** t-SNE embeddings show history and future action latents jointly visualized with paired samples connected by lines representing learned flows. As training progresses:
- Average distance between history and future action chunks in latent space decreases significantly
- Trajectories connecting pairs increasingly align into **parallel paths**

![[2602.07322_p8_2.jpeg|600]]
*Figure 8a: Early training — latent pairs show scattered, non-parallel flow paths.*

![[2602.07322_p8_3.jpeg|600]]
*Figure 8b: Mid training — flows beginning to align and distances shrinking.*

![[2602.07322_p8_4.jpeg|600]]
*Figure 8c: Late training — clear parallel flow structure emerging between history and future latents.*

![[2602.07322_p8_5.jpeg|600]]
*Figure 8d: Converged training — highly parallel, rectilinear flow paths confirming single-step feasibility.*

![[2602.07322_p8_6.jpeg|600]]
*Figure 8e: Final convergence visualization showing minimal transport distances in latent space.*

These phenomena provide strong empirical evidence for the feasibility of single-step flow mapping from history to future latents, while the emerging parallelism underscores the rectilinearity of the learned flow.

**Hardware benchmark (Figure 7, Right):** Mean inference time per sampling step across algorithms on identical hardware (NVIDIA GeForce RTX 5090 GPU, 32GB VRAM):
- **A2A:** <1ms per step, reaching **0.56ms** in single-step regime
- **DDPM baselines:** ~50-100ms total across 100 steps
- **FM baselines:** ~10-20ms across 10 steps

> **Note:** The 0.56ms latency figure is remarkable — for context, typical human reaction times are 150-300ms, and industrial robot controllers often operate at 1kHz (1ms cycle time). A2A's single-step inference meets or exceeds real-time control requirements without the pipeline complexity of traditional diffusion policies. The pure MLP architecture in latent space (vs ACT's Transformer with self/cross-attention) is key to this speed.

Note that A2A and VITA exhibit superior inference speed compared to regression-based ACT. Beyond reduced sampling steps, this efficiency stems from pure MLP operations in latent space. ACT utilizes a costlier Transformer architecture with self-attention and cross-attention mechanisms throughout the sequence.

### 4.3 Generalization Performance

**Section gist:** This section evaluates how A2A handles out-of-distribution conditions — specifically visual perturbations (background changes, lighting variations, camera angle shifts, unseen objects) and initial state uncertainties (randomized robot poses, noisy action histories). A2A demonstrates superior robustness to visual changes compared to all baselines due to its decoupled modality strategy that grounds generation in proprioceptive history rather than relying heavily on visual features. However, it's more sensitive to action history errors — a natural consequence of temporal dependency — though this is mitigated by injecting small training noise (0.1 STD) into historical actions.

#### 4.3.1 Visual Uncertainty

**Section gist:** A2A maintains 30-40% success rate under severe visual randomizations (Levels 1-3: background textures, illumination changes, camera viewpoint shifts) where all baselines drop to single digits or zero. Even in single-step mode, A2A outperforms multi-step baselines. Real-world testing with an unseen glowing cube variant confirms this: FM-UNet and DDPM-UNet fail completely while A2A sustains 80% success. The authors attribute this robustness to decoupled modality processing — grounding generation in proprioceptive history rather than entangling visual and proprioceptive features through simple concatenation.

We evaluate generalization under various visual uncertainties using Roboverse's four progressive randomization levels for the Close Box task:
- **Level 0:** Training dataset with initial box pose variations
- **Level 1:** Significant background texture randomization
- **Level 2:** Added illumination perturbations
- **Level 3:** Camera viewpoint variations

**Table 2: Success rates across randomization levels (100 demonstrations, 200 epochs, Level 0 training)**

| Method | Level 0 (%) | Level 1 (%) | Level 2 (%) | Level 3 (%) |
|--------|-------------|-------------|-------------|-------------|
| **A2A (1 step)** | **100** | 20 | 16 | **22** |
| **A2A (6 steps)** | **100** | **38** | **42** | **38** |
| VITA | 100 | 4 | 2 | 2 |
| FM-UNet | 96 | 6 | 6 | 4 |
| DDPM-UNet | 92 | 2 | 4 | 2 |
| Score-UNet | 94 | 0 | 2 | 0 |
| ACT | 86 | 8 | 2 | 0 |

Even when encountering Levels 1-3 for the first time, A2A (6 steps) maintains a robust 30-40% success rate, consistently outperforming all baselines. In single-step mode, A2A still exhibits superior generalization compared to other algorithms.

**Real-world visual generalization:** Substituting the target cube with an unseen glowing variant induces severe visual distractors. FM-UNet and DDPM-UNet baselines fail entirely, while A2A sustains 80% success rate.

We argue the fundamental reason for this robustness is the **decoupled strategy**, lightening the representation entanglement problem. Unlike conventional methods that simply concatenate proprioceptive and visual features, A2A processes them through distinct strategies:
- Visual observations → conditioning vector $\mathbf{c}$
- Historical actions → source distribution $\mathbf{z}_0$

This enables leveraging complementary strengths of each modality more effectively. Grounding generation in historical actions substantially improves robustness to visual perturbations by enforcing physical consistency over time.

> **Note:** The performance drop from 100% (Level 0) to ~38% (Level 2-3) for A2A is still substantial — it's not immune to visual changes, just more robust than alternatives. The key insight is that proprioceptive grounding provides a "safety net" when visual inputs degrade, whereas vision-heavy methods collapse entirely.

#### 4.3.2 Initial State Uncertainty

**Section gist:** Due to its temporal dependency on historical actions, A2A is inherently more sensitive to errors in the action history than noise-initialized baselines that start fresh each step. However, injecting small Gaussian noise (0.1 STD) into historical actions during training dramatically improves robustness — suggesting the model learns to tolerate bounded uncertainty rather than memorizing exact trajectories. The optimal balance between clean history and stochastic perturbations remains an open question.

Given the temporal dependency of subsequent action sequences on previous ones in A2A, we investigate robustness to uncertainties in the historical sequence by randomizing the robot's initial pose:

![[2602.07322_p9_1.jpeg|600]]
*Figure 9: Generalization under initial state uncertainty — Left: Success rate vs varying levels of initial state uncertainty (Close Box, 30 epochs, 100 demonstrations). Right: Success rate vs intensity of injected noise into historical actions (initial state uncertainty fixed at 0.08 rad). Noised A2A (N-A2A) uses 0.1 STD Gaussian noise on initial action distribution.*

![[2602.07322_p9_2.jpeg|600]]
*Additional visualization of noise injection effects on generalization performance.*

Results indicate that A2A is indeed more sensitive to uncertainties within the action history compared to baselines that generate actions from pure noise at each step. However, by injecting small Gaussian noise (0.1 STD) into historical actions during training, a significant boost in generalization performance is achieved.

> **Note:** This sensitivity to action history errors is a double-edged sword — it's what enables the fast single-step generation (short transport path), but also creates vulnerability if proprioceptive sensors fail or accumulate error. The noise injection solution is elegant but raises questions about optimal noise scheduling and whether adaptive noise levels based on sensor confidence would help further.

## 5. Ablation Study

**Section gist:** This section isolates two critical design choices through controlled ablations: (1) whether the generative flow matching paradigm provides advantages over deterministic regression when all other components are identical; and (2) whether performing flow matching in a learned latent space is superior to operating directly in raw action space. The results confirm both choices — generation generalizes significantly better than regression under perturbations despite similar in-distribution performance, and latent-space flow matching converges faster and enables single-step inference that raw action-space approaches cannot match.

### 5.1 Regression or Generation

**Section gist:** Comparing flow matching (generative) vs deterministic regression with identical architecture reveals they achieve similar success rates on training distribution — consistent with recent findings that regression can match diffusion in-distribution. However, the generative approach exhibits significantly higher resilience to environmental perturbations, while regression fails to generalize to unseen scenarios. The authors attribute this gap to how each method handles modality fusion: regression's direct combination with high-dimensional visual representations may dilute low-dimensional proprioceptive signals that provide robustness.

There is growing discourse regarding generation versus regression merits in robotic control. We substitute the flow matching objective with deterministic regression while keeping all architectural components (encoder, latent space configuration) strictly identical:

- **Flow-latent:** Flow matching within latent space (our final choice)
- **Reg-latent:** Deterministic regression within latent space

Both methods achieve high success rates on the training distribution, aligning with Pan et al. (2025). However, under environmental perturbations, the generative approach exhibits significantly higher resilience while regression fails to generalize to unseen scenarios.

![[2602.07322_p10_1.jpeg|600]]
*Figure 10: Ablation study — Left: Impact of learning objectives and representation spaces comparing flow matching vs regression in both latent and raw action spaces (Close Box, 30 epochs, 100 demonstrations, 6 inference steps). Right: Generalization capability showing robustness comparison between latent-space regression and flow matching under varying environmental perturbations.*

This gap might stem from the decoupling of action and visual inputs. Direct combination with higher-dimensional visual representations for regression may dilute the benefits of low-dimensional proprioceptive signals.

> **Note:** This result is somewhat surprising — one might expect deterministic regression to be more stable than generative methods since there's no sampling variance. The finding that generation generalizes better suggests the flow matching process implicitly learns a richer representation of action distributions that's more robust to distribution shifts, even when point estimates would suffice.

### 5.2 Action Space or Latent Space

**Section gist:** Flow matching performed directly in raw action space (using both U-Net and MLP backbones) converges inferiorly compared to the latent-space approach. The learned latent space effectively aligns initial and target distributions through the autoencoder's topological preservation, creating a structured representation where the transport path between historical and future actions becomes short enough for single-step inference. Raw action-space flow matching lacks this alignment benefit, requiring more complex architectures and multiple steps to achieve comparable performance.

We evaluate flow matching without the latent space using both U-Net and MLP backbones:
- **Flow-action-UNet:** Flow matching directly in raw action space with U-Net
- **Flow-action-MLP:** Flow matching directly in raw action space with MLP (same as A2A)

Flow matching in raw action space leads to inferior convergence performance compared to the latent-space approach. The high-dimensional representation in latent space effectively aligns initial and target distributions of the flow, facilitating smoother learning and enabling high performance even within single-step inference.

> **Note:** The latent space serves dual purposes — compression for computational efficiency and, more importantly, topological alignment that makes the transport problem tractable. Without this learned alignment, even flow matching (which already has simpler geometry than diffusion) struggles with the raw action space's complexity.

## 6. Application to Video Generation

**Section gist:** The A2A paradigm extends naturally to video generation through "Frames-to-Frames" (F2F) flow matching — predicting future frames from historical frame sequences rather than generating from noise. On a pick cube task with 100 training videos per difficulty level, F2F predicts three future frames from three consecutive historical frames, achieving significantly higher generation quality than regression baselines with identical network configurations. This demonstrates the broader applicability of action-to-action flow matching to any temporal continuity task where historical states provide strong priors for future predictions.

Similar to robotic manipulation, video generation through future frame prediction is inherently a temporal continuity task. High-fidelity future video prediction can enhance VLA model performance by providing predictive world models.

We explore the transferability of A2A to video generation as **Frames-to-Frames flow matching (F2F)**:
- **Training:** 100 videos per level (Levels 0-4) of pick cube task
- **Testing:** Four unseen scenarios in the same task
- **Task:** Predict three future frames based on history of three consecutive frames
- **Training:** Both F2F and baseline trained for 500 epochs

![[2602.07322_p11_1.jpeg|600]]
*Figure 11: Video generation results showing predicted third frames in four different unseen scenarios. F2F produces sharper, more temporally consistent predictions than regression baseline.*

F2F achieves significantly higher generation quality compared to regression-based baseline with identical network configuration. While achieved with a small-scale model, the F2F paradigm possesses significant scaling potential for larger architectures.

> **Note:** The video generation application is presented briefly without extensive quantitative metrics — success rates, FID scores, or temporal consistency measures are absent. This feels more like a proof-of-concept teaser than a thorough evaluation. However, it effectively demonstrates that the action-to-action paradigm isn't specific to robotics but applies to any sequential prediction task where temporal continuity provides strong priors.

## 7. Conclusion

**Section gist:** A2A replaces noise-based initialization with action-to-action transport, leveraging the physical consistency of sequential motions to align starting and target distributions. This enables a lightweight MLP architecture to achieve high success rates with minimal latency (0.56ms single-step), effectively eliminating the computational bottlenecks typical of diffusion-based policies. The framework extends beyond robotics to video generation and is inherently suited for diverse continuous temporal tasks characterized by sequential continuity.

This paper introduces A2A, an efficient generative paradigm that replaces noise-based initialization with action-to-action transport. By leveraging the physical consistency of sequential motions, A2A aligns starting and target distributions, enabling a lightweight MLP to achieve high success rates with minimal latency. This approach effectively eliminates the computational bottlenecks typical of diffusion-based policies.

Beyond robotics and video generation, the framework is inherently suited for diverse continuous temporal tasks, and its potential in domains characterized by sequential continuity remains a promising avenue for future exploration.

## 8. Limitation

**Section gist:** The inference consistency loss ($\mathcal{L}_{IC}$) requires ODE integration during training, constraining sampling to fixed step sizes — sacrificing some flexibility compared to vanilla flow matching. However, $\mathcal{L}_{IC}$ is indispensable for latent-space flow and enables single-step inference. When $\mathcal{L}_{IC}$ is infeasible, direct action-space flow matching remains viable but loses the single-step advantage. The authors acknowledge that optimally balancing clean historical data with stochastic noise injection for robustness remains an open research direction.

The inclusion of inference consistency loss ($\mathcal{L}_{IC}$, Eq. 5) necessitates ODE integration during training, which constrains sampling to a fixed step size. While this sacrifices some flexibility compared to vanilla flow matching, $\mathcal{L}_{IC}$ is indispensable for latent-space flow and serves as a cornerstone for enabling single-step inference.

For scenarios where implementing $\mathcal{L}_{IC}$ is infeasible, direct action-space flow matching remains a viable alternative, albeit at the cost of the single-step advantage.

> **Note:** The paper acknowledges limited discussion on computational requirements for the autoencoder training and latent space dimension selection criteria. Additionally, while real-world experiments show promising results on a Franka robot, evaluation on more complex robotic platforms (humanoids, mobile manipulators) or longer-horizon tasks would strengthen the claims about generalizability.

## A. Appendix

### A.1 Randomization Level Setting

**Section gist:** The Roboverse platform provides hierarchical generalization levels with progressively increasing environmental perturbations to systematically evaluate policy robustness. Level 0 randomizes only object positions for training, while Levels 1-3 add background textures, lighting variations (with specific intensity ranges and color temperatures), and camera viewpoint shifts respectively — creating a controlled benchmark for measuring out-of-distribution performance under visual uncertainty.

To systematically evaluate robustness, we utilize Roboverse's hierarchical generalization levels:

**Level 0:** Randomization of initial object positions (training set)
- Varies box/object starting positions within task constraints
- Establishes baseline in-distribution performance

![[2602.07322_p17_1.jpeg|600]]
*Figure S4: Randomization Level 0 showing varied initial object positions used for training.*

**Level 1:** Background randomization
- Introduces diverse environmental textures and patterns
- Evaluates robustness against non-task-relevant visual distractors

![[2602.07322_p17_2.jpeg|600]]
*Figure S5: Randomization Level 1 showing varied background textures that test policy invariance to visual context.*

**Level 2:** Lighting randomization
- Primary DiskLights: 12k-45k intensity
- Auxiliary SphereLights: 5k-20k intensity
- Color temperatures: 2500K to 6500K
- Directional jitters: ±15° for ceiling lights
- Positional offsets: ±0.5m (lateral/longitudinal), ±0.3m (vertical)

**Level 3:** Camera viewpoint randomization
- Lateral/longitudinal shifts: ±20cm uniform distribution
- Vertical shifts: 0 to +10cm (upward only)

### A.2 Hyperparameters

**Section gist:** All experiments use consistent training hyperparameters across methods for fair comparison. The action and observation horizons are both set to 8 frames, with loss weights balancing flow matching (λ₁=1), autoencoder reconstruction (λ₂=0.5), and inference consistency (λ₃=1 with λ₀=0.5 for the latent-action alignment term). Batch size is 32. Notably, the standard ACT implementation has ~60M parameters — nearly double DDPM-UNet's ~28M — so the Transformer backbone was modified to halve ACT's parameter count and align model scales across all baselines.

**Table S1: Training Hyperparameters**

| Hyperparameter | Value |
|----------------|-------|
| n (action horizon) | 8 |
| m (observation horizon) | 8 |
| λ₀ (IC latent weight) | 0.5 |
| λ₁ (FM weight) | 1 |
| λ₂ (AE weight) | 0.5 |
| λ₃ (IC weight) | 1 |
| Batch size | 32 |

### A.3 Experimental Setup

**Section gist:** Real-world experiments deploy A2A on a Franka robotic platform with identical training parameters to simulation. The key difference is the use of dual-view visual input — two camera perspectives providing richer spatial information than the single-view simulation setup, better reflecting real-world sensor configurations.

![[2602.07322_p16_1.jpeg|600]]
*Figure S1: Dual-camera configuration used in real-world Franka robot experiments, providing complementary viewpoints for robust visual perception.*

### A.4 Video Generation

**Section gist:** The Frames-to-Frames (F2F) video generation architecture extends A2A to temporal image prediction using a ResNet-VAE encoder to compress historical frames into 512-dimensional latents, a 4-layer Transformer flow matching network to learn the transport vector field, and a 5-layer convolutional upsampling decoder to reconstruct future frames. Performance is evaluated using standard image quality metrics (PSNR, SSIM, MSE, LPIPS) against a deterministic regression baseline with identical architecture but without flow matching training.

![[2602.07322_p16_2.jpeg|600]]
*Figure S2: F2F architecture overview — ResNet-VAE compresses historical observations into latent space, Transformer-based flow matching computes transport to future states, and convolutional upsampling generates predicted frame sequence.*

**Architecture components:**
- **Encoder:** ResNet18 backbone + VAE head → 512D latent $z_0$
- **Flow Net:** 4-layer Transformer with 4 attention heads learning vector field $v$
- **Decoder:** 5-layer convolutional upsampling → reconstructed frames $I_{>t}$
- **Baseline:** Deterministic regression with identical architecture (no FM objective)

**Evaluation metrics:** PSNR, SSIM, MSE, LPIPS

![[2602.07322_p16_3.jpeg|600]]
*Figure S3: Additional training efficiency comparison showing DDPM-UNet and FM-UNet convergence curves with extended training epochs.*

![[2602.07322_p18_1.jpeg|600]]
*Figure S6a: Latent space convergence visualization for Pick Cube task showing t-SNE embeddings of history-future action pairs with flow trajectories.*

![[2602.07322_p18_2.jpeg|600]]
*Continued latent space convergence patterns.*

![[2602.07322_p18_3.jpeg|600]]
*Flow trajectory alignment during training.*

![[2602.07322_p18_4.jpeg|600]]
*Figure S6b: Latent space convergence for Stack Cube task demonstrating consistent flow structure across different manipulation tasks.*

![[2602.07322_p18_5.jpeg|600]]
*t-SNE visualization with paired samples connected by lines indicating transport distances in 512D latent space.*

![[2602.07322_p18_6.jpeg|600]]
*Additional convergence visualization.*

![[2602.07322_p18_7.jpeg|600]]
*Final latent space alignment showing minimal transport distances enabling single-step inference.*

## Critique

### Strongest counter

The central claim — that action-to-action flow matching enables single-step generation by exploiting temporal continuity priors — faces a fundamental challenge: **the performance gains may stem primarily from architectural efficiency (lightweight MLP in latent space) rather than the action-to-action formulation itself**. The ablation study shows regression in latent space achieves similar in-distribution success rates to flow matching, differing mainly in generalization under perturbations. This suggests the learned latent representation and decoupled modality processing drive much of the performance, not the generative transport mechanism per se. Furthermore, the claim that "distributional distance is drastically reduced" enabling single-step inference lacks quantitative measurement — no explicit distributional divergence metrics (Wasserstein distance, KL divergence) are reported between historical and future action distributions to substantiate this core theoretical claim.

**Anti-sycophancy:** The paper presents the action-to-action paradigm as a fundamental shift from diffusion policies, but this is essentially a warm-start strategy using deterministic priors — conceptually similar to Scholz and Turner's (2025) warm-start diffusion that predicts informed mean/variance, just applied to action sequences rather than noise distributions. The framing as "challenging the necessity of uninformed noise sampling" overstates the novelty; it's an application of existing initialization optimization principles to a domain with strong temporal priors.

### Limitations not acknowledged

- **Sensor error accumulation:** A2A's dependency on historical action sequences creates vulnerability to proprioceptive sensor drift or failures that compound over time — no analysis of long-horizon error propagation is provided.
- **Limited task diversity:** Evaluation covers only 5 manipulation tasks (Close Box, Pick Cube, Stack Cube, Open Drawer, Pick-Place Bowl) — all relatively simple pick-and-place operations; complex multi-stage tasks requiring planning or recovery from failures are untested.
- **Single robot platform:** Real-world experiments use only Franka Emika Panda — a lightweight 7-DOF arm; claims about generalizability to mobile manipulators, humanoids, or high-DOF systems remain unsupported.
- **Compute comparison unfairness:** The 0.56ms latency claim benefits from comparing single-step A2A against multi-step baselines' total inference time, not per-step time — a fairer comparison would normalize by steps or report throughput under fixed latency budgets.
- **No failure mode analysis:** The paper reports success rates but doesn't characterize *how* failures occur — do they result from incorrect action predictions, timing issues, or physical execution errors? Understanding failure modes is critical for safety-critical deployment.

### Simple-boring explanation

A2A's improvements may primarily reflect the benefits of using a learned latent space that compresses action trajectories into a representation where temporal dependencies are more linear and predictable, combined with architectural efficiency from using MLPs instead of Transformers for the core prediction — not fundamentally the flow matching formulation itself. The decoupled processing of proprioceptive history versus visual observations likely provides most of the robustness gains by preventing high-dimensional visual features from overwhelming low-dimensional proprioceptive signals, a known issue in multi-modal fusion that doesn't require generative modeling to address.

### Ablation gaps

- **Noise level scheduling:** How does performance vary with different noise injection levels (0.05, 0.1, 0.2 STD) during training? The paper tests only 0.1 STD without exploring the sensitivity curve.
- **History length ablation:** What is the minimal history window needed for effective single-step prediction? Testing n=1, 2, 4, 8, 16 would reveal the temporal dependency structure.
- **Latent dimension sweep:** How does performance scale with latent space dimensions (128, 256, 512, 1024)? The choice of 512D appears arbitrary without justification.
- **Multi-step vs single-step tradeoff:** Under what conditions do additional inference steps provide meaningful gains beyond the reported "diminishing returns after 4 steps"? Task complexity or noise levels might change this threshold.
- **Comparison to direct regression with same architecture:** A baseline using identical MLP architecture but trained with standard MSE loss on action prediction would isolate the flow matching contribution more cleanly than comparing to Transformer-based ACT.

### Baseline quality

The baselines are generally well-chosen and fairly implemented, with standardized hyperparameters and network scales across methods. However:
- **VITA comparison:** VITA also uses inference consistency loss and latent space processing — the performance gap between A2A and VITA may reflect architectural differences (MLP vs CNN autoencoder) rather than the action-to-action formulation itself
- **Missing contemporaneous baselines:** No comparison to recent warm-start diffusion methods specifically designed for robotic policies (Wagenmaker et al. 2025, Scholz and Turner 2025) that also optimize initialization
- **ACT modification:** Halving ACT's parameters to match DDPM-UNet scale may disadvantage the regression baseline unfairly — the original ACT architecture was designed with specific capacity requirements

### Candidate extracts

- **Claim**: Action-to-action flow matching enables single-step robotic policy generation at 0.56ms latency while maintaining >90% success rates on manipulation tasks — initial confidence: 0.70 (strong empirical evidence but limited task/robot diversity)
- **Claim**: Grounding action generation in proprioceptive history improves robustness to visual perturbations by 2-3x compared to vision-conditioned diffusion policies — initial confidence: 0.65 (consistent results across randomization levels, needs broader validation)
- **Concept**: Action-to-action transport — using historical action sequences as source distribution for flow matching instead of Gaussian noise, exploiting temporal continuity priors in sequential control tasks
- **Question**: To what extent do A2A's performance gains stem from the flow matching formulation versus architectural efficiency and latent space representation learning?
- **Question**: How does action-to-action flow matching scale to long-horizon tasks requiring recovery from accumulated sensor errors or unexpected environmental changes?
- **Passive idea**: Adaptive noise injection scheduling based on real-time sensor confidence estimates could balance determinism and robustness dynamically — would require uncertainty quantification in proprioceptive streams
