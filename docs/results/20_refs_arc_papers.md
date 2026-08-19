# 20 · Reference papers — ARC-direct (5 papers)

These are **directly relevant** to ARC-AGI rule induction. Use as the "what others tried" / "competition landscape" slide(s).

---

## ARChitects · ARC Prize 2025 Solution
**Authors.** Daniel Franzen, Jan Disselhoff (JGU Mainz), David Hartmann (Lambda).

### One-line claim
Masked diffusion models can iteratively refine predictions by feeding their own continuous output embeddings back to themselves with **soft masking** — recursive test-time improvement without architectural changes.

### Headline numbers
- 2024 AR baseline: **56.5 %** (late submission)
- 2025 AR model: **16.94 %** on ARC2 public LB (before pivot)
- Masked diffusion (LLaDA-8B): **~30.5 %** with known shape
- Final public LB: **21.67 %** after shape errors
- Shape prediction model: **~85 % ± 2 %**
- DFS + speculative decoding: **4.7 ×** speedup
- Prefix caching: **5.8 ×** speedup → 8 → 32 augmentations

### Method
- LLaDA-8B (masked diffusion LM) + 2D **Golden Gate RoPE** (diagonal directions).
- Rank-512 LoRA on RE-ARC, ARC-GEN-100K, ARC1, ARC2, ARC-Heavy, ConceptARC (175 K steps, 8×H100).
- **Soft-masking recursion:** add `<mask>` embedding to every predicted position to signal "improve this".
- Per-task test-time LoRA (Rank 32, 128 steps).
- Separate fine-tuned LLaDA for shape prediction.

### Cite-ready quotes
> "Tokens are just vectors. … you can linearly combine token embeddings."

> "Adding the `<mask>` token embedding to every output position … seems to signal to the model 'please improve your answer here.'"

> "The model was trained with hard discrete masks; it never saw its own continuous output fed back as soft input … exploiting a learned semantic in an off-distribution way."

> "Lower training loss unlocks qualitatively new inference behaviors, not just quantitative improvements."

### Why it matters for our project
- **Direct precedent for iterative refinement** at inference (parallels CDFM's iterated denoising).
- **Golden Gate RoPE > standard 2D RoPE** is an open ablation we left on the table for V0.
- **Soft-masking recursion is off-distribution** — they exploit a learned semantic without training for it. CDFM trains for arbitrary $t$ from the start, so we should beat them on this axis.
- LLaDA-8B is **30 ×** our V0 size at 50 M.

---

## NVARC · NVARC Solution to ARC-AGI-2 2025
**Authors.** Ivan Sorokin (NVIDIA Finland), Jean-François Puget (NVIDIA France).

### One-line claim
**Synthetic data generation > architecture innovation.** 103 K high-quality synthetic ARC tasks via LLM-based puzzle-description mixing + program synthesis with consistency filtering = 27.64 % competition score.

### Headline numbers
| Metric | Value |
|---|---|
| Public LB (Qwen3-VL-2B-Instruct, 6 h 10 min) | **27.64 %** (1st during competition) |
| After deadline (Qwen3-4B-Thinking-2507, 12 h) | **29.72 %** |
| Total samples after augmentation | **3.2 M** |
| Synthetic share | **~90 %** of training data |
| Real ARC share | **~9 %** |

### Synthetic-data composition (% of 3.2 M samples)
| Source | Puzzles | Samples |
|---|---|---|
| MINI-ARC | 147 | 1.2 % |
| ConceptARC | 160 | 1.3 % |
| RE-ARC | 400 | 3.2 % |
| ARC-AGI-2 | 609 | 4.8 % |
| **NVARC training** | **47,337** | **34.8 %** |
| **NVARC full** | **55,886** | **54.9 %** |

### Pipeline (4-stage)
1. 716 human-described training puzzles + 29 manually labeled eval puzzles.
2. Claude Sonnet 4.5 → 3 268 summaries.
3. Puzzle mixing (INSTRUCT-SKILLMIX) → **266 593 new summaries**.
4. Input grid programs accepted ~70 % (training) / ~50 % (eval) → output programs with **consistency filtering** → **103 253 validated synthetic puzzles**.

### Cite-ready quotes
> "Synthetic data is the real lever. Don't try to win by being smarter at inference — win by pre-training a model that has seen enough ARC-like patterns."

> "The consistency filter for output programs is probably the most important part — without it, you'd have noisy puzzles where the 'correct' transformation isn't deterministically inferrable."

> "The move from 'try to solve ARC directly' to 'generate a factory of ARC-like tasks' is the right level of abstraction shift."

> "Surpassing submissions that cost 40 times more."

### Why it matters for our project
- **Closes the door on architecture-first arguments.** With this much data, simple AR transformers crush sophisticated models with weak data.
- Validates our V4 deferral: NVARC-scale data is a separate axis we can turn on later.
- TRM-ensemble + synthetic: **7.5 % public LB** (vs. 2.08 % without synthetic data) — confirms synthetic dominates even for tiny models.

---

## Search-Learn ARC25 · *Exploring the Combination of Search and Learn for the ARC25 Challenge*
**Author.** Guillermo Barbadillo.

### One-line claim
**Test-time search + hindsight relabeling > pure search**, but still loses to transduction-only baselines — questions whether program synthesis is the right inductive bias for ARC-AGI-2.

### Headline numbers
- TTT baseline (ARChitects 2024 approach): **11.94 %** on ARC-AGI-2 (April 2025), beating o3 at < 5 %.
- **Hindsight relabeling on BARC induction model**: ARC-AGI-1 eval **23.3 % → 28.3 % (+5 pp)** with 512 preds → 3 learn-then-search cycles.
- BARC: **22 % on ARC-AGI-1** at 512 preds, but **only 0.8 % on ARC-AGI-2** — dramatic distribution shift.
- RL fine-tuning on BARC: 22.3 % → **27 %** on ARC-AGI-1, but all runs eventually collapse.
- Hindsight on toy drawing task: model trained on ≤ 5 primitives generalised to **100+ element drawings**.
- Custom DSL: infinite synthetic data, **zero ARC tasks solved.**

### Method
- **Hindsight Experience Replay (HER)** for program synthesis: failed programs relabeled as "correct for outputs they produced" for training.
- BARC induction model: 8 B Llama fine-tuned on BARC DSL.
- Search-and-Learn cycle: `gen n preds → execute → dedupe → hindsight relabel → fine-tune → sort → repeat`.

### Cite-ready quotes
> "Intelligence is the rate at which a learner turns its experience and priors into new skills." — Chollet 2019 (cited as motivation)

> "The BARC model is heavily overfit to ARC-AGI-1 structure" (22 % → 0.8 % on ARC-AGI-2).

> "Complex multi-rule ARC-AGI-2 tasks are hard for transduction because outputs don't have a clean inductive signal; code can express arbitrary rule combinations."

### Why it matters for our project
- **Validates iterative test-time learning** (+5 pp from search-and-learn over pure search).
- The **22 % → 0.8 % cliff** on ARC-AGI-1 → AGI-2 is exactly the BARC failure cited in `01_problem_arc.md`.
- The **RL collapse** is the failure mode we're avoiding by sticking to BPTT through bridge dynamics rather than sparse-reward fine-tuning.

---

## "Don't Throw the Baby Out with the Bathwater" — Deep Learning for ARC Reasoning
**Reference.** arXiv 2506.14276 (2025 preprint).

### One-line claim
DL succeeds on ARC when the **full paradigm** is applied: **untrained NN + test-time optimiser**. TTFT + augmentation-based voting → **58 % on private test (single P100, 2 h)** — best non-finalist 2024 Kaggle score.

### Headline numbers
| Configuration | Tasks solved (of 100) |
|---|---|
| Zero-shot LongT5 | 5 |
| AIRV (symmetry voting) alone | 13 (**+ 2.6 ×**) |
| AIRV + TTFT | 39 (**+ 7.8 ×**) |
| Full pipeline (priv test) | **58 %** |

### Model-size vs ARC pre-training ablation
| Model | Zero-shot | AIRV | TTFT + AIRV |
|---|---|---|---|
| Fully-trained Base | 5 | 13 | **39** |
| Partially-trained Small (10 % data) | 0 | 5 | 12 |
| Partially-trained Large (10 % data) | 10 | 18 | 26 |

**Key finding:** TTFT gains scale with **ARC pre-training data**, not model size.

### Method
- **LongT5** (encoder-decoder + bidirectional attention in encoder) — direct output-grid generation, not code.
- TTFT: per-puzzle augmentation (colour perm · D₄ · example shuffle) → fine-tune full params.
- **AIRV** = Augment, Inference, Reverse-augmentation, Vote.
- Beam search (greedy too brittle).
- Training mix: NLP + code + custom synthetic ARC-style (cellular automata, multimodal grid translation, extended PCFG).

### Cite-ready quotes
> "What's needed is not just a pre-trained NN, but the **full deep learning paradigm: an untrained NN + an optimizer, active during inference**."

> "Extensive ARC pre-training allows core priors to **sediment into early layers**. This frees up representational capacity in later layers for TTFT to install task-specific reasoning."

> "The fully-trained base (5 → 39) far outperforms the partially-trained large (10 → 26) … TTFT is doing something **qualitatively different** from just 'more gradient steps'."

> "Correct answers are unique, while wrong answers are diverse. Given a reasonably competent model, many augmentations will independently reach the correct answer."

### Why it matters for our project
- **Sedimentation hypothesis** is the mechanistic argument for why our pre-training matters — it should sediment ARC priors into early layers, leaving capacity for V3 TTFT.
- **Encoder-decoder with bidirectional attention** outperforms causal models — supports our V0 architecture choice.
- **AIRV** is essentially free at inference (we already have D₄ + colour perm augmentations baked into V0 §6.2). Once V0 is working, ensembling with AIRV is the next obvious step.

---

## Action-to-Action Flow Matching (A2A)
**Reference.** arXiv 2602.07322 (2026).

### One-line claim
Robotic policies should generate actions from **historical action distributions** instead of Gaussian noise → **0.56 ms single-step latency**, 90 % avg success on 5 manipulation tasks, and stronger generalisation through physical-continuity priors.

### Headline numbers
| Metric | A2A | VITA | FM-UNet |
|---|---|---|---|
| Avg success (5 tasks) | **90 %** | 87.6 % | 45.6 % |
| Latency / step | **< 1 ms** | — | 10–20 ms |
| Single-step latency | **0.56 ms** | — | — |
| Convergence epochs | **40** to 100 % | 100 + | 100 + |
| Visual perturbation L3 (Close Box) | **38 %** | 2 % | 4 % |

Real-world Franka with 30 trajectories: **100 %** in-distribution; A2A 80 % on unseen glowing cube vs DDPM/FM-UNet 0 %.

### Method
- Flow matching foundation: $x_\tau = (1-\tau) x_0 + \tau x_1$, learn velocity field $v_\tau$.
- **A2A novelty:** historical actions → latent $z_0$ via CNN autoencoder; visual obs → conditioning $c$ via ResNet-18.
- 3-part loss: FM (λ₁=1) + AE recon (λ₂=0.5) + inference consistency (λ₃=1).
- Adaptive noise injection (0.1 STD) into historical actions during training for robustness.
- Per-task horizons: $n = m = 8$.

### Cite-ready quotes
> "**Do robotic policies truly need to be generated by sampling from random noise?**"

> "Robot control operates under a fundamentally different regime. Modern robots are equipped with rich proprioceptive and state sensors. … This structured feedback constitutes a strong and reliable prior."

> "Due to the physical consistency of sequential robot motions, adjacent action chunks exhibit inherent similarity … reducing distributional distance drastically simplifies the transport mapping."

> "Grounding generation in historical actions substantially improves robustness to visual perturbations by enforcing physical consistency over time."

### Why it matters for our project
- **Direct theoretical precedent for I²SB-style data coupling** in a domain other than image-to-image.
- The "**sequential continuity as inductive bias**" argument is exactly our justification for data-coupled flow matching: source = test input grid, target = test output grid, and the mapping has structural regularity.
- Single-step generation result (90 % at 1 step, saturates at 4) is the strongest argument we have that **iteration count > 1 isn't free**, even when training supports it.

---

## Slide-deck recommendations
- **One paper per slide** if the talk has time (5 slides, ~1 min each).
- Or **one consolidated competitive-landscape slide** with a 5-row table:

| System | Score | Method | Key idea |
|---|---|---|---|
| ARChitects 2025 | 21.67 % AGI-2 | LLaDA-8B + soft-mask recursion | "Mask = improve" semantic exploit |
| NVARC | 29.72 % AGI-2 | Qwen3-4B + 1.78 M synthetic | Synthetic data as the lever |
| Search-Learn | — | BARC + hindsight relabeling | Search-and-learn beats pure search |
| LongT5 + TTFT | 58 % priv | TTFT + AIRV | Full DL paradigm = NN + test-time optimiser |
| A2A FM | 0.56 ms | Data-coupled flow | Skip noise · transport from prior data |
| **CDFM (us, 5 K)** | **0/40 pass@1, 83 % cell** | I²SB on discrete grids | **Open: where do we land** |
