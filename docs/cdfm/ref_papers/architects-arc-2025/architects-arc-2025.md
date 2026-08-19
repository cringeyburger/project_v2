---
title: 'The ARChitects - Technical Report: ARC Prize 2025 Solution'
slug: architects-arc-2025
type: article
year: 2025
venue: ARC Prize 2025 (Kaggle)
tags:
- ARC
- abstract-reasoning
- masked-diffusion
- autoregressive
- test-time-training
- recursive-sampling
- LLaDA
depth: 1.5
source_file: raw/The ARChitects - Technical Report.pdf
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
# The ARChitects - Technical Report: ARC Prize 2025 Solution

**Authors:** Daniel Franzen (JGU Mainz), Jan Disselhoff (JGU Mainz), David Hartmann (Lambda, Inc.)
**Context:** Kaggle ARC Prize 2025 competition write-up. Final score: **21.67%** on the public leaderboard.

---

## 1. Summary

The ARChitects placed competitively at ARC Prize 2025 using a deliberate exploration-exploitation strategy: spending the first half of the competition squeezing every bit of performance out of their 2024 autoregressive (AR) solution, while simultaneously pivoting toward an entirely new architecture — a masked diffusion language model (LLaDA-8B). Their 2024 approach (Mistral-NeMo-Minitron-8B + DFS sampling + Product-of-Experts) plateaued at around 16.94% on ARC2, which they recognized early was insufficient for the new benchmark's harder puzzles.

The real innovation of their 2025 submission is recursive latent sampling: the discovery that a masked diffusion model can be turned into a continuous iterative solver by feeding its output embeddings back into itself, blended with a soft-mask token at every position. This effectively whispers to the model "everything you predicted needs improvement — refine it." Combined with 2D positional encoding, per-task test-time fine-tuning, and a separate shape-prediction model, they achieved ~30.5% on the eval set (known output shape), which collapsed to ~21.67% on the public leaderboard after accounting for shape prediction errors and some overfitting.

The write-up is notably honest: they tried a lot of things that didn't work (synthetic data, H-Net architectures, reasoning tokens), they ran out of time to bake the recursion trick into training, and they regret not scaling compute earlier. It reads less like a polished paper and more like a real competition debrief — which makes it more useful.

---

## 2. Key Arguments

### 2.1. The 2024 Autoregressive Baseline

Their 2024 submission (which scored 56.5% but came in too late to count) had three components:

1. **ARC-specific data augmentations** — applied during both offline training and test-time fine-tuning. Rotations, reflections, color permutations — the standard ARC augmentation recipe.

2. **Depth-First Search (DFS) sampling** — generate solution candidates by doing a tree search over token sequences, caching intermediate results. Efficient because you reuse KV cache across branches. This is not standard beam search; it's more like a probability-thresholded tree traversal where any branch below a cutoff probability gets pruned.

3. **Product-of-Experts (PoE) selection** — given multiple candidate solutions, score each by running it through the model under all augmentations and aggregating the negative log-likelihoods. The product of expert probabilities makes the scoring robust to individual augmentation noise.

![[The ARChitects - Technical Report_p4_1.jpeg|600]]
*Figure 1: Schematic of the 2024 DFS + PoE approach. DFS generates candidates, PoE selects the most likely.*

> **Note:** The PoE scoring mechanism is underappreciated. Essentially they're building an ensemble of "views" of the same candidate solution, where each view is a different augmentation of the task. The product aggregation is equivalent to assuming independence across views — which is obviously wrong but works empirically. This is the same trick that drives test-time augmentation in vision classifiers, but applied here as a selection filter rather than a prediction aggregator.

### 2.2. ARC 2025: Squeezing the AR Model

Three improvements carried their AR model from ~2024 performance to 16.94% on ARC2:

**Better model, more data.** They used a stronger base (Mistral-NeMo-Minitron-8B) trained on more data including ARC-Heavy (released at the tail end of 2024). They had a head start because they didn't publish their 56.5% model.

**Per-task test-time fine-tuning.** Instead of fine-tuning on a batch of tasks simultaneously, they switched to running a separate fine-tuning job per task at inference time. This is an important change: it means the model is overfitting to each individual puzzle's examples, which helps on tasks with distinctive transformations but may hurt on tasks where more general patterns apply.

**Speculative decoding + prefix caching for DFS.** Two engineering wins:
- Speculative decoding with 16–32 token lookahead → **4.7× speedup** → DFS threshold dropped from 17% to 7% (more candidates explored)
- Prefix caching for the scoring step (KV cache shared across augmentations) → **5.8× speedup** → augmentations for scoring scaled from 8 → 32 (more stable PoE)

> **Note:** The 4.7× and 5.8× speedups are from engineering, not modeling. This matters because they could spend the same compute budget exploring more of the search space. The threshold dropping from 17% to 7% is significant — you're now generating candidates the model considers somewhat unlikely, which is where diverse solutions live. This is essentially compute-for-diversity trading.

They hit a ceiling at ~16.94% and recognized the AR approach couldn't handle certain puzzle types — particularly those requiring global structure understanding (full-grid symmetries, structural transformations). That's when they pivoted.

### 2.3. The Final Submission: Recursive Masked Diffusion

The pivot to LLaDA-8B (a masked diffusion LLM) was motivated by a structural argument: AR models generate left-to-right, which is fundamentally mismatched with ARC grids where global spatial structure matters as much as local sequences. Masked diffusion models can see the entire grid at once and fill in masked positions conditioning on all visible context.

**Architecture modifications:**
- Replaced standard 1D RoPE with a **2D variant** inspired by "Golden Gate RoPE" — not just horizontal/vertical directions but a range of diagonal directions, reflecting how ARC tasks often involve diagonal patterns.
- All grids expanded to 32×32 with delimiter rows/columns (marking grid boundaries), then padding removed after positional ID assignment (so the model has 2D spatial awareness but doesn't pay attention computation on padding tokens).

**Training:**
- Rank-512 LoRA fine-tuning on ReARC, ARC-GEN-100K, ARC1, ARC2, ARC-Heavy, ConceptARC
- 175,000 steps with batch size 8 on 8×H100 (39 hours)
- Masking: random masking probability per output grid, with at least one output grid always fully visible (so the model can learn the transformation from examples)
- Later discovery: masking multiple output grids simultaneously speeds training without hurting performance

**Test-time:** Rank-32 LoRA per-task fine-tuning for 128 steps on Kaggle L4 GPUs.

### 2.4. The Key Insight: Tokens Are Continuous — Token Algebra Unlocks Recursion

This is the most interesting part of the paper. Three observations combined to give them recursive sampling:

**Observation 1: Model output can be re-fed as input.** Standard masked diffusion already does a loop of: start all-masked → model predicts → re-mask some → model refines. The team noticed this output-back-to-input connection.

**Observation 2: Tokens are just vectors.** Inside an LLM, after the embedding layer, everything is floating-point vectors. This means you can linearly combine token embeddings:

$$\mathbf{e}_\text{soft} = \alpha \cdot \mathbf{e}_\text{color\_0} + (1-\alpha) \cdot \mathbf{e}_\text{color\_1}$$

**In simple words:** Imagine each color in the ARC grid is a point in space. Instead of committing to one color, you can stand between two colors. The model then processes this mixture and decides which direction to push it.

**Observation 3 (the breakthrough): Soft-masking.** Adding the `<mask>` embedding to every output position — even ones that already have a predicted color — seems to signal to the model "please improve your answer here":

$$\mathbf{e}_\text{soft-masked} = \mathbf{e}_\text{color} + \mathbf{e}_\text{mask}$$

**In simple words:** The mask token is the model's "I need help here" signal. By injecting that signal everywhere, you're telling the model that everything it predicted is provisional and should be reconsidered. It turns a one-shot prediction into an iterative refinement process.

> **Note:** This is genuinely clever but also a bit hacky — and they know it. The model was trained with hard discrete masks; it never saw its own continuous output fed back as soft input during training. So they're exploiting a learned semantic (mask = improve this) in an off-distribution way. The fact that it works at all is surprising. The deeper question is *why* the model doesn't break when given these continuous mixtures — my guess is that the residual stream in transformers is so high-dimensional that small perturbations from the masking remain in a regime the model can handle.

The full soft-masking loop:
```python
logits = np.zeros(shape)
logits[:, mask_position] = 1  # start fully masked
for step in range(iterations):
    logits = model(logits)
    logits = normalize(logits)      # keep numerically stable
    logits[:, mask_position] = 1    # soft-mask every position again
```

**Candidate selection:** The loop produces multiple candidate solutions as the model oscillates between states. They use **most-visited count** — whichever candidate appeared most often during the refinement loop is selected as guess 1, the second-most as guess 2. They also explored stateless scoring (comparing candidates to model's predicted distribution) which worked similarly.

> **Note:** The most-visited strategy is essentially Monte Carlo counting for mode-finding. It's the right move when you don't trust individual confidence scores. I'd be curious whether the oscillation pattern (how often the model flip-flops before settling) correlates with task difficulty — that could be a useful meta-signal.

### 2.5. Shape Prediction: A Separate Model

A subtle but critical challenge: ARC tasks have variable output grid sizes. The demasking model assumes you already know the output shape. To solve this, they train a **second fine-tuned LLaDA model** specifically for shape prediction:

- Input: same multi-example format, but the final output grid has all pixel-color tokens replaced with mask tokens — leaving only delimiter tokens (which define grid boundaries)
- Target: predict where the delimiters fall, i.e., the grid dimensions

This achieves **~85% ± 2% accuracy** on eval. Combined with the demasking model's ~30.5%, the expected end-to-end score is ~26%, but actual leaderboard was 21.67% — suggesting some overfitting and compounding errors.

> **Note:** Separating shape and content prediction is a pragmatic engineering choice driven by Kaggle's compute constraints. But it introduces a multiplicative error: if shape is wrong, content prediction is hopeless. A joint model would be strictly better architecturally. They acknowledge this. The 4.3% gap between expected (~26%) and actual (21.67%) is partly from this multiplicative failure mode and partly from eval overfitting.

### 2.6. Things That Didn't Work

**Section gist:** The ARChitects' core contribution is a method for making a masked diffusion model iteratively refine its own answers by feeding its soft output embeddings back into itself with a small masking perturbation. This exploits the fact that LLMs don't actually operate on discrete symbols internally — they operate on continuous vectors that can be mixed. Their final 21.67% score shows this works, though they ran out of time to fully validate and stabilize the approach.

---

**Synthetic data.** They fine-tuned Qwen2.5-Coder-32B-Instruct with GRPO to generate Atari-like game screens as ARC tasks. The generators looked visually plausible but only ~1 in 50–100 generations was novel and interesting enough. A 150-task curated synthetic dataset didn't move the needle.

![[The ARChitects - Technical Report_p18_1.jpeg|600]]
*Figure 2: Samples from their Atari-like game screen generator. Visually interesting, but most outputs were not ARC-relevant.*

![[The ARChitects - Technical Report_p19_1.jpeg|600]]
*Figure 3: More synthetic data examples — the aesthetic quality is high but the task structure often isn't meaningful.*

![[The ARChitects - Technical Report_p20_1.jpeg|600]]
*Figure 4: Additional synthetic generation samples.*

> **Note:** The synthetic data failure is important for the field to hear. The ARC community has been hoping that synthetic data can break the sample efficiency wall. The compressibility-based filtering idea (less compressible → more independent noise → task is ambiguous) is interesting but they abandoned it. I suspect the core issue is that generating *novel abstract rules* is genuinely hard — it's not enough to make the pixels look like a pattern; the transformation must be consistently inferrable from examples.

**Architectures that didn't help:** H-Net-style architectures, hierarchical networks, intermediate reasoning tokens, tiny language models, Canon layers, alternative positional encodings.

## 3. Key Claims

- DFS sampling with speculative decoding and prefix caching yields ~4.7× and ~5.8× speedups respectively, enabling much larger search trees at fixed compute
- Per-task test-time fine-tuning (separate fine-tuning per ARC task) outperforms multi-task simultaneous fine-tuning
- Adding a `<mask>` token embedding to every predicted position signals the masked diffusion model to refine its predictions, enabling iterative self-improvement
- Token embeddings can be linearly mixed (soft tokens) and fed back to a model trained only on discrete tokens — the model remains functional in this off-distribution setting
- Masked diffusion models can iteratively refine predictions through recursive soft-masked sampling without any architectural changes, only at inference time
- Shape prediction is reliably achievable (~85%) as a separate subtask from content prediction via a second fine-tuned LLaDA model
- A small curated synthetic dataset of 150 ARC-style tasks (from Atari-like game generators) does not yield measurable performance gains
- Lower training loss unlocks qualitatively new inference behaviors, not just quantitative improvements (from closing remarks)

---

## 4. Evidence and Support

- Ablations on DFS threshold (17% → 7%) and augmentation count (8 → 32) tied to specific speedup numbers from engineering
- Public leaderboard score of 21.67% vs. expected ~26% provides an honest gap analysis
- Shape prediction accuracy of 85% ± 2% on held-out eval set
- Demasking accuracy ~30.5% ± 1% on eval assuming known shape
- Qualitative evidence that soft-masking works (competition results), but no controlled ablation separating soft-masking from other components
- Synthetic data: 150-task dataset showed insufficient gains (no numbers given)

> **Note:** The honest weakness is that there's no clean ablation table. This is a competition write-up, not a controlled experiment. The key claims about soft-masking, most-visited selection, etc. are supported by the competition outcome but not by isolated experiments. The 21.67% could be achieved through any combination of their components. I'd trust the high-level claims but not any specific quantitative attribution.

---

## 5. Limitations and Open Questions

- **Recursive training not closed:** The soft-masking inference trick was never incorporated into training. The model sees discrete inputs in training but continuous mixtures at inference — this is an off-distribution mismatch that limits how deep the recursion can go before instability
- **Multiplicative shape-content error:** Two-model pipeline compounds errors. A joint model would be better but was compute-constrained
- **No ablation table:** Hard to know which of the many components (2D RoPE, LoRA rank, masking strategy, soft-masking, most-visited selection) contributed most
- **Normalization sensitivity:** Getting the logit normalization right during recursive sampling is non-trivial and breaks for long recursion depths
- **Synthetic data scaling question unresolved:** The approach of generating ARC tasks from game generators is not dead — it just needed scale they couldn't afford. The compressibility filter idea in particular seems underexplored
- **Open question:** Does the most-visited count correlate with task difficulty, and could it be used as an adaptive compute allocator?
- **Open question:** Can the soft-masking recursion be baked into training via RLVR or chain-of-thought-style rollouts, making it distribution-matched at inference?

---

## 6. My Thoughts

This is one of the most interesting ARC write-ups I've read, precisely because it's honest about the gap between "we found this cool thing on day 5" and "we had time to properly validate it." The soft-masking insight is the kind of observation that feels obvious in retrospect but took a specific combination of circumstances to discover: noticing that masked diffusion already does output-to-input looping, realizing tokens are continuous, and then experimentally finding that adding `<mask>` everywhere acts as a "please improve" signal.

The comparison to energy-based iteration is worth flagging explicitly: what they're doing resembles running gradient descent in the model's embedding space — each refinement step pushes the representation toward lower energy (better fit to the transformation examples). They don't frame it this way, but the connection to energy-based models and diffusion-as-score-matching is real.

The thing I want to follow up on most: they mention "tiny recursive models" they were watching on X/arXiv that also use recursion between input and output but with radically different embedding designs. This seems to be referring to something like HYENA or small-model recursion papers (unclear which). The claim that "embedding design matters a lot" is interesting and worth tracking.

The 2024 → 2025 progression is instructive for my own research: they hit a ceiling with the AR approach not because of data or scale but because the *inductive bias of left-to-right generation is wrong for global spatial reasoning*. Masked diffusion fixes this at the architecture level by conditioning on all positions. This is a concrete mechanistic explanation for why diffusion might outperform AR on ARC specifically.

Finally: the closing observation that "lower training loss unlocks qualitatively new inference behaviors" is important. They found the soft-masking trick *only* because they had a better-trained model that responded coherently to off-distribution inputs. A weakly trained model would have just collapsed. This suggests there's a model capability threshold below which recursive inference tricks won't work, which has implications for when to attempt these methods.

---

