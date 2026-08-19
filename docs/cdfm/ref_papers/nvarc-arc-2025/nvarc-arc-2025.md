---
title: NVARC Solution to ARC-AGI-2 2025
slug: nvarc-arc-2025
type: paper
year: 2025
venue: ARC Prize 2025 (Kaggle)
tags:
- ARC
- abstract-reasoning
- synthetic-data
- test-time-training
- masked-diffusion
- autoregressive
- LLM
- NeMo
depth: 1.5
source_file: raw/NVARC-arc_2025.pdf
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
# NVARC Solution to ARC-AGI-2 2025

**Authors:** Ivan Sorokin (NVIDIA, Finland), Jean-François Puget (NVIDIA, France)
**Result:** **27.64%** on public leaderboard during competition (ranked 1st); **29.72%** after deadline. State-of-the-art for ARC-AGI-2.

---

## Abstract

The NVARC team (NVIDIA) won the ARC Prize 2025 Kaggle competition with a solution built on three components: a novel multi-stage synthetic data generation pipeline producing 103k ARC-style tasks, an improved version of The ARChitects' autoregressive approach fine-tuned on this data, and an ensemble with the Tiny Recursive Model (TRM). The core insight is that synthetic data — generated through LLM-based puzzle description mixing and program synthesis with consistency filtering — scales the AR approach far beyond what real ARC training data allows, directly addressing the overfitting problem that plagues ARC-AGI solutions.

---

## 1. Introduction

### 1.1. The ARC-AGI Challenge and What Makes It Hard

**Section gist:** The ARC challenge forces solutions to learn each test puzzle from scratch at inference time (test-time fine-tuning), using only a handful of examples. NVARC's key insight: if you pre-train on 100k+ high-quality synthetic ARC tasks first, test-time fine-tuning becomes much more effective because the model already understands the abstract operations ARC tasks use.

---

ARC-AGI tasks present a few input-output grid examples and ask the model to predict the output for a new input. The grids are up to 30×30 with 10 colors. What makes ARC-AGI brutally hard for standard ML:

1. **No static generalization:** The hidden test tasks are fundamentally different from the public training tasks. Models pretrained on public tasks overfit immediately and don't transfer. The only way to perform well is **test-time fine-tuning (TTFT)** — training on each test task's examples at inference time.

2. **Compute constraints:** The Kaggle environment limits submissions to 12 hours with 4 L4 GPUs for 240 tasks. This rules out large models and expensive inference. The team had to work with models up to 4B parameters.

> **Note:** The compute constraint is interesting to think about as a research benchmark design choice. François Chollet has always insisted ARC should be solvable with limited compute to prevent "just throw more FLOPS at it" approaches. The 12h/4×L4 constraint is roughly ~24 TFLOP-hours of compute. The NVARC team still managed 27.64% with this budget by being clever about data rather than model scale.

The NVARC solution's main bet: **synthetic data is the real lever**. Don't try to win by being smarter at inference — win by pre-training a model that has seen enough ARC-like patterns that TTFT quickly converges on the right transformation.

## 2. Synthetic Puzzles

This is the main contribution of the paper. The synthetic data generation (SDG) pipeline has four stages, building from human puzzle descriptions to validated Python programs that generate input-output grid pairs.

### 2.1. Puzzle Summaries (Seed Stage)

**Data sources for seed descriptions:**
- **H-ARC** ([LeGris et al., 2025]): Human ARC attempts dataset from 1700+ people, crucially including natural-language descriptions of how humans solve each puzzle. Surprisingly underused in the ARC community.
- **BARC** ([Li et al., 2024]): 160 manually written puzzle descriptions.
- Combined: descriptions for 716 training puzzles from ARC-AGI-2.

They also manually labeled 29 ARC-AGI-2 *evaluation* puzzles (taking 20-30 minutes each — tedious, slow), then used Claude Sonnet 4.5 to generate descriptions for the remaining 91 evaluation puzzles and 1000 training puzzles using the 29 human-labeled ones as few-shot examples.

**Puzzle summary format** — each summary has 5 sections:
- `input_generation` — step-by-step instructions for creating the input grid
- `solution_steps` — step-by-step transformation instructions
- `rules_summary` — concise transformation rule description
- `key_insight` — the core concept or insight of the puzzle
- `puzzle_concepts` — short list of puzzle-specific concepts

Total summaries: **3268** (= 716×3 + 29 + 91 + 1000). Generated primarily with `gpt-oss-120b` (NVIDIA's internal model run on NeMo-Skills at 15k tokens/s on 8×H100) and `claude-opus-4` / `claude-sonnet-4-5`.

> **Note:** The deliberate inclusion of ARC-AGI-2 *evaluation* puzzles in the seed data is worth flagging. They "leaked" descriptions of these puzzles into their SDG pipeline. They acknowledge this and report that local validation loss on augmented eval puzzles correlated well with the public leaderboard anyway — so the leak didn't create a misleading signal. Still, this means their synthetic data is not fully independent of the test distribution, which is philosophically interesting. It's less "teaching the model the rules of ARC" and more "teaching the model patterns from the specific puzzles it will be tested on."

### 2.2. Mixing Summaries (Complexity Injection)

Inspired by **INSTRUCT-SKILLMIX** ([Park, 2025]), they prompt an LLM to join two puzzle summaries and produce a new, more complex puzzle that combines elements from both. This is the skill-mixing technique from educational NLP applied to ARC task construction.

**Result: 266,593 new puzzle summaries** generated using `gpt-oss-120b`.

> **Note:** This is an elegant way to get combinatorial coverage of ARC concepts. If you have puzzles A (involving reflection) and B (involving color substitution), the mix might give you a puzzle requiring both simultaneously. The key assumption is that the LLM can coherently combine two abstract rules into a valid single transformation — which is far from guaranteed but apparently works well enough in practice.

### 2.3. Input Grid Programs (Python Code Generation)

Rather than generating full puzzles (input + output together), they split into two stages. First: generate only the Python code that creates valid input grids.

**Filtering criterion:** Accept only programs that can generate **at least 30 unique input grids** and where **all grids pass all unit tests** (unit tests are also generated by the LLM alongside the program).

**Acceptance rates:**
- Mixtures of training puzzles: ~70%
- Mixtures of evaluation puzzles: ~50%

The harder puzzles (eval mixtures) are harder to write reliable code for — makes sense.

**Result: 126,901 accepted input grid programs.**

### 2.4. Output Grid Programs (Consistency Filtering)

**Section gist:** They built a factory for ARC puzzles: start from human-written descriptions, mix them to create new harder combinations, then have an LLM write Python programs to generate the grids. Programs are accepted only if they produce consistent outputs across many trials — guaranteeing the puzzle has a deterministic, learnable rule.

---

For each input grid program, they generate **20 candidate output grid programs** per program, then filter to keep only programs whose outputs are consistent with each other — i.e., all surviving programs transform the same 30 input grids identically.

This is a clever self-consistency filter: if 15 out of 20 independently generated programs agree on all outputs, the probability they're all wrong in the same way is very low.

**Result: 103,253 synthetic puzzles**, each with:
- 1 input grid program
- Multiple (consistent) output grid programs
- ~30 input-output grid pairs per puzzle

> **Note:** The consistency filtering approach is really smart. You're essentially using majority vote at the program level, not the output level. Two programs that produce identical outputs on 30 different inputs almost certainly implement the same transformation rule. This is much stronger evidence of correctness than just checking one or two outputs. The acceptance rate (103k/127k ≈ 81%) is surprisingly high — suggests the LLM is genuinely good at writing ARC transformation programs when it has good descriptions.

## 3. The ARChitects Approach (Improved)

### 3.1. Pretraining Dataset

Training data breakdown (total: **3.2M augmented samples**):

| Source | Unique Puzzles | Augmented Samples | Share |
|--------|----------------|-------------------|-------|
| MINI-ARC | 147 | 37,632 | 1.2% |
| ConceptARC | 160 | 40,960 | 1.3% |
| RE-ARC | 400 | 102,392 | 3.2% |
| ARC-AGI-2 | 609 | 155,904 | 4.8% |
| **NVARC training** | 47,337 | 1,132,633 | 34.8% |
| **NVARC full** | 55,886 | 1,785,960 | 54.9% |
| **Total** | 104,539 | **3,255,481** | 100% |

Real ARC data (RE-ARC + ARC-AGI-2 + ConceptARC) is only ~9% of training. Synthetic data is **~90%** of training. This is the bet: synthetic quality > real quantity.

**Input format:** They use a simplified Qwen3 dialog template:
```
<|im_start|>user\n123\n456<|im_end|>
<|im_start|>assistant\n78\n90<|im_end|>
```
Only 16 tokens needed for the template scaffolding (10 digits, 1 newline, user/assistant keywords, 2 special tokens, 1 padding). Simpler than the ARChitects' custom format.

**Training setup:** Full fine-tuning of 4B model using NeMo RL framework with Megatron backend. 4 nodes of 8×H100, 27 hours. Uses tensor model parallelism + context parallelism + sequence packing up to 256k tokens.

### 3.2. Test-Time Fine-Tuning (TTFT)

LoRA TTFT per puzzle independently: **r=256, alpha=32**, bfloat16, Flash Attention 2 with Unsloth framework. No gradient checkpointing, no 4-bit quantization (to maximize training speed).

> **Note:** r=256 is a large LoRA rank — close to full fine-tuning in expressiveness. This is an unusual choice; most efficient TTFT would use much smaller ranks. The rationale is presumably that test-time speed is not the bottleneck (they're within their compute budget), and higher expressiveness helps the model specialize to each task.

### 3.3. Batch DFS and Nondeterminism

They implemented a **batch version of DFS** that scales near-linearly with batch size. However, this introduces nondeterminism because floating-point operations in different batch configurations produce slightly different results, which cascades when making branching decisions based on logit thresholds.

They used a solution from Thinking Machines Lab to make inference **batch-invariant** (matching outputs regardless of batch configuration). The batch-invariant version was 17% slower on Kaggle, so they didn't use it in the final submission — accepting the nondeterminism as a necessary trade-off.

> **Note:** The nondeterminism issue is fascinating and underappreciated. In a DFS algorithm where branching decisions depend on floating-point logit values, tiny differences in computation order (due to batch size) can lead to completely different search paths and thus completely different candidate sets. This means two "identical" runs of the same model can produce different outputs. For a competition setting this is concerning — it means you can't reliably reproduce your own results. But also: it's a form of implicit stochastic search, which might actually help diversity.

### 3.4. Augmentation Re-Scoring (Improved PoE)

The original ARChitects approach re-scores DFS candidates using Product-of-Experts over augmentations. The NVARC improvement:

1. **Fixed augmentations:** Use the **same 8 augmentations** for every candidate solution. This makes scores across different candidates directly comparable (different augmentations could otherwise create unfair scoring variance).

2. **New aggregate score formula:**

$$score_{agg}(s) = \sum_{c \in C_p} [c = s] + \frac{1}{m} \sum_{j=1}^{m} \log \hat{P}_j(s)$$

**In simple words:** The score for a candidate solution has two parts. First: how many times did the DFS search independently arrive at this same answer? (Frequency = confidence.) Second: what is the geometric mean of the model's log-probability for this answer under each of the 8 augmentations? The final score combines raw vote count with model confidence under diverse views. A solution that's both frequently found AND consistently high-probability is the winner.

> **Note:** This is a nice combination of two orthogonal signals: search coverage (how often the DFS rediscovers this answer) and model confidence (how likely the model thinks this answer is). Using both is strictly better than either alone. The frequency signal is particularly valuable because it captures implicit model knowledge that the pure log-probability may not — the DFS was exploring the model's distribution, so frequently visited states are modes of that distribution.

![[NVARC-arc_2025_p7_1.jpeg|600]]
*Figure 1: Loss during pretraining with different proportions of synthetic data. More NVARC synthetic data consistently improves loss on augmented evaluation puzzles, showing good correlation with the public leaderboard.*

### 3.5. Results

**Section gist:** NVARC improved The ARChitects' approach by training on 3.2M samples dominated by their 100k synthetic puzzles, using simplified Qwen3 formatting, and improving candidate selection with a combined frequency+confidence score. The result: 27.64% during competition, 29.72% with the 4B thinking model afterward.

---

During competition: **27.64%** (public LB, Qwen3-VL-2B-Instruct, 6h10min) → ranked 1st.
After deadline: **29.72%** (Qwen3-4B-Thinking-2507, 12h full budget).

| Model | Eval Score (120 puzzles) | Runtime | Public LB |
|-------|--------------------------|---------|-----------|
| Qwen3-VL-2B-Instruct | 25% | 6h10min | 22.22% |
| Qwen3-4B-Thinking-2507 | 30% | 12h | **29.72%** |

> **Note:** The jump from 2B to 4B (22.22% → 29.72%) is significant — about 7.5 percentage points. But this is also a transition from a VL model to a thinking/reasoning model (Qwen3-4B-Thinking), so it's not a clean model size comparison. The thinking variant likely helps by allowing more explicit reasoning steps during TTFT or inference. Would be interesting to know whether it's primarily size or reasoning mode that drives the gain.

## 4. Tiny Recursive Model (TRM)

### 4.1. What TRM Is and the Embedding Table Problem

The Tiny Recursive Model (TRM, Jolicoeur-Martineau 2025) is a 7M-parameter model. But it comes with a catch: it includes a **puzzle embedding table** with 512 parameters *per puzzle*. At 100k puzzles × 1000 augmentations, that's effectively **51 billion additional parameters** — completely infeasible for Kaggle.

Constraints forced to:
- 3k synthetic + 1,200 real puzzles (from 100k)
- 256 augmentations per puzzle (from 1,000)
- 10k epochs (from 100k)
- Train in 24h on 8×H100

**Result at submission:** 7.5% public LB (vs. 2.08% without synthetic data pretraining).
**After deadline (4k epochs):** 10.0% in <4h.

> **Note:** The embedding table scaling issue is a fundamental architectural limitation of TRM. It's designed as a task-specific model where each puzzle gets its own learnable representation — which is why it can generalize so well with tiny weights but scales so poorly with puzzle count. This is an interesting trade-off: parameter efficiency within a task vs. parameter efficiency across tasks. For Kaggle's constraint, TRM is almost a bad fit by design.

### 4.2. TTFT for TRM

Same procedure as pretraining but starting from the pretrained weights, using only the test puzzle examples. The embedding table is reset (different test puzzles than training puzzles), initialized with the **average of pretrained embeddings** — a sensible warm start.

Tuned parameters for Kaggle (≤2h runtime): 4 H-cycles (vs default 3), 10 halt max steps (vs 16), 2000 epochs, 200 warmup steps.

### 4.3. Ensembling TRM with ARChitects

**Section gist:** TRM is architecturally incompatible with Kaggle-scale deployment due to its puzzle embedding table growing with the number of training puzzles. With reduced scale it achieves 7.5-10%, but ensembling with the stronger Qwen3 approach shows minimal gains because the scoring is dominated by Qwen3's preferences.

---

TRM generates 10 candidate solutions per puzzle. These are added to the DFS candidates from the ARChitects approach and scored by the Qwen3 model using the same PoE scoring.

**Results: mixed.** Most TRM-solved puzzles were already solved by Qwen3. TRM contributed an average of ~1 additional puzzle (from 2-3 unique TRM solutions, Qwen3 scoring picks only 1 on average).

**Final ensemble scores:**
- Qwen3-2B alone: 21.53%
- Qwen3-2B + TRM: 20.28% (slightly worse — submitted anyway as "more robust")
- Qwen3-4B: 27.22%
- Qwen3-4B + TRM: 27.22% (unchanged)

> **Note:** The TRM ensemble actually hurt slightly with the 2B model and made no difference with the 4B model. This is a common ensembling failure mode: when one model is much stronger than the other, the weaker model's contributions mostly add noise rather than signal. The scoring mechanism (Qwen3 PoE) was optimized for Qwen3's output distribution, so TRM candidates are systematically underscored. A proper ensemble would need a different scoring strategy — perhaps model-agnostic consistency checking.

## 5. Conclusion

NVARC won ARC Prize 2025 primarily through **synthetic data scale**: 103k programmatically generated ARC tasks from a careful 4-stage pipeline that uses LLM summary mixing, Python program generation, and consistency filtering. Applied to the ARChitects AR framework with Qwen3 models, this achieved 27.64% during the competition and 29.72% afterward with the 4B thinking model.

The key lesson: for ARC-AGI, the limiting resource is **not model architecture or test-time compute — it's the diversity and quality of pre-training data**. Getting more real ARC tasks is nearly impossible, but generating high-quality synthetic tasks through structured program synthesis is tractable.

---

## 6. My Thoughts

The NVARC paper is the clearest articulation I've seen of why synthetic data is the right lever for ARC. The move from "try to solve ARC directly" to "generate a factory of ARC-like tasks" is the right level of abstraction shift. What I find most interesting:

**The puzzle summary format is underrated.** Breaking each puzzle into five semantic fields (input_generation, solution_steps, rules_summary, key_insight, puzzle_concepts) is not just a formatting choice — it forces the LLM to explicitly represent the abstract rule structure. This is essentially asking the LLM to do the conceptual work that the generating model needs to then learn. The structured decomposition might be what makes the mixing step (Section 2.2) coherent.

**The consistency filter for output programs is probably the most important part.** Without it, you'd have noisy puzzles where the "correct" transformation isn't deterministically inferrable. With it, you're guaranteed each synthetic puzzle has a ground truth. This is the data quality gate.

**The H-ARC insight is worth following up.** Natural-language human descriptions of how to solve ARC puzzles are gold for seeding SDG pipelines. The H-ARC dataset apparently had 1700 contributors — that's a large corpus of human-legible transformation descriptions. Anybody building ARC-related systems should be using this.

**TRM's embedding table design is a dead end for scalable deployment.** The "tiny" in Tiny Recursive Model is misleading — the effective parameter count scales with puzzle count, making it fundamentally incompatible with large-scale pretraining. TRM's strength is in its recursion mechanism, not its scale. Worth separating those contributions.

**The comparison with ARChitects' score is striking:** ARChitects reached 21.67% with their recursive masked diffusion approach. NVARC reached 27.64% with the ARChitects' own approach + synthetic data. This is a fairly direct comparison suggesting that **data > architecture** in the current ARC regime. Which is somewhat deflating for the masked diffusion innovation — though NVARC never tried the recursive diffusion approach, so we don't know the combined score.

Finally: the note that "surpassing submissions that cost 40 times more" suggests that some competing teams were throwing much more compute at the problem (presumably OpenAI, Anthropic, or Google internal systems). NVARC being compute-efficient is meaningful — it suggests the synthetic data pipeline is genuinely sample-efficient, not just a brute-force solution.

---

