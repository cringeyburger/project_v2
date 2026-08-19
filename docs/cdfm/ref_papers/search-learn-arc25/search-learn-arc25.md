---
title: Exploring the Combination of Search and Learn for the ARC25 Challenge
slug: search-learn-arc25
type: article
year: 2025
venue: ARC Prize 2025 (Kaggle) — Solo researcher report
tags:
- ARC
- abstract-reasoning
- program-synthesis
- hindsight-relabeling
- test-time-training
- search-and-learn
- BARC
- reinforcement-learning
depth: 1.0
source_file: raw/Solution summary - arc25.pdf
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
# Exploring the Combination of Search and Learn for the ARC25 Challenge

**Author:** Guillermo Barbadillo (Veridas / independent researcher)
**Context:** Solo ARC25 challenge participant technical report. Best leaderboard result: **11.94%** (transduction + TTT baseline, achieved early April 2025). Main research direction — deep-learning-guided program synthesis with hindsight relabeling — validated in principle but didn't beat the transduction baseline.

---

## 1. Summary

This is a thoughtful, honest solo-researcher retrospective from someone who made a strategic bet on program synthesis + search-and-learn and spent six months building toward it — ultimately unable to beat the transduction baseline he established in his first attempt. The core vision: ARC will be solved by a system that combines search (generating candidate programs) and learning (updating model beliefs from failed attempts via hindsight relabeling) in a tight loop. The vision is compelling and the experiments provide real validation: hindsight relabeling improved ARC-AGI-1 solve rate from 23.3% to 28.3%, and RL improved it from 22% to 27% — but neither approach cracked ARC-AGI-2 (the 2025 benchmark), which remained at near 0% for any program synthesis approach.

The report is structured in three layers: (1) a theoretical vision of four possible paths to solving ARC, (2) arguments for why search-and-learn is the right long-term bet, and (3) a research journey through five experiments that test the key hypotheses. The writing is unusually philosophical for a competition report — Barbadillo genuinely engages with what intelligence means and why ARC is the right benchmark.

---

## 2. Key Arguments

### 2.1. ARC as an Intelligence Benchmark

Following Chollet's definition from "On the Measure of Intelligence" (2019):

> "Intelligence is the rate at which a learner turns its experience and priors into new skills."

Barbadillo argues this is the right definition and that ARC is the only current benchmark that actually measures this. All other benchmarks measure skill (math, coding, general knowledge) which can be achieved through unlimited pretraining. ARC deliberately controls for priors, experience, and generalization difficulty by providing only a handful of novel examples per task.

![[Solution summary - arc25_p3_1.jpeg|600]]
*Figure 1: Sample ARC tasks — visual grids with input-output pairs that reveal an abstract transformation rule.*

> **Note:** I agree with the framing, though "only benchmark that measures intelligence" is a strong claim. ARC controls for skill in the specific sense of "prior task familiarity" but it doesn't control for all forms of priors. The visual format itself is a prior (ARC doesn't have audio or symbolic tasks). And the core knowledge priors Chollet allows (object permanence, basic geometry) are not equally natural to all learning systems. Still, ARC is a much better proxy for generalizable intelligence than MMLU or HumanEval.

### 2.2. The Vision: Search and Learn

The central thesis: solving novel tasks requires exactly two mechanisms:

1. **Search** — generate candidate solutions by exploring the space
2. **Learn** — update your model from the results (including failures)

> "All my work during the ARC25 challenge has moved in that direction."

The analogy to human problem-solving is explicit: when we encounter a new problem, we try approaches, learn from failures, and update our hypotheses before trying again. This is the search-learn loop. For ARC tasks, this cycle takes seconds. For building an ARC solver, it takes months.

![[Solution summary - arc25_p5_1.jpeg|600]]
*Figure 2: The search-and-learn cycle. Search generates candidates; learn updates beliefs from outcomes.*

### 2.3. Four Paths to the Vision

**Path 1: Search and Learn (the main bet)**
Build a tight loop: generate programs, execute them, use hindsight relabeling to train the model on what worked (even partially), repeat. The core technique is Hindsight Experience Replay (HER) applied to program synthesis.

**Path 2: Combine ARC24 best approaches (transduction + program synthesis)**
Test-time training on transduced predictions gives strong training signal. Program synthesis gives verifiable outputs. The hypothesis: use HER to combine them — failed programs are relabeled as "the correct program for the output they actually produced" and used for training.

![[Solution summary - arc25_p6_1.jpeg|600]]
*Figure 3: Hindsight relabeling for program synthesis. A failed program P that transforms A into C (not B) is relabeled as "the correct program for A→C" and used to train the model.*

**Path 3: Imitate humans**
Human ARC solving involves: a Policy (what action to take), a World Model (what happens if I do this), a Judgment module (is the solution correct?), and Learning (update beliefs from errors). The AI analog:
- Policy = Large Reasoning Model
- World Model = Python interpreter  
- Judgment = metric function
- Learning = RL + HER

![[Solution summary - arc25_p6_2.jpeg|600]]
*Figure 4: The human ARC-solving loop — hypothesis → test → feedback → update — that the AI system should replicate.*

![[Solution summary - arc25_p7_1.jpeg|600]]
*Figure 5: AI implementation of Path 3 — LRM as policy, Python interpreter as world model, metric function as judge.*

**Path 4: Frame ARC as an RL Game**
ARC as a sparse-reward game where actions are code tokens. Standard RL struggles with sparse rewards; HER, curiosity-driven exploration, and human demonstrations are needed.

### 2.4. Why Search-and-Learn Should Win (Barbadillo's Argument)

**Section gist:** Barbadillo believes that the right way to solve ARC is to build a system that generates solution programs, tests them, learns from failures (even treating failed programs as "correct for what they actually produced"), and repeats — just like a human would iterate when trying to figure out a puzzle.

---

Against transduction (direct grid prediction):
- Transduction can't verify correctness before submission — program synthesis can (run against training examples)
- Complex multi-rule ARC-AGI-2 tasks are hard for transduction because outputs don't have a clean inductive signal; code can express arbitrary rule combinations
- Black-box predictions are hard to debug; generated code can be interpreted

Against o3-style natural language search:
- Any natural language description can be expressed as Python — no clear advantage to NL over code
- Python interpreter is deterministic: once the right program is found, it always produces the right output. LLM grids are stochastic

Against pure frontier LLM search (Greenblatt/Berman style):
- A frozen model (however large) may not generalize across large distribution shifts
- Learning from failures during test-time changes the distribution the model operates in — that's the edge

> **Note:** The argument against transduction is interesting but ultimately wrong for ARC25 — the top results were all transduction-based. The issue is that transduction's "bad training signal" (you can't verify mid-training whether you're learning the right transformation) is offset by its *direct* training signal (you're training on exactly the task grids). Program synthesis has verification but the training signal is indirect and sparse. Barbadillo acknowledges this in the conclusions.

## 3. Key Claims

- Test-time training with the ARChitects 2024 AR model scored 11.94% on ARC-AGI-2, more than doubling o3's <5% score (measured April 2025)
- Hindsight relabeling on a drawing toy task allowed a model trained on ≤5 drawing primitives to generalize to 100+ element drawings at test time
- Hindsight relabeling applied to the BARC induction model improves ARC-AGI-1 solve rate from 23.3% to 28.3% (+5%) with 512 predictions and 3 learn-then-search cycles
- The BARC induction model solves ~22% of ARC-AGI-1 evaluation tasks at 512 predictions, but only ~0.8% of ARC-AGI-2 evaluation tasks (dramatic drop)
- Qwen2.5-Coder models with access to the BARC DSL can solve some ARC tasks, but prediction diversity collapses rapidly with more samples (unique outputs drop fast)
- RL fine-tuning improves BARC induction model from 22% to 27% on ARC-AGI-1, but all RL runs eventually collapse
- The BARC induction model (8B Llama fine-tuned) cannot refine its predictions given feedback from execution; frontier models can
- RL-trained refinement improves solve rate from 16.3% to 17.8% (marginal)
- Infinite synthetic data with low diversity fails to train generalizable program synthesis models

---

## 4. Evidence and Support

### 4.1. Experiment 1: TTT vs o3

Simply adapting the ARChitects 2024 solution (per-task TTT, multi-GPU setup, hyperparameter tuning) scored 11.94% in April 2025 while o3 scored <5%. This was the first >10% score on ARC-AGI-2 and became a persistent baseline.

### 4.2. Experiment 2: Hindsight Relabeling on Toy Drawing Tasks

Model trained on ≤5 drawing primitives (drawpixel, drawline, drawRectangle). Out-of-distribution tasks: 25+ squares. Algorithm:
1. Generate n=256 predictions
2. Execute → get outputs
3. Deduplicate
4. **Hindsight relabeling**: treat each prediction's actual output as the target, fine-tune model to predict the code that produced it
5. Sort by ascending pixel accuracy (worst first)
6. Fine-tune and repeat

![[Solution summary - arc25_p11_1.jpeg|600]]
*Figure 6: Training examples for the drawing task — model learns to produce code from input/output grid pairs.*

![[Solution summary - arc25_p11_2.jpeg|600]]
*Figure 7: More training examples showing different drawing primitives.*

![[Solution summary - arc25_p11_3.jpeg|600]]
*Figure 8: Out-of-distribution performance drops dramatically without hindsight relabeling.*

![[Solution summary - arc25_p11_4.jpeg|600]]
*Figure 9: Best prediction per epoch for a 25-square task. The model iteratively converges on the correct solution through hindsight relabeling at test time.*

![[Solution summary - arc25_p12_1.jpeg|600]]
*Figure 10: Accuracy distribution evolution across epochs. By later epochs, the model reliably finds perfect solutions that were impossible for the base model.*

Key finding: **sorting tasks by accuracy is unnecessary** — even random ordering of hindsight relabeled tasks improves performance. This suggests the learning signal is robust; it doesn't require a curriculum.

![[Solution summary - arc25_p12_2.jpeg|600]]
*Figure 11: After hindsight relabeling TTT, the model can draw a chick image with complex multi-element structure — far outside its training distribution.*

![[Solution summary - arc25_p13_1.jpeg|600]]
*Figure 12: Another complex drawing solved through hindsight relabeling — illustrating the power of search-and-learn for program synthesis.*

### 4.3. Experiment 3: Program Synthesis on ARC Tasks

**3.1 — Custom DSL:** 32 task generators, ~40 primitive functions. Despite infinite synthetic data, low diversity prevented model from learning generalizable patterns. Zero ARC tasks solved.

**3.2 — Open-weight models + BARC DSL:**

![[Solution summary - arc25_p14_1.jpeg|600]]
*Figure 13: Larger Qwen2.5-Coder models generate valid BARC DSL outputs more frequently.*

![[Solution summary - arc25_p14_2.jpeg|600]]
*Figure 14: DSL usage rates for different Qwen2.5-Coder model sizes.*

![[Solution summary - arc25_p15_1.jpeg|600]]
*Figure 15: Solve rate vs. prediction count for Qwen2.5-Coder 7B on ARC-AGI-1 training set — saturates fast as unique outputs collapse.*

![[Solution summary - arc25_p15_2.jpeg|600]]
*Figure 16: Diversity collapse — the number of unique outputs drops rapidly with more predictions.*

**3.3.1 — BARC induction model:**

![[Solution summary - arc25_p16_1.jpeg|600]]
*Figure 17: Solve rate vs. predictions for BARC induction model on ARC-AGI-1. ~22% at 500 predictions (vs. paper's ~15% at same budget due to different model checkpoint).*

![[Solution summary - arc25_p16_2.jpeg|600]]
*Figure 18: Pass@n curves — how many tasks are solvable given n predictions.*

![[Solution summary - arc25_p16_3.jpeg|600]]
*Figure 19: Detailed solve curves for BARC induction model.*

Critical result: **22% on ARC-AGI-1 eval, but only 0.8% on ARC-AGI-2 eval.** The BARC model is heavily overfit to ARC-AGI-1 structure.

**3.3.2 — Hindsight relabeling + BARC induction:**

![[Solution summary - arc25_p21_1.jpeg|600]]
*Figure 20: Search-and-learn vs. baseline on ARC-AGI-1 evaluation. Orange = baseline (512 predictions). Green = 256 predictions + 1 learn step + 256 more. Blue = 128 predictions + 3 learn steps of 128 each.*

| Initial Predictions | Epochs | Predictions/Epoch | pass@n |
|---------------------|--------|-------------------|--------|
| 512 | 0 | 0 | 23.3% |
| 256 | 1 | 256 | 26.0% |
| 128 | 3 | 128 | **28.3%** |

+5% improvement. Validates the core hypothesis that search-and-learn outperforms pure search for the same total prediction budget.

### 4.4. Experiment 4: RL for Stronger Base Model

RL fine-tuning on BARC induction model (GRPO-style). Improves from 22.3% to 27% on ARC-AGI-1 eval at 480 predictions. But **all runs eventually collapse** — model starts looping repeated tokens or generating gibberish. Many stabilization techniques tried without resolution.

![[Solution summary - arc25_p23_1.jpeg|600]]
*Figure 21: RL training collapse pattern — reward improves then suddenly falls. Consistent across multiple attempts.*

### 4.5. Experiment 5: Prediction Refinement

- **5.1:** BARC 8B model asked to refine code given feedback from execution. No significant improvement over independent predictions. The model lacks the instruction-following/self-critique capabilities of frontier models.
- **5.2:** RL training for refinement (17k steps on failed predictions): 16.3% → 17.8%. Small but real.

---

## 5. Limitations and Open Questions

- **ARC-AGI-2 is a different beast:** BARC model achieving 22% on ARC-AGI-1 but only 0.8% on ARC-AGI-2 suggests the 2025 benchmark requires qualitatively different capabilities — not just more of what ARC-AGI-1 needed. This gap is not explained or resolved.
- **RL collapse is unsolved:** The consistent training collapse pattern in RL experiments (improve then collapse) is unresolved. Exact cause unknown despite many interventions.
- **Diversity bottleneck:** Open-weight models fail to generate diverse programs even at high sample counts. Without diversity, search is futile. Frontier model diversity is the crucial missing ingredient for program synthesis on a compute budget.
- **Verification advantage is insufficient:** The theoretical advantage of program synthesis (verifiable outputs) didn't translate to better competition scores than transduction. The verification advantage is real but the base model quality and diversity bottlenecks dominate.
- **Open question:** What is the right induction model architecture for ARC? The BARC model is a fine-tuned LLM; is there a better architecture with stronger inductive priors for grid-based tasks?
- **Open question:** Can hindsight relabeling + search-and-learn close the ARC-AGI-2 gap if given a stronger base model?
- **Philosophical question (from conclusions):** Do humans have a continuous world model or a discrete, ever-growing one with targeted edits? Is gradient descent the right learning algorithm for fast test-time adaptation, or are there more sample-efficient alternatives?

---

## 6. My Thoughts

This is the most intellectually honest ARC write-up in this set. Barbadillo made a strategic bet on search-and-learn, spent six months on it, and got beaten by the baseline he established in his first week. Most people would optimize the baseline. He stuck with the harder long-term direction and documented why. That's valuable for the community.

**The 5% improvement from hindsight relabeling (23.3% → 28.3%) is real and meaningful.** It's not as dramatic as the TTT improvement in transduction (11% → 33% from ARC-AGI-1 to competition), but it validates the core mechanism. The question is whether this mechanism scales — would more search budget, a stronger base model, or more learning epochs close the remaining gap? My intuition says yes for ARC-AGI-1, but ARC-AGI-2's 0.8% baseline is so low that 5% relative improvement still leaves you at ~0.8%.

**The RL collapse problem is the most important unsolved issue here.** RL fine-tuning on ARC code generation is theoretically the right tool — it would allow the model to directly optimize for the verifiable correctness signal rather than imitation learning. The collapse pattern (improve then degenerate) is characteristic of mode collapse under sparse reward, similar to what was seen in early RLHF attempts. The solution likely involves better reward shaping (partial credit for partially correct programs) or process reward models that provide denser signal.

**The BARC model's 22% → 0.8% drop from ARC-AGI-1 to ARC-AGI-2 is alarming.** This suggests that BARC's training distribution (based on ARC-AGI-1 code + LLM augmentation) is not diverse enough to cover ARC-AGI-2's rule space. Compare this to NVARC's approach: their synthetic data pipeline (which also covers ARC-AGI-2 evaluation puzzles) produced 103k tasks that actually transfer. The lesson: **seed data quality and diversity matter more than quantity**. Barbadillo's custom DSL failure (Section 3.1) and BARC's ARC-AGI-2 failure both illustrate this.

**The connection to NVARC and ARChitects is worth drawing explicitly:** NVARC shows that synthetic data can solve the "base model" problem for the transduction approach. If Barbadillo had access to NVARC's synthetic data and used it to train a better induction model, his search-and-learn experiments might look very different. The pipeline missing piece isn't the search-and-learn loop — it's the base model.

**Barbadillo's philosophical questions at the end are worth sitting with:** "Do humans have a continuous model of the world, or a discrete, ever-growing model where we apply targeted edits when evidence contradicts our beliefs?" This maps directly to the question of whether neural networks (continuous) or neuro-symbolic systems (discrete) are the right substrate for ARC-like reasoning. Given the results in this challenge, neither pure approach is winning. The recursive soft-masking in ARChitects and the search-and-learn in this paper are both trying to add iterative refinement to continuous systems — which suggests the field believes continuous but iterable is the right direction.

---

