---
title: 'Don''t Throw the Baby Out with the Bathwater: How and Why Deep Learning for ARC'
slug: deep-learning-arc-reasoning
type: paper
year: 2025
venue: Preprint
tags:
- ARC
- reasoning
- test-time-fine-tuning
- deep-learning
- in-context-learning
depth: 1.5
source_file: raw/2506.14276v2.pdf
date_added: 2026-04-24
date_critiqued: ''
date_prepared: ''
extracted_claims: []
extracted_concepts: []
extracted_questions: []
extracted_passive_ideas: []
contributed_to_topics: []
---
## 1. Abstract and Introduction

**Section gist:** ARC is a benchmark where each puzzle gives you a few example grid transformations and asks you to apply the same rule to a new grid. Most people thought deep learning was the wrong tool for this because LLMs fail at it zero-shot. This paper argues the opposite: deep learning works great if you include the *optimizer* as part of inference — fine-tuning the model on each puzzle's examples right before predicting. This approach won competitions and hit 58% on the private test set.

The **Abstraction and Reasoning Corpus (ARC-AGI)** is a benchmark where each task gives you three input-output grid examples and asks you to figure out the transformation rule, then apply it to a test input. The grids are tiny (up to 30×30 cells, 10 colors), but the transformations can be wildly varied — surround a color with corners, reflect, tile, count, recolor based on adjacency, etc. The crucial property: each task requires learning a *new* rule on the spot, not recognizing a rule learned during training. This makes it a test not of stored knowledge, but of the efficiency of the learning process itself.

![[2506.14276v2_p2_1.jpeg|600]]
*Figure 1: An ARC task. The system must infer that red squares get yellow corners, blue squares get orange side pixels, and cyan/magenta remain unchanged.*

The dominant narrative in the community is that deep learning is the wrong tool for ARC — because large foundation models score near-zero out of the box, and because the tasks seem to require logical inference rather than pattern matching. This paper pushes back hard on that narrative.

The authors' central claim: **ARC tasks are fundamentally perceptual and qualitative, not quantitative.** The space of possible transformations is nearly infinite with no good way to enumerate it symbolically, so symbolic/program-synthesis approaches are limited by search cost. Deep learning, on the other hand, is precisely the tool for acquiring performant abstractions from data on qualitative problems (NLP, vision, etc.).

Their argument is that what's needed is not just a pre-trained NN, but the full deep learning paradigm: **an untrained NN + an optimizer**, active during inference. The optimizer creates novel abstractions on the fly for each new task, rather than hoping a pre-trained model already has them.

Key contributions:
- **Architecture and pre-training recipe** optimized for ARC (Section 3.1)
- **Test-Time Fine-Tuning (TTFT)**: fine-tuning the model on augmented versions of each task's few examples during inference (Section 3.2)
- **AIRV** (Augment, Inference, Reverse-augmentation, Vote): a symmetry-exploitation ensemble method (Section 3.3)
- 1st place in 2023 ARCathon; best score on ARC private test set in 2024 Kaggle competition (58%)
- AIRV gives a 2.6× boost; TTFT gives a further 3× boost over baseline ARC pre-training

> **Note:** The title is a bit cheeky — they're responding to people who say "deep learning can't do ARC, abandon it for symbolic methods." Their answer is: you're throwing out the optimizer, which is the key ingredient. The framing is nice, but 58% on a benchmark that humans trivially solve at 100% is... still a long way to go. Interesting that they achieved this in 2023–2024 before the explosion of reasoning models.

## 2. Problem and Desired Properties of a Solver

### 2.1. Dataset Description

Formally, the ARC dataset $\mathcal{D}$ is a collection of tasks $T_i$. Each task consists of:
- $n_i$ **training grid-pairs** $(x_j^{(i)}, y_j^{(i)})_{j=1}^{n_i}$: input and output grids illustrating the transformation
- $m_i$ **test inputs** $x_k^{(i)}$ whose outputs must be predicted

Each grid is $x \in C^{h \times w}$, a 2D array with variable height/width over 10 colors. Typically $n_i \in [2, 6]$.

**In simple words:** You get a few "before and after" pictures as examples. Your job is to figure out what rule maps each "before" to its "after," then apply that rule to a new "before" image.

The objective is to infer a task-specific function $f_i$ such that $f_i(x_j^{(i)}) = y_j^{(i)}$ for all training pairs, then predict test outputs.

### 2.2. What Does a Solver Need to Excel on ARC?

The core requirement is **associative learning**: the solver must develop associations *within* each grid-pair and *across* grid-pairs, then apply those learned associations to the test input.

This is different from typical meta-learning benchmarks like Mini-ImageNet where tasks share lots of common structure (all image classification), allowing good general features to transfer. On ARC, encoding pre-trained features is often *harmful* because the transformation rules are so diverse — good general features can cause wrong assumptions. Instead the solver needs a learning process that reasons about the *specific* set of examples in front of it.

The authors highlight a key quality: the solver needs to be **dynamic** — it must not only develop representations from the examples but also access those dynamically created representations when predicting the test output.

> **Note:** This is a clean articulation of why zero-shot LLMs fail at ARC: they bring lots of pre-trained structure that fits most tasks, but ARC tasks are designed to be novel, so that pre-trained structure actively interferes. The test isn't "do you know this rule?" but "can you infer this new rule from scratch?"

### 2.3. Associative Learning in the Forward Pass

**Section gist:** To solve ARC, a model can't process each example grid independently and then combine the answers — it needs to look at all examples at the same time, noticing how the transformation rule plays out across all of them jointly. Models that process examples separately (averaging embeddings) are too shallow for this. Models with full attention over all examples — like LLMs treating all grids as one long sequence — naturally do this joint reasoning.

A key architectural requirement follows from Section 2.2: **all grid-pairs must be processed jointly**, not independently.

Consider an architecture like Proto-Net applied naively to ARC: each input-output grid-pair is embedded separately into a vector, then averaged to create a "prototypical" representation. The averaging is the only cross-pair interaction — and it's too shallow. If one task requires noticing that red objects mirror horizontally and blue objects mirror vertically, averaging embeddings might destroy exactly the information needed to distinguish these two sub-rules.

More generally, shallow architectures (like CodeIt) that lack mechanisms for simultaneous reasoning across all grid-pairs fail on tasks where multiple examples must be considered *together* to infer the full rule.

What's needed is cross-grid-pair associative learning in the forward pass — the model must see all examples at once and extract the patterns holistically. The paper argues that LLMs with their full attention over the entire context window naturally provide this, if you format the grids as tokens correctly.

> **Note:** The Proto-Net critique is legitimate but also a bit of a strawman — nobody serious was using Proto-Net for ARC. The more important point is buried: attention-based models that see all grid-pairs as one sequence naturally do cross-pair reasoning. This is why formatting ARC as a language problem actually makes sense architecturally, not just as a convenience.

## 3. Solution

### 3.1. Part 1: Emphasizing In-Context Learning (ICL)

#### 3.1.1. Associative Learning in LLMs' Forward Pass

The first design choice is the backbone model. The paper uses **LongT5**, an encoder-decoder transformer with extended context window [19]. The T5 family was chosen because it was pre-trained as a sequence-to-sequence transformation task (non-causal → causal text), which instills non-causal (bidirectional) attention in the encoder — important for cross-pair associative reasoning.

**Grid encoding:** Each ARC riddle is encoded as a single text sequence, with grids unrolled row-wise, pixel colors represented numerically, and rows separated by spaces. All grid-pairs are concatenated into one unified input:

```
solve: train input1 2999 4299 4442 2922 output1 19 4 4 294 2999 4429 4492 2922.
input2 27757 27525 22277 57757 52257 output2 29 5 5 275 27757 27275 27257
55727 52257.
testtinput1 4884448 ... toutput1 [PREDICT]
```

By presenting the entire riddle as one sequence, attention can freely flow between tokens from different grid-pairs. This satisfies the Section 2.3 requirement for joint cross-pair reasoning.

**Direct output vs. code generation:** The authors chose to predict the output grid directly as a token sequence, rather than generating code that then gets executed. Their argument: generating correct, general-purpose code is harder than just generating the answer, and their experiments confirmed that direct generation outperformed code generation. The code approach's main advantage — verifiability by running the program — wasn't worth the complexity cost.

> **Note:** The LongT5 choice is interesting — this is before the era of extremely capable decoder-only models. Using an encoder-decoder makes sense for a seq2seq task (input grid sequence → output grid sequence), and the bidirectional encoder is a nice design choice for cross-pair attention. I'd be curious whether a decoder-only model with all examples in context would do better today.

Evidence that LLMs have relevant associative learning capacity: [18] found that models like BART and T5 can track changing entity states over a narrative (who has an object, whether it's empty) without explicit supervision, and these representations are localized and causal-like. Most of this ability comes from pre-training, not fine-tuning — supporting the idea that LLMs already have the type of contextual reasoning ARC needs.

#### 3.1.2. Multi-Task Training

Training on multiple tasks simultaneously forces the model to handle diverse modes and contexts, reducing reliance on memorizing task-specific details and nudging toward genuine contextual reasoning. The authors mix ARC data with additional NLP tasks requiring high levels of contextualization.

This echoes the finding from [23] that vanilla transformers can exhibit robust "learning to learn" when trained on sufficiently diverse task sets — the diversity pushes the model out of a "memorization regime."

#### 3.1.3. Code Pre-Training and Contextualization

Code data gives a bigger boost than general NLP data. The reasoning:
- Code requires meticulous attention to context — you must track variables and resolve dependencies across long spans
- Memorization is insufficient for code (unlike NLP, where world-knowledge shortcuts exist)
- Code is "more logical and less ambiguous" [24], training the model to focus on context rather than surface statistics

> **Note:** This is a recurring finding — code pre-training improves reasoning tasks even when the downstream task has nothing to do with code. The explanation here is reasonable: code forces the model to be rigorous about context in a way natural language doesn't.

#### 3.1.4. Automatic Riddle Generators

**Section gist:** The pre-training recipe has four ingredients: (1) use LongT5 with bidirectional attention so all grids can talk to each other; (2) format the whole riddle as one text sequence so attention flows freely; (3) mix in diverse NLP tasks and especially coding data, which forces rigorous context-tracking; (4) generate synthetic riddles programmatically and train to predict both the output grid and the underlying transformation rule. Each ingredient pushes the model toward genuine in-context learning rather than memorization.

To expand training data beyond the small ARC training set (only 400 tasks), the authors use programmatic riddle generation via DSL techniques, inspired by Andreas Koepf's DSL [25] and Icecuber's DSL [26].

An interesting training strategy: train the model to predict *both* (a) the output grid and (b) the DSL function names and parameters that generated the riddle. This dual-prediction objective produces more robust performance than training on either target alone — essentially forcing the model to learn to understand the structure of the transformation, not just pattern-match the outputs.

Key design principle for synthetic data: riddles must be **overspecified** rather than underspecified. If training riddles leave aspects of the transformation ambiguous, the model may encode those ambiguities into its weights (memorizing that "when the pattern is ambiguous, do X"), rather than learning to resolve ambiguity contextually from the examples.

> **Note:** The dual-prediction idea (predict output + predict the DSL function) is clever. It's essentially an auxiliary task that forces the model to build an explicit representation of the transformation rule, not just learn input-output statistics. This is the kind of inductive bias that likely matters a lot at the scale of training they have (relatively small).

### 3.2. Part 2: Test-Time Fine-Tuning (TTFT)

The core idea of TTFT: during evaluation on each test riddle, take the riddle's own training examples and use them to create synthetic fine-tuning data, then briefly fine-tune the model before predicting.

**Procedure:**
1. Take one of the riddle's demo grid-pairs and treat it as a "held-out test" (we know the answer).
2. Apply augmentations to create more training variants:
   - **Color permutation:** randomly shuffle color labels
   - **Spatial transforms:** rotate/flip/transpose grids, sampled from the dihedral group $D_4$
   - **Example shuffling:** reorder the demo examples
3. Fine-tune the model on these augmented riddles using full parameter updates.
4. Run inference on the actual test inputs.

This is a form of test-time training [27] — the model adapts to each specific riddle at inference time.

#### 3.2.1. Motivation: Iterative Reframing

![[2506.14276v2_p6_1.jpeg|600]]
*Figure 3: An ARC riddle used to illustrate the "wrong framing" problem. The correct rule is to select the color of the line that doesn't intersect others.*

The key insight: a solver might initially adopt an **incorrect framing** of the transformation rule. For example, seeing the first few examples of Figure 3, a solver might hypothesize "pick the thinnest line" when the actual rule is "pick the non-intersecting line." Once committed to the wrong framing, the solver discards evidence that doesn't fit.

Reframing requires re-processing the input from scratch — you can't patch a wrong initial interpretation incrementally. TTFT provides this: fine-tuning on augmented versions of the riddle forces the model to re-encounter the evidence from different angles, potentially "unlocking" the correct framing.

Why full parameter updates over lighter alternatives (chain-of-thought, LoRA, etc.)? Simplicity and reliability. Full fine-tuning is guaranteed to be powerful enough to generate whatever new abstractions the task requires. The authors don't rule out that lighter methods could work, but defaulted to the obvious approach.

> **Note:** This is a really interesting argument. The "reframing" intuition is compelling — it's essentially saying that the model's initial forward pass might commit to a wrong interpretation early, and TTFT is a way to "restart" from a different angle. The analogy to humans re-reading a puzzle when stuck is apt. But I'd want to see evidence that the TTFT boost actually comes from reframing vs. simply getting more gradient steps on relevant data.

#### 3.2.2. Attention and Masking

The encoder-decoder architecture is preferred over decoder-only because the encoder uses **non-causal (bidirectional) attention**. In a causal architecture, input grid tokens can't attend to subsequent output grid tokens — critical information would be invisible at encoding time. The authors tested encoder-decoder vs. similarly-sized causal decoder-only models and found substantial gains from the encoder-decoder structure (likely attributable to non-causal attention, though they couldn't fully disentangle the architecture vs. attention-mask effect).

#### 3.2.3. Specialization to the Riddle

TTFT also helps with **execution precision**. Even when the model correctly identifies the transformation, it may make pixel-level errors due to limited capacity. Brief fine-tuning on the specific riddle adapts the model's "execution" capabilities to the exact grid sizes and pixel patterns of that riddle, improving pixel-perfect accuracy.

#### 3.2.4. Beam Search for Decoding

Since the model generates grids autoregressively, greedy decoding is brittle — one wrong token derails everything. **Beam search** maintains multiple candidate sequences, pruning based on cumulative probability. ARC benefits especially from beam search because there's exactly one correct answer — correct and incorrect paths diverge sharply as decoding proceeds.

### 3.3. AIRV: Augment, Inference, Reverse-Augmentation, Vote

**Section gist:** TTFT fine-tunes the model on augmented versions of each test riddle's own examples right before predicting — this lets the model "reset" if it initially framed the problem wrong. AIRV runs inference on multiple rotated/flipped versions of the riddle, undoes the transformation, and votes on the most consistent answer — exploiting the fact that correct answers are unique while wrong answers are varied. Together, these give a ~8× boost over baseline.

AIRV is a test-time ensemble strategy exploiting ARC's spatial symmetries:

1. **Augment:** apply a spatial transformation to the riddle (rotate, flip)
2. **Infer:** run the model on the transformed riddle, get a predicted output
3. **Reverse:** undo the transformation on the predicted output (back to original frame)
4. **Vote:** collect predictions from multiple augmentations, pick the most frequent

![[2506.14276v2_p8_1.jpeg|600]]
*Figure 4: AIRV applied to an ARC riddle. Multiple spatial augmentations produce reversed predictions that all converge on the correct answer via voting.*

Key insight: the correct answer is unique, while wrong answers are diverse. Given a reasonably competent model, many augmentations will independently reach the correct answer, so voting amplifies the correct signal while suppressing noise. Wrong predictions tend to be inconsistent with each other; correct predictions converge.

This is analogous to AlphaCode's clustering step [36], where generated programs are clustered and the most common cluster is taken as the best answer.

> **Note:** AIRV is a neat technique and the intuition is sound — "errors are diverse, truth is one." But it only works if the model is already somewhat competent (around or above chance). If the model mostly outputs garbage, majority vote would just pick the most common garbage. The 260% boost they report from AIRV alone is impressive and suggests the pre-trained model is at a level where AIRV can actually find consistent correct answers.

## 4. Results

### 4.1. ARC Dataset Splits and Testing Setup

The ARC dataset has:
- 400 **training** riddles (easiest)
- 400 **public evaluation** riddles (harder)
- 100 **private test** riddles (hardest, used for competition scoring)

Testing is done on the private test set under competition constraints: **2 hours on a single P100 GPU (16 GB VRAM)**. Accuracy = fraction of tasks with an exact pixel-perfect match on the output grid (2 attempts allowed per task).

### 4.2. Analysis and Discussion

**Section gist:** The fully-trained base model starts at 5 correct tasks. AIRV bumps it to 13 (2.6×). TTFT+AIRV pushes it to 39 (8× from baseline, 58% on the Kaggle private test with more optimizations). The key finding: model size helps zero-shot performance, but for TTFT to work well, you need extensive ARC pre-training. The hypothesis is that ARC pre-training "sediments" core puzzle priors into early layers, leaving room for TTFT to do task-specific adaptation.

Three conditions compared: Zero-Shot (no test-time methods), AIRV Only, and TTFT+AIRV. Three model sizes: Base (fully trained), Small (10% of data), Large (10% of data).

| Model | Zero-Shot | AIRV Only | TTFT+AIRV |
|-------|-----------|-----------|-----------|
| Fully trained Base LongT5 | 5 | 13 | **39** |
| Partially trained Small LongT5 | 0 | 5 | 12 |
| Partially trained Large LongT5 | 10 | 18 | 26 |

(Scores = number of tasks solved out of 100)

![[2506.14276v2_p9_1.jpeg|600]]
![[2506.14276v2_p9_2.jpeg|600]]
![[2506.14276v2_p9_3.jpeg|600]]
![[2506.14276v2_p9_4.jpeg|600]]
*Figure 5 & 6: Results across model sizes and test-time configurations. Zero-shot and AIRV performance scale with model size; TTFT+AIRV performance scales with training data quantity more than model size.*

Key findings:

**AIRV:** Gives up to **260% gain** (5→13 tasks) on the fully-trained base model. Scales positively with model size — larger forward passes make more associations.

**TTFT:** Gives an additional **300% gain** on the base model (13→39 tasks). Interestingly, TTFT gains do NOT scale with model size in the same way: the fully-trained base beats the partially-trained Large despite being smaller. The crucial factor is amount of ARC pre-training, not model size.

**Model size vs. pre-training data:** For zero-shot and AIRV performance, larger model > more ARC pre-training data (even with only 10% training, the large model beats the fully-trained base). But for TTFT+AIRV, extensive ARC pre-training dominates — the fully-trained base (5→39) far outperforms the partially-trained large (10→26).

> **Note:** This is a striking result. The large model is much better at zero-shot reasoning (forward-pass expressiveness), but the base model with more ARC pre-training takes far better advantage of TTFT. This suggests TTFT is doing something qualitatively different from just "more gradient steps" — it's building on top of deeply internalized ARC priors that only come from extensive pre-training.

**The "sedimentation" hypothesis:** The authors propose that extensive ARC pre-training allows core priors (e.g., "each example is input-output paired," "prefer simpler transformations") to **sediment into early layers**. This frees up representational capacity in later layers for TTFT to install task-specific reasoning. Shallow pre-training means TTFT has to waste capacity re-learning basics. This connects to recent findings [43,44,45] showing that simple features appear in early layers first, and that longer pre-training pushes complex features earlier.

> **Note:** The sedimentation hypothesis is speculative but elegant. I believe it — it's consistent with the general finding that pre-training creates better "scaffolding" for fine-tuning. But they don't directly verify it mechanistically.

**Pre-training vs. program synthesis:** Program synthesis approaches explicitly encode the priors (cross-pair association, hypothesis verification) that pre-training implicitly learns. The argument is that explicit encoding requires human engineering effort and is less flexible in the face of diverse, perceptual transformations. Deep learning learns these priors from data and generalizes more broadly.

## 5. Related Work

### 5.1. In-Context Learning and Meta-Learning

Classical meta-learning is formulated as a two-level optimization (outer model accumulates meta-knowledge, inner model adapts to each task). Modern ICL sidesteps this by doing meta-learning *in the forward pass* — the model adapts to new tasks purely through attention over context, without gradient updates. The MLC architecture [47] is a good example: it mines examples similar to the new task and presents them all in context simultaneously, achieving strong generalization purely via ICL.

### 5.2. Concurrent Work on TTFT

After this paper introduced TTFT, several concurrent works independently explored similar ideas:
- [48] explicitly incorporates a short fine-tuning phase during ARC inference — essentially the same as TTFT
- [51] explores inductive vs. transductive reasoning on ARC, using TTFT for the transductive component, and finding that program synthesis excels at symbolic tasks while TTFT (transduction) excels at perceptual ones — ensembling the two achieves strong results

The convergence of multiple groups toward TTFT validates the approach.

### 5.3. Code Data in LLMs

Multiple papers confirm that code pre-training improves reasoning across the board, not just on coding tasks [52,53,54,55,56]. Code models outperform text models even on synthetic reasoning tasks expressed as natural language — the benefit is the representational discipline that code training instills.

### 5.4. Prior ARC Approaches

**Section gist:** Prior approaches to ARC fell into three camps: frozen LLMs (too weak, 6–10%), program synthesis (brittle, expensive search), and brute-force DSL search (won 2020 but compute-intensive). This paper introduces TTFT, which several concurrent groups independently discovered, validating the approach. Code pre-training is consistently shown to help reasoning across the board.

| Approach | Category | Score | Notes |
|---|---|---|---|
| GPT-4 zero-shot [57] | Frozen LLM | 6.75% public | Limited pattern recognition |
| Wang et al. [62] | LLM + program synthesis | 27.5% training subset | Only 40 tasks |
| CodeIt [63] | Code generation + self-improvement | 14.8% eval | Limited cross-pair reasoning |
| GPAR [64] | PDDL + object-centric | 50% object-centric subset | Limited to object tasks |
| Icecuber [26] | Brute-force DSL search | Won 2020 Kaggle | Computationally expensive |
| This paper | Deep learning + TTFT + AIRV | **58% private test** | 2024 Kaggle best |

**Critique of prior work:**
- Many evaluate on public data (possibly in pre-training corpora) — inflated estimates
- Many lack computational cost reporting — unfair comparison
- Object-centric approaches fail when "object" is task-specific and ambiguous
- Code/program synthesis approaches are brittle on perceptual tasks (the search space is too large)

> **Note:** The 58% vs. competitors is impressive, but the methodology for comparison is a bit murky — they're comparing against methods that sometimes evaluate on public data or don't have compute constraints. The private test set at competition compute budget is the right comparison point, and by that metric they do seem genuinely state-of-the-art for the era.

## 6. Conclusion

The core claim of the paper: **the deep learning paradigm — untrained NN + optimizer — is the right approach for ARC**, not a deviation from it. The optimizer applied at test time (TTFT) is what creates novel abstractions for each new task, and the full DL pipeline achieves state-of-the-art on the private test set.

The paper validates several non-obvious hypotheses:
1. ARC is fundamentally a perceptual/qualitative reasoning problem, not a symbolic/quantitative one
2. The full DL paradigm (including test-time optimization) is appropriate for this
3. Extensive ARC pre-training is necessary for TTFT to work well (sedimentation hypothesis)
4. AIRV (symmetry-based voting) is an effective low-cost test-time ensemble

The approach was validated in competition conditions (restricted compute, unseen private test set) rather than on public data — an important methodological point given that public ARC data may appear in LLM pre-training corpora.

## Appendix A. Training Dataset Construction

The training data combines public NLP/reasoning datasets with custom synthetic ARC-style data:

**Public datasets:**
- Language/reasoning: WizardLM (196k), TinyStories-GPT4 (150k), SQuAD v2, CoT, SlimOrca
- Scientific: ArXiv Math/CS/Physics instruct datasets
- Multimodal: CLEVR, NLVR, VCR from M3IT collection
- Code: Magicoder Evolution Instruct (110k)

**Custom synthetic datasets:**
- Arithmetic and counting tasks (fine-grained numerical operations)
- Multimodal grid translation (Base64 ↔ text ↔ English ↔ code for simple grids)
- Extended PCFG dataset: 100 string operations with few-shot examples, ARC-riddle structure, with function name generation as an explicit target
- Multi-task integration: arithmetic code gen + boolean expression eval + PCFG tasks in JSON format
- Cellular automata and mathematical patterns: CA tasks, equation-generated boards, repair-type riddles

![[2506.14276v2_p19_1.jpeg|600]]
*Figure 7: Gallery of synthetic ARC-style riddles used in pre-training: symmetry repair, noise-robust completion, fractal growth, core-concept generalization, area repair, and cellular automata evolution.*

**Framework-generated data:** ARC_gym [67] for configurable riddle generation; IceCuber-based generation including solution graph prediction tasks.

**Augmented public ARC data:** ConceptARC with abstraction variations, RE-ARC (procedurally generated versions of the 400 official training tasks) added in early 2024 — the latter was particularly helpful for improving TTFT by increasing task-specific exposure.

> **Note:** The training mix is impressively diverse. The PCFG dataset with 100 string operations is a clever bridge between language structure and ARC-like pattern induction. The RE-ARC addition (procedurally generated variations of official training tasks) is interesting because it directly increases coverage of the actual task distribution — this is the data version of "sedimentation" they describe theoretically.

