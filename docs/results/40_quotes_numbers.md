# 40 · Quotes, numbers, and headline cards — the quick-reference deck

Single-source for every "big number" / "quote slide" candidate. **Use this as the deck builder's grab-bag.**

---

## Headline scoreboard (cover-card numbers)
| Statistic | Value |
|---|---|
| ARC-AGI-2 SOTA | **≈ 30 %** |
| Pure transformer, no TTFT, ARC-AGI-2 | **≈ 0 %** |
| BARC ARC-AGI-1 | **22 %** |
| BARC ARC-AGI-2 | **0.8 %** (a 27 × cliff) |
| TRM ARC-AGI-1 | **45 %** (7 M params) |
| TRM ARC-AGI-2 | **8 %** |
| Pareto-ARC ARC-AGI-1 | **44 %** ($0.67 cost) |
| ARChitects 2025 (final LB) | **21.67 %** |
| NVARC public LB | **27.64 %** (1st during competition) |
| NVARC after deadline | **29.72 %** |
| LongT5 + TTFT private test | **58 %** |
| **CDFM V0 5 K** — pass @ 1 | **0 / 40 (0 %)** |
| **CDFM V0 5 K** — cell accuracy | **83.1 %** |

---

## TRM diagnosis — number cards
| Statistic | Value |
|---|---|
| TRM step 0 → exact | **0 %** |
| TRM step 1 → exact | **10 %** |
| TRM step 16 → exact | **12.5 %** |
| Extra ACT steps (15 × 36 = 540 transformer passes) → improvement | **+ 1.5 pp** |
| Demo vs Test — weight gen failure | **24 / 40 (60 %)** |
| Demo vs Test — rule rep failure | **9 / 40 (22.5 %)** |
| Demo vs Test — both solved | **6 / 40 (15 %)** |
| Embedding ablation — puzzles needing correct emb | **37 / 40** |
| Active manifold — top-50 / 512 dims | **17.4 % activity** |
| Active manifold — causal ablation effect | **0** (on every puzzle) |

---

## EXP C v6 cold-start (hero number)
| Step | Loss | Exact |
|---|---|---|
| 1 K | 2.04 | crossed `ln 10` floor |
| 10 K | 0.20 | 0 % |
| 15 K | — | 26.5 % |
| 29 K | — | 98.5 % |
| **43 K +** | **≈ 0** | **100 % (all 40 puzzles)** |

## EXP C novel eval (the brutal number)
- `held_exact = 0.00` at every checkpoint, 50 evals, 100 K steps.
- `held_tok = 0.37–0.40` flat throughout.
- Canary `0d3d703e`: 0.00 the entire run.
- Train_exact = 1.00 from step 72 K.

---

## Representation experiments — comparison tables

### Combined Δ cell vs no-change baseline
| Method | ARC-1 | ARC-2 | Combined |
|---|---|---|---|
| EXP 3 v1 (58-dim) | +0.064 | +0.127 | +0.096 |
| EXP 3 v2 (29-dim) | +0.033 | +0.156 | **+0.101** |
| EXP 4 MLP | +0.048 | +0.131 | +0.090 |
| EXP 5 attn k=1 | +0.034 | +0.150 | +0.099 |
| EXP 5 attn k=3 | +0.003 | +0.156 | +0.088 |

**Hard ceiling at +0.10 Δ cell regardless of representation quality.**

### EXP 6 colour-only vs full-29
| Subset | Color-only | Full 29-dim |
|---|---|---|
| Color-perm (n=5) | **+0.067** | **−0.019** ← below baseline |
| Non-color-perm (n=13) | +0.133 | +0.148 |
| All valid (n=18) | +0.114 | +0.101 |

---

## Quotable lines (organise by topic)

### On the architectural question
> "Vanilla transformers don't solve ARC. **What architectural mechanism would let a model induce composite rules from a few demos and apply them to new inputs?**"

> "We are **not aiming for SOTA**. We are aiming for a **novel architectural mechanism for few-shot rule induction**, with ARC as the testbed."

> "Data > architecture in this regime. We can't out-architect a data deficit."

### On rules
> "Rules are not something we generate, induce, or compose. **Treat rules as fundamental.** The model only acts consistently with one — never *produces* one."

> "**No rule slot anywhere in the architecture.**"

> "Test should be an **active query**, not a passive reader."

> "The asymmetry is what makes the problem **ICL**, not just denoising."

### On methodology
> "Don't let theoretical-sounding lenses substitute for confronting actual problem structure."

> "Just because you reframed something, doesn't mean it works for any field. **You need to look at the maths.**"

> "**No paper's theory is doing the work for us.** We design, train, measure."

### On TRM and demo isolation
> "All experiments → **one root cause: demo isolation.**"

> "TRM doesn't fail to *learn* the rule. It fails to *apply* it to a new grid."

> "TRM is a **one-step memoriser with a per-puzzle lookup table.** No persistent reasoning substrate."

### On the EXP C novel-eval failure
> "The information pathway MASK ← THINK ← demo is mechanically active. **But held_exact is still zero.**"

> "Training puzzle memorisation and held-out generalisation are **fully decoupled**."

> "The architecture **does not do true rule induction.**"

### On per-cell representation
> "ARC rules are written at the **object level**. Per-cell representation + cell-level retrieval was always going to hit a ceiling."

> "Higher silhouette did not translate to better prediction. **The bottleneck is the prediction mechanism, not representation quality.**"

> "Colour change is the clean signal. Structural dims are grid-context-dependent noise."

### On V0 CDFM
> "We never used Sinkhorn, entropic OT, or DDSBM IMF. **So we stopped pretending.**" (CDSF → CDFM rename)

> "Per-cell loss is the **wrong objective for rule learning.**"

> "Iteration = rule refinement, not just bridge advancement."

### From the reference papers
> "Tokens are just vectors. … you can linearly combine token embeddings." — ARChitects

> "Synthetic data is the real lever. **Don't try to win by being smarter at inference — win by pre-training a model that has seen enough ARC-like patterns.**" — NVARC

> "Intelligence is the rate at which a learner turns its experience and priors into new skills." — Chollet 2019, cited by Search-Learn

> "What's needed is not just a pre-trained NN, but the **full deep learning paradigm: an untrained NN + an optimizer, active during inference**." — DL-for-ARC

> "**Do robotic policies truly need to be generated by sampling from random noise?**" — A2A FM

---

## Comparison-of-systems table (slide of record)

| System | Score (AGI-2) | Method | Key idea |
|---|---|---|---|
| ARChitects 2025 | 21.67 % | LLaDA-8B + soft-mask recursion | "Mask = improve" semantic exploit |
| NVARC | 29.72 % | Qwen3-4B + 1.78 M synthetic | Synthetic data as the lever |
| Search-Learn | 11.94 % (TTT base) | BARC + hindsight relabeling | Search-and-learn beats pure search |
| LongT5 + TTFT | 58 % priv test (AGI-1) | TTFT + AIRV | NN + test-time optimiser |
| A2A FM | (robotics, not ARC) | Data-coupled flow | Skip noise · transport from prior data |
| TRM | 8 % | 7 M recurrent + per-puzzle emb | Embedding-as-rule lookup |
| **CDFM V0 (us, 5 K)** | **0/40 pass @ 1, 83 % cell** | I²SB on discrete grids | **Open: where we land** |

---

## Three "headline number" hero slides

### Hero A — TRM is idle
> **96 %**
>
> One ACT step does 96 % of the work. Fifteen extra steps add **+1.5 pp**.

### Hero B — V0 5 K
> **0 / 40**
>
> Pass @ 1 on ARC-AGI-1.
>
> 83 % cell accuracy. The gap is the whole talk.

### Hero C — Novel eval
> **held_exact = 0.0**
>
> 100 K steps. 50 evals. Same number, every time.

---

## Acknowledgements / closing

- Reference work: ARChitects 2025 · NVARC 2025 · Search-Learn ARC25 · DL-for-ARC · A2A FM · Schrödinger Bridges textbook · Beyond Reward Margin · Boltzmann Drifting Sampler.
- Internal precedent: TRM (45 % AGI-1, 8 % AGI-2) · SuRe (failed v1–v9.2).
- Software: open-slide (this deck) · RE-ARC (procedural data) · flash-attn (V0 training).
