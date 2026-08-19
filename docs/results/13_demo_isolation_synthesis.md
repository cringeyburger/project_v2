# 13 · Phase 1 synthesis — demo isolation is the root cause

## The single-line claim (use as section closer)
> **TRM does not do in-context few-shot learning.** Each batch element is **one input grid + one output grid**. Demo pairs and test pairs are **separate rows**. The model **never** sees multiple demo pairs concatenated as context.

The puzzle embedding is the only place rules live → fast memorisation, no compositional generalisation.

---

## Failure breakdown (already covered, here for the synthesis slide)
| Cause | Count | Fix |
|---|---|---|
| Weight generalisation | 24 / 40 (60 %) | In-context demos |
| Rule representation | 9 / 40 (22.5 %) | In-context demos (induction replaces memorisation) |
| Solved | 6 / 40 (15 %) | — |
| Mixed | 1 / 40 | — |

## Architecture priorities locked at the end of Phase 1
| # | Priority | Addresses |
|---|---|---|
| 1 | **Demo pairs in-context** (highest) | 60 %+ of failures directly |
| 2 | RSM final-step loss | Step-1 answer corruption · compatible with manifold-traversal dynamics |
| 3 | Token-level ACT | Per-position halt · no magnitude warning means freeze |
| **NOT** | Memory banks · runtime $z_H$ constraints | SuRe tried this · plateaued |

## SuRe — the failed improvement attempt
- Evolved TRM v1 → v9.2 trying physics-informed gating (cosine alignment between velocity and force) and momentum.
- Conceptually described as "Coconut + Superposition" but **never properly implemented either.**
- Always single-hypothesis. The y/z split in v2 is a mild Coconut approximation but single-state, not multi-hypothesis.
- **Failure pattern shared by all v1 – v9.2:**
  - Faster initial convergence than TRM (loss drops quicker early on).
  - Plateaus and gets stuck.
  - **No SuRe variant ever outperformed TRM** on final accuracy.
- Locked in one basin, no mechanism to explore alternatives.

## Master architecture brief at end of Phase 1 (precursor to V0 CDFM)
- **Sequence:** `[demo pairs | test_in | THINK_1..K | test_out_MASK]`
- Bidirectional transformer + K THINK tokens (latent continuous thoughts).
- **Progressive curriculum** (Coconut-style, replacing demo pairs not reasoning steps).
- **Verification loss:** reconstruct removed demo outputs from THINK tokens (prevents passenger THINK tokens).
- Masked parallel output prediction (MaskGIT-style); diffusion deferred.
- RSM stochastic scheduling in final curriculum stage only.
- Scale: 7 M → 50–100 M if needed. No hard constraint.
- **Eval:** train on N puzzles, test on **M unseen** puzzles (zero-shot). Even 10–20 % = breakthrough.

## Why this matters for the slides
This is the bridge slide between Phase 1 (TRM diagnosis) and Phase 2 (in-context architecture EXP C v6 / v6b / novel-eval). Use as a section divider.

## Quotable
> "All experiments → **one root cause: demo isolation**."
>
> "TRM doesn't fail to *learn* the rule. It fails to *apply* it to a new grid."
