# 11 · EXP 6 — Demo vs Test accuracy (the smoking gun)

**Method.** For each of 40 puzzles, run inference on **5 training demo grids** vs **1 test grid**. Same puzzle identifier (same embedding) for both. Difference is purely **input-grid content** (spatial generalisation).

## Verdict counts (the four-card slide)
| Verdict | Count | What it means |
|---|---|---|
| **WEIGHT_GENERALIZATION_FAILURE** | **24 / 40** | Demo solved · test 0 % |
| RULE_REPRESENTATION_FAILURE | 9 / 40 | Demo ~0 % · test 0 % |
| BOTH_SOLVED | 6 / 40 | Demo & test ≥ 1 |
| MIXED | 1 / 40 | demo 0.67, test 1.0 (62c24649 only) |

**Primary bottleneck = weight generalisation (60 % of failures), NOT embedding capacity.**

## The 10 puzzles with **demo = 100 %, test = 0 %** (perfect training overfitting)
`2281f1f4 · 4be741c5 · 28bf18c6 · 3bdb4ada · e48d4e1a · aedd82e4 · f8c80d96 · 97999447 · 3906de3d · a87f7484`

For these, the model **can** apply the rule to training grids but fails on the test grid. Weights memorised "how to apply rule to **these 5** specific grids", not the general rule.

## The 6 BOTH_SOLVED puzzles
`f2829549 · 3618c87e · aabf363d · 8be77c9e · 49d1d64f · 4258a5f9`

These are the **embedding-independent** ones (per EXP 8): weights solve from input alone.

## RULE_REPRESENTATION_FAILURE (9 puzzles, can't solve at all)
`b2862040 · 41e4d17e · d2abd087 · 54d9e175 · 7fe24cdd · 0d3d703e · a85d4709 · 08ed6ac7 · 6b9890af`

Includes `0d3d703e` — the **canonical TRM failure** (colour permutation). Demo & test both 0 %.

## Why it matters for v1 design
- **5 training examples per variant is too few to generalise weights.**
- **Fix:** in-context demos. Model sees test grid alongside demos at inference → can compare spatial patterns directly rather than relying on memorised weight patterns.
- This is **the** justification for V0/V1's all-in-context design.

## Slide format
- **Headline number:** 24 / 40 (60 %) weight-gen failure
- **Four-card row:** 24 · 9 · 6 · 1 with verdict labels
- **Annotated callout:** "10 puzzles with 100 % demo, 0 % test → perfect training overfitting"
- **Closing line:** "TRM doesn't fail to *learn* the rule — it fails to *apply* it to a new grid."
