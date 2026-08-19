# 01 · The problem — ARC-AGI

## What ARC is (one slide)
- **Few-shot rule induction on grid puzzles.** Each puzzle ships **3–5 demonstration `(input, output)` pairs** + 1 test input.
- Goal: predict the test output **exactly** (pixel-perfect). Pass@1 = exact grid match.
- Each puzzle has a **hidden program** (the rule) — given only through the demos.
- Grids vary in size; up to 10 colours; output shape can differ from input shape.

## Why it's hard (one slide)
- The "rule" is a **program**, not a vector. **Combinatorial hypothesis space.**
- Few demos (typically 3) → pure ICL with no fine-tuning fails almost everywhere.
- Errors are **correlated** — one wrong cell usually kills the whole object → no exact match → pass@1 = 0.
- ARC-AGI-2 is much harder than ARC-AGI-1; distribution shift kills naive transfer.

## Scoreboard — the numbers that constrain us
| System | ARC-AGI-1 | ARC-AGI-2 | Notes |
|---|---|---|---|
| ARC-AGI-2 SOTA (best public) | — | **≈ 30 %** | Multi-month effort · synthetic data + TTFT + ensembling |
| Pure transformer, no TTFT | low | **≈ 0 %** | ICL alone does **not** solve this |
| BARC (program synthesis) | **22 %** | **0.8 %** | Distribution coverage matters more than architecture |
| NVARC AR + 103 K synthetic | strong | strong | Synthetic data dominates over architecture |
| TRM (our earlier baseline, 7 M params) | **45 %** | **8 %** | Recurrent thinking · per-puzzle embedding |
| Pareto-ARC (75 M params) | **44 %** | — | $0.67 inference cost; 3D RoPE + dual-axis aug |

Every system that gets > 5 % on AGI-2 uses **test-time fine-tuning (TTFT).**

## What this means for our design (must-cite slide bullet)
- **Data > architecture in this regime.** We can't out-architect a data deficit.
- We use **RE-ARC** procedural generators on the 400 ARC-AGI-1 tasks (50 K–100 K puzzles).
- TTFT is **deferred (V3)**. It's not the architecture question; it composes with whatever we build.
- **We are not aiming for SOTA.** We are aiming for a **novel architectural mechanism for few-shot rule induction**, with ARC as the testbed.

## The architectural question we're trying to answer
> **Vanilla transformers don't solve ARC. What architectural mechanism would let a model induce composite rules from a few demos and apply them to new inputs?**

This single sentence is the whole reason for V0/V1. Use it as a hero slide quote.

## Image suggestion
- A 3×3 ARC puzzle grid (input/output pairs) — `analysis/results/exp3_flow_matching_v2/arc1/puzzle_d2abd087/grids.png` is good (3 demos, shows shape change + colour rule)
- Already copied to `../../ (deck lives outside this repo)arc_puzzle_grids.png`
