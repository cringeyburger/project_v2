# 10 · TRM diagnosis — overview of Phase 1 (EXP 3 – EXP 9)

This is **prior work** that motivated CDFM. Use as background section.

## What TRM is
- **Tiny Recursive Reasoning Model** — 7 M parameters, tied-weight recurrent transformer.
- Two latent states: $z_H$ (slow, 916×D) · $z_L$ (fast, 916×D).
- Sequence: `[puzzle_emb (16 tokens) | input_grid (900 tokens)]` = **916 tokens**, bidirectional + RoPE.
- $H_\text{cycles} = 3$, $L_\text{cycles} = 6$, $L_\text{layers} = 2$ → **36 transformer passes per ACT step**.
- ACT max 16 steps → **up to 576 transformer passes per inference**.
- Loss: $\ell_\text{lm} + 0.5 \cdot \ell_{q\_halt}$ (BCE on `q_halt > 0` predicting whether the answer is correct).
- **Per-puzzle embedding** is the rule storage. `puzzle_emb_lr = 1e-2` — 100× the main lr → fast memorisation.
- At eval the embedding is frozen.

## TRM scoreboard
| Benchmark | Score |
|---|---|
| Sudoku-Extreme | strong |
| Maze-30×30-Hard | strong |
| **ARC-AGI-1** | **45 %** (state-of-art for 7 M params) |
| **ARC-AGI-2** | **8 %** |

## The Phase-1 experiment list (used in earlier slides)
| # | Title | One-line finding |
|---|---|---|
| EXP 1 + 2 | ACT step curve (base / aug) | step 1 does 96 % of the work — recurrence is idle |
| EXP 3 | q_halt per-puzzle | q_halt is a stability detector, not a correctness detector |
| EXP 4 | q_halt precision/recall | global AUROC 0.90 is misleading (between-puzzle) |
| EXP 5 | Step 0 baseline | step 0 → 35 % token / 0 % exact, step 1 → 77 % / 10 %, step 16 → 79 % / 12.5 % |
| EXP 6 | Demo vs test | **24/40 weight-gen failure (60 %)** |
| EXP 7 | $z_H$ change magnitudes | no fixed points · three regimes (wrong fixed pt · constant-amp limit cycle · correct manifold) |
| EXP 8 | Embedding ablation | **37/40 puzzles need correct embedding** |
| EXP 9 v2 | Active manifold | top-50 / 512 dims = **17.4 % of activity** · zero ablation effect on every puzzle |

## Master synthesis (what unifies all 7 experiments)
> All experiments → one root cause: **demo isolation.**
>
> Each batch row is one input + one output grid. The model never sees demo pairs concatenated as context. The "rule" has nowhere to live except a frozen embedding.

| EXP | What it found | Why demo isolation explains it |
|---|---|---|
| EXP 5 | Recurrence is idle | No error signal between steps · because no demo context |
| EXP 6 | Weight gen fails | Weights generalise from 5 grids · too few · because no demo context |
| EXP 3 + 4 | q_halt = stability not correctness | No demo to compare against |
| EXP 7 | Dynamics don't converge | $z_H$ cycles in wrong-rule space · no anchor signal |

This is the bridge from TRM analysis into the V0/V1 design space.

## Plot to embed
- `analysis/results/arc_step_curve/step_curve_base.png` (the flat curve at step 4 → step 16) — **already copied** to `../../ (deck lives outside this repo)trm_step_curve.png`.
