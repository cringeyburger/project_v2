# 12 · EXP 5 / 7 / 9 — TRM dynamics (no recurrence, no manifold)

## EXP 5 · Step 0 baseline — "**One step does 96 % of the work**"
| Step | Token acc | Exact acc |
|---|---|---|
| 0 (H_init) | 35 % | 0 % |
| 1 | 77 % | 10 % |
| 16 | 79 % | 12.5 % |

- 15 extra steps × 36 transformer passes each → **+ 1.5 pp**.
- **No error signal between steps.** Self-correction only fires when the rule can be derived from the test input alone (rare). For demo-dependent rules, **recurrence is idle**.

## EXP 7 · $z_H$ change magnitudes (Frobenius norm, per step)

### Step 1 Frobenius = ∞ (numerical)
- $H_\text{init} \to z_H^{(1)}$ is an **extremely large jump**. Confirms EXP 5: step 1 does the lifting.

### Three behavioural regimes (replaces the naive "fixed-point" picture)
| Regime | Example | Pattern |
|---|---|---|
| Wrong fixed point | `0d3d703e` base, stuck at 60 % | Frobenius monotonically decreases 549 → 5 over 16 steps · token acc EXACTLY 60 % at all steps |
| Constant-amplitude limit cycle | `0d3d703e` aug | Frobenius **constant** at 110–115 for late steps · token acc oscillates 0.60 / 0.55 alternating |
| Correct-answer manifold | `4258a5f9` base | Step 4 (first exact = 1) Frobenius = 217, **larger** than step 3 (80) — convergence is a **state jump**, not settling. After convergence: $z_H$ keeps moving (5–18 / step) but stays correct |

- **TRM does NOT converge to fixed points** even for solved puzzles.
- For `62c24649`: corruption step has *smaller* Frobenius than the preceding correct step → **change magnitude does not predict corruption**.

## EXP 9 v2 · Active manifold — "**No sparse causal manifold**"

### Headline
- **Top-50 / 512 dims = 17.4 %** of total activity.
- **Mean fraction of total activity in top-50 dims: 0.198** (per puzzle); min 0.136, max 0.266.
- **Mean pairwise top-50 overlap across puzzles: 0.316.**

### Causal ablation (zero the top dims)
- Variant A — zero carry between steps 2–16 → **0 effect on any of 40 puzzles**.
- Variant B — patch `H_init[zero_dims] = 0` so step 1 is also ablated → **0 effect on any of 40 puzzles**.
- 36 transformer passes per step compute the correct answer from the **remaining 462 dims alone**.

### Idiosyncratic dim usage (solved puzzles)
| Puzzle | Top-3 dims | Overlap with global top-50 |
|---|---|---|
| `f2829549` | 191 / 92 / 485 | 0.140 |
| `49d1d64f` | 111 / 248 / 190 | 0.100 |
| `8be77c9e` | 79 / 497 / 353 | 0.120 |
| `4258a5f9` | 44 / 68 / 40 | 0.600 |
| `aabf363d` | 63 / 33 / 81 | 0.260 |
| `3618c87e` | 182 / 67 / 63 | 0.460 |
| `62c24649` | 450 / 330 / 434 | 0.360 |

- **Solved overlap with global top-50: 0.291.** Each solved puzzle uses a **unique memorisation niche.**
- **Unsolved overlap: 0.522** — they cluster on shared "confused" dims (especially **dim 68**, top-3 for ~70 % of unsolved puzzles).

## Slide structure
- **Slide A — step curve** (already in deck): the 96 % line + numbers.
- **Slide B — three regimes table** (wrong FP / limit cycle / correct manifold) with one example each.
- **Slide C — sparse manifold table**: top-50 dims, 17.4 % activity, **zero effect on 40/40 puzzles** as the headline number.
- **Slide D — idiosyncratic dims**: 7-row solved-puzzle table with their top-3 dims (visualises "memorisation niches").

## Punchy one-liners
> "TRM is a **one-step memoriser with a per-puzzle lookup table.**"
> "**No persistent reasoning substrate** at any step."
> "Solved puzzles use **idiosyncratic dims** — each is a unique memorisation niche."
