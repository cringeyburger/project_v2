# V0 — CDFM (Conditional Discrete Flow Matching)

## What V0 is, in one paragraph
A bidirectional transformer denoiser. The test input grid is "transported" toward the test output grid via a discrete bridge — each cell independently is at the source value with probability $1-t$ or the target value with probability $t$. The model predicts the clean endpoint $x_1$ from a partially-transitioned bridge state $x_t$, conditioned on demo pairs and the test input. At inference, the denoiser is iterated with **input injection** until a fixed point.

## Key components
- **Tokenized grids**: 16-token vocabulary (10 colors + 6 special: `<mask>`, `<pad>`, `<row>`, `<grid>`, `<demo>`, `<test>`).
- **Single sequence**: demos + test input + bridge state, all concatenated. Bidirectional attention everywhere.
- **2D RoPE** within each grid region; standard 1D RoPE across the sequence.
- **AdaLN time conditioning** (DiT-style) — sinusoidal embedding of $t$, projected to per-block scale/shift.
- **Bridge conditional** is closed-form (per-cell Bernoulli). One-line sampling.
- **Training objective**: cross-entropy of $x_1$ given $(x_t, \mathcal{D}, x_\mathrm{in}, t)$. Uniform $t \sim U(0,1)$.
- **Inference**: iterate denoiser; advance bridge per-cell using model's predicted endpoint as the target; halt on **acceleration plateau** (not step-norm).

## V0 hyperparameters
| Quantity | Value |
|---|---|
| Layers | 12 |
| Model dim $d$ | 512 |
| Heads | 8 |
| FFN | GeGLU, ×4 expansion |
| Params | ~50M |
| Vocab | 16 |
| Sequence length ($k=3$ demos, 32×32 max) | ~8500 |
| $K_\mathrm{max}$ inference iterations | 25 |
| Optimizer | AdamW, peak LR $3 \times 10^{-4}$, cosine decay |
| Training data | RE-ARC procedural generators |

## What we deliberately did NOT do in V0
- **No DDSBM, no Sinkhorn, no entropic OT.** We use data coupling directly. This is the I²SB simplification.
- **No explicit energy head.** Defers V7.
- **No Hopfield memory module.** Defers V1 (originally — now v1 has shifted away from Hopfield).
- **No test-time fine-tuning.** Defers V3.
- **No NVARC synthetic data.** Defers V4.

These are deferrals, not omissions. Each is a separate axis we can turn on later.

## V0 5k-step results
| Metric | Value |
|---|---|
| Per-$t$ loss (10 bins, $t=0$→$t=1$) | 1.186 / 1.045 / 0.788 / 0.336 / 0.395 / 0.395 / 0.552 / 0.337 / 0.153 / 0.069 |
| **Pass@1** on ARC-AGI-1 (40-puzzle slice) | **0/40 (0%)** |
| **Cell accuracy** | **83.1%** |
| Loss curve | Clean ~90 → ~19; gradient norms bounded |

## What the 5k checkpoint tells us
- Loss shape is **healthy** — broadly monotonic in $t$, lowest near the clean endpoint, highest near the source. The denoiser is learning.
- Cell accuracy 83% vs random 6% → **the model has learned grid structure**.
- Pass@1 = 0% → **errors are correlated**. One wrong cell kills exact match. Cell-level loss is fighting against rule learning.
- This is consistent with "model learning structure but not rules yet" at 5k steps. **Not a death sentence**, but a clear signal: per-cell loss is the wrong objective for *rule* learning. v1 needs to address this.

## One bug we had to fix in V0 inference
The `solve()` loop had:
```python
still_src = (x != MASK_VAL) & (x == x_hat_0)
```
The `(x != MASK_VAL)` clause prevented `<mask>` cells from ever flipping during inference, which broke shape-change puzzles entirely (any extension positions stayed `<mask>` forever).
Fix:
```python
still_src = (x == x_hat_0)
```

## Honest naming note
We initially called this CDSF (Conditional Discrete Schrödinger Flow). The Schrödinger framing was decorative — we never used Sinkhorn, entropic OT, or DDSBM IMF. The math we use is mathematically equivalent to **conditional masked diffusion with data coupling**. Renaming to CDFM (Conditional Discrete Flow Matching) was an act of admitting what the model actually is.
