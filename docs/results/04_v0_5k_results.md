# 04 · V0 — 5 K-step results

## Headline numbers (one slide)
| Metric | Value |
|---|---|
| **Pass @ 1** on ARC-AGI-1 (40-puzzle slice) | **0 / 40 (0 %)** |
| **Cell accuracy** | **83.1 %** |
| Loss curve | clean ~90 → ~19 |
| Gradient norms | bounded |
| **Cell acc vs random baseline (1/16 = 6.25 %)** | **+77 pp** |

## Per-$t$ loss (10 bins, $t = 0 \to t = 1$)
| Bin (t ≈) | 0.05 | 0.15 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|
| Loss | 1.186 | 1.045 | 0.788 | 0.336 | 0.395 | 0.395 | 0.552 | 0.337 | 0.153 | 0.069 |

- **Highest loss near $t \approx 0$** (most ambiguous source).
- **Lowest near $t \approx 1$** (nearly clean — easy reconstruction).
- Broadly monotonic in $t$ — denoiser is learning the right shape.

## What the 5 K checkpoint tells us (slide bullets)
- Loss shape is **healthy** — broadly monotonic, lowest near clean endpoint.
- Cell accuracy 83 % vs random 6 % → **the model has learned grid structure**.
- Pass @ 1 = 0 % → **errors are correlated**. One wrong cell kills exact match. **Cell-level loss is fighting against rule learning.**
- Consistent with "model learning structure but not rules yet" at 5 K steps. **Not a death sentence, but a clear signal: per-cell loss is the wrong objective for *rule* learning.** v1 needs to address this.

## The diagnostic implication for v1
- v1 must either change the **objective**, the **representation**, the **cross-demo information flow**, or all three.
- One wrong cell killing pass @ 1 is the symptom; the disease is that the model thinks cell-by-cell while ARC rules think **object-by-object**.

## V0 success / failure criteria (locked at design time)
**V0 succeeds if:**
- Trains stably (loss decreases, no divergence, gradient norms bounded) ✓
- Endpoint-only probe passes (trivial reconstruction at $t=1$) ✓ (loss 0.069 at the highest bin)
- **Iteration helps** (Prediction 1) — TBD at 100 K / 500 K
- **Any pass @ 1 > 0** on ARC-AGI-1 eval — currently 0 / 40 ✗

**V0 fails if:** training diverges · no better than chance on endpoint · iteration hurts · pass @ 1 = 0 after 500 K steps.

We're at 5 K, so the pass @ 1 = 0 isn't yet a fail — the test is at 500 K.

## Slide hooks
- **Big number slide:** "**0 / 40**" pass @ 1 vs "**83 %**" cell accuracy — the gap is the whole talk.
- **Per-$t$ bar chart slide:** the loss-by-bin table above plotted as a bar chart with annotation "highest where it should be (near source), lowest at endpoint".
- **Quote slide:** "Per-cell loss is the wrong objective for rule learning."
