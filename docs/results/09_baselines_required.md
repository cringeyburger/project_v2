# 09 · Required baselines — part of V0, not afterthoughts

These two baselines must be built **alongside** CDFM V0, not after. Without them, any CDFM result is uninterpretable.

## Baseline A — Vanilla transformer (single pass)
- Same architecture, same parameter count, same training data.
- Input: full sequence with demos + test input. Output: test output **in one forward pass**.
- **No iteration. No bridge.**
- This is the **ICL-only** baseline.
- **Diagnostic question:** if CDFM doesn't beat this, **iteration adds nothing.**

## Baseline B — Masked diffusion (noise-to-data)
- Same architecture and iteration scheme as CDFM, but the bridge starts from **uniform noise** over $\mathcal V$ rather than from $\hat x_0$.
- **No data coupling** — the source is not the test input.
- **Diagnostic question:** if CDFM doesn't beat this, **data-to-data coupling adds nothing over standard masked diffusion.**

All three share the **same transformer backbone and training infrastructure**. Marginal implementation cost is low; interpretive value is high.

---

## Interpretation table (the slide-of-record)
| Result | Conclusion |
|---|---|
| Baseline A ≈ Baseline B ≈ CDFM | Iteration sufficient · flow framing irrelevant |
| CDFM > Baseline A ≈ Baseline B | Data coupling irrelevant · iteration matters |
| CDFM ≈ Baseline B > Baseline A | Masked diffusion sufficient · data-to-data coupling irrelevant |
| CDFM > Baseline B > Baseline A | **Data coupling + iteration both contribute** |

This 4-row table is the single most slide-able artifact in the project. It's the "what would falsify your work?" answer made concrete.

---

## Slide hooks
- **Section title:** "How would we know if CDFM is doing anything?"
- **Visual:** three boxes (A, B, CDFM) with arrows into the interpretation table.
- **Quote slide:** "*Marginal implementation cost is low. Interpretive value is high.*"
