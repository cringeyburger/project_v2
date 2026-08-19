# 14 · EXP C — the in-context rebuild (v5 → v6 → v6b → novel eval)

This is the **arc of the rebuild attempt** — the architecture that came **before** CDFM and motivated the V0 spec.

---

## EXP C v5 · Two-stage curriculum (text → grid warm-start)
- **Stage 0** (text format, 42 tokens): converged at step ≈ 6500 · exact = **0.984**.
- **Stage 1** (grid format, warm-started): **0 % exact throughout 30 K steps. FAIL.**
- Attention diagnosis: `content_std = 0.0149` immediately after Stage 0 (genuine transfer!) → collapses to 0.0007 by step 5 K → 0.0003 by step 10 K. **Model forgets the warm-start, falls back to uniform attractor.**
- **Conclusion:** format gap too large. Phase 2 must stay in grid format throughout.

---

## EXP C v6 · Cold-start on real ARC (40 puzzles, 50 K steps) — **STRONG PASS**

### Headline
| Step | Loss | Exact |
|---|---|---|
| 1 K | 2.04 | crossed `ln(10)` floor |
| 10 K | 0.20 | **0 %** |
| 15 K | — | **26.5 %** |
| 29 K | — | **98.5 %** |
| 43 K + | ≈ 0 | **100 %** (all 40 puzzles) |

- **Below `ln(10)` floor at step 1 K** — vs v4 random permutations which **never** crossed floor in 960 K tasks.
- **All 40 puzzles solved at 100 %**, including:
  - `0d3d703e` (colour permutation — TRM type-3 oscillation, never solved)
  - `007bbfb7` (fractal tiling — TRM near-miss plateau)
- Sequences up to **3260 tokens**.

### Why v6 works but v4 didn't
- ARC has **structural regularity** (rotation · colour replace · flood fill) that transfers across puzzles.
- Random permutations are **independent islands** — no transfer.

### What v6 proves
1. **Stage 0 in-context architecture is viable** — 3.16 M tasks → 100 %.
2. **Demo isolation IS the root TRM failure** — the same rule types TRM couldn't crack are trivial here.
3. **Cold-start works** for structured tasks; curriculum only needed for unstructured ones.

### Caveat
- This is **Stage 0**: same 40 puzzles at train and eval (just different colour perms). **NOT generalisation to unseen puzzles.**

---

## EXP C v6b · THINK-token analysis

### v6b architecture
- Sequence: `[demo_1..n | removed_demo_in | THINK_1..K | removed_demo_out_MASK | test_in | test_MASK]`
- Progressive curriculum: last 2 demos removed · K = 16 THINK tokens.
- **Verify loss** (λ = 0.5): CE on removed-demo-out MASK positions → forces THINK to read removed demos.

### Are THINK tokens doing real work?
| Variant | test_exact | MASK→THINK | THINK ablate Δ |
|---|---|---|---|
| v6b · no bottleneck | **97.75 %** | 5.7 % | -0.731 |
| v6b · no THINK at all | **99.75 %** (HIGHER) | — | — |
| v6b · bottleneck (forced route) | **77.5 %** | **30.6 %** | -0.85 |

### The free-flow finding
- Without a bottleneck, THINK tokens are **vestigial** — model routes around them via direct demo attention.
- Puzzle `97999447`: 95 % WITHOUT THINK vs 0–30 % WITH THINK. THINK actively hurts it.

### Verify-loss limitation
- **Verify loss forces THINK to READ demos**, but **nobody forces output to READ FROM THINK**.
- THINK is a pass-through, not a bottleneck.

### Bottleneck variant — structural mask
- Block MASK rows from all demo positions. Only allowed route: MASK → THINK.
- MASK→THINK jumps from **5.7 % → 30.6 %** (mechanical bottleneck working).
- THINK→demo: 20.5 % into removed_demo_out (THINK is reading the right content).
- Test exact: 77.5 % at 30 K steps · curve still rising · 21/40 at 100 % · 6 at 0 %.

---

## EXP C Novel Eval — **complete failure** (the brutal slide)

### Setup
- Bottleneck architecture, trained from scratch on **30 puzzles**.
- Cold eval on **10 held-out puzzles** never seen during training.
- Pass criterion: any nonzero `held_exact`.

### Held-out puzzles (10)
`0d3d703e · aabf363d · 49d1d64f · 62c24649 · 007bbfb7 · 41e4d17e · 57aa92db · b548a754 · 08ed6ac7 · 54d9e175`

### Results
| Metric | Value |
|---|---|
| `held_exact` at every checkpoint (2 K → 100 K, 50 evals) | **0.0** |
| `held_tok` | 0.37–0.40 — **flat** |
| `train_exact` from step 72 K | 1.0 (loss ≈ 1e-5) |
| Canary `0d3d703e` | **0.0** the entire run |

### Attention at step 100 K
- MASK→demo = 0.0 (enforced)
- MASK→THINK = 20.6 %
- THINK→demo = 77.6 %
- **The information pathway MASK ← THINK ← demo is mechanically active. But held_exact is still 0.**

### Diagnosis
> The THINK bottleneck routes information correctly but produces **puzzle-specific lookup representations**, not transferable rule representations.
>
> Training puzzle memorisation and held-out generalisation are **fully decoupled**.

### Distinction from v6 Stage 0
- v6 (40-puzzle, 100 % exact) was memorising same puzzles under different colour perms — rule application was already in the weights.
- Novel eval asks for **true rule induction**.
- **This architecture does not do true rule induction.**

---

## What survives into V0 CDFM
- The **in-context** structure (demos in sequence with test).
- The **iterated denoising** loop with input injection.
- The **MaskGIT-style parallel output prediction** (no autoregression).
- The deferred items (TTFT · NVARC data · explicit energy) → V3 / V4 / V7.

What got dropped: the THINK-token bottleneck. The verify loss didn't force the output to depend on THINK — it just forced THINK to read demos. We needed a different forcing function — that's what CDFM's bridge dynamics provide.
