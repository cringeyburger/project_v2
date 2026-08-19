# 02 · V0 — CDFM (Conditional Discrete Flow Matching)

## One-paragraph definition
A **bidirectional transformer denoiser**. The test input grid is **transported** toward the test output grid via a **discrete bridge** — each cell independently is at the source value with probability $1-t$ or at the target value with probability $t$. The model predicts the clean endpoint $x_1$ from a partially-transitioned bridge state $x_t$, conditioned on demo pairs and the test input. At inference, the denoiser is **iterated with input injection** until a fixed point (acceleration plateau).

## Naming honesty (slide-worthy)
- We started calling it **CDSF** (Conditional Discrete Schrödinger Flow).
- Renamed to **CDFM** because the Schrödinger framing was decorative.
- **What we actually use:** I²SB-style data-coupled flow matching — **mathematically equivalent to conditional masked diffusion**.
- We never used Sinkhorn, entropic OT, or DDSBM IMF. So we stopped pretending.

## Hyperparameter table
| Quantity | Value |
|---|---|
| Layers | 12 |
| Model dim $d$ | 512 |
| Heads | 8 |
| FFN | GeGLU, ×4 expansion |
| **Params** | **~50 M** |
| Vocab $|\mathcal V|$ | **16** (10 colours + 6 specials) |
| Sequence length ($k=3$ demos, 32×32 max) | **~8500 tokens** |
| $K_\text{max}$ inference iterations | 25 (V0) / 50 (later) |
| Optimizer | AdamW, peak LR $3 \times 10^{-4}$, cosine decay, $\beta_2 = 0.95$ |
| Training data | RE-ARC (procedural generators on 400 ARC-AGI-1 tasks) |

## Vocabulary breakdown ($|\mathcal V| = 16$)
- 10 ARC colours: `0..9`
- `<mask>`: placeholder for cells not yet predicted (used in $\hat x_0$ when input shape < output shape)
- `<pad>`: padding outside the actual grid
- `<row>`: row delimiter
- `<grid>`: separator between input and output within a demo pair
- `<demo>`: separator between demo pairs
- `<test>`: marker for test section

## Sequence layout (single sequence, bidirectional attention)
```
<demo> d1_in <grid> d1_out <demo> d2_in <grid> d2_out … <test> x_in <grid> x_t
```
- 2D RoPE inside each grid region.
- Standard 1D RoPE across the full sequence.
- AdaLN time-conditioning (DiT-style): $\text{AdaLN}(x; t) = (1+\gamma(t))\cdot \text{LN}(x) + \beta(t)$.
- Sinusoidal embedding of $t$, projected to per-block scale/shift.

## What V0 deliberately did **NOT** include (callout box)
- **No DDSBM, no Sinkhorn, no entropic OT.** Data coupling directly. (I²SB simplification.)
- **No explicit energy head.** Deferred → V7.
- **No Hopfield memory module.** Deferred → V1 (originally).
- **No test-time fine-tuning.** Deferred → V3.
- **No NVARC synthetic data.** Deferred → V4.

These are deferrals, not omissions — each is a separate axis we can turn on later.

## Memory budget (one stat block)
At $L=8500$, $d=512$, 12 layers, FP16, with **flash attention**:
- Model: ~100 MB
- Activations / sample (with flash + grad checkpointing): ~1–2 GB
- $B=32$ → peak ~40–64 GB → A100 80 GB or grad accumulation.
- **Flash attention is non-optional at this sequence length.**

## Slide takeaways
- V0 is **vanilla transformer + iterated denoising** — nothing exotic in the architecture.
- The **iteration loop is the whole story**: input injection makes the denoiser's prediction the next bridge step.
- All the interesting machinery is **deferred** to v1 → v7. V0 is the platform we add to.
