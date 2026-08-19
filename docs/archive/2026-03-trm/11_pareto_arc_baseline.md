# pareto_arc: New Baseline Reference

**Repo:** `project_v2/pareto_arc/` (cloned from github.com/mvakde/mdlARC)
**Result:** 44% on ARC-AGI-1 public eval
**Cost:** ~$0.67 (2hrs on a 5090 / ~20min on H100)
**Parameters:** 75M

---

## Architecture: TinyTransformer

A standard autoregressive transformer with a few targeted innovations.

**Core config (medium/high preset):**
- `d_model`: 768
- `n_heads`: 12
- `d_ff`: 3072 (4× expansion, SwiGLU gated)
- `n_layers`: 8
- `vocab_size`: 14 (digits 0–9 + `<start>`, `<next_line>`, `<input_output_separator>`, `<end>`)
- `max_seq_len`: 1863 tokens
- `num_examples`: 1280 (task-specific embeddings)
- `num_dihedrals`: 8

**Embedding scheme (summed, not concatenated):**
```
hidden = token_emb(token) + example_emb(task_id) + dihedral_emb(dihedral_idx)
```
Every token carries a task identity signal and a geometric transform signal from the start.

**3D RoPE (key innovation):**
Instead of 1D position indices, every token gets a `(x, y, z)` coordinate:
- `x, y`: actual grid column/row (clamped to grid dims)
- `z`: semantic zone:
  - 0 = `<start>` token
  - 1 = inside input grid
  - 2 = inside output grid
  - 3 = transitional tokens
  - 4 = `<end>` token

RoPE is applied with these 3D coordinates — the model sees grid geometry directly via positional encoding rather than learning it from data alone. Positions are precomputed on CPU with Numba JIT.

**Attention:**
Two paths depending on availability:
- Flash-Attention varlen (packed sequences, no padding waste)
- PyTorch SDPA (fallback)

Post-norm: RMSNorm → Attention → residual → RMSNorm → FFN → residual.

**FFN:** SwiGLU gated — `out = linear(hidden) * SiLU(gate(hidden))` — standard modern choice.

---

## Data Representation

Grids are tokenized row-by-row, with `<next_line>` inserted after each row:
```
<start> [row0_tokens] <next_line> [row1_tokens] <next_line> ... <input_output_separator> [output_row0] <next_line> ... <end>
```

Training trains on the full sequence autoregressively, but loss is split:
- **input_loss**: predicting the input grid tokens
- **output_loss**: predicting the output grid tokens (the task objective)

Optimization focuses on output_loss. input_loss is logged but not the primary gradient signal.

---

## Data Augmentation: Dual-Axis

**Axis 1 — Dihedral symmetry (8 transforms):**
All 8 symmetries of the square (4 rotations × 2 flips) are precomputed for every input-output pair. At training time, a random dihedral is selected per sample. This is exact — the precomputed dihedral variants are stored in `tokens_by_dihedral`.

**Axis 2 — Color permutation (N variants):**
For each task, the set of colors that appear in training inputs is identified. Random permutations of those colors are applied to tokens. Duplicate sequences are deduplicated. This generates up to 8×N augmented variants per training example.

**Test-Time Augmentation (TTA) + AAIVR voting:**
At inference, multiple augmented predictions are generated per test pair. Inverse transforms are applied (undo the dihedral + color permutation) to normalize all predictions back to original space. Candidates are ranked by frequency. Top-2 are submitted as attempt_1 and attempt_2.

---

## Training

**Optimizer: NorMuon (Muon + AdamW hybrid)**
- Linear layer weights → Muon: Newton-Schulz orthogonalization (5 iterations), momentum 0.95, LR ~1.66e-3
- Everything else (embeddings, norms, biases) → AdamW, LR 3e-4

Muon is applied to 2D matrices only (linear layers). The orthogonalization step normalizes the gradient's spectral structure before applying momentum, which stabilizes training without needing LR warmup for linear weights.

**Differentiated weight decay:**
- Core linear weights: decay=0.1
- Attention layers: decay=0.01
- Embeddings: decay=0.01
- Norms/biases: no decay

**Schedule:**
2% warmup → flat → decay starting at 80% of training.

**Batch:** 32 sequences, variable-length packed (Flash-Attention varlen avoids padding waste). Gradient clipping at 1.0.

**Epochs:** ~240 for medium/high preset (~76,800 gradient steps on 1280 train tasks × 8 augments).

---

## Key Points vs TRM

| Dimension | TRM | pareto_arc |
|---|---|---|
| Parameters | 7M | 75M |
| ARC-AGI-1 | 45% | 44% |
| Architecture | Tied-weight recurrent | Standard autoregressive transformer |
| Positional encoding | Learned or RoPE (1D) | 3D RoPE (x, y, semantic_z) |
| Augmentation | Not primary focus | Dual-axis (dihedral × color), 8×N variants |
| Task conditioning | `puzzle_emb` (per-puzzle, sparse) | `example_emb` + `dihedral_emb` (dense, summed into every token) |
| Test-time | Single pass | AAIVR voting over augmented variants |
| Optimizer | AdamW (adam-atan2 variant) | NorMuon |
| Inference | Autoregressive, fixed K steps | Greedy autoregressive |
| Compute cost | ~3 days / 4×H100 (ARC-AGI-1) | 2hrs / 1×5090 |

TRM is 10× smaller than pareto_arc but achieves slightly higher accuracy on ARC-AGI-1. pareto_arc's edge is dramatically lower compute cost and training time.

---

## Codebase Map

```
pareto_arc/
  src/
    common.py         — vocabulary, tokenization, 3D position computation, dataset/dataloader
    tinytransformer.py — model definition (TinyTransformerConfig, TinyTransformer, attention, FFN)
    train.py          — NorMuon optimizer, training loop, checkpointing
    evaluate.py       — inference (batched_greedy_generate), AAIVR voting, submission building
    build.py          — dataset construction, augmentation, collation
  run_script.py       — entry point; defines low/medium/high presets and orchestrates train+eval
  dataset_building_scripts/ — download and preprocess ARC tasks
```
