# Architecture & Models

## 1. TRM (Tiny Recursive Reasoning Model)

### State Space
TRM maintains two latent tensors across its recurrent steps, both of shape `(B, seq_len + puzzle_emb_len, hidden_size)`:
- **z_H**: The high-level state. This is where reasoning accumulates. The output logits and halting signal are read from z_H.
- **z_L**: The low-level state. It acts as a transient buffer that mixes input with z_H.

Both tensors are initialized from learned buffers (`H_init`, `L_init`) at the start of each new puzzle.

### The Recurrent Loop
The model runs `H_cycles` outer steps. Within each outer step, `L_cycles` inner steps update z_L, then one step updates z_H:

```
for H_step in range(H_cycles):           # default: 3
    for L_step in range(L_cycles):       # default: 6
        z_L = Block(z_L + (z_H + input_embeddings))   # inject input into z_L
    z_H = Block(z_H + z_L)              # inject z_L into z_H
```

**Critical detail:** Only the final H_step runs with gradients. All previous H_steps run under `torch.no_grad()`. The new carry (z_H, z_L) is always detached before being stored — so gradient flow is cut between outer steps. This is truncated BPTT with a window of 1.

**Why this structure:** z_L absorbs and mixes the input embedding with the current high-level state (z_H). It "translates" the high-level state into a per-token representation. z_H then reads from that refined z_L to update its global belief. The inner loop runs more times (6) than the outer (3), giving z_L more budget to do the mixing.

### Block Structure
Each block is a standard post-norm transformer layer:
```
hidden = RMSNorm(hidden + SelfAttention(hidden))   # or MLP-T for the ablation
hidden = RMSNorm(hidden + SwiGLU(hidden))
```

**Two variants:**
- **Attention variant**: Uses non-causal self-attention (bidirectional) with RoPE or learned positional encodings.
- **MLP-T variant** (`mlp_t=True`): Replaces self-attention with a transposed MLP — the sequence dimension becomes the hidden dimension and vice versa. This is a token-mixing MLP (like in MLP-Mixer), used to demonstrate that attention is not required for the recurrent optimizer to work.

**Tied weights:** The same Block instance is reused across all inner and outer steps. This is what makes TRM parameter-efficient — the block runs 3 × 6 = 18 times per puzzle, but there's only one set of weights.

### Input Representation
The input sequence has two parts:
1. **Puzzle embedding prefix** (`puzzle_emb_len = 16` tokens): A per-puzzle learned embedding (via `CastedSparseEmbedding`), reshaped into 16 tokens of hidden_size. Prepended to the sequence.
2. **Token embeddings**: Standard token IDs embedded into hidden_size, with positional encodings added.

The combined embedding is scaled by `√hidden_size` before injection.

**Puzzle embeddings** are zero-initialized and learned during training via a specialized `SignSGD`-based optimizer (`CastedSparseEmbeddingSignSGD_Distributed`) with high weight decay. They are sparse — only the embeddings for puzzles in the current batch receive gradient updates.

### Output Heads
Both heads read from z_H:
- **lm_head** (`hidden_size → vocab_size`): Applied to `z_H[:, puzzle_emb_len:]` — strips the puzzle prefix, produces logit distributions over tokens.
- **q_head** (`hidden_size → 2`): Applied to `z_H[:, 0]` — the *first* puzzle prefix token acts as a global summary token for the halt/continue decision. Outputs two scalars: `q_halt_logit` and `q_continue_logit`.

### ACT (Adaptive Computation Time)
The ACT wrapper runs the inner model in a loop, maintaining a carry across steps:
- Each call to the model is one "ACT step" (= one full `H_cycles × L_cycles` pass).
- The model halts a sequence when `q_halt_logit > 0` (during training). At eval, always runs to `halt_max_steps`.
- **Exploration**: With probability `halt_exploration_prob=0.1`, a random minimum number of steps (2 to halt_max_steps) is enforced before halting is allowed. This prevents premature convergence to a trivial "always halt early" policy.
- Halted sequences have their carry reset on the next puzzle, non-halted sequences carry state forward.
- `halt_max_steps = 16` — ACT can run up to 16 full `H_cycles × L_cycles` passes per puzzle.

### Default Config (Sudoku/Maze)
| Parameter | Value |
|---|---|
| hidden_size | 512 |
| num_heads | 8 |
| H_cycles | 3 |
| L_cycles | 6 |
| L_layers | 2 |
| halt_max_steps | 16 |
| halt_exploration_prob | 0.1 |
| puzzle_emb_ndim | 512 |
| puzzle_emb_len | 16 |

For **ARC-AGI**: H_cycles=3, L_cycles=4, L_layers=2, halt_max_steps=16 (4 GPUs for 3 days).

---

## 2. Training Details

### Loss
```
total_loss = lm_loss + 0.5 * (q_halt_loss + q_continue_loss)
```
- **lm_loss**: `stablemax_cross_entropy` — a numerically stable variant of cross-entropy using `s(x) = 1/(1-x)` for x<0, `x+1` for x≥0 as the softmax base.
- **q_halt_loss**: Binary cross-entropy on the halt signal. Target: 1.0 if this step's answer is correct enough to stop.
- Loss is scaled by `1/global_batch_size` before backward (not averaged inside the model), allowing explicit control over gradient magnitude with DDP.

### Optimizer
- **Model weights**: `AdamAtan2` (AdamW variant that uses `atan2` for the update step instead of dividing by a running variance estimate — more numerically stable). LR=1e-4, weight_decay=1.0.
- **Puzzle embeddings**: `CastedSparseEmbeddingSignSGD_Distributed` — sign-based SGD (update = -lr * sign(grad)) with weight decay 1.0. Gradients are allreduced across ranks before applying sign. Zero grad applied only to embeddings that appeared in the current batch.

**Note:** weight_decay=1.0 is very aggressive. This is intentional — the puzzle embeddings are expected to stay small (near zero) and the model is pushed toward low-norm solutions.

### EMA
An Exponential Moving Average copy of the model weights is maintained with `ema_rate=0.999`. At evaluation, the EMA copy is used instead of the live weights.

### LR Schedule
Cosine warmup schedule:
- Warmup for `num_warmup_steps` steps (linear ramp from 0 to base_lr)
- Then cosine decay from base_lr to 0 over the remaining steps
- One cycle (num_cycles=0.5), minimum ratio 0.0

---

## 3. HRM (Hierarchical Reasoning Model)

The HRM has *two distinct sets of weights* instead of TRM's one:
- **H_level** (`H_layers` blocks): Processes z_H, the high-level global state.
- **L_level** (`L_layers` blocks): Processes z_L, the per-token local state.

Loop:
```
for H_cycle in range(H_cycles):
    for L_cycle in range(L_cycles):
        z_L = L_level(z_L + z_H + input_embeddings)
    z_H = H_level(z_H + z_L)
```

This is the HRM from the original paper (the inspiration for TRM). TRM simplifies it by tying H_level and L_level to the same block.

---

## 4. Transformers Baseline

A standard single-level transformer. No z_L — just z_H processed through `H_layers` blocks in a single pass per ACT step. Used as an ablation to confirm that hierarchical recurrence (z_H/z_L coupling) is necessary.

---

## 5. SuRe (Successive Reasoning)

Documented separately in `06_sure_version_history.md`. Current version: v9.2, state tuple `(y, z, v)`, physics-informed momentum gating. **Status: did not outperform TRM.** All versions converged faster early but plateaued at a higher loss than TRM's eventual minimum.
