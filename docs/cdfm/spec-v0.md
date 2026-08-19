# CDFM V0: Conditional Discrete Flow Matching

**Target:** few-shot rule induction on discrete grids (ARC-AGI).
**Status:** V0 vanilla spec. Hopfield variants, explicit energy, verification scoring, demo coupling all deferred.
**Last updated:** 2026-04-24.

**Naming note.** Originally called "CDSF" (Conditional Discrete Schrödinger Flow). The Schrödinger framing was decorative — we use I²SB-style data coupling with a uniform reference, which mathematically reduces to masked-diffusion-style conditional flow matching. The SB optimality machinery (Sinkhorn, entropic OT coupling, DDSBM IMF) is never invoked. Renamed to **CDFM = Conditional Discrete Flow Matching** to be honest about the model. Existing code retains `CDSF*` class names for continuity; new modules use `CDFM*`.

---

## 1. Overview

### 1.1 What CDFM is

CDFM is an **iterated denoiser** that transports a test input grid into a test output grid, conditioned on a handful of demonstration pairs. The full forward process:

1. Take demos $\mathcal{D} = \{(x^{(i)}_\mathrm{in}, x^{(i)}_\mathrm{out})\}_{i=1}^k$ and a test input $x_\mathrm{in}$.
2. Embed the test input into a partially-known grid $\hat{x}_0$ (input cells filled in, unknown cells set to `<mask>`).
3. Iteratively refine: at each step, the model looks at demos + $x_\mathrm{in}$ + current state $x_t$ and predicts where each cell should end up. Some cells then commit toward that prediction. Repeat.
4. After enough iterations, the state stabilizes. That's the predicted output.

**In simple words.** The model gets shown some example "before/after" puzzle pairs, plus a new "before" grid. It then progressively transforms the before grid into the after grid by repeatedly looking at everything and updating cells. Each iteration commits a few more cells toward what the model thinks is right.

### 1.2 Mechanically, V0 is

A conditional masked-diffusion-style training of a bidirectional transformer:
- **Discrete state space:** tokenized grids of size up to $32 \times 32$, vocabulary size 16.
- **Bridge conditional:** per-cell masking bridge between source $\hat{x}_0$ (test input embedded) and target $x_1$ (test output). Each cell is independently $\hat{x}_0$ with prob $1-t$ or $x_1$ with prob $t$.
- **Reference process:** uniform per-cell-flip rate (the most degenerate possible CTMC reference; encodes nothing about grid structure).
- **Coupling:** data pairs from puzzles directly. No Sinkhorn, no entropic OT.
- **Training objective:** cross-entropy on predicting clean endpoint $x_1$ given $(x_t, \mathcal{D}, x_\mathrm{in}, t)$.
- **Inference:** iterated denoising with input injection at every step.

### 1.3 What V0 is not

These are deliberate simplifications:
- **Not DDSBM.** No alternating forward/reverse generators, no IMF iterations. Single denoiser.
- **Not a true Schrödinger bridge** under the uniform reference. We use data coupling instead of the entropic OT coupling, so the textbook's Prop 6.4 exactness guarantee doesn't apply.
- **Not explicit energy.** No scalar energy head. The "energy" of the model is implicit in $-\log p_\theta$.
- **Not Hopfield.** No stored-pattern memory module.
- **Not demo-coupled.** All demos and the test pair go through one bidirectional sequence; no cross-demo recurrence (deferred to v1).
- **Not TTFT.** No per-puzzle weight updates.

### 1.4 Structural claims (testable)

- The model learns a demo-conditioned denoiser that regresses the clean output from partially-transitioned states.
- Inference iterates the denoiser with input injection until a fixed point; the fixed point is the predicted output.
- No rule is explicitly represented anywhere. The "rule" is whatever attention patterns from test cells to demo tokens emerge through training.

---

## 2. Notation

| Symbol | Meaning |
|---|---|
| $\mathcal{V}$ | token vocabulary; $\|\mathcal{V}\| = 16$ (see §3) |
| $\mathcal{X}$ | state space: grids of shape $H \times W$ with cells in $\mathcal{V}$, $H, W \leq 32$ |
| $k$ | number of demos in a puzzle (typically 1–3) |
| $\mathcal{D} = \{(x^{(i)}_\mathrm{in}, x^{(i)}_\mathrm{out})\}_{i=1}^{k}$ | demo pairs (both grids known) |
| $x_\mathrm{in}, x_\mathrm{out}$ | test input grid and test output grid |
| $\hat{x}_0$ | source of the bridge: $x_\mathrm{in}$ embedded into the output shape, with `<mask>` filling cells where output is larger than input |
| $x_t \in \mathcal{X}$ | bridge state at time $t \in [0, 1]$ |
| $x_1 \equiv x_\mathrm{out}$ | clean endpoint (training target) |
| $f_\theta$ | denoiser network: takes $(x_t, \mathcal{D}, x_\mathrm{in}, t)$, outputs per-cell logits over $\mathcal{V}$ |
| $\hat{x}_1^{(k)}$ | denoiser's prediction of clean state at iteration $k$ |
| $K_\mathrm{max}$ | maximum number of inference iterations (default 50) |
| $t_k = k / K_\mathrm{max}$ | discretized time at iteration $k$ |
| $L$ | sequence length after tokenization |
| $d$ | model hidden dimension |
| $h$ | number of attention heads |

---

## 3. State space and tokenization

### 3.1 Grids and padding

All grids are padded to $H_\mathrm{max} = W_\mathrm{max} = 32$. Cells outside the actual shape get the `<pad>` token.

**In simple words.** Even if the real puzzle grid is $5 \times 5$, we represent it as a $32 \times 32$ grid where the top-left $5 \times 5$ holds the real values and the rest is `<pad>`. This gives every grid a fixed token count regardless of size.

### 3.2 Vocabulary

$|\mathcal{V}| = 16$ tokens:

| Token | Index | Purpose |
|---|---|---|
| color 0 | 0 | ARC color 0 |
| color 1 | 1 | ARC color 1 |
| ... | ... | ARC colors 2–8 |
| color 9 | 9 | ARC color 9 |
| `<mask>` | 10 | placeholder for "this cell is awaiting prediction" (used in $\hat{x}_0$ for shape extension) |
| `<pad>` | 11 | grid-region padding (cell outside the actual shape) |
| `<row>` | 12 | row delimiter inside a grid |
| `<grid>` | 13 | separator between input and output grids of one demo |
| `<demo>` | 14 | prefix marking each demo pair |
| `<test>` | 15 | prefix marking the test pair |

**Why these.** Colors are the actual data. `<mask>` is the bridge source value for "we don't know yet" cells. `<pad>` is the structural padding outside grid extents. The four delimiter tokens are insurance against parse bugs — they're redundant in principle (region embeddings + 2D RoPE could do the job) but cheap and defensive.

### 3.3 Sequence format

A single flat sequence, processed with bidirectional attention:

```
<demo> d1_in <grid> d1_out  <demo> d2_in <grid> d2_out  ...  <test> x_in <grid> x_t
```

Each grid is unrolled row-major, with `<row>` after every row:

```
[c00 c01 ... c0,31 <row>] [c10 c11 ... c1,31 <row>] ... [c31,0 ... c31,31 <row>]
```

So one $32 \times 32$ grid = $32 \times 33 = 1056$ tokens.

**Total sequence length** for $k$ demos:
$$
L = (k+1) \times 2 \times 1056 + \text{delimiters}
$$

For $k=3$: $L \approx 8500$ tokens.
For $k=1$: $L \approx 4300$ tokens.
For $k=0$ (test only): $L \approx 2150$ tokens.

### 3.4 Positional encoding

- **2D RoPE** on grid cell positions (row, col) within each grid region. Used in q/k of every attention layer.
- Separator tokens (`<row>`, `<grid>`, `<demo>`, `<test>`, `<pad>`) get position $(0, 0)$ → identity rotation, so they don't contribute spatial information through RoPE.

**In simple words.** Every grid cell knows where it sits via 2D rotary embeddings. Separators have no spatial position.

### 3.5 Region embeddings

Each token also gets a learned embedding for which "region" it belongs to:
- Demo-input grid (separate embedding per demo index? — V0: shared across demos)
- Demo-output grid
- Test-input grid
- Bridge state grid
- Separator

This region embedding is added to the token embedding before the first transformer layer.

**Why both region and position?** Position tells you *where in a grid* a cell is. Region tells you *which grid* the cell belongs to. Both signals are needed.

### 3.6 Shape handling (V0 simplification)

V0 doesn't have a dedicated shape predictor. The model predicts `<pad>` outside the actual output shape. At inference, we read out the predicted shape by trimming to the first `<pad>` row/column.

This is known to produce errors — ARChitects' separate shape model achieved ~85% shape accuracy on ARC-AGI-2, and shape errors compound multiplicatively with content errors. V0 accepts this loss; V5 (deferred) adds a separate shape head.

---

## 4. Mathematical framework

### 4.1 Reference process (per-cell binary CTMC)

The "reference process" is what the dynamics would look like with no learning — a stochastic baseline against which the learned model deviates.

For CDFM V0, each cell independently transitions between exactly two values: the source value $\hat{x}_0[i]$ and the target value $x_1[i]$. The per-cell rate matrix at time $t$:

$$
\mathbf{Q}^0_t(x, y) = \begin{cases}
\gamma(t) & x = \hat{x}_0[i],\ y = x_1[i] \\
0 & y \neq x,\ y \neq x_1[i] \\
-\gamma(t) & x = y = \hat{x}_0[i] \\
0 & x = y = x_1[i]
\end{cases}
$$

**In simple words.** A cell can be at "source" (its $\hat{x}_0$ value) or "target" (its $x_1$ value). It starts at source, and at rate $\gamma(t)$ it flips to target. Once at target, it stays there.

**Choice of rate $\gamma(t)$.** We pick $\gamma(t) = 1/(1 - t)$, which gives the cumulative jump probability $\Pr(\text{flipped by } t) = t$. This makes the bridge sampling formula clean (next subsection).

### 4.2 Coupling: data pairing

The "coupling" is the joint distribution over (source, target) pairs we train against. The textbook SB framework requires the entropic OT coupling (computed via Sinkhorn) to recover the actual SB. We don't do that.

Instead: **each puzzle gives us one $(\hat{x}_0, x_1)$ pair directly.** We train against that pairing. No Sinkhorn, no OT.

**Consequence.** The trained model is *not* the textbook Schrödinger bridge under the uniform reference. It's a conditional bridge regression model — the I²SB pattern (Liu et al. 2023) applied in discrete state space. We sacrifice the SB optimality guarantee for tractability. In practice, this is the standard masked-diffusion training pattern.

### 4.3 Bridge conditional (closed form)

Given source $\hat{x}_0$ and target $x_1$, the bridge state at time $t \in [0, 1]$ has a closed-form per-cell distribution:

$$
x_t[i] = \begin{cases}
\hat{x}_0[i] & \text{with probability } 1 - t \\
x_1[i] & \text{with probability } t
\end{cases}
$$

Cells are independent. This is the discrete analog of the Brownian bridge.

**Sampling.** One line of code: sample $u_i \sim U[0,1]$ for each cell, set $x_t[i] = x_1[i]$ if $u_i < t$ else $\hat{x}_0[i]$.

**In simple words.** Each cell independently flips a coin: with probability $t$ it's already at the answer, with probability $1-t$ it's still at the source. So at $t=0$ the whole grid is the source. At $t=1$ the whole grid is the target. At $t=0.5$ roughly half the cells are at the answer.

### 4.4 Training objective: conditional flow matching

The denoiser $f_\theta$ produces per-cell logits over $\mathcal{V}$. The training loss is **cross-entropy on the clean endpoint** evaluated only at bridge cells:

$$
\mathcal{L}(\theta) = \mathbb{E}_{(\mathcal{D}, x_\mathrm{in}, x_1) \sim p_\mathrm{data}} \, \mathbb{E}_{t \sim U(0,1)} \, \mathbb{E}_{x_t \sim q(\cdot \mid \hat{x}_0, x_1, t)} \left[ \sum_{i \in \text{bridge cells}} -\log p_\theta\!\left(x_1[i] \,\bigg|\, x_t, \mathcal{D}, x_\mathrm{in}, t\right) \right]
$$

**In simple words.** For each puzzle: (1) sample a random time $t$, (2) sample a bridge state (some cells at source, some at target), (3) feed it to the model, (4) the model has to predict the target cell value at every bridge position. Cross-entropy loss. Average over puzzles, times, and bridge realizations.

**Why uniform $t$.** Monte Carlo estimator for the time integral. The model must be a valid denoiser at *every* level of partial transition because inference will traverse the whole interval $[0, 1]$.

**Why only bridge cells contribute to loss.** The demo regions and test-input region are inputs, not predictions. We don't want the model spending capacity learning to "predict" things that are given. Cross-entropy is masked to only the bridge-state region.

**The conditional flow matching theorem.** This loss is the discrete analog of conditional flow matching (Lipman et al. 2022; textbook Prop 6.3). It says: training to predict the clean endpoint from conditional bridge samples recovers the marginal denoising dynamics in expectation. We don't need to compute the marginal velocity / score; we just regress against per-pair conditionals.

### 4.5 Inference: iterated denoising

The bridge state advances from $t = 0$ (entirely source) to $t = 1$ (entirely target). At each iteration $k$:

**Step 1 — Predict clean endpoint.**
$$
\hat{x}_1^{(k)} = \arg\max_v \, f_\theta\!\left(x^{(k)}, \mathcal{D}, x_\mathrm{in}, t_k\right)_{v} \quad \text{per cell}
$$

(Or sample stochastically for ensembling; greedy in V0 default.)

**Step 2 — Advance bridge.** For each cell:
- If currently at source ($x^{(k)}[i] = \hat{x}_0[i]$): flip to $\hat{x}_1^{(k)}[i]$ with probability $p_\mathrm{flip} = (t_{k+1} - t_k)/(1 - t_k)$.
- If currently not at source (already flipped): stay.

**Conditional flip probability derivation.** Given the bridge has $\Pr(x_t[i] = \hat{x}_0[i]) = 1 - t$, conditioned on not having flipped yet at time $t_k$, the remaining flip time is uniform on $[t_k, 1]$. The probability of flipping by $t_{k+1}$ given still at source at $t_k$ is the conditional cumulative:
$$
\Pr(\text{flip by } t_{k+1} \mid \text{still at source at } t_k) = \frac{t_{k+1} - t_k}{1 - t_k}
$$

**In simple words.** Each iteration moves us forward in time by $\Delta t = 1/K_\mathrm{max}$. At every iteration the model says "here's where each cell should end up." For cells that haven't committed yet, we flip them to the predicted target with a probability that ramps up so that by $t=1$ everyone has flipped.

**Step 3 — Input injection.** At every iteration, $(\mathcal{D}, x_\mathrm{in})$ is re-prepended as the fixed prefix. Only $x^{(k)}$ and $t_k$ change. This is the input injection pattern from [[input-injection-promotes-fixed-point-convergence]]. Critical for fixed-point convergence: without re-injecting the demos, the model has no way to keep referencing the rule.

### 4.6 Halting (acceleration-based)

Track per-cell flip indicators across iterations:
$$
\Delta^{(k)}[i] = \mathbf{1}[x^{(k)}[i] \neq x^{(k-1)}[i]]
$$

Compute the second-order change:
$$
a^{(k)} = \frac{\|\Delta^{(k)} - \Delta^{(k-1)}\|_1}{\|\Delta^{(k)}\|_1 + \|\Delta^{(k-1)}\|_1 + \varepsilon}
$$

Halt when $a^{(k)} < \tau_\mathrm{halt}$ for two consecutive iterations (two-hit check), or when $t \geq 1 - \epsilon$, or at $k = K_\mathrm{max}$.

**Why acceleration and not step-norm.** Step-norm halting (stop when few cells are flipping) is fooled when a stable handful of cells keeps flipping back-and-forth. Acceleration measures whether the *pattern* of flips is stable — which it should be at convergence. From [[latent-loop-geometry]].

---

## 5. Model architecture

### 5.1 Backbone

Bidirectional transformer. V0 defaults:

| Hyperparameter | Value | Notes |
|---|---|---|
| Layers $L_\text{trans}$ | 12 | |
| Hidden dim $d$ | 512 | |
| Attention heads $h$ | 8 | head dim = 64 |
| FFN multiplier | 4× | inner dim = 2048 |
| FFN activation | GeGLU | gate × value form |
| Normalization | pre-norm RMSNorm | |
| Param count | ~50M | excluding embeddings |

Scale up later if base size doesn't suffice.

### 5.2 Component-by-component

**Token embedding** ($|\mathcal{V}| \times d$).
A learned matrix mapping each of the 16 vocabulary tokens to a $d$-dim vector.

**Region embedding** ($N_\mathrm{regions} \times d$).
Learned, added to token embedding before layer 1. Region IDs:
- 0: separator (`<demo>`, `<grid>`, `<test>`, `<row>`)
- 1: demo input grid (cells)
- 2: demo output grid (cells)
- 3: test input grid (cells)
- 4: bridge state grid (cells)
- 5: pad (token-level, beyond sequence length within a batch)

**Time embedding.**
$t \in [0, 1]$ → sinusoidal features (256 dims) → MLP (one hidden layer, SiLU) → vector of dim $d$. Used to drive AdaLN.

**Per-block AdaLN (DiT-style).**
Each transformer block uses adaptive layer norm modulated by the time embedding:
$$
\mathrm{AdaLN}(x; t) = (1 + \gamma(t)) \cdot \mathrm{LN}(x) + \beta(t)
$$

$\gamma, \beta$ are linear projections from time embedding to $d$. **Zero-initialized**, so at training step 0 the AdaLN is identity and the model starts as a standard pre-norm transformer.

**Attention.** Bidirectional, full $L \times L$ attention. 2D RoPE applied to q and k per head. **Flash attention is required** at our sequence lengths ($L \sim 8500$); materializing the full attention matrix is impossible in memory.

**FFN.** GeGLU: $\mathrm{down}(\mathrm{GELU}(\mathrm{up}_\mathrm{gate}(x)) \odot \mathrm{up}_\mathrm{val}(x))$ with hidden dim $4d = 2048$.

**Output head.**
Final RMSNorm, then linear projection to $|\mathcal{V}|$. Loss is computed only at bridge-cell positions; predictions at demo / test-input / separator positions are ignored.

### 5.3 Block structure (pseudocode)

```python
class CDSFBlock(nn.Module):
    def forward(self, x, t_emb, rope, pos_row, pos_col, attn_mask):
        # AdaLN time conditioning
        x_norm = self.adaln.forward_attn(x, t_emb)     # = (1+γ(t)) LN(x) + β(t)
        x = x + self.attn(x_norm, rope, pos_row, pos_col, attn_mask)

        x_norm = self.adaln.forward_ffn(x, t_emb)
        x = x + self.ffn(x_norm)
        return x
```

### 5.4 Why bidirectional (and not causal)

Demos must be readable from anywhere in the bridge state, and bridge cells must be readable across the grid. Causal attention would order tokens linearly and force the model to "remember" demos as it processes the bridge — unnecessary and counterproductive. Bidirectional attention is the natural choice for this problem and matches the masked-diffusion literature.

### 5.5 Attention mask

Within sequence-length: every real token attends to every other real token.
Beyond sequence length (padding from variable-length puzzles): masked out additively with $-\infty$.

Note (V0 simplification): grid-internal `<pad>` tokens (cells outside the actual grid shape, but within the $32 \times 32$ region) are *not* additionally masked. They participate in attention. This costs some compute but doesn't break correctness; the model learns to route around them via the region embedding signal.

---

## 6. Training procedure

### 6.0 Debugging regime: start with $k = 1$ demo

Before any serious training run, validate the pipeline at $k = 1$ demo (one demo pair + test pair = 4 grids ≈ 4300 tokens):

- Attention is 4× cheaper ($L^2$ scaling).
- Failure modes are unambiguous: with one example, the model has minimal context — if it can't learn a simple rule from 1 demo, the architecture is broken before complexity helps.
- Debugging is faster.

Scale ladder: 1 demo → 2 demos → 3 demos. Validate each step before moving up.

### 6.1 Data sources

**RE-ARC** (procedural generators for the official 400 ARC-AGI-1 tasks):
- Each task has a parameterized generator; we sample 50k–100k puzzles by repeatedly invoking generators with random difficulty parameters.
- Per puzzle: sample 1 task, generate $k+1$ pairs. Use first $k$ as demos, last as test.

**ARC-AGI-1 training set** (400 official tasks):
- Each task has 2–10 train pairs. Use up to $k$ as demos, one as test.
- Repeat each task 10–20 times per epoch with different demo subsamples and augmentations.

**ARC-AGI-2** (1000 train, 120 eval):
- For evaluation. Stretch target.

**Deferred:** NVARC's 103k synthetic puzzles. Would substantially improve coverage but requires reproducing their pipeline.

### 6.2 Augmentations (per-puzzle, online)

Applied consistently across all grids in a puzzle so the rule is preserved:

- **Dihedral $D_4$:** uniformly choose one of 8 symmetries (4 rotations × 2 reflections). Apply to all grids.
- **Color permutation:** sample random permutation of $\{0, ..., 9\}$. Apply to all grids.
- **Demo shuffling:** randomize order of demos.
- **Demo subsampling:** sometimes use $k - 1$ demos instead of $k$ (teaches robustness to demo count).

Each augmentation preserves the puzzle's rule. They multiply effective training data by ~80× without adding noise.

### 6.3 Optimizer and schedule

- **Optimizer:** AdamW with $\beta_1 = 0.9$, $\beta_2 = 0.95$, weight decay 0.1.
- **Learning rate:** peak $3 \times 10^{-4}$, linear warmup over 1000 steps, cosine decay to 10% of peak.
- **Gradient clipping:** at norm 1.0.
- **Mixed precision:** bfloat16 autocast.

### 6.4 Batch and steps

- **Batch size:** 16 per step × gradient accumulation 2 = effective 32 puzzles per step.
- **Steps:** 100k for sanity check; 500k–1M for serious runs.
- **Checkpointing:** every 5k steps.
- **Evaluation:** every 5k steps. Per-$t$ loss diagnostic + iterative inference on 40 puzzles.

### 6.5 Per-step training algorithm

```python
for step in range(num_steps):
    # 1. Sample a batch of puzzles
    batch = sample_puzzles(batch_size)        # list of (D, x_in, x_out)
    batch = apply_augmentations(batch)        # D4 + color perm + shuffle

    # 2. Sample bridge states
    t = uniform(0, 1, size=batch_size)        # one t per puzzle
    x_hat_0 = embed_into_output_shape(batch.x_in, batch.x_out.shape)
    x_t = sample_bridge(x_hat_0, batch.x_out, t)

    # 3. Tokenize: demos + test_in + bridge state
    seq, region_ids, pos_rows, pos_cols, bridge_mask, targets = tokenize(
        batch.D, batch.x_in, x_t, batch.x_out
    )
    # bridge_mask: True at bridge-cell positions
    # targets: x_out color tokens at bridge positions, -100 elsewhere

    # 4. Forward pass
    logits = model(seq, region_ids, pos_rows, pos_cols, t)   # (B, L, |V|)

    # 5. Cross-entropy loss on bridge positions only
    loss = F.cross_entropy(
        logits.view(B*L, |V|),
        targets.view(B*L),
        ignore_index=-100,
    )

    # 6. Backprop and step
    loss.backward()
    clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()
```

### 6.6 Training diagnostics (logged per checkpoint)

- **Loss curve (every 50 steps):** should decrease smoothly. Spikes indicate instability.
- **Gradient norm:** should be bounded (typically 1–5 after initial transient). Wild oscillation = LR too high or AdaLN unstable.
- **Per-$t$ loss bucketed into 10 bins:** loss should be monotonically decreasing as $t$ increases. At $t \in [0, 0.1]$ loss is high (model must predict from input alone). At $t \in [0.9, 1.0]$ loss is low (most cells already at target).
- **Endpoint reconstruction probe:** at $t = 1$ (or $t=0.95$), per-cell accuracy should be very high. If not, tokenization is broken.
- **Inference eval on held-out puzzles:** pass@1 and per-cell accuracy. See §7 for the inference loop.

### 6.7 Worked example: one training step

Concrete trace through a single training step, $k = 1$ demo, batch size 1.

**Inputs:**
- Demo 1: input is $3 \times 3$ "all blue with a red dot at (1,1)"; output is $3 \times 3$ "all blue with a red dot at (2,2)" (the rule: shift the dot down-right by 1).
- Test: input is $3 \times 3$ with red at (0,0); output is $3 \times 3$ with red at (1,1). Same rule.

**Step 1 — Sample $t$.** Suppose $t = 0.4$.

**Step 2 — Construct $\hat{x}_0$.** Test input is $3 \times 3$, output is $3 \times 3$. No shape mismatch, so $\hat{x}_0 = x_\mathrm{in}$ directly.

**Step 3 — Sample $x_t$.** For each cell, with prob 0.4 set to $x_\mathrm{out}[i]$, else $\hat{x}_0[i]$. Suppose 4 of 9 cells got flipped. The bridge state is a mix:
```
x_t = [[red, blue, blue],     where the (0,0) cell is from x_hat_0 (red),
       [blue, red, blue],     but (1,1) is from x_out (red),
       [blue, blue, blue]]    ...etc.
```

**Step 4 — Tokenize.** Build sequence: `<demo> demo1_in <grid> demo1_out <test> x_in <grid> x_t`. Total ≈ 4300 tokens at $32 \times 32$ padding.

**Step 5 — Forward pass.** Run model with $t = 0.4$ as time conditioning. Output: logits shape $(1, 4300, 16)$.

**Step 6 — Loss.** Cross-entropy at the 9 bridge-cell positions only. Each position's target is the corresponding $x_\mathrm{out}$ cell. Suppose initial cross-entropy ≈ 1.5 per cell (model is confused, prob ~0.22 for correct). After many steps of training, this drops to ~0.3 per cell (prob ~0.74).

**Step 7 — Backprop.** Gradients flow back through the transformer and embeddings. Step the optimizer.

**In simple words.** Show the model: "here's a demo of red moving down-right, here's a test input with red at top-left, here's a partial transformation where some cells have moved and some haven't." Ask it to predict the full output. Penalize per-cell errors.

---

## 7. Inference procedure

### 7.1 Algorithm

```python
def solve(D, x_in, K_max=50, tau_halt=0.05):
    # Initialize
    H_out, W_out = predict_or_max_shape(D, x_in)
    x_hat_0 = embed_into_output_shape(x_in, H_out, W_out)
    x = x_hat_0.copy()
    t = 0.0
    history = [x.copy()]

    for k in range(K_max):
        # 1. Predict clean endpoint
        seq, ... = tokenize(D, x_in, x)
        logits = model(seq, t)
        x1_pred = argmax(logits)                # per-cell argmax

        # 2. Advance bridge
        t_next = (k + 1) / K_max
        flip_prob = (t_next - t) / (1 - t + 1e-8)
        still_src = (x == x_hat_0)              # cells not yet flipped
        flip = still_src & (uniform(x.shape) < flip_prob)
        x_new = where(flip, x1_pred, x)

        history.append(x_new.copy())

        # 3. Halting check
        if k >= 2 and acceleration(history[-3:]) < tau_halt:
            x = x_new
            break

        x, t = x_new, t_next

    return trim_to_shape(x, H_out, W_out)
```

### 7.2 Hyperparameters

- $K_\mathrm{max} = 50$: max iterations.
- $\tau_\mathrm{halt} = 0.05$: acceleration halting threshold.
- Greedy decoding (V0 default; sampling deferred to V2).

### 7.3 Per-step inference diagnostics

Log per puzzle:
- Iterations until halt.
- Final $t$ reached.
- Per-iteration step size (number of cells flipped).
- Acceleration trajectory.

Aggregate across eval set:
- Distribution of iterations-to-halt (should peak well below $K_\mathrm{max}$).
- Correlation between iterations-to-halt and puzzle difficulty (proxy: number of cells changing between input and output).

### 7.4 Worked example: one inference run

Same puzzle as the training example. Test input: $3 \times 3$ red dot at (0,0). Trained model.

**Setup.** $K_\mathrm{max} = 25$. $H_\mathrm{out}, W_\mathrm{out} = (3, 3)$ (assumed = input shape). $\hat{x}_0 = x_\mathrm{in}$. $x = \hat{x}_0$. $t = 0$.

**Iteration 0** ($t = 0$, $t_\mathrm{next} = 0.04$):
- Tokenize, run model. Model predicts: `[[blue, blue, blue], [blue, red, blue], [blue, blue, blue]]` (confidently — correct prediction).
- $\hat{x}_1^{(0)}$ = predicted clean state.
- Flip probability = $(0.04 - 0)/(1 - 0)$ = 0.04. About 0.4 cells flip on average.
- Suppose cell (0,0) flips: `x = [[blue, red, ...], ...]` (the (0,0) cell, which was red in source, now becomes blue per prediction).
  Wait, the prediction at (0,0) is blue and at (1,1) is red. Cell (0,0) was at source (red). With 4% prob, it flips to predicted (blue). Suppose it does.
- $x = [[blue, blue, blue], [blue, blue, blue], [blue, blue, blue]]$ (one cell changed).

**Iteration 1** ($t = 0.04$, $t_\mathrm{next} = 0.08$):
- Run model again on updated state. Predicts same target.
- Flip prob = $(0.08 - 0.04)/(1 - 0.04) ≈ 0.042$. About 0.34 cells flip among 8 still-at-source cells.
- Maybe cell (1,1) flips to red.

**Iterations 2–24.** Cells progressively flip. By $t \approx 0.5$, about half the cells have committed.

**Iteration ~15** (or earlier, if halting fires):
- All cells have flipped. State matches $x_\mathrm{out}$.
- Acceleration goes to zero (no cells changing).
- Halt fires after two consecutive low-acceleration iterations.

**Output.** Trimmed to $(3, 3)$: `[[blue, blue, blue], [blue, red, blue], [blue, blue, blue]]`. Pass@1 = correct.

**In simple words.** At every iteration, the model says "the answer is X" and we commit a few cells toward X. Because the prediction is consistent across iterations (the model is confident), cells just progressively snap into place. By the end, the whole grid is the answer.

**What if the prediction is wrong or unstable.** If the model's $\hat{x}_1$ varies across iterations (because the bridge state shifts how it interprets the puzzle), some cells commit to a wrong value early and stay stuck. Cell accuracy drops. This is the failure mode the iteration is supposed to *not* exhibit; if it does, the model needs more training or a different architecture.

---

## 8. Evaluation

### 8.1 Benchmarks

- **ARC-AGI-1 train (400 tasks):** sanity check. Should solve a substantial fraction after RE-ARC training. V0 target: ≥5% pass@1.
- **ARC-AGI-1 eval (400 tasks):** the genuine test. V0 target: any non-zero solve rate.
- **ARC-AGI-2 eval (120 tasks):** stretch target. Expected low without NVARC-scale data.

### 8.2 Primary metric

Pass@1 with exact grid match. Two attempts allowed (per Kaggle rules) — use two different decoding seeds at inference and accept either match.

Secondary: per-cell accuracy. Useful diagnostic — high cell accuracy with low pass@1 indicates correlated errors (rule misunderstanding) rather than independent noise.

### 8.3 Ablations to run (priority order)

1. **Iteration count $K_\mathrm{max}$ ∈ {1, 5, 25, 50, 100}.** Does pass@1 monotonically improve until a ceiling? If pass@1 at $K = 1$ matches $K = 50$, iteration adds nothing — rethink.
2. **Input injection on/off.** Theory predicts off → degenerate convergence. Measure.
3. **Time conditioning on/off.** AdaLN vs no time conditioning. If off matches on, the "time-agnostic" property of masked diffusion holds here.
4. **Halting criterion: acceleration vs step-norm vs fixed $K$.** Best pass@1 at fixed compute.
5. **Demo count $k$ ∈ {1, 2, 3, 5}.** Scaling behavior with more context.
6. **Greedy vs sampled decoding + multi-sample voting.** Does sampling help?

### 8.4 Required baselines (built alongside V0, not after)

Without these baselines, V0 results are uninterpretable.

**Baseline A — Vanilla transformer (single pass).**
Same architecture, same params, same training data. Forward pass on full sequence (demos + test input). Predict output in one shot. No iteration, no bridge.

If CDFM doesn't beat this → iteration adds nothing.

**Baseline B — Masked diffusion (noise-to-data).**
Same architecture and iteration scheme. Bridge starts from uniform noise over $\mathcal{V}$ instead of from $\hat{x}_0$. No data coupling.

If CDFM doesn't beat this → data-to-data coupling adds nothing over standard masked diffusion.

**Interpretation table:**

| Result | Conclusion |
|---|---|
| A ≈ B ≈ CDFM | Iteration sufficient; flow framing irrelevant |
| CDFM > A, CDFM ≈ B | Iteration matters but data coupling doesn't |
| CDFM ≈ B > A | Masked diffusion sufficient; data coupling irrelevant |
| CDFM > B > A | Both data coupling and iteration contribute |

---

## 9. Predictions (theory check)

**Prediction 1: iteration helps.** Pass@1 at $K_\mathrm{max} = 50 >$ pass@1 at $K_\mathrm{max} = 1$. If false: architecture doesn't benefit from iteration.

**Prediction 2: fixed-point convergence.** For most puzzles, $\|\Delta^{(k)}\|_1 \to 0$ within $K_\mathrm{max}$. If step sizes oscillate indefinitely → dynamics not contractive → check normalization, input injection.

**Prediction 3: per-$t$ loss is monotonic.** Loss highest at $t \approx 0$, lowest at $t \approx 1$. (Confirmed at 5k steps: 1.186 → 0.069.)

**Prediction 4: acceleration halting beats step-norm.** From [[latent-loop-geometry]]. Measure both.

**Prediction 5: overthinking.** Pass@1 peaks at some $K^*$ and declines past it. From [[overthinking-degrades-recurrent-depth-performance]]. Halting calibration matters.

---

## 10. Implementation notes

### 10.1 Tensor shapes

For a batch of $B$ puzzles with $k$ demos at max $32 \times 32$:
- Sequence length: $L = (k+1) \times 2 \times 1056 + \text{delimiters} \approx 8500$ for $k=3$; $\approx 4300$ for $k=1$.
- Token embedding output: $(B, L, d) = (B, 8500, 512)$ for $k=3$.
- Attention is $L \times L$ at $L \sim 8500$ — flash attention is mandatory. Materializing the full attention matrix is impossible.

### 10.2 Memory budget

At $L = 8500$, $d = 512$, $L_\text{trans} = 12$, bf16, with flash attention and gradient checkpointing:
- Model parameters: ~100 MB.
- Activations per sample: ~1–2 GB.
- Effective batch 32 → peak ~40–64 GB. Fits A100 80GB; tight on 40 GB.

### 10.3 Known implementation gotchas

- **2D RoPE on variable grids.** Use absolute (row, col) within each grid region. Frequency base ≥ $32^2$ to avoid aliasing.
- **Demo shuffling.** Random per forward pass, not per puzzle. Otherwise the model memorizes demo ordering.
- **Bridge sampling determinism.** Fresh RNG seed per puzzle. Sharing a seed across batch creates correlated bridge realizations.
- **`<pad>` cross-entropy.** Average loss over only real grid cells (mask out `<pad>` regions). Otherwise easy padding predictions dominate the loss signal.
- **MASK_VAL handling at inference.** Cells starting at `<mask>` (shape extension) should also be eligible to flip during inference. The condition is `still_src = (x == x_hat_0)`, *not* `(x != MASK_VAL) & (x == x_hat_0)`. Bug found in earlier version of `solve()`.

### 10.4 Debugging checklist (if training doesn't converge)

1. **Endpoint probe** ($t$ fixed at 1.0): trivially learn $x_1 = x_1$. Failure → tokenization or output head is broken.
2. **Source probe** ($t$ fixed at 0.0): predict $x_1$ from $\hat{x}_0$ + demos alone. Failure → demos aren't being used.
3. **Per-$t$ loss curves** should decrease smoothly. Spike at one bin → bug in bridge sampling.
4. **Gradient norm.** Stable. Wild oscillation → LR too high, AdaLN unstable, or numeric precision issue.

---

## 11. Explicit deferrals

These are intentionally not in V0. Each is a separate extension with a clear motivation.

> **Status annotations added 2026-08-19 during repo restructure.** Tags reflect decisions taken
> after this section was written (see `v1-design-space.md` and `where-stuck.md`). The entry text
> itself is unedited. V10 and V11 are restored from the parallel 2026-04-25 draft of this spec,
> which carried them but not the CDFM rename; that draft has been merged away.

- **v1: Demo coupling.** Demos and test become parallel co-evolving flows that share a rule state. Cross-demo recurrence as architectural primitive. See `../archive/2026-04-v1-draft/spec-v1-rule-state.md`.
  — **PARTLY REJECTED.** Demo coupling and cross-iteration recurrence are *kept* (see `v1-design-space.md` → "What we keep"). The **shared rule state is rejected**: rules do not decompose into slots, and a fixed-shape rule object reintroduces explicit rule extraction under another name. The stronger form of the rule is "no rule slot anywhere in the architecture". The referenced draft is archived at `../archive/2026-04-v1-draft/spec-v1-rule-state.md`.
- **V2: Verification-based candidate selection.** Generate $N$ candidates, score by terminal log-likelihood, pick best.
  — **LIVE.**
- **V3: Per-puzzle TTFT.** LoRA fine-tune on each puzzle's demos before solving. Standard ARC trick, deferred to isolate zero-shot ICL capacity in V0.
  — **LIVE.** Explicitly *not* an architectural fix — it composes with whatever architecture wins.
- **V4: NVARC-scale data.** 100k+ synthetic puzzles. Tests whether architectural and data gains compose.
  — **LIVE**, and weightier than it looks: `problem.md` concludes data dominates architecture in this regime.
- **V5: Shape prediction.** Separate head for predicting output shape, instead of `<pad>` trimming.
  — **LIVE.** Note V11 below offers a head-free route to the same thing.
- **V6: DDSBM upgrade.** Full IMF with forward + reverse generators. Theoretically sounder than data-coupled regression.
  — **REJECTED** together with the Schrödinger framing. The SB optimality machinery (Sinkhorn / entropic OT / DDSBM IMF) was never used and the framing was decorative; see the rename note in §15.
- **V7: Explicit energy head.** NRGPT-style — block as gradient of scalar energy. Convergence guarantees, cleaner verification.
  — **CONDITIONALLY LIVE.** Energy/attractor framing is acceptable only if integrated into the architecture, not bolted on as a head.
- **V8: Bidirectional training.** Train forward + reverse direction. Claim is "rule representation becomes genuine"; we don't believe this claim.
  — **SELF-REJECTED** at time of writing; unchanged.
- **V9: Vocabulary simplification.** 16 → 12 by dropping delimiter tokens. Not worth refactor at V0.
  — **SELF-DEFERRED** at time of writing; unchanged.

- **V10: Grid-internal `<pad>` attention masking.** §10.3 says `<pad>` tokens in demos and test input should be masked out of attention. V0 `model.py` only masks beyond-sequence padding (sequence-level), not grid-internal `<pad>` (e.g. row 27, col 30 of a 5×5 grid inside a 32×32 slot). The model attends to these cells during training, which wastes compute and may produce spurious learned patterns. Likely harmless for V0 — the region embedding already signals PAD and attention can route around it — but worth fixing in v1. Fix: expand `attn_mask` to also exclude grid-internal PAD positions in demo and test-input regions. Note: bridge-region PAD should remain attended (it is a valid prediction target — the model must output PAD outside the actual output shape).
  — **LIVE, and it is a defect in the code as it stands**, not a future feature.
- **V11: Bridge `<pad>` as a training target.** V0 sets `target_ids = -100` at bridge positions outside the actual output shape (i.e. `<pad>` positions in the bridge grid), so the model receives no gradient signal for those cells. Two interpretations: **(a) current** — bridge PAD is masked from loss; evaluation cheats by passing ground-truth output shape to `solve()` at inference. Shape prediction is a separate unsolved problem. **(b) alternative** — set `target_ids = Vocab.PAD` at bridge-PAD positions; model learns to output PAD outside the actual shape. This opens a path to honest shape prediction directly from the model's output argmax, with no separate head. Lean toward (b) for v1. For V0, (a) is simpler and eval explicitly flags `"pass1_note": "gt_shape_given"` in logs to avoid misreading results as honest pass@1.
  — **LIVE.** This is why the 5k `pass@1` figure is shape-assisted; any headline number must carry that caveat.

---

## 12. Success criteria

**V0 succeeds if:**
- Trains stably (loss decreases, no divergence, gradient norms bounded).
- Endpoint probe passes.
- Iteration helps (Prediction 1 holds).
- Pass@1 > 0 on ARC-AGI-1 eval.

**V0 fails if:**
- Training diverges.
- No better than chance on endpoint reconstruction.
- Iteration hurts performance.
- Pass@1 = 0 after 500k steps.

If V0 succeeds: proceed to ablations (§8.3) and v1 (demo coupling).
If V0 fails: failure mode maps to a diagnostic in §10.4.

---

## 13. Open questions

Not blockers, but worth flagging:

1. **Does the bridge conditional survive the mask-padding trick?** When $\hat{x}_0$ has `<mask>` at shape-extension cells and $x_1$ has a color, the per-cell bridge is "mask → color with prob $t$". Equivalent to standard masking bridge at the cell level (each cell is Bernoulli between two values, one being `<mask>`). Should be fine but double-check empirically.

2. **Is 2D RoPE actually better than learned 2D position embeddings?** ARChitects claimed Golden Gate RoPE (with diagonals) helped. V0 uses standard 2D RoPE for simplicity. Ablation later.

3. **How does the model handle mismatched input/output shapes?** The masking bridge handles it formally but real behavior is untested.

4. **Acceleration halting on discrete flip indicators.** The criterion was designed for continuous step vectors. Discrete adaptation may need tuning.

---

## 14. Comparison to related approaches

| Approach | What it does | Relation to V0 |
|---|---|---|
| Masked diffusion (noise → data) | Learn to reverse a corruption process from uniform noise | V0 is the same training pattern with input grid as source instead of noise |
| I²SB (Liu 2023) | Image-to-image bridge with data coupling, continuous space | V0 is the discrete analog |
| DDSBM (Kim 2024) | Full discrete SB via alternating projections | V0 skips the alternating projections (uses single-pass conditional flow matching) |
| Recurrent-depth transformer | Iterate a transformer block at inference | V0 iterates the bridge state; depth is fixed |
| ARChitects 2025 | LLaDA + 2D RoPE + per-task TTFT, soft-masking inference | V0 adopts 2D RoPE, doesn't use soft-masking, doesn't do TTFT |
| NVARC 2025 | AR + 103k synthetic data + LoRA TTFT | V0 doesn't use synthetic data scale or TTFT |

---

## 15. Changelog

- 2026-04-24: V0 vanilla CDSF spec drafted. Uniform reference, data coupling, bidirectional transformer denoiser, AdaLN time conditioning, iterated inference with acceleration halting.
- 2026-04-24: Fixed sequence length error (~2200/~6000 → correct ~8500 for $k=3$). Updated memory budget. Added §6.0 (1-demo debugging). Promoted baselines to V0 (§8.4) with interpretation table. V8 (bidirectional training) and V9 (vocab simplification) added to deferrals with reasoning.
- 2026-04-24: Renamed CDSF → CDFM (Conditional Discrete Flow Matching). Schrödinger framing was decorative; mathematically the model uses I²SB-style data coupling with a uniform reference, equivalent to masked-diffusion-style conditional flow matching. SB optimality machinery (Sinkhorn, entropic OT, DDSBM IMF) was never used. Existing code retains `CDSF*` class names; new modules use `CDFM*`.
- 2026-04-24: Expanded V0 doc to match v1 depth. Added detailed component-by-component architecture (§5), worked training example (§6.7), worked inference example (§7.4), comparison table to related approaches (§14), and "in simple words" sections throughout. Added MASK_VAL inference bug note to §10.3.
- 2026-08-19: Repo restructure. Two parallel drafts of this spec existed (one carrying the CDFM
  rename and the expanded §5/§6.7/§7.4/§14, one carrying V10/V11); merged into this single
  canonical document. §11 entries annotated LIVE/REJECTED against decisions taken since April.
  V0 code renamed `cdsf/` → `cdfm/` with `CDSF*` → `CDFM*`, superseding the "existing code retains
  `CDSF*`" note above — the split naming outlived its usefulness once V0 was the only code there was.
  Model rebuilds to 63,357,440 params, matching the 5k checkpoint's logged `n_params`.
