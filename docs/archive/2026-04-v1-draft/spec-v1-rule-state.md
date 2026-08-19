> **ARCHIVED — superseded 2026-04-25.** This is the *first* CDFM v1 draft. Its central
> construct, the fixed-slot rule state `r ∈ ℝ^(16×256)` (§5), was rejected: rules do not
> decompose into slots, and a fixed-shape rule object reintroduces explicit rule extraction
> under another name. The position that replaced it is "no rule slot anywhere in the
> architecture". See `../../cdfm/v1-design-space.md` for the rejection and
> `../README.md` for what survived it. Kept for the reasoning, not the design.

# CDFM v1: Demo-Coupled Conditional Discrete Flow Matching

**Target:** few-shot rule induction on discrete grids (ARC-AGI), with cross-demo recurrence as a first-class architectural primitive.

**Status:** v1 design spec. Builds on V0 (spec-v0.md, originally named CDSF). Intended to be implementable from this document alone.

**Naming note.** This was previously called "CDSF" (Conditional Discrete Schrödinger Flow). The Schrödinger framing was decorative — we use I²SB-style data coupling and a uniform reference process, which makes the actual training mathematically equivalent to masked-diffusion-style conditional flow matching. The SB optimality machinery (Sinkhorn / entropic OT coupling / DDSBM IMF) was never used. We've renamed to **CDFM = Conditional Discrete Flow Matching** to be honest about what the model is. V0 keeps its original `CDSF*` naming in existing code for continuity; new v1 modules use `CDFM*`.

**Core commitment (one sentence):** demos are not flat ICL context — they are *parallel co-evolving flows* that share a *rule state*, which is updated across iterations by weighting each demo's contribution by how well that demo's flow is currently fitting its known target. The test pair rides the same rule state without contributing to its update.

---

## 1. Overview

### 1.1 What's the same as V0

Same V0 components stay verbatim:

- Discrete state space: tokenized grids up to 32×32, vocabulary of 16 tokens.
- Bridge conditional: per-cell masking bridge between source $\hat{x}_0$ and target $x_1$.
- Reference CTMC: uniform cell-flip rate.
- Coupling: data coupling (no Sinkhorn).
- Time conditioning: AdaLN with sinusoidal time embedding.
- Inference: iterated denoising with bridge advancement.

### 1.2 What's new in v1

Three architectural changes, all coupled into one design:

1. **Multiple parallel flows.** Each demo has its own bridge state $x_t^{D_i}$ that evolves through time. The test pair has its own bridge state $x_t^{T}$. They are not concatenated into a single sequence.

2. **Shared rule state $\mathbf{r}$.** A latent tensor that all denoisers read at every iteration. It is the only channel through which the demo flows and the test flow communicate.

3. **Cross-demo update of $\mathbf{r}$.** At each iteration, each demo's denoiser produces a prediction. The prediction is scored against the demo's known target (we have these — they are the demo outputs). The rule state updates as a score-weighted aggregation of per-demo hidden states. Better-fitting demos contribute more.

### 1.3 What this is NOT

- Not TTFT. No weight updates. The recurrence is in activations, not in $\theta$.
- Not flat ICL. Demos do not appear in a single concatenated sequence with the test.
- Not separate from V0's flow matching. The flow within each instance is exactly V0's bridge dynamics. The new structure is the cross-instance coupling.
- Not a separate Hopfield module. The rule state behaves like a Hopfield memory but is integrated into the denoiser via AdaLN modulation, not bolted on as a retrieval head.

### 1.4 Why this shape

The intuition: **a rule is what's common across demos.** If all three demos exhibit the same rule, then anything that explains all three well is the rule; anything that fits one and breaks the others is puzzle-specific noise. The rule state is the running estimate of "what's common." It updates each iteration by trusting the demo whose predictions are closest to its known target.

The test pair has no known target, so it cannot contribute to the rule state. It only consumes it. This is how few-shot generalization happens: the rule state is built from demos, and the test prediction is whatever falls out when the test flow descends through the rule-state-conditioned energy.

---

## 2. Notation

| Symbol | Meaning |
|---|---|
| $N_D$ | number of demos in a puzzle (typically 1–3) |
| $\mathcal{D} = \{(x_\mathrm{in}^{D_i}, x_\mathrm{out}^{D_i})\}_{i=1}^{N_D}$ | demo pairs |
| $x_\mathrm{in}^{T}, x_\mathrm{out}^{T}$ | test pair (output known at training, unknown at inference) |
| $\hat{x}_0^{i}$ | source of bridge for instance $i$: input grid embedded into output shape, with `<mask>` where shapes don't overlap. Index $i \in \{D_1, ..., D_{N_D}, T\}$ |
| $x_1^{i}$ | target of bridge for instance $i$: known for demos, the unknown we're predicting for test |
| $x_t^{i}$ | bridge state for instance $i$ at time $t$ |
| $K$ | total number of iterations of the joint loop (we'll use $K=25$ as default) |
| $t_k = k/K$ | time at iteration $k$ |
| $\mathbf{r}^{(k)} \in \mathbb{R}^{M \times d_r}$ | rule state at iteration $k$. $M$ is number of "rule slots", $d_r$ is rule-state dimension |
| $f_\theta$ | shared denoiser. Takes one instance's bridge state + rule state + time + context. Outputs per-cell logits and a hidden summary vector |
| $\hat{x}_1^{i,(k)}$ | denoiser's prediction of clean target for instance $i$ at iteration $k$ |
| $\mathbf{h}^{i,(k)} \in \mathbb{R}^{d}$ | denoiser's hidden summary for instance $i$ at iteration $k$ (a pooled representation of the predicted clean state) |
| $s_i^{(k)} \in [0,1]$ | score of demo $i$'s prediction at iteration $k$ |
| $w_i^{(k)}$ | normalized weight of demo $i$ in the rule update (softmax over scores) |

---

## 3. The architectural picture (high level)

```
                    ┌─────────────────────────────────────────────┐
                    │            rule state  r^(k)                │
                    │    (shared across all instances)            │
                    └──────────────────────┬──────────────────────┘
                                           │ AdaLN-modulates each denoiser
        ┌──────────┬──────────┬────────────┼────────────┐
        ↓          ↓          ↓                         ↓
   ┌─────────┐┌─────────┐┌─────────┐                ┌─────────┐
   │  D1     ││  D2     ││  D3     │      ...       │  Test   │
   │ flow    ││ flow    ││ flow    │                │ flow    │
   │ x_t^D1  ││ x_t^D2  ││ x_t^D3  │                │ x_t^T   │
   └────┬────┘└────┬────┘└────┬────┘                └────┬────┘
        │          │          │                          │
        ↓          ↓          ↓                          ↓
   denoiser    denoiser    denoiser                 denoiser
        │          │          │                          │
        ↓          ↓          ↓                          ↓
   x̂_1^D1     x̂_1^D2      x̂_1^D3                   x̂_1^T
   h^D1       h^D2         h^D3                     h^T
        │          │          │                       (h^T is computed
        │          │          │                        but not used in
        │          │          │                        rule update)
        ↓          ↓          ↓
   score s1    score s2    score s3
   = accuracy against KNOWN x_out^Di
        │          │          │
        └──────────┼──────────┘
                   ↓
        weighted aggregation:
        r^(k+1) = α r^(k) + (1-α) Σ w_i h^Di
        where w_i = softmax(s_i / τ)
```

**In simple words:** every demo is a separate puzzle being solved in parallel. Each demo's flow advances independently in its own grid. After every iteration, we look at how well each demo is being solved (how close the predicted output is to the known correct output), and we use that to build a shared "rule context" — heavily weighted by whichever demo the model is solving best right now. That rule context flows back into all the denoisers (including the test denoiser) for the next iteration. Over $K$ iterations, the rule state stabilizes onto whatever explains all demos consistently. Since the test denoiser has been reading this rule state the whole time, by the end its prediction has been shaped by it.

---

## 4. State and bridge (recap from V0, unchanged)

### 4.1 Per-instance source

For each instance $i \in \{D_1, ..., D_{N_D}, T\}$:
$$
\hat{x}_0^i = \text{embed\_into\_output\_shape}(x_\mathrm{in}^i, \text{shape}(x_1^i))
$$

For test, at training, output shape is known (we have ground truth). At inference, output shape is unknown — V0's simplification (assume same as input) carries here.

### 4.2 Per-instance bridge

Independently for each instance $i$, the bridge conditional factorizes over cells:
$$
x_t^i[c] = \begin{cases}
\hat{x}_0^i[c] & \text{with prob } 1-t \\
x_1^i[c] & \text{with prob } t
\end{cases}
$$

**In simple words:** each cell, in each puzzle, independently flips a coin with probability $t$ of being already at the answer. Same as V0. The point is that this is computed *per instance* — demo 1's bridge state has nothing to do with demo 2's bridge state at the cell level.

### 4.3 Shared time

For simplicity in v1: **all instances share the same time $t_k = k/K$ at iteration $k$.** All bridges advance in lockstep.

A more sophisticated version would let each instance have its own $t$ (some demos converge faster). Defer for now.

---

## 5. The rule state

### 5.1 What it is

A tensor $\mathbf{r} \in \mathbb{R}^{M \times d_r}$ where:
- $M$ = number of "rule slots" (default $M = 16$)
- $d_r$ = rule slot dimension (default $d_r = 256$)

Total parameters: a learned initial state $\mathbf{r}^{(0)}_\text{init} \in \mathbb{R}^{M \times d_r}$ (tied across all puzzles, just an initialization).

**In simple words:** the rule state is a small fixed-size matrix. Think of it as "a workspace." Each row is a slot that can hold some piece of rule information. The model writes to and reads from these slots over the iterations.

### 5.2 What it represents (intuition, not enforced)

Heuristically, slots can specialize to:
- Which color maps to which color
- Which spatial transform applies (rotation, reflection, shift)
- Which objects move and which stay
- The output shape relative to input shape
- Etc.

We don't enforce any of this. The slots are just a continuous workspace for the model to use. Specialization is emergent if it happens.

### 5.3 Initial state

At $k=0$:
$$
\mathbf{r}^{(0)} = \mathbf{r}^{(0)}_\text{init}
$$

A learned tensor. Same initialization for every puzzle. The model "writes" the puzzle-specific rule into this state across iterations.

**Why a learned init and not zeros:** zero rule state means AdaLN modulation does nothing at $k=0$, so the denoiser at $k=0$ is identical for all puzzles regardless of demos. We want demo information to enter through attention even at $k=0$, but the rule-state channel should also have a useful prior. A learned non-zero init gives that.

---

## 6. The denoiser

### 6.1 Signature

$$
f_\theta: (x_t^i, \mathbf{r}, t, c^i) \mapsto (\text{logits}^i, \mathbf{h}^i)
$$

where:
- $x_t^i$: bridge state for instance $i$ (a discrete grid sequence)
- $\mathbf{r}$: shared rule state $\in \mathbb{R}^{M \times d_r}$
- $t$: scalar time
- $c^i$: per-instance context. For demos: the demo's input grid + the demo's bridge state structure. For test: the test input + the test bridge state.
- $\text{logits}^i$: per-cell logits over vocab, shape (cells, $|\mathcal{V}|$)
- $\mathbf{h}^i \in \mathbb{R}^{d}$: pooled hidden summary of instance $i$'s state at this iteration

### 6.2 Internal architecture

Bidirectional transformer, V0 backbone. Modifications:

1. **Sequence content per instance.** Each forward pass processes ONE instance, not all of them concatenated. The sequence for instance $i$ is:
   ```
   <test> x_in^i <grid> x_t^i
   ```
   Just the input and the bridge state. **No demos in the sequence.** Demos communicate through the rule state, not through attention.

2. **Time conditioning.** AdaLN with sinusoidal time embedding (same as V0).

3. **Rule conditioning (NEW).** Additional AdaLN modulation conditioned on a pooled summary of the rule state:
   $$
   \mathbf{r}_\text{pool} = \text{Pool}(\mathbf{r}) \in \mathbb{R}^{d_r}
   $$
   $$
   \text{AdaLN-rule}(x; \mathbf{r}) = (1 + \gamma_r(\mathbf{r}_\text{pool})) \cdot \text{LN}(x) + \beta_r(\mathbf{r}_\text{pool})
   $$
   where $\gamma_r, \beta_r$ are linear projections from $d_r$ to $d_\text{model}$.

4. **Rule cross-attention (also NEW, complementary to AdaLN modulation).** Additional cross-attention layer per block: queries from instance state, keys/values from rule state slots.
   $$
   x_\text{attn} = x + \text{CrossAttn}(Q=x, KV=\mathbf{r})
   $$

   Why both AdaLN and cross-attention: AdaLN is a global gating signal; cross-attention lets specific cells selectively read specific rule slots. They serve different purposes and stack cleanly.

5. **Hidden summary head.** A pooling layer at the top of the denoiser that produces $\mathbf{h}^i$:
   $$
   \mathbf{h}^i = \text{MeanPool}(z^i_\text{final-layer}[\text{bridge cells only}])
   $$
   This hidden vector is what gets passed up to the rule update.

**In simple words:** for each instance, we run a transformer that sees only its own input and bridge state, but the transformer's normalization layers and one cross-attention layer per block are conditioned on the shared rule state. The transformer outputs both the prediction for this instance AND a pooled summary vector that says "here's what I think this instance is about." That summary feeds into the rule update.

### 6.3 Block structure

Per layer:
```
x_norm     = AdaLN_time(x; t)
x_norm     = AdaLN_rule(x_norm; r)
x          = x + Attention(x_norm)
x          = x + CrossAttn(Q=x, KV=r)        # NEW: rule cross-attention
x_norm     = AdaLN_time_ffn(x; t)
x_norm     = AdaLN_rule_ffn(x_norm; r)
x          = x + FFN(x_norm)
```

All AdaLN projections zero-init (same as V0). The rule cross-attention's output projection is also zero-init, so at training start the model behaves like V0.

---

## 7. The cross-instance update rule

This is the load-bearing new mechanism. After each iteration, we update the rule state using the demo predictions and their scores.

### 7.1 Step-by-step

**Step 1 — Per-instance forward pass.**
For each instance $i$ (all demos AND test):
$$
(\text{logits}^i, \mathbf{h}^i) = f_\theta(x_{t_k}^i, \mathbf{r}^{(k)}, t_k, c^i)
$$

The denoiser's prediction:
$$
\hat{x}_1^{i,(k)} = \arg\max_v \, \text{logits}^i_{c, v} \quad \text{per cell } c
$$

(Or sample stochastically; argmax for default.)

**In simple words:** every instance gets one forward pass through the same denoiser. Each one outputs its predicted clean grid and a summary vector.

**Step 2 — Score each demo.**

For demos $i \in \{D_1, ..., D_{N_D}\}$, score against known target:
$$
s_i^{(k)} = \frac{1}{|\text{cells}^i|} \sum_{c \in \text{cells}^i} \mathbf{1}[\hat{x}_1^{D_i,(k)}[c] = x_1^{D_i}[c]]
$$

(Cell accuracy, in $[0,1]$.)

**In simple words:** for each demo, the score is the fraction of cells the denoiser got right. We have ground truth for demos because they ARE the demonstrations. This is not cheating — it's the whole point of demos.

**Test gets no score** (no ground truth at inference, so we don't use ground truth at training either to keep training/inference symmetric).

Alternative score: log-likelihood of correct token instead of accuracy. More gradient-friendly. Use this for v1:
$$
s_i^{(k)} = \frac{1}{|\text{cells}^i|} \sum_c \log p_\theta(x_1^{D_i}[c] \mid x_{t_k}^{D_i}, \mathbf{r}^{(k)}, t_k, c^{D_i})
$$

(Mean log-prob of correct token under the denoiser's distribution. In $(-\infty, 0]$. Higher is better.)

**In simple words:** instead of "what fraction of cells were exactly right," we use "how confident was the model in the correct cell on average." This is differentiable, which matters because gradients need to flow through the score into the rule update.

**Step 3 — Compute weights.**

Softmax over scores with temperature:
$$
w_i^{(k)} = \frac{\exp(s_i^{(k)} / \tau)}{\sum_{j} \exp(s_j^{(k)} / \tau)}
$$

Default $\tau = 0.1$. Smaller $\tau$ = more concentration on best demo.

**In simple words:** the demo doing best gets the largest weight. The temperature controls how aggressively. At $\tau \to 0$, only the single best demo contributes. At $\tau \to \infty$, all demos contribute equally.

**Step 4 — Aggregate hidden summaries.**

$$
\bar{\mathbf{h}}^{(k)} = \sum_{i \in \text{demos}} w_i^{(k)} \, \mathbf{h}^{D_i}
$$

**In simple words:** the demos' hidden summaries get averaged, weighted by who's doing best. Test's hidden summary is computed but not used here.

**Step 5 — Update rule state.**

Project $\bar{\mathbf{h}}^{(k)}$ to rule slot space and combine with current rule state:
$$
\Delta \mathbf{r}^{(k)} = \text{Update}(\mathbf{r}^{(k)}, \bar{\mathbf{h}}^{(k)})
$$
$$
\mathbf{r}^{(k+1)} = \alpha_r \mathbf{r}^{(k)} + (1 - \alpha_r) \Delta \mathbf{r}^{(k)}
$$

The Update function: a small transformer block that takes $\mathbf{r}^{(k)}$ as queries and $\bar{\mathbf{h}}^{(k)}$ (broadcast/projected to $M$ slots) as keys/values. Output is the same shape as $\mathbf{r}^{(k)}$.

Concretely:
```
proj = Linear(d → M * d_r)
fan_out = proj(h_bar).reshape(M, d_r)            # (M, d_r)
q = r^(k)                                          # (M, d_r)
attn_out = MultiHeadAttention(Q=q, KV=fan_out)     # (M, d_r)
delta_r = LayerNorm(attn_out + r^(k))
r^(k+1) = α_r * r^(k) + (1-α_r) * delta_r
```

Default $\alpha_r = 0.5$ (half new, half old per iteration).

**In simple words:** the weighted demo summary gets fanned out into $M$ slot proposals, and the current rule state attends to those proposals to produce an update. A momentum-like mixing prevents the rule state from changing too violently between iterations.

### 7.2 Why this works (intuition)

The rule state at iteration $k$ is approximately "the things that explain demos best so far." If demo $D_2$ is currently being solved with high confidence, then the model's hidden summary for $D_2$ contains a representation of "what got me there." We push this into the rule state. Next iteration, all denoisers (including the others demos AND the test) read this updated rule state. Other demos that share the rule should now solve better. Demos that have a *different* rule will continue to fail and get downweighted.

Eventually, the rule state stabilizes onto the rule that best explains all demos jointly. The test, which has been listening to this rule state the whole time, produces a prediction consistent with it.

### 7.3 Why the test doesn't contribute

If the test's hidden summary contributed to the rule state, the rule state would drift toward whatever makes the test pair internally consistent — but we have no ground truth to anchor that drift. The rule could be any self-consistent fiction.

By keeping the test out of the rule update, the rule state is anchored only by demos (which have ground truth). The test passively inherits whatever rule the demos collectively support.

This asymmetry — demos write, test only reads — is the formal mechanism by which few-shot generalization works in this architecture.

---

## 8. Bridge advancement (per instance, per iteration)

After computing $\hat{x}_1^{i,(k)}$ at iteration $k$, advance each instance's bridge state from $t_k$ to $t_{k+1}$.

For each cell $c$ in instance $i$:
- If currently at source ($x_{t_k}^i[c] = \hat{x}_0^i[c]$): flip to $\hat{x}_1^{i,(k)}[c]$ with probability
$$
p_\text{flip} = \frac{t_{k+1} - t_k}{1 - t_k}
$$
- If currently at target: stay.

Same as V0 §4.5. All instances advance simultaneously and independently — the cross-instance coupling is in the rule state, not in the bridge dynamics.

**In simple words:** each instance's grid evolves toward its own predicted clean output, cell by cell, at the same rate. Demos move toward their known outputs (which we have). Test moves toward the model's current best guess of test output.

---

## 9. Training

### 9.1 Per-step procedure

For each training step:

```
Sample a batch of puzzles. Each puzzle is (D_1, ..., D_{N_D}, T) with all targets known.

For each puzzle in the batch:
    Initialize bridges:
        for instance i in (D_1, ..., D_{N_D}, T):
            x_hat_0^i = embed_into_output_shape(x_in^i, shape(x_out^i))
            sample t_init ~ Uniform(0, 1)        # see §9.3
            x_t^i = sample_bridge(x_hat_0^i, x_out^i, t_init)
    
    Initialize rule state:
        r = r_init           # learned parameter, broadcast to batch
    
    For k in 0..K_train-1:
        For each instance i:
            (logits^i, h^i) = denoiser(x_t^i, r, t_init, c^i)
        
        # score demos
        for i in demos:
            s_i = mean_log_prob(logits^i, x_out^i)
        
        # weights
        w = softmax(s / tau)
        
        # aggregate
        h_bar = sum_i w_i * h^Di
        
        # update rule
        delta_r = rule_update_module(r, h_bar)
        r = alpha_r * r + (1 - alpha_r) * delta_r
        
        # advance bridges
        # NOTE: at training, we don't actually advance; see §9.3 for why
    
    # final loss: cross-entropy on test prediction
    loss = cross_entropy(logits^T, x_out^T)
    
    # plus optional auxiliary losses; see §9.4
```

### 9.2 Gradient flow

Gradients flow:
- Through the test denoiser: standard CE loss → denoiser parameters.
- Through the rule state across all $K_\text{train}$ iterations: backprop through time. The test denoiser at iteration $K_\text{train}-1$ depends on $\mathbf{r}^{(K_\text{train}-1)}$, which depends on $\mathbf{r}^{(K_\text{train}-2)}$ and demo summaries at iteration $K_\text{train}-2$, etc.
- Through demo denoisers: their scores feed into the rule state, so gradients flow back into demo predictions and thence into the denoiser parameters.

This is a recurrent computation graph. Memory cost scales with $K_\text{train}$. Default $K_\text{train} = 4$ at training (small enough to fit; large enough to learn the recurrence). Inference uses larger $K = 25$.

**In simple words:** during training, we unroll the iteration $K_\text{train}$ times and let gradients flow through the whole unrolled graph. The model learns to use the rule state effectively because the loss directly depends on what the rule state ends up being.

### 9.3 Time sampling at training

Two regimes:

**Regime A (synchronized time, default for v1).** All $K_\text{train}$ iterations of one puzzle share a single $t$ sampled uniformly. Bridge state $x_t^i$ is sampled once at this $t$ and re-used. The rule state still iterates $K_\text{train}$ times, but the bridges don't advance. We're learning "for this $t$, what does the rule converge to."

Why: the iteration is over the rule state, not over time. Mixing both in one short training unroll is hard.

**Regime B (advancing time, deferred).** Bridges advance through $K_\text{train}$ time steps. Each iteration sees a different $t$. Closer to inference, but harder to train.

Use Regime A for v1. Switch to B if Regime A trains but inference behaves badly.

### 9.4 Auxiliary losses

In addition to the test loss, optionally add:

**Demo CE loss:**
$$
\mathcal{L}_\text{demo} = \frac{1}{N_D} \sum_i \text{CE}(\text{logits}^{D_i}, x_1^{D_i})
$$
At final iteration $k = K_\text{train} - 1$. Forces demos to actually be solved correctly by the end.

**Rule consistency loss:**
$$
\mathcal{L}_\text{consistency} = \| \mathbf{r}^{(K_\text{train})} - \mathbf{r}^{(K_\text{train}-1)} \|^2
$$
Penalizes large rule-state changes near the end of iteration. Encourages convergence.

Total:
$$
\mathcal{L} = \mathcal{L}_\text{test} + \lambda_d \mathcal{L}_\text{demo} + \lambda_c \mathcal{L}_\text{consistency}
$$

Defaults: $\lambda_d = 1.0$, $\lambda_c = 0.01$.

### 9.5 Worked example (one training step)

Consider a puzzle with $N_D = 2$ demos and 1 test. Set $K_\text{train} = 3$, time $t = 0.5$ sampled.

Initialization:
- Embed all four bridges (D1, D2, T sources from inputs, targets known for D1, D2; T target known but not used until loss).
- Sample bridge states at $t = 0.5$: each cell in each instance is independently at source or target with prob 0.5.
- Rule state: $\mathbf{r}^{(0)} = \mathbf{r}_\text{init}$ (learned param).

Iteration 0:
- Denoiser pass on D1: outputs logits and $\mathbf{h}^{D_1}$. Suppose log-prob of D1 target = -1.2.
- Denoiser pass on D2: outputs logits and $\mathbf{h}^{D_2}$. Log-prob of D2 target = -0.4.
- Denoiser pass on T: outputs logits and $\mathbf{h}^{T}$.
- Scores: $s_1 = -1.2$, $s_2 = -0.4$. Softmax with $\tau=0.1$: $w_1 \approx 0.0003$, $w_2 \approx 0.9997$. D2 dominates.
- Aggregate: $\bar{\mathbf{h}}^{(0)} \approx \mathbf{h}^{D_2}$.
- Rule update: $\mathbf{r}^{(1)} = 0.5 \mathbf{r}^{(0)} + 0.5 \cdot \text{rule\_update}(\mathbf{r}^{(0)}, \bar{\mathbf{h}}^{(0)})$.

Iteration 1:
- All denoisers re-run with new $\mathbf{r}^{(1)}$.
- D1's score improves because the rule now contains D2-aligned information. Now D1 log-prob = -0.7, D2 = -0.3. Weights: $w_1 \approx 0.018$, $w_2 \approx 0.982$. D2 still dominates but D1 contributes more.
- Aggregate, update.

Iteration 2 (final):
- Both demos solving well: D1 log-prob = -0.4, D2 = -0.3. Weights: $w_1 \approx 0.27$, $w_2 \approx 0.73$.
- Final rule state $\mathbf{r}^{(3)}$.

Loss:
- Test logits at iteration 2 → CE against $x_\mathrm{out}^T$.
- Backprop through three iterations of the rule recurrence.

**In simple words:** at iteration 0, demo 2 is being solved well so its representation dominates the rule state. By iteration 1, the rule state has been shaped by demo 2's success, and demo 1 starts solving better too. By iteration 2, both demos are doing well and contribute roughly equally. The test prediction at iteration 2 has been conditioned on a rule state shaped by both. Loss flows back through this whole graph.

---

## 10. Inference

### 10.1 Procedure

```
Given: D = (D_1, ..., D_{N_D}), x_in^T (test input). Output: predicted x_out^T.

Initialize:
    for each instance i in (D_1, ..., D_{N_D}, T):
        x_hat_0^i = embed_into_output_shape(x_in^i, shape(x_out^i))
        # for test, output shape = test input shape (V0 simplification)
        x_t^i = x_hat_0^i      # start at t = 0
    r = r_init
    
For k in 0..K-1:
    t = k / K
    t_next = (k+1) / K
    
    # forward pass for each instance
    for instance i:
        (logits^i, h^i) = denoiser(x_t^i, r, t, c^i)
        x_1_pred^i = argmax(logits^i)
    
    # score demos against known targets (we always have demo outputs)
    for i in demos:
        s_i = mean_log_prob(logits^i, x_out^Di)
    w = softmax(s / tau)
    h_bar = sum_i w_i * h^Di
    
    # rule update
    delta_r = rule_update_module(r, h_bar)
    r = alpha_r * r + (1 - alpha_r) * delta_r
    
    # advance each instance's bridge
    flip_prob = (t_next - t) / (1 - t + eps)
    for instance i:
        still_src = (x_t^i == x_hat_0^i)
        flip = still_src & (uniform() < flip_prob)
        x_t^i = where(flip, x_1_pred^i, x_t^i)
    
    # halting check
    if energy_or_acceleration_criterion(r_history, k) < tau_halt:
        break

return x_t^T trimmed to output shape
```

### 10.2 Halting

Use the rule-state plateau as the convergence signal:
$$
\Delta r^{(k)} = \| \mathbf{r}^{(k)} - \mathbf{r}^{(k-1)} \|_2 / \| \mathbf{r}^{(k-1)} \|_2
$$

Halt when $\Delta r^{(k)} < \tau_\text{halt}$ for two consecutive iterations.

Why rule-state plateau (not bridge plateau): bridges always reach $t=1$ regardless of correctness. The rule state is what should stabilize when the model has "figured out" the rule.

### 10.3 What if demos disagree

If demos genuinely encode different rules (which can happen on adversarial puzzles), the rule state will oscillate or compromise. Indicators:
- Demo scores remain low across iterations (no demo above ~0.5 mean log-prob).
- Rule state $\Delta r$ doesn't decay.
- Different inference runs (with different bridge sampling seeds) produce different outputs.

In this case the model is genuinely uncertain. We can:
- Sample multiple inference runs, score each by demo-fitting quality, pick best.
- Increase $K$.
- Increase rule update temperature $\tau$ to allow more demos to contribute (rather than just trusting the best one).

### 10.4 Cost

Per inference: $K \times (N_D + 1)$ denoiser forward passes plus $K$ rule updates. For default $K=25$, $N_D=3$: 100 denoiser calls per puzzle. Compared to V0's 25 calls. ~4× cost for the recurrence.

---

## 11. Hyperparameters

| Symbol | Default | Notes |
|---|---|---|
| $L$ | 12 | denoiser depth |
| $d_\text{model}$ | 512 | denoiser width |
| $h$ | 8 | attention heads |
| $M$ | 16 | rule slots |
| $d_r$ | 256 | rule slot dim |
| $K$ | 25 | inference iterations |
| $K_\text{train}$ | 4 | training unroll length |
| $\tau$ | 0.1 | demo score softmax temperature |
| $\alpha_r$ | 0.5 | rule state momentum |
| $\lambda_d$ | 1.0 | demo CE weight |
| $\lambda_c$ | 0.01 | rule consistency weight |
| $\tau_\text{halt}$ | 0.05 | rule plateau threshold |
| $\text{lr}$ | 3e-4 | AdamW peak |
| $\text{warmup}$ | 1000 | linear warmup steps |

---

## 12. Implementation notes

### 12.1 Module layout

New modules on top of V0:

- `RuleState`: holds $\mathbf{r}_\text{init}$ as `nn.Parameter`. Method to expand to batch size.
- `RuleCrossAttention`: cross-attention layer used inside the denoiser block. Q from instance hidden state, KV from rule state.
- `RuleAdaLN`: AdaLN modulation conditioned on pooled rule state. Output projection zero-init.
- `RuleUpdater`: the module computing $\Delta \mathbf{r}^{(k)}$ from $(\mathbf{r}^{(k)}, \bar{\mathbf{h}}^{(k)})$. Small transformer block.
- `HiddenSummaryHead`: pooling + projection at top of denoiser, outputs $\mathbf{h}^i$.

V0 modules that change:
- `CDSFBlock`: add `RuleAdaLN` and `RuleCrossAttention` calls. Pass `r_pool` and `r` through.
- `CDSFModel.forward`: add `r` argument. Add hidden summary computation. Return `(logits, h_summary)` instead of just `logits`.
- `CDSFModel`: now operates on a single instance per call. The cross-instance loop is in a wrapper.

New top-level wrapper module:
- `CDFMCoupledFlow(model, rule_updater, rule_state)`: orchestrates the per-iteration pass: runs denoiser on each instance, computes scores, updates rule state, advances bridges. This is what `train.py` and `eval.py` call. (V0 modules `CDSFBlock` and `CDSFModel` keep their existing names — they live in V0's codebase.)

### 12.2 Batching

A "batch" is a batch of puzzles. Each puzzle has $N_D + 1$ instances. The denoiser sees a "batch" of size $B \cdot (N_D + 1)$ instances. The rule state is per-puzzle: shape $(B, M, d_r)$.

Internally, when running the denoiser on all instances at once, reshape the instance batch as $(B \cdot (N_D + 1), L_\text{seq}, d_\text{model})$. Rule state is broadcast to the right shape: each puzzle's $\mathbf{r}$ is replicated for all its instances.

After the forward pass, the per-instance hidden summaries are reshaped back to $(B, N_D + 1, d)$ and the rule update happens per-puzzle.

### 12.3 Variable demo count

Default $N_D = 3$. But sometimes only 1 or 2 demos available.

Solution: pad to $N_D = 3$ with "null demos" (all `<pad>` grids), and zero out their weights $w_i = 0$ before softmax. The score $s_i$ for null demos is $-\infty$, so softmax weights them to zero.

### 12.4 Test instance handling

Test denoiser is run alongside demos. Test hidden summary $\mathbf{h}^T$ is computed but ignored in rule aggregation.

At training, test ground truth IS available (it's training data). But it's only used for the final loss, not for the rule state. Discipline: treat the test pair exactly the same at training and inference, only use $x_1^T$ in the loss term.

### 12.5 Memory

$K_\text{train} = 4$ unrolled iterations, $N_D + 1 = 4$ instances per puzzle, batch 16 puzzles. Each iteration: 16 × 4 = 64 sequences through the denoiser. Total stored activations: 4 × 64 = 256 sequences worth of activations, gradient checkpointing each iteration.

Rough estimate at $L = 8500$ tokens, $d = 512$, fp16, gradient checkpointing: ~80 GB peak. Fits A100 80GB tight; shrink batch size or reduce $K_\text{train}$ otherwise.

If memory is an issue: detach the rule state across iterations, only backprop one iteration at a time. Sacrifices some learning signal for memory.

### 12.6 Initialization

- Denoiser: V0 init (Gaussian std 0.02 for Linear, std 0.02 for Embedding).
- AdaLN projections: zero-init (V0).
- RuleAdaLN projections: zero-init.
- RuleCrossAttention output projection: zero-init.
- RuleUpdater: standard transformer init.
- $\mathbf{r}_\text{init}$: Gaussian std 0.02.

At step 0, the rule state has no effect on the denoiser (zero-init modulations). The model behaves as V0 at step 0. As training progresses, the rule channel learns to carry information.

### 12.7 Debugging probes

Sanity checks before any long training run:

**Probe 1: equivalence to V0 at step 0.** Disable the rule update entirely (force $\mathbf{r}^{(k+1)} = \mathbf{r}^{(k)}$). Train. Loss should match V0 at this configuration. If not, the denoiser-side changes (RuleAdaLN, RuleCrossAttention) introduced a bug.

**Probe 2: rule ablation.** After training, run inference with rule update disabled. Cell accuracy should drop substantially. If it doesn't, the rule state isn't contributing — the model is solving via attention alone.

**Probe 3: best-demo dominance.** During training, log $w_i$ over iterations. Should see weights consolidate on the best-fitting demo at each step, then redistribute as other demos catch up. If weights stay uniform, the temperature $\tau$ is too high or the scores are saturated.

**Probe 4: rule state norm.** Track $\| \mathbf{r}^{(k)} \|$ over iterations. Should grow modestly and stabilize. Explosion suggests $\alpha_r$ too low or RuleUpdater poorly normalized. Collapse to zero suggests $\alpha_r$ too high or all updates canceling.

---

## 13. Open questions

These are deliberate unknowns. Decide during implementation or leave as ablations.

**Q1.** Should the rule state be the same for all demos, or should each demo see a slightly perturbed rule? Current design: same. Alternative: each demo sees $\mathbf{r} + \epsilon_i$ where $\epsilon_i$ is per-demo noise. Reduces the risk of getting stuck in a local rule.

**Q2.** Should the denoiser's hidden summary $\mathbf{h}^i$ depend on $\mathbf{r}^{(k)}$? If yes, $\mathbf{r}^{(k+1)}$ depends on $\mathbf{r}^{(k)}$ in a self-referential way. Current design: yes, since the denoiser reads $\mathbf{r}^{(k)}$. This is fine but creates more recurrent gradient flow.

**Q3.** Is the score function (mean log-prob) the right choice? Alternatives: hard accuracy (non-differentiable but more interpretable), edit distance (more graded), or a learned scorer.

**Q4.** Is the best-demo softmax the right aggregation? Alternatives: uniform average (no demo gets more weight), top-1 hard select (only the best contributes), learned weights (model picks weights itself).

**Q5.** Should the rule update have a "reset" mechanism? If the rule state goes to a wrong attractor early, we can never recover. Some explicit reset (e.g., periodic injection of $\mathbf{r}_\text{init}$) might help.

**Q6.** $K_\text{train} = 4$ vs. some larger value. Larger means more recurrence learned but more memory. Could use truncated BPTT or implicit-function-theorem solvers (deep equilibrium model style) at higher $K_\text{train}$.

---

## 14. What v1 inherits, modifies, and adds vs. V0

| Component | V0 | v1 |
|---|---|---|
| Vocabulary | 16 tokens | unchanged |
| State space | discrete grids ≤32×32 | unchanged |
| Bridge | masking, per-cell | unchanged (per instance) |
| Sequence layout | demos + test in one sequence | each instance is its own short sequence |
| Denoiser backbone | bidirectional transformer | unchanged |
| Time conditioning | AdaLN | unchanged |
| Rule conditioning | none | NEW: AdaLN-rule + cross-attention to rule state |
| Per-iteration computation | one forward pass | $N_D + 1$ forward passes + rule update |
| Rule state | none | NEW |
| Loss | CE on bridge cells | CE on test + demo CE + rule consistency |
| Inference | iterate denoiser, advance bridge | iterate jointly across instances, advance rule state, advance all bridges |
| Halting | acceleration on bridge state | rule state plateau |

The compute cost increases by $N_D + 1$ (~4×) per inference iteration and by $K_\text{train}$ (4×) per training step. So v1 is roughly 4–16× more expensive than V0 per puzzle. Worth it only if the cross-demo coupling actually helps.

---

## 15. Success criteria for v1

**v1 succeeds if:**
- Training stable: loss decreases, gradients bounded, rule state norm stable.
- Probe 1 passes: with rule update disabled, matches V0 performance.
- Probe 2 fails appropriately: with rule update disabled at inference (after training with it enabled), cell accuracy drops by >5 absolute points. This shows the rule state is doing real work.
- On ARC-AGI-1 eval (40 puzzles): pass@1 > V0's. Even a 2–3% absolute improvement is meaningful given the architectural complexity.

**v1 fails if:**
- Training diverges or memory blows up.
- Probe 1 fails: V0-equivalent config doesn't match V0.
- After training, ablating the rule update causes no performance drop. Means the rule state isn't being used — the model has routed around it.
- pass@1 same as V0 or worse at equal compute budget.

---

## 16. Changelog

- 2026-04-24: v1 spec drafted. Demo-coupled co-evolving flows with shared rule state. Rule state updated by score-weighted aggregation of demo hidden summaries. Test pair reads rule state but does not contribute to its update. Trained via unrolled BPTT over $K_\text{train}$ iterations with CE loss on test prediction plus auxiliary demo CE and rule consistency losses.
- 2026-04-24: Renamed from CDSF (Conditional Discrete Schrödinger Flow) to CDFM (Conditional Discrete Flow Matching). The Schrödinger framing was decorative; mathematically the model uses I²SB-style data coupling with a uniform reference, which is conditional masked-diffusion-style flow matching. SB-specific machinery (Sinkhorn / entropic OT / DDSBM IMF) was never used. New v1 wrapper class renamed `CDSFCoupledFlow` → `CDFMCoupledFlow`. V0 modules retain their `CDSF*` names in existing code. Rule state design and architecture are unchanged in this rename.
