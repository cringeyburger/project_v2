# v1 design space — what we rejected, what we keep

## What v1 is trying to fix
V0 is a vanilla bidirectional transformer with iteration. Vanilla transformers don't solve ARC at any scale we can run. v1 must add a **mechanism** beyond "transformer + denoising loop." Specifically: a mechanism that lets the model **induce** composite rules from few demos and **apply** them to new inputs.

The 5k V0 result told us per-cell loss fights rule learning (errors are correlated, cell acc 83% but pass@1 0%). v1 must either change the objective, the representation, the cross-demo information flow, or all three.

---

## What we rejected (and why)

### ❌ Slot-based rule state
The first v1 draft had a fixed-slot rule tensor $\mathbf{r} \in \mathbb{R}^{16 \times 256}$ that the demos wrote into and the test read from.

**Why it's wrong:** Rules don't decompose into 16 slots. There's no reason to commit to that shape. It's a bolted-on Hopfield-style abstraction. Any fixed-shape "rule object" hits the same problem.

**Stronger version of the same lesson (from a later turn):** rules are **not something we generate, induce, or compose**. Treat rules as fundamental — the model only acts consistently with them, never *produces* one. This means **no rule slot anywhere in the architecture**.

### ❌ Test as passive consumer of rule state
Original v1 had the test grid passively reading from an aggregated rule representation built by the demos.

**Why it's wrong:** The test should be an **active query** that probes the demos directly. The asymmetry between demos (given) and test (unknown) is what makes the problem ICL — flatten that asymmetry and you've turned the architecture into symmetric denoising.

### ❌ Demos separated from test in attention context
The first v1 draft kept demos and test in different attention contexts.

**Why it's wrong:** Over-correction. Demos and test should share attention; the cross-iteration coupling is what should be different, not the per-iteration attention pattern.

### ❌ Mirror-Descent ICL framing
We considered framing v1 around the recent paper *Transformers Implement Mirror Descent for ICL* (D'Angelo & Flammarion, 2026). The paper proves a 3-layer transformer can implement one step of EG/MD on a synthetic mixture-of-transition-distributions task.

**Why it's wrong:** ARC's "rule" is a **program**. The MD-ICL paper's latent variable is a **simplex point of fixed low dimension**. Mirror descent on a simplex says nothing about inferring programs from demonstrations. People have tried and tested transformers on ARC-AGI; the math of MD-ICL doesn't carry over to a combinatorial hypothesis space just because you reframe it.

**Lesson:** "just because you reframed something, doesn't mean it works for any field. you need to look at the maths." Don't let theoretical-sounding lenses substitute for confronting actual problem structure.

### ❌ Schrödinger-Bridge framing (carried over from V0 → CDFM rename)
Already covered in `v0-cdfm.md`. Dropped because we never used SB-specific machinery; the math is conditional masked diffusion. Honesty about what the model is.

---

## What we keep for v1

### ✅ Per-instance bridges
Each demo $(x_0^{(i)}, x_1^{(i)})$ and the test $(x_0^\mathrm{test}, ?)$ has its **own** bridge — its own intermediate state, its own noise schedule, its own per-cell flip dynamics. Not one big joint bridge.

In V0, demos were frozen ICL context and only the test had a bridge. v1's claim: demos should also evolve on their own bridges. The model sees all of them at every iteration.

### ✅ Cross-iteration recurrence as an architectural primitive
V0's iteration loop only updates the bridge state — model weights re-process from scratch each step, no persistent activation across iterations. v1: some hidden state (KV cache, latent tokens, "workspace") **persists from iteration $k$ to $k+1$**. The model accumulates inference rather than re-deriving it every step.

This is the explicit acknowledgment that **iteration = rule refinement**, not just bridge advancement.

### ✅ BPTT training over $K_\mathrm{train}$ iterations
Train through the iteration loop with real recurrent gradient signal (not just predicting $x_1$ from a single random $x_t$). $K_\mathrm{train}$ is small (4–8) for tractability. Inference can use longer rollouts.

### ✅ Score-weighted demo aggregation (the *idea*, not the implementation)
Motivation: at iteration $k$, some demos are "more confidently fit" by the current dynamics than others. Weight high-score demos more when they pass information to the test. The wrong implementation was a softmax over slots; the *idea* (use demos differentially based on fit) survives.

### ✅ Symmetric training/inference
Test ground-truth is used **only in the loss**, never as architectural input. Training and inference see the same model interface.

---

## Candidate mechanisms still on the table

### Cross-iteration coupling — three sub-options
- **α (iterated demo KV cache):** demos cached as keys/values; cache refreshed each iteration using current test bridge state as context; test cross-attends to the refreshed cache.
- **β (single sequence + per-iteration recurrence token):** demos and test in one sequence (V0 style); add a small "recurrence token" that accumulates state across iterations.
- **γ (latent bus per iteration):** small set of latent tokens, demos+test share sequence, latents persist across iterations as a workspace.

### Object-aware representation
The 5k checkpoint shows correlated errors. If the model thinks in **objects** rather than independent cells, getting one cell of an object wrong tends to mean getting the whole object wrong, which would get penalized as a whole — better gradient signal for *rule* learning.

### Latent bridge / JEPA-style
Bridge dynamics happen in **learned latent space** rather than grid space. Encoder + decoder around the flow. Single-pixel errors don't matter; the model is forced to think at the right level.

### Two-sided trajectory (the live intuition)
For demos: forward bridge from input + backward bridge from output, find where they meet. For the test: model emits a tentative $\hat{x}_1^\mathrm{test}$, runs a backward bridge from it and a forward bridge from $x_0^\mathrm{test}$; loss = how badly they fail to meet under the same dynamics that explain the demos. **Consistency objective**, not denoising objective. (This is the live thread — see `where-stuck.md`.)

### Self-timed bridges
Different transformations have different "depths." A color-swap is 1 step; a fill-then-rotate is many. Each cell (or each demo) gets its **own progress variable** $t^{(i,c)} \in [0,1]$, advanced by the model's confidence at that cell. Halt per-cell. The shared workspace sees demos at heterogeneous $t$, tagged accordingly.

---

## User design preferences (constraints v1 has to respect)
- Energy/attractor framing is welcome **only if integrated, not bolted on**.
- **No explicit rule extraction.** The "rule" stays implicit in the dynamics.
- Demos must be **more than flat ICL context**. Cross-demo information flow is required.
- Test should be an **active query**, not passive reader.
- Want something **genuinely novel** — not "transformer + obvious wrapper."
- Architecture must have **mathematical substance**, not just vibes.
