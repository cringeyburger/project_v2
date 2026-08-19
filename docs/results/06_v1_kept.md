# 06 · v1 — what we keep

Five commitments. These are not negotiable in the candidate space.

---

## ✅ Per-instance bridges
- Each demo $(x_0^{(i)}, x_1^{(i)})$ **and** the test $(x_0^\text{test}, ?)$ has its **own** bridge — its own intermediate state, its own noise schedule, its own per-cell flip dynamics.
- **Not** one big joint bridge.
- In V0, demos were frozen ICL context and only the test had a bridge. v1's claim: **demos should also evolve on their own bridges.** The model sees all of them at every iteration.

## ✅ Cross-iteration recurrence as an architectural primitive
- V0's iteration loop only updates the bridge state — model weights re-process from scratch each step, **no persistent activation across iterations**.
- v1: some hidden state (KV cache · latent tokens · "workspace") **persists from iteration $k$ to $k+1$**.
- Explicit acknowledgment that **iteration = rule refinement**, not just bridge advancement.

## ✅ BPTT training over $K_\text{train}$ iterations
- Train through the iteration loop with **real recurrent gradient signal** — not just predicting $x_1$ from a single random $x_t$.
- $K_\text{train}$ is small (4–8) for tractability. Inference can use longer rollouts.

## ✅ Score-weighted demo aggregation (the *idea*, not the slot implementation)
- At iteration $k$, some demos are "**more confidently fit**" by the current dynamics than others.
- Weight high-score demos more when they pass information to the test.
- The wrong implementation (softmax over slots) was rejected; **the idea — use demos differentially based on fit — survives.**

## ✅ Symmetric training/inference
- Test ground-truth is used **only in the loss**, never as architectural input.
- Training and inference see the same model interface.

---

## How to slide this
- **One slide, 5 cards.** Same look as the existing "what we rejected" page so the audience parses it visually.
- **Punchline at top:** "Five commitments — every candidate mechanism in v1 must respect all of them."

## Quotable lines
> "Demos must be **more than flat ICL context.** Cross-demo information flow is required."

> "**Iteration = rule refinement**, not just bridge advancement."

> "Test ground-truth lives in the loss, not in the architecture."
