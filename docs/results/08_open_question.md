# 08 · Where we're stuck — the open architectural question

## The question, restated (use as section opener)
> Vanilla transformers don't solve ARC. We've ruled out slot-based rule state, mirror-descent ICL framing, and SB framing.
>
> **What architectural mechanism would let a model induce composite rules from a few demos and apply them to new inputs?**

We have candidate directions but **no commitment**. The presentation should land on the open question, not on a false answer.

---

## The live intuition

### Rules are untouchable
- Treat rules as **fundamental**.
- The model never generates, induces, or composes rules. It only **acts consistently** with one.
- The "rule" is implicit in the joint conditional $p(x_1^\text{test} \mid \text{demos}, x_0^\text{test})$.
- **No rule slot anywhere.**

### Per-instance bridges, in parallel, self-timed
- Each demo and the test gets its own bridge. They evolve in parallel.
- Self-timed: demo 1 might finish in 5 steps, demo 2 in 10. Different transformations have different depths.
- A shared workspace lets information flow across them.

### Two-sided trajectories — the meet-in-the-middle idea
- In each demo, we have **both** the input and the output.
- **Why only run a forward bridge?**
- **Proposal:** in alternating timesteps, build trajectories from *both* directions —
  - step 1: input takes one step toward output
  - step 2: output takes one step toward input
  - repeat until they intersect
- Probability/stochasticity creates a **cloud of trajectories** branching like a tree. Where forward-cloud and backward-cloud overlap → candidate paths consistent with both endpoints.
- This is the **honest Schrödinger bridge** (the reciprocal class). I²SB collapsed both sides into one closed-form per-cell mixture for tractability. The two-sided proposal is to *un-collapse* that.

### The test extension
- For demos: two-sided is over-engineered — we have $x_0$ and $x_1$, the bridge is closed-form.
- For the test: we don't have $x_1^\text{test}$. A forward-only bridge from $x_0^\text{test}$ has no target to anchor to. So:
  - At iteration $k$, the model emits a **tentative** $\hat x_1^\text{test}$ — seeded from the demos, not free.
  - Run a backward bridge from $\hat x_1^\text{test}$ AND a forward bridge from $x_0^\text{test}$.
  - Loss = **how badly the two fail to meet** under the same dynamics that explain the demos.
- This is a **consistency objective**, not a denoising objective.

### Why test as active query
- The alternative — "test as another demo with a missing target" — is **symmetric**.
- Symmetric attention treats demos and test as exchangeable evidence. **They aren't.**
- Demos are *given*; test is *unknown*. The asymmetry should be in the architecture: **demos constrain, test extracts.**

---

## What's not yet decided (three nested decisions)

### 1. Test bridge — one-sided or two-sided?
- Hypothesised $\hat x_1$ + meet-in-the-middle (two-sided) **vs.** just $x_0^\text{test}$ (one-sided, V0-style).
- This decision **cascades into everything else**.

### 2. Cross-iteration coupling primitive
- α (iterated KV cache) / β (recurrence token) / γ (latent bus).

### 3. Representation level
- Object-aware (encoder that segments → bridge over object-tokens) **vs.** stick with cell-tokens for v1.

### Open: continuous vs discrete tokens
- Bridge state in grid space vs latent space (JEPA-style) — depends on user's pointers, not yet shared.

---

## Hard "do not redo" list (slide-worthy)
- Don't propose slot-based rule states again.
- Don't propose MD-ICL framing again.
- Don't lean on a single paper's theory to validate the design. **We design, train, measure.**
- Don't propose deferred items (TTFT · NVARC data · μP) as if they were architectural fixes — they **compose** with whatever architectural work we do.

---

## TL;DR for the closing slide
- We ruled out three wrong directions. Each had a real lesson behind the rejection.
- We agreed on what v1 must preserve.
- The open question is the **mechanism** for cross-demo information flow + how the test queries the demos.
- The two-sided trajectory + meet-in-the-middle is the most interesting live thread.
- **No paper's theory is doing the work for us.**
