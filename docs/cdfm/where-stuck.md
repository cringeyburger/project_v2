# Where we're stuck — the open architectural question

## The question, restated
> Vanilla transformers don't solve ARC. We've ruled out slot-based rule state, mirror-descent ICL framing, and SB framing. **What architectural mechanism would let a model induce composite rules from a few demos and apply them to new inputs?**

We have candidate directions (see `v1-design-space.md`) but no commitment. The presentation should land on the open question, not on a false answer.

---

## The live intuition we're working with

### Rules are untouchable
Treat rules as **fundamental**. The model never generates, induces, or composes rules. It only **acts consistently** with one. The "rule" is implicit in the joint conditional $p(x_1^\mathrm{test} \mid \text{demos}, x_0^\mathrm{test})$. **No rule slot anywhere.**

### Per-instance bridges, in parallel
Each demo and the test gets its own bridge. They evolve in parallel. They're **self-timed** — demo 1 might finish in 5 steps, demo 2 in 10. Different transformations have different depths. A shared workspace lets information flow across them.

### Two-sided trajectories (the meet-in-the-middle idea)
In each demo, we have **both** the input and the output. Why only run a forward bridge?

**Proposal:** in alternating timesteps, build trajectories from *both* directions:
- step 1: input takes one step toward output
- step 2: output takes one step toward input
- repeat until they intersect

Probability/stochasticity creates a **cloud of trajectories** branching like a tree. Where forward-cloud and backward-cloud overlap, we have candidate paths consistent with both endpoints.

**This has a real name.** It's the **honest Schrödinger bridge** (the reciprocal class). I²SB collapsed both sides into one closed-form per-cell mixture for tractability. The two-sided proposal is to *un-collapse* that.

### The test extension is where it gets interesting
- For **demos**: two-sided is over-engineered. We have $x_0^{(i)}$ and $x_1^{(i)}$ — the bridge is closed-form, no need to "search" for intersections, they're given.
- For **test**: we don't have $x_1^\mathrm{test}$. A forward-only bridge from $x_0^\mathrm{test}$ has no target to anchor to. So:
  - At iteration $k$, the model emits a **tentative** $\hat{x}_1^\mathrm{test}$.
  - Run a **backward bridge** from $\hat{x}_1^\mathrm{test}$ and a **forward bridge** from $x_0^\mathrm{test}$.
  - Loss = how badly the two **fail to meet** under the same dynamics that explain the demos.

This is a **consistency objective**, not a denoising objective. The test bridge must be coherent in both directions under the same model that explains the demo bridges. Crucially, the tentative $\hat{x}_1^\mathrm{test}$ isn't free — it's seeded from the demos.

### Why "test as active query"
The alternative is "test as another demo with a missing target," which is **symmetric**. Symmetric attention treats demos and test as exchangeable evidence. They aren't — demos are *given*, test is *unknown*. The asymmetry should be in the architecture: demos constrain, test extracts. KV-cache demos and queue test as queries — that's option α. Or shared sequence with distinguished role tokens — that's option β. The asymmetry is what makes the problem **ICL**, not just denoising.

---

## What's not yet decided

### The first decision (cascades into everything else)
Does the test bridge have a **hypothesized $\hat{x}_1$** (two-sided, the intersection idea) or **just $x_0^\mathrm{test}$** (one-sided, V0-style)?

### The second decision
Which cross-iteration coupling primitive? α (iterated KV cache) / β (recurrence token) / γ (latent bus)?

### The third decision
Do we add **object-aware representation** as a parallel axis (encoder that segments → bridge over object-tokens, not cell-tokens), or stick with cell-tokens for v1?

### Open: continuous vs discrete tokens
User has pointers on this they haven't shared yet. The decision affects whether the bridge state lives in grid space or latent space (the JEPA-style direction).

---

## What we explicitly will NOT redo
- Don't propose slot-based rule states again.
- Don't propose MD-ICL framing again.
- Don't lean on a single paper's theory to validate the design. We design, train, measure.
- Don't propose things deferred for clear reasons (TTFT, NVARC data, μP) as if they were architectural fixes — they are improvements that **compose with** whatever architectural work we do.

---

## My current best read (not committed)
Object-aware representation + latent bridge are most promising, **more so than just adding cross-iteration coupling**. Reasoning:
- Cross-iteration coupling alone doesn't directly address why per-cell loss fights rule learning.
- Object-aware addresses the correlated-error failure mode at 5k steps directly.
- Latent bridge addresses the same problem from a different angle — bridge dynamics in concept space, not pixel space.
- These two **compose** into a single coherent architecture.

But user has not committed to any of these. This is the live edge.

---

## TL;DR for the slide
- We ruled out three wrong directions. Each had a real lesson behind the rejection.
- We agreed on what v1 should preserve: per-instance bridges, cross-iteration recurrence, BPTT, asymmetric demo/test roles, no rule slot.
- The open question is the **mechanism** for cross-demo information flow + how the test queries the demos. The two-sided trajectory + meet-in-the-middle is the most interesting live thread.
- Expect to design, train, measure. No paper's theory is doing the work for us.
