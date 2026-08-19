# 07 · v1 — candidate mechanisms

Five candidates. They group into three orthogonal axes — **cross-iteration coupling**, **representation level**, **trajectory geometry**. Different combinations are possible.

---

## A · Cross-iteration coupling — three sub-options

### α · Iterated demo KV cache
- Demos cached as keys/values. Cache **refreshed each iteration** using current test bridge state as context.
- Test cross-attends to the refreshed cache.
- Asymmetry naturally encoded: demos = fixed context (cached), test = active query.

### β · Single sequence + per-iteration recurrence token
- Demos and test in one sequence (V0 style).
- **Add a small "recurrence token"** that accumulates state across iterations.
- Cheapest of the three; minimal architectural change from V0.

### γ · Latent bus per iteration
- Small set of **latent tokens** persist across iterations as a workspace.
- Demos + test share the sequence; latents act as the cross-iteration memory.
- Most expressive · most complexity.

---

## B · Object-aware representation
- 5 K checkpoint shows **correlated errors** (one wrong cell kills the object).
- If the model thinks in **objects** rather than independent cells, getting one cell of an object wrong tends to mean getting the whole object wrong → **whole object penalised** → better gradient signal for rule learning.
- Architecture: encoder that segments grid into object tokens before the bridge runs.

## C · Latent bridge / JEPA-style
- Bridge dynamics happen in **learned latent space** rather than grid space.
- Encoder + decoder around the flow.
- Single-pixel errors don't matter; the model is forced to think at the right level.

## D · Two-sided trajectory (the live intuition)
- For demos: forward bridge from input + backward bridge from output, find where they meet.
- For the test: model emits a tentative $\hat x_1^\text{test}$, runs a backward bridge from it AND a forward bridge from $x_0^\text{test}$.
- **Loss = how badly they fail to meet** under the same dynamics that explain the demos.
- A **consistency objective**, not a denoising objective.
- This is the **honest Schrödinger bridge** (the reciprocal class). I²SB collapses both sides into one closed-form per-cell mixture for tractability — the two-sided proposal is to **un-collapse** that.

## E · Self-timed bridges
- Different transformations have different "depths": colour-swap = 1 step, fill-then-rotate = many.
- Each cell (or each demo) gets its **own progress variable** $t^{(i,c)} \in [0,1]$, advanced by the model's confidence at that cell.
- **Halt per-cell.** The shared workspace sees demos at heterogeneous $t$, tagged accordingly.

---

## Composition matrix (slide-worthy)
| Axis | Options |
|---|---|
| **Coupling** (must pick one) | α (KV cache) · β (recurrence token) · γ (latent bus) |
| **Representation** (compose freely) | grid cells · objects · latent (JEPA) |
| **Trajectory geometry** (must pick one) | one-sided (V0 default) · two-sided (meet-in-the-middle) |
| **Time scheduling** | shared $t$ · self-timed per cell |

## Best-read direction (currently uncommitted)
> Object-aware representation + latent bridge are most promising — **more so than just adding cross-iteration coupling**.
> - Cross-iteration coupling alone doesn't directly address why per-cell loss fights rule learning.
> - Object-aware addresses the correlated-error failure mode at 5 K **directly**.
> - Latent bridge addresses the same problem from a different angle — bridge dynamics in concept space, not pixel space.
> - These two **compose** into a single coherent architecture.

But user has not committed. **This is the live edge of the project.**

## Quotable
> "**Iteration = rule refinement**, not just bridge advancement."

> "I²SB collapsed both sides into one closed-form per-cell mixture. The two-sided proposal is to **un-collapse** that."
