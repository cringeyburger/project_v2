# CDSF: TODO and Open Decisions

A running list of things we need to decide, fix, or design — with explanations. Tick off as we resolve.

Last updated: 2026-04-24

---

## A. What replaces the rule state $\mathbf{r}$?

**Decision needed.** v1 had a fixed-slot rule state $\mathbf{r} \in \mathbb{R}^{M \times d_r}$. We agreed that's wrong: rules don't decompose into $M$ slots, and "rule state" reintroduces explicit-rule extraction by another name.

**What I was actually planning to replace it with: iterated demo encoding + test as query.**

The idea:
- Demos sit in the model's context as token sequences (same as V0's flat sequence).
- At each iteration $k$, the demos get encoded into hidden states $z^{D_i,(k)}$ via the same denoiser pass that produces the predictions.
- These $z^{D_i,(k)}$ form a KV cache that the test cross-attends to.
- Across iterations, $z^{D_i,(k+1)}$ depends on $z^{D_i,(k)}$ — i.e., the demo encodings refine themselves over iterations, and they refine as a function of the test's current bridge state too.
- The test query at iteration $k+1$ is computed against the refined demo encodings.
- There is no separate "rule" object. The rule is the implicit conditional distribution induced by attention from test queries to refined demo keys/values.

Compared to v1's rule state:
- No fixed $M$. Demo memory grows with the number of demo cells.
- No explicit "rule slot" semantics. Demos are themselves the memory.
- Cross-iteration coupling is the demo-encoding refinement, not a separate update rule on $\mathbf{r}$.

The concrete change vs. V0: V0 does a flat single-pass attention from test to demos. The replacement does iterated attention where each iteration's demo encoding is conditioned on the previous iteration's test state.

- [ ] **A1.** Confirm "iterated demo encoding + test as query" is the right replacement, or propose a different mechanism.
- [ ] **A2.** If yes: decide how the iteration enters. Specifically, should each iteration's demo encoding take the previous iteration's test state as input, or be computed fresh each time? The first introduces real cross-iteration recurrence; the second is just V0 unrolled.
- [ ] **A3.** Decide how the KV cache from demos is structured. Per-token (every demo cell is a key) or pooled (each demo gets one summary vector). Per-token is more expressive; pooled is cheaper.

---

## B. Schrödinger bridge variants (Ch1-8 of the textbook): what we're using and what we're not

I re-read the chapters. Here's a quick map of what variants exist and what we should think about for our problem.

### Variants that exist in the textbook

| Variant | Location | What it does | Relevance to us |
|---|---|---|---|
| Standard dynamic SB | Ch2 | Bridge between $\pi_0$ and $\pi_T$ via SDE/CTMC | base framework |
| Gaussian SB | §5.1 | Closed-form when both endpoints Gaussian | not directly useful (we're discrete) |
| Generalized SB (mean-field) | §5.2 | Adds running cost $\mathcal{I}(x, p_t)$ depending on the current population density | could matter — see below |
| Multi-marginal SB | §5.3 | Multiple intermediate marginals at fixed times | relevant if we want intermediate "scratchpad" states |
| Unbalanced SB | §5.4 | Mass creation/destruction via growth rate $g$ | relevant for variable shapes (output bigger/smaller than input) |
| Branched SB | §5.5 | Multi-modal targets: primary branch + $K$ secondary branches | relevant if we want to model multiple plausible outputs |
| Fractional SB | §5.6 | Non-Markov fBM reference, Markov-lifted via OU | probably not useful for us |
| Discrete SB / DDSBM | Ch7 | CTMC-based, alternating Markovian/reciprocal projections | base framework for discrete |
| Adjoint matching SB | §6.5 | Trains using only energy gradients, no target samples | useful if we go to energy-based later |

### Branched SB specifically

§5.5 motivation: when the terminal $\pi_T$ has multiple modes (e.g., "stem cell can become neuron OR muscle cell"), standard SBs collapse to one mode. Branched SB explicitly models the branching: a primary trajectory loses mass to $K$ secondary branches over time, each targeting a different mode.

Mathematically: each branch is its own unbalanced SB. Mass conservation links them. The objective is a mass-weighted sum of per-branch costs.

**Why it could matter for ARC:** some puzzles have ambiguous demos where multiple rules are consistent. The model's terminal distribution should be multi-modal: "given these demos, the output could be A or B." Standard SB averages these into one wrong answer; branched SB keeps them separate.

**Why it probably doesn't matter for V0/v1:** ARC puzzles are designed to have a unique answer. Multi-modality is an exception, not the rule. Premature optimization to handle it.

### Generalized SB with mean-field interactions

§5.2 adds a term $\mathcal{I}(x, p_t)$ — a running cost that depends on the current population density. This is the slot in the math where cross-instance coupling could go.

Specifically: if we wanted demo bridges and test bridge to influence each other through the marginal, we could write $\mathcal{I}(x, p_t) = $ "how far is this state from being consistent with the rule implied by the current population." The HJB equation picks up this term cleanly (per Cor 5.7).

This is the formal version of "demos shape the field, test descends it." We haven't used it because we agreed cross-instance coupling lives in the denoiser parameters, not in the bridge dynamics. But if we ever wanted to put coupling in the dynamics directly, this is the slot.

### Adjoint matching (§6.5)

Trains the SB using only the energy gradient, without target samples. Relevant *if* we go full energy-based (V7 from spec-v0.md). Not relevant for I²SB-style data-coupled training.

- [ ] **B1.** Confirm we want to stay with standard discrete SB + I²SB-style data coupling (V0 baseline).
- [ ] **B2.** Decide whether branched SB is worth thinking about for ambiguous-demo puzzles. My take: defer.
- [ ] **B3.** Decide whether generalized SB (mean-field interaction) is the right formal home for cross-instance coupling. My take: useful framing, but implement coupling in the denoiser for now, not in the dynamics.

---

## C. How does our SB differ from the textbook's SB?

Our approach is not "the SB from the textbook." We've made several departures, some intentional, some by accident. Cataloging them:

### Departure 1 — Data coupling, not entropic OT coupling

Textbook: the SB requires the entropic OT coupling $\pi_{0,T}^\star$ (Sinkhorn output) to be exact (Prop 6.4).

Us: we use data coupling — pairs $(x_\mathrm{in}, x_\mathrm{out})$ come from the puzzle directly. No Sinkhorn.

Consequence: we are NOT solving the SB. We're solving conditional bridge regression with a given pairing. This is the I²SB simplification (Liu 2023, §6.4 of textbook). We sacrifice Prop 6.4 exactness for tractability.

### Departure 2 — Conditional generation, not unconditional bridging

Textbook: SB bridges two fixed distributions $\pi_0$ and $\pi_T$.

Us: we want $\pi_0$ and $\pi_T$ to depend on a context (demos). The "task" changes per puzzle.

Consequence: we're outside the textbook's formal scope. The textbook gives us tools (bridge, SOC, score matching) but not the conditional structure. We've added it ourselves via demo conditioning.

This is also why some textbook ideas don't transfer cleanly — e.g., "find the coupling" doesn't apply because the coupling is given, and the rule (which generates the coupling) is what we're trying to learn.

### Departure 3 — Discrete I²SB

Textbook covers I²SB only in continuous space (§8.1) and full DDSBM only in discrete (§7.6). The combination "I²SB in discrete state space" is not in the textbook.

Us: we're doing it. Each cell independently bridges from input value to output value via the masking conditional. This works mathematically — it's the per-cell factorization of the discrete bridge with paired endpoints — but it's not blessed by a textbook proposition.

### Departure 4 — Reference generator is per-cell uniform between two values

Textbook discrete SB (§7.2b): reference generator can be uniform over all states, or a pretrained model, etc.

Us: reference generator is uniform between just two values per cell — the source value and the target value. It's not a generic uniform CTMC over the whole vocab; it's a binary cell-wise CTMC.

Consequence: bridge sampling is trivial (one Bernoulli per cell). But the "reference process" is so degenerate it barely encodes anything about the structure of grids. A more structured reference (e.g., a pretrained masked diffusion model on grids) would be richer but harder to handle.

### Departure 5 — Iterated denoiser with input injection, halting, etc.

Textbook: SB inference is SDE/CTMC simulation. You run the optimal generator forward.

Us: we run a denoiser with input injection, halting based on acceleration, multiple iterations refining toward fixed point.

This is actually closer to MDLM/masked-diffusion inference patterns than to textbook SB simulation. The framing as "discrete SB" is partly retroactive — the actual computational pattern is closer to iterated denoising than to CTMC trajectory simulation.

### Bottom line

We're doing **discrete masked-diffusion-style iterated denoising with data coupling, conditioned on demos, dressed in SB language.** The SB framing gives us vocabulary and a cleaner story. It doesn't give us proofs of correctness — those would require the actual SB conditions (entropic OT coupling, full DDSBM, etc.).

**This isn't a problem unless we're claiming to solve the actual SB.** We aren't. We're using the framework as a design language.

- [ ] **C1.** Acknowledge the departures explicitly in any future writeups. We do "discrete I²SB-style conditional flow matching." Not "discrete Schrödinger bridge."
- [ ] **C2.** Decide if any of these departures should be reverted. My take: no. Each one is a deliberate simplification that makes V0 implementable. The right move is to be honest about them, not to add complexity.

---

## D. The active TODO list (decisions and work items)

Things we need to actually do, in rough priority order. Tick off as resolved.

### D.1. Architecture redesign (high priority)

- [ ] **D1.1** Replace the slot-based rule state with iterated demo encoding (Section A above). Decide on A1, A2, A3.
- [ ] **D1.2** Decide whether test should be passive consumer or active query (revisit §7.3 of spec-v1-rule-state.md). My current take: active query. Test queries the demo cache; demos don't write to a separate state at all.
- [ ] **D1.3** Put demos and test back in the same attention context (undo v1's separation). The cross-iteration coupling is in the iterative refinement of demo representations, not in keeping them apart.
- [ ] **D1.4** Decide on cross-instance coupling location: in the denoiser (current plan) or in the bridge dynamics (mean-field SB). Default: keep in denoiser.

### D.2. Continuous vs. discrete state space (you said you have pointers)

- [ ] **D2.1** Wait for your pointers on this. Don't commit further architecturally until we resolve.

### D.3. Pretraining curriculum

- [ ] **D3.1** Decide whether to add a Phase-0 pretraining: mask-and-recover on individual grids before introducing demos and rule application. My take: yes, this is nearly free and likely helps. Run an ablation later.
- [ ] **D3.2** If yes: spec the Phase-0 task. Each grid in RE-ARC gets its cells randomly masked, model predicts cells. Same denoiser, same vocabulary, no rule structure yet.

### D.4. Representation-first training (your Q10)

- [ ] **D4.1** Decide whether to commit to JEPA-style "learn representation where transformation is simple" instead of (or in addition to) output-accuracy training. This is a major architectural commitment.
- [ ] **D4.2** If yes: figure out what "simple transformation" means as a loss term. Options: low-rank operator $T$, sparse operator, low-capacity network for $T$, contrastive between different rules.
- [ ] **D4.3** Even if we don't go full JEPA, add an auxiliary loss that rewards simple latent structure. Cheap to add, likely helps.

### D.5. Cross-instance coupling concrete mechanism

After A1-A3 are resolved:
- [ ] **D5.1** Spec the iterated demo encoding mechanism in detail. What gets cached, when does it refresh, how does test query it.
- [ ] **D5.2** Spec the per-iteration loop. How many iterations at training, at inference. How loss flows back.
- [ ] **D5.3** Decide whether iteration shares time $t$ across all instances (Regime A in v1) or each instance has its own $t$ (Regime B).

### D.6. SB framing housekeeping

- [ ] **D6.1** Update spec-v0.md and spec-v1-rule-state.md to acknowledge the departures from textbook SB (Section C above).
- [ ] **D6.2** Decide if branched SB is worth integrating for ambiguous-demo puzzles. Default: no.

### D.7. Engineering / V0 housekeeping

- [ ] **D7.1** Re-evaluate V0 at later checkpoint (25k+ steps) to see if the trajectory continues. We stopped at 5k.
- [ ] **D7.2** Add the V0 fixes from the earlier code review (MASK_VAL bug in inference solve).
- [ ] **D7.3** Decide whether to keep training V0 or use V0 as scaffold for v2 directly.

---

## E. Things explicitly NOT to do (deferred indefinitely unless we change our minds)

These are things I might propose later that you should reject unless we have a specific reason:

- Branched SB for multi-modal outputs (too speculative for ARC)
- Fractional SB (non-Markov references) — overkill
- Adjoint matching — only relevant if we go full energy-based
- A separate "rule extraction" head — we agreed rules stay implicit
- Output-shape prediction in V0 — handled by V5 from spec-v0.md, not a V1 concern
- Per-puzzle TTFT — explicitly different from this architecture's mechanism

---

## F. The plan, summarized

The order I'd propose:

1. **Resolve A (rule state replacement).** This is the architectural blocker. Until we have the right cross-instance mechanism, everything else is downstream.

2. **Resolve D2 (your continuous-token pointers).** Big enough that it could change A.

3. **Resolve D3.1 (Phase-0 pretraining).** Cheap, likely helps, doesn't conflict with anything.

4. **Resolve D4 (representation-first commitment).** Big architectural decision. Probably the biggest single decision left.

5. **Spec v2 with all of the above resolved.**

Don't try to resolve everything at once. Pick A first, hash it out, then move to D2, etc.
