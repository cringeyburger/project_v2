# Docs

Three layers, by how current they are.

| | what it holds | trust |
|---|---|---|
| [`cdfm/`](cdfm/) | the current architecture and the open question | current |
| [`results/`](results/) | condensed numbers, tables and citations for every experiment | current |
| [`archive/`](archive/) | superseded designs and earlier conclusions | dated — read the archive README first |

---

## Coming back to this cold

Read in this order:

1. [`cdfm/state-2026-04-25.md`](cdfm/state-2026-04-25.md) — the resume point. Written
   deliberately as a snapshot: what the model is, what's running, what was settled, what wasn't.
2. [`cdfm/where-stuck.md`](cdfm/where-stuck.md) — the open architectural question and the live
   intuition (two-sided trajectories, meet-in-the-middle).
3. [`cdfm/v1-design-space.md`](cdfm/v1-design-space.md) — what was rejected and why. Read before
   proposing anything; three directions are already ruled out with reasons.

Then, as needed: [`cdfm/spec-v0.md`](cdfm/spec-v0.md) for how the code actually works, and
[`results/`](results/) for any specific number.

## `cdfm/` — current architecture

| file | what it is |
|---|---|
| [`overview.md`](cdfm/overview.md) | the arc of the project in one page |
| [`problem.md`](cdfm/problem.md) | ARC-AGI and the constraints it imposes (the scoreboard that bounds ambition) |
| [`spec-v0.md`](cdfm/spec-v0.md) | **the implementation contract.** Math, architecture, training, inference, gotchas, debug checklist, deferral ladder. The code is this document. |
| [`v0-cdfm.md`](cdfm/v0-cdfm.md) | V0 at narrative altitude + the 5k results |
| [`v1-design-space.md`](cdfm/v1-design-space.md) | rejected directions, kept commitments, candidate mechanisms |
| [`where-stuck.md`](cdfm/where-stuck.md) | the open question |
| [`open-decisions.md`](cdfm/open-decisions.md) | running decision list, plus the four named departures from textbook Schrödinger bridges |
| [`research-threads.md`](cdfm/research-threads.md) | eight threads from the literature — attractors as concepts, recurrent depth, input injection, attention as an adiabatic limit |
| [`notes-5k-eval.md`](cdfm/notes-5k-eval.md) | close reading of the 5k checkpoint; identifies the *t*≈0 bucket as the real bottleneck |
| [`state-2026-04-25.md`](cdfm/state-2026-04-25.md) | project state snapshot |
| [`ref_papers/`](cdfm/ref_papers/) | extracted reference papers with figures |

### On the name

The architecture was specced as **CDSF** (Conditional Discrete Schrödinger Flow) and renamed to
**CDFM** (Conditional Discrete Flow Matching) on 2026-04-24. The rename was not cosmetic and it
was not only cosmetic either — worth being precise about which:

- **The mechanism never changed.** Same uniform cell-flip CTMC, same closed-form per-cell bridge,
  same data coupling, same objective, same iterated inference. One model throughout.
- **The claim changed.** The Schrödinger framing was decorative: Sinkhorn, entropic OT coupling
  and DDSBM IMF were never used, and the math is I²SB-style data-coupled flow matching —
  equivalent to conditional masked diffusion. The rename was an act of naming the thing
  correctly. (The CDSF spec had already disclaimed this in its own §1; the rename closed the gap.)
- **The roadmap changed, and this is the substantive part.** The CDSF deferral ladder is now
  partly dead: the rule-state design was rejected outright, and the DDSBM upgrade went with the
  SB framing. `spec-v0.md` §11 tags every entry LIVE or REJECTED.

The V0 code was `cdsf/` with `CDSF*` classes until the 2026-08 restructure renamed it to `cdfm/`.
Old checkpoints under `checkpoints/cdsf_v0/` keep their original path; new runs write to
`checkpoints/cdfm_v0/`. Weights are unaffected — the rebuilt model matches the 5k checkpoint's
logged parameter count exactly (63,357,440).

## `results/` — condensed findings

Twenty-one self-contained packets, each with the claims, numbers, tables and quotes for one
piece of work. Sections: project narrative and V0 (01–09), earlier diagnostics — TRM, EXP C,
representation (10–15), references (20–22), plot inventory and quotable numbers (30, 40).
Start at [`results/00_index.md`](results/00_index.md).

Originally written as source material for a talk, which is why it's unusually dense. That makes
it the fastest route back into any single result.

## `archive/` — superseded

See [`archive/README.md`](archive/README.md). Contains the rejected v1 draft, the March 2026 TRM
docs (several conclusions later overturned by the experiments in this same repo), and raw
SuRe-era experiment logs.
