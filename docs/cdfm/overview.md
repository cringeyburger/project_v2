# Overview — the arc of the project

## Goal
Few-shot rule induction on **ARC-AGI**.
Given a few demonstration `(input, output)` puzzle pairs, predict the test output for a new test input.

## Approach in one line
A **discrete flow-matching denoiser** that transports a test input grid to a test output grid, conditioned on demonstration pairs, with **iterated refinement** at inference.

## Where we are
- **V0 (CDFM)**: built, currently training. 5k-step checkpoint shows the model learns *structure* but not *rules* (cell accuracy 83%, exact-match pass@1 = 0%).
- **v1**: actively designing. Several candidate mechanisms on the table. Rejected several wrong moves already. Stuck on the central architectural question.

## The story arc for the talk
1. **Problem** — what ARC is, why it's hard, why every working system uses test-time fine-tuning.
2. **V0 (CDFM)** — what we built, what worked, what the 5k checkpoint actually tells us.
3. **v1 design space** — what we rejected (slot-based rule state, mirror-descent framing, Schrödinger framing) and *why*. What we're keeping.
4. **Where we're stuck** — the architectural mechanism question, plus the two-sided trajectory intuition we're chewing on.

## Naming / framing change worth flagging
We started calling this **CDSF** (Conditional Discrete Schrödinger Flow). Renamed to **CDFM** (Conditional Discrete Flow Matching) once we admitted the Schrödinger framing was decorative — the math we use is just I²SB-style data-coupled flow matching, equivalent to conditional masked diffusion. Honesty about what the model actually is, not what it sounds like.

## Files in this folder
- `overview.md` — this file.
- `problem.md` — ARC-AGI and the constraints it imposes.
- `spec-v0.md` — the full V0 implementation spec (the code is this document).
- `v0-cdfm.md` — V0 spec at a high level + 5k-step results.
- `v1-design-space.md` — what we rejected, what we keep, the candidate mechanisms.
- `where-stuck.md` — the open architectural question + two-sided trajectory intuition.
- `open-decisions.md` — running decision list + the departures from textbook Schrödinger bridges.
- `research-threads.md` — eight threads from the literature feeding the design.
- `notes-5k-eval.md` — close reading of the 5k checkpoint.
- `state-2026-04-25.md` — project state snapshot; the resume point.
- `ref_papers/` — extracted reference papers with figures.

See `../README.md` for reading order.
