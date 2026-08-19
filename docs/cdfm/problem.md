# The problem — ARC-AGI

## What ARC is
- A benchmark of grid puzzles. Each puzzle: 3–5 demonstration `(input grid, output grid)` pairs + 1 test input.
- Goal: predict the test output exactly. Pass@1 = exact pixel-perfect match.
- Each puzzle has a hidden "rule" — a transformation that maps every input to its output. The rule is given only through examples.
- Grids range in size, contain up to 10 colors. Output shape can differ from input shape.

## Why it's hard
- The "rule" is a **program**, not a vector. Combinatorial hypothesis space.
- Few demos (typically 3) — pure ICL with no fine-tuning fails almost everywhere.
- Errors are **correlated**: getting one cell wrong usually means getting the whole object wrong → no exact match → no pass@1.
- ARC-AGI-2 in particular is far harder than ARC-AGI-1. Distribution shift kills naive transfer.

## ARC reality check (numbers that constrain v1)
- ARC-AGI-2 SOTA ≈ **30%**. Multi-month efforts by skilled teams using synthetic data + test-time fine-tuning + ensembling.
- Pure transformers, no test-time fine-tuning: **~0% on AGI-2**. ICL alone does not solve this.
- **Every** system that gets >5% on AGI-2 uses test-time fine-tuning (TTFT).
- BARC's program synthesis: **22% on AGI-1, 0.8% on AGI-2.** Distribution coverage matters more than architecture.
- Synthetic data has been shown to dominate over architecture choice (NVARC's 103k synthetic puzzles + simple AR architecture beat sophisticated architectures with weaker data).

## What this means for our design
- **Data > architecture in this regime.** We can't out-architect a data deficit.
- We're using RE-ARC (procedural ARC-AGI-1 generators). We're at risk of the same AGI-1 → AGI-2 cliff BARC hit.
- TTFT is deferred (V3). It's not the architecture question; it composes with whatever we build.
- We're not aiming for SOTA. We're aiming for a **novel architectural mechanism** for few-shot rule induction, with ARC as the testbed.

## The architectural question we're actually trying to answer
> Vanilla transformers don't solve ARC. What architectural mechanism would let a model **induce composite rules from a few demos** and **apply them to new inputs**?

This is the question all of v1 is in service of.
