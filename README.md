# arc-rule-induction

Few-shot rule induction on ARC-AGI: diagnosing recursive reasoners, and a discrete
flow-matching alternative.

Given a handful of demonstration `(input grid, output grid)` pairs, predict the test output
for a new test input — exactly, pixel for pixel. The hidden transformation is a *program*,
given only through examples. This repository is the record of two attempts at that problem
and the diagnostic work connecting them.

**Status:** active research, mid-stream. The current architecture (CDFM) has one V0 trained to
5,000 of 100,000 steps. Nothing here is a finished result.

---

## The short version

**Phase 1 — TRM and SuRe (Oct 2025 – Mar 2026).** Started from TRM, a 7M-parameter tied-weight
recurrent reasoner (45% ARC-AGI-1, 8% ARC-AGI-2), and tried to improve it. Nine SuRe variants,
all of which converged faster than TRM early and then plateaued below it. None ever won.

**Phase 2 — diagnosis (Mar 2026).** Rather than keep guessing, instrumented TRM directly. The
finding that reframed the project: **TRM does no in-context learning.** Each batch row is one
grid; demos are never in context; the puzzle embedding *is* the rule storage. Consequences,
measured:

| finding | evidence |
|---|---|
| One ACT step does ~96% of the work | step 1 = 10% exact, step 16 = 12.5% |
| Weight generalization is the bottleneck, not embedding capacity | 24/40 puzzles: demos 33–100% exact, test 0% |
| `q_halt` detects *stability*, not correctness | P(correct \| halt) = 0.22; wrong attractors halt too |
| No sparse causal manifold on ARC | zeroing the top-50 of 512 dims changes nothing, on all 40 puzzles |

All roads led to demo isolation. So: put the demos in context.

**Phase 3 — in-context architecture (Mar 2026).** A bidirectional transformer over
`[demos | test_in | THINK tokens | test_out]`. Cold-start on 40 puzzles reached **100% exact** —
including the two puzzles TRM never cracked. Then the honest test: train on 30, evaluate on 10
unseen. `held_exact = 0.0` at all 50 checkpoints from 2K to 100K steps, while training puzzles
sat memorized at loss ~1e-5. The THINK bottleneck routes information correctly and learns
puzzle-specific lookup tables, not transferable rules.

**Phase 4 — representation experiments (Apr 2026).** Six experiments asking what information
predicts a cell's transformation. Ruled out pixel-level and object-level basis operations,
nearest-neighbour retrieval at any representation quality, MLP flow matching, and attention
enrichment. Transport vectors *do* cluster by transformation type (silhouette 0.93) — the
information is present; cell-level retrieval is the ceiling, pinned at ~+0.10 cell delta.

**Phase 5 — CDFM (Apr 2026 – present).** Conditional Discrete Flow Matching. A denoiser that
transports the test input toward the test output along a per-cell discrete bridge, conditioned
on the demos, iterated to a fixed point with input injection. No rule is ever represented
explicitly; the rule is the shape of the demo-conditioned score field.

---

## Where things actually stand

V0 trained to **5,000 of 100,000 steps**, then stopped. At that checkpoint:

- per-*t* loss decreasing cleanly, 1.186 (*t*→0) to 0.069 (*t*→1) — the bridge is healthy
- **cell accuracy 83.1%** against ~6% random — the model has learned grid structure
- **pass@1 = 0/40** — and errors are *correlated*, which is what rule-induction failure looks
  like. Per-cell loss is fighting rule learning.
- the eval is handed the ground-truth output shape (`pass1_note: "gt_shape_given"`), so that
  pass@1 is shape-assisted, not honest

Two caveats a future reader should not miss:

1. **Baselines A and B do not exist yet.** The spec (§8.4) says they must be built alongside V0,
   not after, because without them any CDFM number is uninterpretable. They were not built. The
   83.1% has nothing to sit against.
2. **v1 is designed but not committed.** The first v1 draft was rejected — see below.

The open question, stated plainly: *vanilla transformers don't solve ARC. What architectural
mechanism would let a model induce composite rules from a few demos and apply them to new
inputs?* Three directions have been ruled out with reasons. No replacement is committed.
`docs/cdfm/where-stuck.md` is the live edge.

---

## Layout

```
cdfm/          CDFM V0 — model, data pipeline, training loop (~1,900 lines)
training/      TRM / SuRe training entry points (Hydra + torchrun)
models/        TRM, HRM, SuRe, transformer baseline
analysis/
  dynamics/        Sudoku/Maze interpretability probes (phase 1)
  trm_diagnosis/   EXP 3–9 — the ARC diagnosis
  in_context/      EXP C — the in-context / THINK-token line
  representation/  EXP 1–6 — transport vectors, flow matching, attention
  phase1/ phase2/  observation and intervention harnesses
config/        Hydra configs   dataset/  builders   evaluators/  scorers
scripts/       run scripts and slurm submissions
docs/          see below
vendor/        pinned third-party repos (submodules)
```

## Docs

Start at [`docs/README.md`](docs/README.md). In brief:

- [`docs/cdfm/`](docs/cdfm/) — the current architecture. `spec-v0.md` is the implementation
  contract; `where-stuck.md` is the open question; `state-2026-04-25.md` is the resume point.
- [`docs/results/`](docs/results/) — condensed per-experiment numbers, tables and citations.
  The fastest way back into any single result.
- [`docs/archive/`](docs/archive/) — superseded work, kept dated and labelled. Some of its
  conclusions were later overturned; the archive README says which.

## Setup

```bash
pip install -r requirements.txt
git submodule update --init --recursive      # third-party repos under vendor/
```

Datasets are not in the repo. ARC JSON goes in `kaggle/`, built datasets in `data/`, both
ignored. See `docs/archive/2026-03-trm/09_datasets_and_evaluation.md` for the build commands.

## Running things

```bash
# CDFM V0
bash cdfm/run_v0.sh                     # or: python -m cdfm.train --help

# TRM (4×H100, ~3 days for ARC-AGI-1)
torchrun --nproc-per-node 4 training/pretrain_trm.py arch=trm \
    data_paths="[data/arc1concept-aug-1000]" arch.L_layers=2 \
    arch.H_cycles=3 arch.L_cycles=4 ema=True

# any analysis experiment — always from the repository root
python -u analysis/trm_diagnosis/exp6_demo_accuracy.py
```

Analysis scripts resolve imports against the repository root, so run them from there.

## Credit

TRM is [Jolicoeur-Martineau, 2025](https://arxiv.org/abs/2510.04871); this codebase descends
from that work, which descends from [HRM](https://arxiv.org/abs/2506.21734). `vendor/` pins the
third-party repos read or compared against — including
[RE-ARC](https://github.com/michaelhodel/re-arc), which generates CDFM's training data, and
[mdlARC](https://github.com/mvakde/mdlARC), the 75M-param baseline that reaches 44% for ~$0.67.
