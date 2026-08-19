# Archive

Superseded material, kept because the reasoning is worth more than the conclusions. Everything
here is dated. **Do not read any of it as current.**

---

## `2026-04-v1-draft/` — the rejected v1 spec

`spec-v1-rule-state.md` (723 lines, drafted 2026-04-24) is the first CDFM v1 design:
demo-coupled co-evolving flows sharing a **rule state** — a tensor `r ∈ ℝ^(16×256)`, 16 slots of
256 dims, written by the demos and read by the test.

Rejected within days. From [`../cdfm/v1-design-space.md`](../cdfm/v1-design-space.md):

> Rules don't decompose into 16 slots. There's no reason to commit to that shape. It's a
> bolted-on Hopfield-style abstraction. Any fixed-shape "rule object" hits the same problem.

and the stronger form that replaced it — rules are not something the model generates, induces or
composes; the model only acts *consistently* with one. **No rule slot anywhere in the
architecture.**

Kept because the rejection is one of the sharper moments in the project, and because §7 (the
cross-instance update rule) and §9 (BPTT training) contain machinery that survived the rejection
of the thing they were attached to.

## `2026-03-trm/` — TRM-era documentation

Eleven numbered docs plus `arc_diagnosis_plan.txt` (166 KB — the working lab notebook for the
whole diagnosis campaign, and still the most detailed record of TRM's architecture read from
the code).

**Two conclusions here were later overturned by experiments in this same repository:**

1. **The sparse active manifold.** `01_project_overview.md` and `04_results_and_failures.md`
   report that TRM learns a sparse ~50-dimensional active manifold out of 512, and that these
   dimensions are causally required. That held on Sudoku. On ARC it did not: EXP 9 v2 found the
   top-50 dims carry only 17.4% of total activity, and zeroing them — including `H_init` at step
   1 — produced **zero** accuracy drop on all 40 puzzles. See
   [`../results/12_step_dynamics_exp5_7_9.md`](../results/12_step_dynamics_exp5_7_9.md).

2. **`10_future_directions.md`** proposes applying SuRe v9.2 to ARC and speculates the split
   `(y, z, v)` state would make a good meta-learner. That line was abandoned. No SuRe variant
   ever beat TRM, and the diagnosis that followed pointed somewhere else entirely.

`05_codebase_map.md` describes the pre-2026-08 layout (`pretrain_trm.py` at root, flat
`analysis/`) and is superseded by the root README.

## `2025-sure/` — raw SuRe-era logs

`evals_sure_v4.txt`, `trm_exp.txt`, `trm_sure.txt`, `Project SuRe Superposition.txt`. Unedited
working notes and eval dumps from the SuRe period. The narrative version is
`2026-03-trm/06_sure_version_history.md`; these are the underlying records.

The one-line summary, if you don't want to read them: every SuRe variant v1–v9.2 dropped loss
faster than TRM early, then plateaued. TRM descends more slowly but keeps going. No variant ever
won on final accuracy.
