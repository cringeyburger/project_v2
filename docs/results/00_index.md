# BTP slide data — index

Each file is a self-contained packet for the slide deck: claims, numbers, tables, quotes, and image paths to embed.

## Section A — Project narrative (current state, V0/V1)
- `01_problem_arc.md` — what ARC is, why hard, scoreboard, what the architectural question actually is
- `02_v0_cdfm.md` — V0 spec, hyperparams, what we deliberately did NOT do
- `03_v0_theory.md` — bridge math, training objective, inference loop, halting, the bug we fixed
- `04_v0_5k_results.md` — per-t loss table, cell acc 83 % / pass@1 0 %, what it means
- `05_v1_rejected.md` — slot rule state, MD-ICL, SB framing → why each was wrong
- `06_v1_kept.md` — per-instance bridges, cross-iter recurrence, BPTT, asymmetric demo/test
- `07_v1_candidates.md` — α/β/γ coupling, object-aware, latent bridge, two-sided, self-timed
- `08_open_question.md` — where we're stuck, the meet-in-the-middle intuition
- `09_baselines_required.md` — Baseline A vs B vs CDFM, the interpretation table

## Section B — Earlier diagnostic experiments (TRM + EXP C + representation)
- `10_trm_diagnosis_overview.md` — what TRM is, the 11 analysis experiments, scoreboard
- `11_demo_vs_test_exp6.md` — 60 % weight-gen failure, 40-puzzle ledger
- `12_step_dynamics_exp5_7_9.md` — step curve, four regimes, no sparse manifold
- `13_demo_isolation_synthesis.md` — the master claim from Phase 1
- `14_expC_in_context_arch.md` — v6 cold-start 100 %, v6b bottleneck, novel-eval = 0
- `15_representation_exp1_to_6.md` — basis tests → transport vectors → MLP/attention/colour-only

## Section C — Reference papers (citations ready)
- `20_refs_arc_papers.md` — Architects, NVARC, Search-Learn, DL-ARC-reasoning, A2A flow matching
- `21_refs_schrodinger_bridges.md` — 8 chapters consolidated, what we cited / what we don't use
- `22_refs_diffusion_sampling.md` — Beyond reward margin, Boltzmann drifting sampler

## Section D — Visual assets
- `30_plots_inventory.md` — every plot path with what it shows + recommended slot

## Section E — Quotes & numbers
- `40_quotes_numbers.md` — quotable lines, exact comparison tables, scoreboard cards
