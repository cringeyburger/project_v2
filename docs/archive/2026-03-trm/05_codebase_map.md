# Codebase Map

## Entry Points

`pretrain_trm.py` — main training script for TRM (and HRM/transformers_baseline via config).
`pretrain_sure.py` — training script adapted for SuRe (handles extra return values: z, internal_stats, trace_strings).
`pretrain_sure_entropy.py` — variant with entropy regularization term in the loss (experimental, mostly abandoned).
`pretrain_sure_new.py` — scratch pad for newer SuRe experiments.

All use Hydra for config management. Run with:
```
python pretrain_trm.py arch=trm data_paths="[data/sudoku-extreme-1k-aug-1000]" ...
```

## Config System (`config/`)

`config/cfg_pretrain.yaml` — root config. Sets defaults for data, training hyperparams, evaluators.

`config/arch/` — one yaml per architecture:
- `trm.yaml` — `H_cycles=3, L_cycles=6, L_layers=2, hidden_size=512, num_heads=8, halt_max_steps=16`
- `sure.yaml` — `H_cycles=16, L_cycles=6, L_layers=2, num_state_classes=9, momentum_beta=0.9`
- `hrm.yaml` — `H_cycles=2, L_cycles=2, H_layers=4, L_layers=4, hidden_size=512`

Hydra merges arch yaml into cfg_pretrain at runtime. CLI overrides (e.g., `arch.mlp_t=True`) work as expected.

## Models (`models/`)

`models/recursive_reasoning/trm.py` — TRM implementation.
- `TinyRecursiveReasoningModel_ACTV1_Inner` — the actual network (embedding, loop, heads).
- `TinyRecursiveReasoningModel_ACTV1` — ACT outer wrapper (halt logic, carry management).

`models/recursive_reasoning/sure.py` — SuRe v9.2.
- `SuReNetwork_Inner` — the network with (y, z, v) state and physics-informed momentum.
- `SuReNetwork` — ACT outer wrapper.

`models/recursive_reasoning/hrm.py` — HRM with separate H_level and L_level weight sets.

`models/recursive_reasoning/transformers_baseline.py` — single-level transformer, no z_L.

`models/layers.py` — building blocks: `Attention`, `SwiGLU`, `RotaryEmbedding`, `rms_norm`, `CastedLinear`, `CastedEmbedding`.

`models/losses.py` — `ACTLossHead` wraps any model and computes combined loss + all training metrics (accuracy, exact_accuracy, q_halt_accuracy, steps, refinement_delta, sys/* stats).

`models/sparse_embedding.py` — `CastedSparseEmbedding` for per-puzzle embeddings. Only updates embeddings present in the current batch. Paired with `CastedSparseEmbeddingSignSGD_Distributed` optimizer.

`models/ema.py` — `EMAHelper`: maintains shadow params at rate 0.999, applied at eval time.

`models/common.py` — `trunc_normal_init_`, shared init utilities.

`models/arch/cfg_pretrain.yaml` — duplicate/backup of root config (unclear, check before modifying).

## Data (`dataset/` and `puzzle_dataset.py`)

`puzzle_dataset.py` — `PuzzleDataset` (IterableDataset). Lazy-loads `.npy` memory-mapped arrays. Handles train/test splits, multi-GPU rank sharding, and per-batch collation. Yields dicts with keys: `inputs`, `labels`, `puzzle_identifiers`, `puzzle_indices`, `group_indices`.

`dataset/common.py` — shared utilities:
- `PuzzleDatasetMetadata` — schema stored alongside each built dataset (seq_len, vocab_size, num_puzzle_identifiers, etc.).
- Dihedral transforms (8 symmetries of the square): `apply_dihedral(grid, k)` and `DIHEDRAL_INVERSE` lookup table.

`dataset/build_sudoku_dataset.py` — builds the Sudoku dataset:
- Downloads from HuggingFace (`sapientinc/sudoku-extreme`).
- Augmentation: digit permutation, grid transpose, band/stack permutations (`shuffle_sudoku()`).
- Outputs `.npy` files for inputs, labels, puzzle_indices, group_indices.

`dataset/build_maze_dataset.py` — builds the Maze dataset (30×30 hard mazes, 8 dihedral augments).

`dataset/build_arc_dataset.py` — builds ARC-AGI datasets (arc1 / arc2, with concept-arc augmentation).

## Evaluators (`evaluators/`)

`evaluators/arc.py` — ARC evaluator. Collects predictions across multiple ACT steps, votes across K predictions per input, computes pass@K (K=1,2,5,10,100,1000), writes submission.json.

`evaluators/sudoku_evaluator.py` — token-level accuracy for Sudoku.

`evaluators/maze_evaluator.py` — token-level accuracy for Maze.

## Analysis (`analysis/`)

`analysis/common.py` — `TRMAnalyzer`: loads checkpoint + config + dataset, provides `plot_sudoku()`, `check_sudoku_constraints()`, soft/hard energy computation.

`analysis/phase1/diagnostic_analyzer.py` — core diagnostics:
- Hard energy: count constraint violations in Sudoku (row/col/box duplicates).
- Soft energy: differentiable probability-based surrogate.
- `compute_intrinsic_gradient`: autograd through soft energy w.r.t. z.

`analysis/phase1/run_sudoku_diagnosis.py` — runs a checkpoint for exactly 64 forced steps on Sudoku test set. Tracks: latent variance, update vector norms, momentum proxies (cos(Δz_t, Δz_{t-1})), force-vector alignment (cos(Δz_t, -∇E)), soft energy, hard energy. Saves results to pickle.

`analysis/phase1/run_maze_diagnosis.py` — same for maze.

`analysis/phase1/generate_phase1_plots.py` — reads pickled results, generates: latent activity heatmap (showing the ~50-dim active manifold), gradient coherence line plots (trained vs untrained).

`analysis/phase1/compare_models.py` — side-by-side comparison across checkpoints.

`analysis/phase2/run_interventions.py` — "Lobotomy" experiment: identifies top-K active dims from Phase 1 baseline, zeroes or attenuates them mid-inference every step, tracks hard/soft energy consequences.

`analysis/phase2/plot_lobotomy.py` — plots lobotomy results. Uses hard energy (constraint violations), not soft energy (which is deceptive for dead models).

## Root-Level Diagnostic Scripts (`[N]_*.py`)

One-off diagnostic/visualization scripts. Each can be run directly.

| File | What it measures |
|---|---|
| `1_cinema_of_logic.py` | Board state at each H/L cycle step, outputs PNG frames + GIF |
| `2_law_and_order.py` | Constraint violations (hard energy) over internal steps |
| `3_fog_of_war.py` | Entropy evolution over steps |
| `4_brain_waves.py` | Convergence velocity (Hamming distance between consecutive steps) |
| `5_noise_robustness.py` | Lyapunov stability: perturb initial state, track trajectory divergence |
| `6_dimensionality_collapse.py` | PCA: effective dimensionality of latent states over steps |
| `7_phase_portrait.py` | 2D/3D PCA projection of latent trajectory (orbit visualization) |
| `8_hidden_knowledge.py` | Linear probe: how much info about solution is in z at each step |
| `9_saliency_map.py` | Gradient of target logit w.r.t. input embeddings |
| `10_logit_lens.py` | Apply lm_head to intermediate z states, visualize belief evolution |
| `11_act_calibration.py` | Halt probability distribution vs solution quality across 100+ samples |

## SLURM Scripts

`submit_trm_attn_sudoku.slurm` — single-node Sudoku (attention variant).
`submit_trm_mlp_sudoku.slurm` — single-node Sudoku (MLP variant).
`submit_trm_attn_maze.slurm` / `submit_trm_mlp_maze.slurm` — single-node Maze.
`submit_trm_attn_maze_multinode.slurm` / `submit_trm_mlp_maze_multinode.slurm` — multi-node Maze.
`submit_analysis.slurm` — analysis jobs.

Multi-node setup documented in `multinode_slurm_guide.md`.
