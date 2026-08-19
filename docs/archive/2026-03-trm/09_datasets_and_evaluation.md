# Datasets and Evaluation

## Datasets

### Sudoku (Extreme)

9×9 grids. Tokens are digits 1–9 (0 for blank cells), flattened to a sequence of 81 tokens.

Built by `dataset/build_sudoku_dataset.py`:
- Source: HuggingFace `sapientinc/sudoku-extreme` (puzzles requiring backtracking/forward-checking, not simple elimination).
- Default: 1000 base puzzles × 1000 augments per puzzle.

Augmentation (`shuffle_sudoku()`):
- **Digit permutation**: random bijection over 1–9 (preserves validity).
- **Grid transpose**: swap rows and columns.
- **Band/stack permutation**: permute the three row-bands (and column-stacks) within the 9×9 grid. Valid because Sudoku row-bands are independent.

One group = one base puzzle with all its augments. `puzzle_identifiers` index into a per-puzzle embedding.

### Maze (Hard, 30×30)

30×30 grids flattened to 900 tokens. Tokens: wall (`#`), path, start (`S`), end (`E`).

Built by `dataset/build_maze_dataset.py`. Default: 1000 puzzles × 8 augments (dihedral transforms).

Augmentation: all 8 dihedral symmetries of the square (4 rotations × 2 flips), applied via `apply_dihedral()` from `dataset/common.py`. The 8 dihedral transforms form the symmetry group D4; inverses are precomputed in `DIHEDRAL_INVERSE`.

### ARC-AGI

Variable-sized 2D grids of colors (0–9). Few-shot: each example contains 2–3 input/output demonstration pairs and one test input.

Built by `dataset/build_arc_dataset.py`. Supports ARC-AGI-1, ARC-AGI-2, and ConceptARC augmentation.

Note: ARC-AGI-2 training data contains some ARC-AGI-1 eval data — can't train on both and evaluate on both.

---

## Dataset Format

All datasets are stored as memory-mapped `.npy` arrays under a directory structure the `PuzzleDataset` expects:
- `inputs.npy` — token IDs, shape `(N, seq_len)`, dtype int16.
- `labels.npy` — target token IDs, shape `(N, seq_len)`, `IGNORE_LABEL_ID` for positions not supervised.
- `puzzle_identifiers.npy` — integer ID per example mapping to a puzzle embedding.
- `puzzle_indices.npy` — maps example to its base puzzle.
- `group_indices.npy` — maps example to its augmentation group.
- `metadata.json` — `PuzzleDatasetMetadata` (seq_len, vocab_size, num_puzzle_identifiers, total_groups, etc.).

`PuzzleDataset` lazy-loads via `np.memmap` (inputs/labels/indices stay on disk). Multi-GPU sharding is done manually inside the iterator via `rank` and `num_replicas` — no PyTorch DistributedSampler.

---

## Training Data Flow

Each training iteration:
1. Shuffle groups with a Philox RNG seeded by `config.seed + iteration`.
2. For each group: sample one base puzzle, subsample a random set of examples without replacement.
3. Pack into batches of size `global_batch_size // num_replicas` per rank.
4. Collate: pad to `local_batch_size`, convert to int32, replace `ignore_label_id` with `-100`.

---

## Evaluation

### Metrics

**Token accuracy** (`accuracy`): fraction of correctly predicted individual tokens (ignoring `IGNORE_LABEL_ID` positions). Useful for tracking training progress but misleading on hard constraint problems — a puzzle that's 99% correct is still a complete failure.

**Exact puzzle match** (`exact_accuracy`): 1.0 only if every token in the puzzle matches ground truth. This is the real success metric.

**ACT steps** (`steps`): average number of ACT steps taken per sequence (how many full H×L passes before halting). At eval, always runs to `halt_max_steps=16`.

**Refinement delta** (`refinement_delta`): `step_1_loss - final_loss`. Positive = the model improved its answer over recurrent steps. Zero or negative = recurrence is not helping.

**Hard energy** (diagnostic only, not in training loop): constraint violation count. For Sudoku: number of row/col/box duplicates. Ground truth measure of solution quality.

**Soft energy** (diagnostic only): differentiable surrogate. Deceptive — a dead model outputting uniform logits will show low soft energy. Always validate with hard energy.

### ARC Evaluation

`evaluators/arc.py` collects predictions across all ACT steps (each step = one candidate answer). For each test input, votes across all candidates and picks the most frequent valid prediction. Computes pass@K for K = 1, 2, 5, 10, 100, 1000. Writes `submission.json`.

### Eval Loop

The eval loop in `pretrain_trm.py` runs the model in a `while not all_finish` loop, feeding the same batch repeatedly until all sequences have halted (or hit `halt_max_steps`). The carry is reset to None at the start of each evaluation set. Uses EMA weights.
