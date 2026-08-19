# Project Overview

## What This Is

An attempt to improve upon the Tiny Recursive Reasoning Model (TRM) — a 7M parameter tied-weight recurrent network that achieves 45% on ARC-AGI-1 and 8% on ARC-AGI-2. The model was trained and validated on Sudoku (Extreme), Maze (30×30 Hard), and ARC-AGI-1/2.

The baseline TRM is the model from the paper "Less is More: Recursive Reasoning with Tiny Networks" (Jolicoeur-Martineau, 2025). This codebase is derived from that work (which itself derives from HRM).

## The Core Hypothesis (from Phase 1 diagnosis)

TRM doesn't memorize solutions. It learns an implicit energy function over the problem's constraint space, and its recurrent steps act as a learned optimizer descending that energy landscape. Evidence:

- **Trained vs untrained comparison**: Early in training, the latent trajectory is a random walk (gradient coherence ≈ 0). Fully trained, the trajectory shows strong, sustained positive alignment between latent updates and the negative energy gradient.
- **Sparse active manifold**: Out of 512 hidden dimensions, only ~50 are actively changing during solving. The rest are static ("dark matter").
- **Causal confirmation (Lobotomy)**: Zeroing those 50 active dimensions kills solving completely (hard energy stays flat). Zeroing the other 462 inactive dimensions does nothing. The active manifold is causally necessary and sufficient.

## What Was Attempted (SuRe)

A series of architectural modifications to improve over TRM, collectively called SuRe (Successive Reasoning). The goal was to reduce answer oscillation and improve convergence. All variants (v1 through v9.2) failed to beat TRM's final accuracy. The consistent failure mode: faster early convergence but a plateau before reaching TRM's eventual loss floor. Full history in `06_sure_version_history.md`.

## New Baseline Reference: pareto_arc

A different approach from the community (mvakde/mdlARC): 75M parameter standard autoregressive transformer, 44% on ARC-AGI-1, trained for ~$0.67. Key techniques: 3D RoPE positional encoding, dual-axis augmentation (dihedral × color permutation), AAIVR test-time voting, NorMuon optimizer. Detailed in `11_pareto_arc_baseline.md`.

TRM at 7M params still slightly outperforms pareto_arc at 75M params on ARC-AGI-1 accuracy. The gap is compute cost: pareto_arc is vastly cheaper to train.

## Current State

The diagnosis phase (Phases 1 and 2) is complete. SuRe is abandoned. The project is now looking for a principled architectural improvement over TRM that preserves its long-run optimization behavior while improving on one of its actual limitations.
