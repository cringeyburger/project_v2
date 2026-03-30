# Results, Insights, and Failures

## Phase 1 Results: The "Smoking Gun"
1. **The Optimizer Exists**: 
   - Early in training (10%), the TRM's latent trajectory is a random walk. Gradient Coherence is essentially flat at 0.
   - Fully trained (100%), the TRM shows a strong, sustained positive gradient alignment. It is actively pushing down an implicit energy function.
2. **The Low-Rank Manifold**:
   - The Latent Brain Activity heatmap proved that the fully trained model learns an incredibly sparse manifold. Out of 512 dimensions, solving Sudoku relies entirely on strong "vertical bands" comprising ~50 dimensions. The rest remain static.

## Phase 2 Failures and Breakthroughs (The "Lobotomy" Incident)

### The Setup
We attempted the Lobotomy experiment: we zeroed out the hyper-active Top-50 dimensions and let the model run.

### The Confusion
When we first plotted the **"Soft Energy"** of the lobotomized model, it looked like the model **was still minimizing energy**. The red line (lobotomized) dropped almost as fast as the baseline. This was alarming: if we removed the active dimensions and it still solved the puzzle, our theory of "Causal Active Dimensions" was wrong.

### The Realization (The "Safe Guess" Illusion)
We realized that the **Soft Energy** metric was being mathematically fooled by a dead model.
The soft energy penalizes when output probabilities don't act deterministically. But if you zero out the active dimensions, the remaining "dead" latent state might output uniform, non-committal logits (e.g., probability $p = 1/9$ for all Sudoku digits). Because it wasn't making "bold wrong guesses," the Soft Energy squared-penalty settled softly at a low baseline. It looked "safe."

### The Rectification
We switched our plotting metric from the differentiable proxy (Soft Energy) to the ground-truth **Hard Energy (Constraint Violations)**.

### The True Result
The Hard Energy plot revealed the truth:
- **Baseline Model**: Constraint violations steadily drop to 0 over 64 steps.
- **Lobotomized Model (Hard Zero)**: Constraint violations remain completely flat and high for all 64 steps.
- **Soft Attenuation / Delayed**: Graded and rapid loss of functionality.

**Conclusion**: The patient was indeed comatose. The Active Dimensions were causally required to solve the puzzle. We successfully proved that the TRM builds a sparse causal control system.
