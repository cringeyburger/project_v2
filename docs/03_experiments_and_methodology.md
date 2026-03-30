# Experimental Methodology

Our scientific campaign was split into Observation (Phase 1) and Causality (Phase 2).

## Phase 1: Observational Diagnosis (Completed)
**Goal**: Observe the TRM acting as a learned optimizer without altering its behavior.
We took fully trained models (Step 48,820) and early models (Step 4,882) and forced them to run for exactly 64 steps on test sets.

We tracked several metrics:
1. **Trajectory Dynamics**: Loss, Hard Energy, and Soft Energy plotted against thinking step $t$.
2. **Force-Vector Alignment (Gradient Coherence)**: $\cos(\Delta z_t, -\nabla E)$. We checked if the change in the latent state was mathematically aligned with the negative gradient of the intrinsic energy landscape.
3. **Brain Activity (Latent Variance)**: We mapped the state changes across all $D=512$ latent dimensions over time to create a "Brain Activity Heatmap".

## Phase 2: Causality and Interventions (Executed Partially)
**Goal**: Intervene in the model's dynamics to prove that the structures observed in Phase 1 are causal.

### Experiment 1.1: The "Lobotomy" (Active Dimension Ablation) - [Executed]
From Phase 1, we identified that only ~50 out of 512 dimensions were actively changing. The rest were "dark matter." 
We ran inference and surgically intervened at every step $t$:
- **Hard Zeroing**: $z_t[active] \leftarrow 0$.
- **Soft Attenuation**: $z_t[active] \leftarrow 0.25 \times z_t[active]$.
- **Delayed Lobotomy**: Apply ablation starting at step 10.

### Planned (Unexecuted) Phase 2 Interventions
*We paused the project to pivot before doing these, but they represent the theoretical roadmap.*
1. **The Distraction**: Injecting Gaussian noise into the 200 *inactive* dimensions. (Hypothesis: Model ignores it completely due to manifold robustness).
2. **The Shove**: Applying a random perturbation vector mid-trajectory to see if the optimizer recovers (Attractor dynamics) or shatters.
3. **Phase Analysis**: Joint plotting of Momentum $\cos(\Delta z_t, \Delta z_{t-1})$ vs Gradient Alignment to find phase transitions in the optimization.
4. **The Stumble**: Forcing an identity step $z_{t+1} = z_t$ to test temporal recurrence stability.
