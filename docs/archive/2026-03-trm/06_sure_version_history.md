# SuRe (Successive Reasoning) Version History

## The Core Failure Pattern

Every SuRe variant shared the same failure mode relative to TRM:

> **Fast early convergence, then plateau.** SuRe would drop loss faster than TRM in the first few hundred to a few thousand steps, then hit a floor and stop improving. TRM, by contrast, descends more slowly but keeps going — linearly, steadily — all the way to near-minimal loss and highest accuracy.

No SuRe variant ever outperformed TRM on final accuracy. The physics-inspired stabilization solved oscillation but introduced a different problem: the momentum/gating created a bias that found a basin quickly but could not escape it. TRM's unconstrained trajectory, despite being noisier early, had better long-run optimization properties.

---

## v1: The Clone

Direct port and rename of TRM. Single latent state `z` serves as both reasoning scratchpad and committed answer. Erratic oscillation between correct and incorrect answers across steps, because the model has no mechanism to differentiate "thinking" from "committing."

## v2: The Split

Separates state into `y` (answer) and `z` (thought). `z` updates itself to explore the constraint graph; then `z` updates `y`. Cleaner conceptually, but unconstrained interaction between `y` and `z` still allows rapid oscillation — nothing prevents `z` from overwriting a correct `y`.

## v4: Differential Accumulator

Adds `task_emb_think` and `task_emb_act` — learned embeddings that condition the core network on whether it's doing a "think" step (updating `z`) or an "act" step (updating `y`). Forces different behavior in the two phases. Improved stability but still no hard mathematical brake — a strongly conflicting update can still overwrite a correct `y`.

## v5–v8: Stabilization Experiments

Various attempts to constrain trajectories:
- Entropy loss to force the model into confident states early.
- Different gating mechanisms.
- Burst mode: train with H=16 steps, evaluate with H=3 (hypothesis: force the model to learn aggressive gradient steps). Failed — the model learned to rely on the cushion of 16 steps, structuring the energy landscape so early steps are exploratory and descent only happens late. Truncating at H=3 cuts before descent begins.

Most additions were eventually removed. Complexity increased without principled gains.

## v9.1: Damped Momentum

Adds velocity `v` to the state tuple `(y, z, v)`. The network outputs a "Force" (gradient proxy) rather than a direct position update:

```
v_new = beta * v + (1 - beta) * force
y_new = y + step_size * v_new
```

Inertia prevents single-step overwrites — the model needs sustained, consistent force to change direction. Oscillation reduced significantly. But constant damping is too rigid: once momentum locks into a direction, the model is stubborn even when it has genuinely made an error and needs to reverse.

## v9.2: Physics-Informed Gating (Final Version)

Adaptive damping based on cosine alignment between current velocity and incoming force:

```
alignment = cosine_similarity(v_normalized, force_normalized)
physics_bias = -5.0 * alignment + 2.0
damping = sigmoid(damping_proj(raw_update) + physics_bias)

v_damped = (1 - damping) * v
v_new = beta * v_damped + (1 - beta) * force
y_new = y + step_size * v_new
```

When force agrees with momentum (alignment → 1): physics_bias → -3, damping → low, gate opens, smooth acceleration. When force contradicts momentum (alignment → -1): physics_bias → 7, damping → high, gate closes, brakes applied.

Default: damping_proj.bias initialized to -2.0, so sigmoid(-2 + 2) = sigmoid(0) = 0.5 at zero alignment — moderate initial friction.

This is the most architecturally stable SuRe version. It trains without oscillation. However, it still exhibits the core plateau failure: faster early convergence than TRM, lower final accuracy than TRM.

---

## Summary

| Version | Key Idea | Why It Failed |
|---|---|---|
| v1 | Clone of TRM | Oscillation (no y/z split) |
| v2 | Split y and z | Oscillation (no brake) |
| v4 | Think/act task embeddings | No hard brake |
| v5–v8 | Entropy loss, gating, burst mode | Burst mode: horizon mismatch; rest: complexity without gains |
| v9.1 | Damped momentum (constant) | Too rigid once locked in |
| v9.2 | Physics-informed adaptive damping | Plateau: finds basin fast but can't beat TRM's final accuracy |
