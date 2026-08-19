# 15 · EXP 1 – 6 — representation experiments

This is the **diagnostic phase** that came after the EXP C novel-eval failure. **Not building the final system** — understanding what information per-cell representations have to carry to predict ARC transformations.

## Setup (common to all 6 experiments)
- 10 ARC-1 puzzles: `0d3d703e · aedd82e4 · 3618c87e · 4258a5f9 · aabf363d · 1f0c79e5 · 28e73c20 · e48d4e1a · d2abd087 · fcc82909`
- 10 ARC-2 puzzles: `2685904e · f3e62deb · 6df30ad6 · e5790162 · 09629e4f · 4acc7107 · 84db8fc4 · 2bcee788 · 522fdd07 · f9d67f8b`
- All puzzles confirmed same-size input/output dims (required for transport).

---

## EXP 1 · Pixel-level basis test
- Library: ~185 concrete grid operations (rotations · flips · recolour · flood fill · tile · translate).
- Method: depth 1/2/3 compositional search on pixel sequences.
- **Result: 0 / 40 fully solved.** 1 partial (`aabf363d` depth-2 support only). Mean per-cell coverage **60 %**.
- **Conclusion:** ARC rules are **not sparse compositions** of input-agnostic pixel operations.

## EXP 2 · Object-level basis test
- Library: 335 object-level operations on connected components (4-connectivity).
- **Result: 1 / 40 fully solved** (`3618c87e`: gravity_all_down → gravity_color_1_up). 6 support-only. Mean coverage **72.5 %**.
- **Conclusion:** Object-level is richer than pixel-level — **but still can't express relational rules.**

---

## EXP 3 v1 · Flow matching — 58-dim cell representation
- 10 colour one-hot · 2 normalised pos · 2 centred pos · 44 neighbourhood (4 neighbours × 11 dims).
- **Mean silhouette ARC-1: 0.704** · ARC-2: 0.626.
- Mean EXP4 Δ over no-change baseline: ARC-1 +0.064 · ARC-2 +0.127.
- Exact accuracy: 0.0 everywhere.

## EXP 3 v2 · 29-dim object-aware representation
| Dims | Content |
|---|---|
| 0–9 | colour one-hot (10) |
| 10 | background flag (1) — most common colour = bg |
| 11–13 | obj size — `size_frac · size_rank · n_objs/total` (3) |
| 14–16 | obj position — `dist_to_bnd · on_boundary · in_interior` (3) |
| 17–22 | grid pos — `r/(H-1) · c/(W-1) · sin/cos(2πr/H) · sin/cos(2πc/W)` (6) |
| 23–26 | obj-grid — `centroid_r · centroid_c · bbox_h · bbox_w` (4) |
| 27–28 | inter-object — `nearest_other_dist · n_adjacent` (2) |

### Results (vs v1)
| Metric | v1 (58-dim) | **v2 (29-dim)** |
|---|---|---|
| Mean silhouette ARC-1 | 0.704 | **0.931** |
| Mean silhouette ARC-2 | 0.626 | **0.868** |
| Mean Δ cell ARC-1 | +0.064 | +0.033 (slightly worse) |
| Mean Δ cell ARC-2 | +0.127 | +0.156 (slightly better) |
| **Combined Δ cell** | — | **+0.101** ← v2 baseline |
| Exact accuracy | 0.0 | 0.0 |

### Failure diagnostic
- Background cells (`is_bg=1`) and small isolated objects (low `obj_size_frac`, low `n_adjacent`) **fail disproportionately**.
- Their transformation depends on **global scene context** not captured per-cell.

### Key insight (slide-worthy)
> Higher silhouette **did NOT** translate to better prediction. Bottleneck is the **NN paradigm**, not representation quality. The transport space was really measuring colour change — structural dims add noise.

### Plot
`exp3_flow_matching_v2/arc1/puzzle_0d3d703e/transport_pca.png` — 4-demo PCA, clean color clusters, identical structure across demos. **Already in slide deck assets.**

---

## EXP 4 · MLP velocity field (learned flow matching)
- Conditional flow matching: train MLP $v(z, t) \to dz/dt$ on $(z_\text{in}, z_\text{out})$ pairs.
- Loss: $\|v(z(t), t) - (z_\text{out} - z_\text{in})\|^2$ where $z(t) = (1-t) z_\text{in} + t \, z_\text{out}$.
- Architecture: 30 → 128 → 128 → 29, ReLU, **600 epochs**, cosine LR decay, **Euler integration (20 steps)**.

| Metric | NN | **MLP** |
|---|---|---|
| Δ cell ARC-1 | +0.033 | **+0.048** |
| Δ cell ARC-2 | +0.156 | +0.131 |
| Exact accuracy | 0.0 | 0.0 |

### Why MLP collapses to NN
- Trajectory PCA: **MLP learns a nearly linear velocity field** — collapses to same predictions as NN.
- **Conclusion:** flow matching framing **adds nothing when the representation space is linear and the training data is tiny**.

### Plot
`exp4_flow_mlp/arc1/puzzle_d2abd087/trajectory_pca.png` — linear (dashed) vs MLP (solid) overlap exactly. **Already in deck.**

---

## EXP 5 · Attention-enriched transport vectors
- $k$ rounds of dot-product self-attention (no learned weights):
  ```
  scores = (E @ E.T) / sqrt(29)
  A      = softmax(scores, row-wise)
  E      = LayerNorm(E + A @ E)     # residual
  ```

### Results
| $k$ | ARC-1 Δ cell | ARC-2 Δ cell | Combined Δ cell |
|---|---|---|---|
| 0 (v2 baseline) | +0.033 | +0.156 | **+0.101** |
| 1 | +0.034 | +0.150 | +0.099 |
| 2 | +0.020 | +0.149 | +0.092 |
| 3 | +0.003 | +0.156 | +0.088 |

**Attention monotonically degrades ARC-1.** ARC-2 flat. Exact accuracy 0.0 everywhere.

### Why attention fails
- $Z_i \cdot Z_j$ is **dominated by the 10-dim colour one-hot** (binary, 0 or 1 per dim).
- Same colour → high attention · different colour → low attention.
- Attention acts as a **colour-clustering operator** — collapses within-colour variance, amplifies between-colour differences.
- Background cells attend mostly to background → **never learn about small objects.**
- Small isolated objects attend mostly to each other → never learn their relational role.

### Plot
`exp5_attention_enrichment/arc1/puzzle_28e73c20/enrichment_pca_v2.png` — 3×4 grid (input/output/transport × $k = 0..3$). **Already in deck.**

---

## EXP 6 · Color-only NN vs full 29-dim NN

### Motivation
- Grid-position dims (17–22) are exactly 0 always (function of r/c, identical in $z_\text{in}$ and $z_\text{out}$).
- Object-structural dims compare independently-computed decompositions from different grids → **no object correspondence**.
- Only dims 0–9 (colour change) are clean transport signal.

### Results
| Subset | Color-only | Full 29-dim |
|---|---|---|
| Color-perm puzzles (n=5) | **+0.067** | **−0.019** ← below baseline |
| Non-color-perm (n=13) | +0.133 | +0.148 |
| **All valid (n=18)** | **+0.114** | +0.101 |

**Color-perm diagnosis confirmed.** For puzzles with consistent color mappings, **structural dims actively hurt** (full-29 goes below baseline). Color-only beats full-29 by **+0.086** on these.

### `0d3d703e` deep analysis
- Color-only gets **3 / 9** despite `consist=1.0`.
- Color *mapping* changes across demos:
  - Demo 0 input colours: `{1, 2, 3}`
  - Demo 1 input colours: `{2, 3, 8}`
  - Demo 2 test input colours: `{5, 6, 8}`
- Colours 5, 6 never appear as training inputs → no NN match → **6/9 cells fail by definition.**
- This puzzle requires **per-demo rule induction**, not retrieval. **No representation scheme fixes this.**

---

## Aggregate conclusions from EXP 1–6

### What was ruled out
1. Pixel-level basis operations — can't express relational rules.
2. Object-level basis operations — better, but still can't.
3. NN retrieval (any representation) — **ceiling at ≈ +0.10 Δ regardless of representation quality**.
4. MLP flow matching — learns linear field, collapses to NN.
5. Attention enrichment — colour-dominated attention doesn't propagate cross-object info.
6. Per-cell representation + NN as prediction mechanism — **fundamental ceiling**, not a representation problem.

### What was confirmed
1. Transport vectors **DO** cluster by transformation type (silhouette 0.93) — the information **is** present.
2. **The bottleneck is the retrieval/prediction mechanism, not representation quality.**
3. Color change is the clean signal · structural dims are grid-context-dependent noise.
4. For structural puzzles, structural dims help despite the noise.
5. Failure modes (background cells · small isolated objects) don't improve with more context — they need **object-level reasoning**, not cell-level enrichment.

### The deeper insight (closing slide)
> **ARC rules are written at the object level** ("move the red object next to the blue object").
>
> Per-cell representation + cell-level retrieval was always going to hit a ceiling because it can't express object identity, object correspondence, or relational predicates.
>
> The experiments confirmed this ceiling **empirically** and **identified exactly where it is** (+0.10 Δ).

This is the bridge into v1's "object-aware representation" candidate.

## What remains to try (not yet run)
- **Approach B representations:** invariant/relative features only (`size_rank · is_boundary · color · object_count · n_adjacent`) — no absolute centroid, position, or bbox. Grid-independent and comparable across demos.
- **Object-level transport:** represent entire objects (not cells), with explicit inter-object relations. Unit of prediction = object's colour + movement, not cell's next colour.
- **Hungarian matching:** match objects across input/output grids, compute transport in matched object space.
