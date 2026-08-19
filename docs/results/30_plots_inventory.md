# 30 · Plots inventory — what to embed where

276 PNGs total. The handful below are the **slide-grade** ones — clean, self-explanatory, story-relevant. Per-puzzle plots come in 4 flavours: `grids.png`, `transport_pca.png`, `transport_heatmap.png`, `change_map.png`, plus per-experiment specials.

All paths are relative to the repository root.

---

## TIER 1 — already copied to `../../ (deck lives outside this repo)`

| File | Source | Use on slide |
|---|---|---|
| `trm_step_curve.png` | `analysis/results/arc_step_curve/step_curve_base.png` | TRM Phase 1 · "1 step does 96 % of the work" |
| `arc_puzzle_grids.png` | `analysis/results/exp3_flow_matching_v2/arc1/puzzle_d2abd087/grids.png` | Cover · "what an ARC puzzle looks like" |
| `transport_pca.png` | `exp3_flow_matching_v2/arc1/puzzle_0d3d703e/transport_pca.png` | EXP 3 v2 · transport vectors cluster |
| `transport_heatmap.png` | `exp3_flow_matching_v2/arc1/puzzle_d2abd087/transport_heatmap.png` | EXP 3 v2 · per-cell transport magnitudes |
| `change_map.png` | `exp3_flow_matching_v2/arc1/puzzle_d2abd087/change_map.png` | EXP 3 v2 · which cells change |
| `mlp_trajectory.png` | `exp4_flow_mlp/arc1/puzzle_d2abd087/trajectory_pca.png` | EXP 4 · MLP collapses to linear NN |
| `attention_enrichment.png` | `exp5_attention_enrichment/arc1/puzzle_28e73c20/enrichment_pca_v2.png` | EXP 5 · attention degrades by k |

---

## TIER 2 — recommended additional pulls

### TRM step curve (the second variant)
- `analysis/results/arc_step_curve/step_curve_aug.png`
- Use alongside `step_curve_base.png` to show that aug mode peaks earlier (step 1, 12.5 %) and degrades to 10.5 % at step 16.

### A second ARC-1 puzzle for the transport story
- `exp3_flow_matching_v2/arc1/puzzle_aedd82e4/grids.png` (3-demo, 3×3 colour-replace)
- `exp3_flow_matching_v2/arc1/puzzle_aedd82e4/transport_pca.png`
- `exp3_flow_matching_v2/arc1/puzzle_aedd82e4/change_map.png`

### ARC-2 example (to motivate the AGI-1 → AGI-2 cliff)
- `exp3_flow_matching_arc2/puzzle_2bcee788/grids.png` (4-demo, 10×10, 95.8 % cells change)
- `exp3_flow_matching_arc2/puzzle_84db8fc4/grids.png` (4-demo, 10×10)
- `exp3_flow_matching_arc2/puzzle_f9d67f8b/grids.png` (4-demo, **30×30** — biggest grid, shows scale challenge)

### EXP 4 — additional trajectory plots (one per ARC-1 puzzle)
- `exp4_flow_mlp/arc1/puzzle_28e73c20/trajectory_pca.png` — high-Δcell, 6×6
- `exp4_flow_mlp/arc1/puzzle_e48d4e1a/trajectory_pca.png` — 10×10 with negative Δ
- All have `results.txt` accompanying with per-method numbers

### EXP 5 — attention enrichment for additional puzzles
- `exp5_attention_enrichment/arc1/puzzle_d2abd087/enrichment_pca_v2.png` — 10×10
- `exp5_attention_enrichment/arc1/puzzle_e48d4e1a/enrichment_pca_v2.png` — 10×10

---

## Per-puzzle directory structure
Every puzzle in `exp3_flow_matching{_v2,_arc2}/.../puzzle_<id>/` has:
- `grids.png` — 3×N grid (Demo X Input | Output | Diff) — **best for showing what a puzzle is**
- `transport_pca.png` — N PCA panels, one per demo, transport vectors
- `transport_heatmap.png` — per-cell transport magnitude
- `change_map.png` — binary map of which cells change
- `cross_demo_pca.png` — overlay of all demos in shared PCA space
- `analysis.json` · `prediction_accuracy.txt` · per-puzzle data

## Per-puzzle directory list (10 ARC-1 + 10 ARC-2)
ARC-1 (in `exp3_flow_matching{,_v2}/arc1/`):
`0d3d703e · 1f0c79e5 · 28e73c20 · 3618c87e · 4258a5f9 · aabf363d · aedd82e4 · d2abd087 · e48d4e1a · fcc82909`

ARC-2 (in `exp3_flow_matching_v2/arc2/` and `exp3_flow_matching_arc2/`):
`09629e4f · 2685904e · 2bcee788 · 4acc7107 · 522fdd07 · 6df30ad6 · 84db8fc4 · e5790162 · f3e62deb · f9d67f8b`

---

## What we do NOT have plots for (yet)
- **V0 CDFM training curves** — the 5 K-step run produced loss curves, but I haven't located a saved PNG. **Need to grab from the `pareto_arc/` or training logs if used.**
- **V0 per-$t$ loss bar chart** — only have the table in `v0-cdfm.md`. Slide will need to render the table as a chart in the slide tool itself (open-slide can do this with inline JSX bars).
- **V1 architecture diagram** — must be drawn in JSX (use the existing pattern from `Architecture` page in the current deck).
- **TRM dynamics — Frobenius norm plots** — EXP 7 produced data; not all have saved PNGs. Generate from `exp7_zh_dynamics/` JSON if needed.

---

## Recommended slide → plot map (target deck)

| Slide # | Plot |
|---|---|
| 01 Cover | (no plot) |
| 02 ARC problem | `arc_puzzle_grids.png` (small inset, lower-right) |
| 04 V0 architecture | (JSX diagram — token-pill row from current deck) |
| 05 V0 5K results | (JSX bar chart of per-$t$ loss) |
| 09 V1 candidate panel | (JSX matrix — composition table) |
| 11 Phase 1 step curve | `trm_step_curve.png` |
| 12 Phase 1 dynamics | (JSX 3-row table) |
| 14 EXP 6 demo vs test | (JSX 4-card row) |
| 17 EXP C v6 cold start | (JSX training-step table) |
| 19 EXP 1 + 2 basis tests | (JSX 2-card layout — 0/40 + 1/40) |
| 20 EXP 3 v2 transport | `transport_pca.png` + `transport_heatmap.png` |
| 21 EXP 4 MLP collapse | `mlp_trajectory.png` |
| 22 EXP 5 attention | `attention_enrichment.png` |
| 23 EXP 6 colour-only | (JSX 3-row comparison table) |
