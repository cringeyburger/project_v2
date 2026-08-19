"""
EXP 5: Attention-Enriched Transport Vectors.

For each cell, start with the 29-dim representation from EXP 3 v2.
Apply k rounds (k=1,2,3) of dot-product self-attention over all cells in the grid:
    E = LayerNorm(E + Attn(E))    (residual, stays 29-dim throughout)
Recompute transport = enriched_out - enriched_in.
Run the same NN prediction (EXP4) and compare.

Hypothesis: after attention, background cells know about nearby objects and small
isolated objects know their relational role — the specific failure modes from EXP 3 v2.

Reports per puzzle, per k:
  - cell accuracy (per-cell)
  - exact accuracy (full grid: 1 if all cells correct, else 0)
  - delta vs no-change baseline
  - delta vs v2 (k=0, no attention)

Also re-runs the failure diagnostic (wrong_mean_feats) at each k to track whether
the identified failure cases (small objects, background cells) actually improve.
"""

import json
import os
import warnings
from collections import Counter, deque

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARC1_PATH = os.path.join(BASE_DIR, "kaggle/combined/arc-agi_training_challenges.json")
ARC2_PATH = os.path.join(BASE_DIR, "kaggle/combined/arc-agi_training2_challenges.json")
OUT_BASE  = os.path.join(BASE_DIR, "analysis/results/exp5_attention_enrichment")

ARC1_IDS = [
    "0d3d703e", "aedd82e4", "3618c87e", "4258a5f9", "aabf363d",
    "1f0c79e5", "28e73c20", "e48d4e1a", "d2abd087", "fcc82909",
]
ARC2_IDS = [
    "2685904e", "f3e62deb", "6df30ad6", "e5790162", "09629e4f",
    "4acc7107", "84db8fc4", "2bcee788", "522fdd07", "f9d67f8b",
]

ATTN_LAYERS = [0, 1, 2, 3]   # k=0 is the v2 baseline (no attention)

# ---------------------------------------------------------------------------
# 8-connected components + precompute (same as v2)
# ---------------------------------------------------------------------------

DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

def connected_components_8(grid):
    H, W = len(grid), len(grid[0])
    labels = [[-1]*W for _ in range(H)]
    components = {}
    label = 0
    for r in range(H):
        for c in range(W):
            if labels[r][c] == -1:
                color = grid[r][c]
                q = deque([(r,c)])
                labels[r][c] = label
                cells = []
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr,cc))
                    for dr,dc in DIRS8:
                        nr,nc = cr+dr,cc+dc
                        if 0<=nr<H and 0<=nc<W and labels[nr][nc]==-1 and grid[nr][nc]==color:
                            labels[nr][nc] = label
                            q.append((nr,nc))
                components[label] = cells
                label += 1
    return labels, components

def precompute(grid):
    H, W = len(grid), len(grid[0])
    total_cells = H * W
    diag = (H*H + W*W) ** 0.5
    flat = [grid[r][c] for r in range(H) for c in range(W)]
    bg_color = Counter(flat).most_common(1)[0][0]
    label_grid, components = connected_components_8(grid)
    n_objs = len(components)

    obj_stats = {}
    for lbl, cells in components.items():
        rows = [c[0] for c in cells]; cols = [c[1] for c in cells]
        size = len(cells)
        r_min, r_max = min(rows), max(rows)
        c_min, c_max = min(cols), max(cols)
        centroid = (sum(rows)/size, sum(cols)/size)
        bbox_h = r_max - r_min; bbox_w = c_max - c_min
        diameter = (bbox_h**2 + bbox_w**2)**0.5
        if diameter == 0: diameter = 1.0
        cell_color = grid[cells[0][0]][cells[0][1]]
        boundary = set(); interior = set()
        for (r,c) in cells:
            is_bnd = any(
                not (0<=r+dr<H and 0<=c+dc<W) or grid[r+dr][c+dc] != cell_color
                for dr,dc in DIRS8
            )
            (boundary if is_bnd else interior).add((r,c))
        bnd_list = list(boundary) if boundary else cells[:1]
        dist_to_bnd = {}
        for (r,c) in cells:
            if (r,c) in boundary:
                dist_to_bnd[(r,c)] = 0.0
            else:
                d = min(((r-br)**2+(c-bc)**2)**0.5 for br,bc in bnd_list)
                dist_to_bnd[(r,c)] = d / diameter
        obj_stats[lbl] = {
            'size': size, 'size_frac': size/total_cells,
            'centroid': centroid,
            'bbox_h': bbox_h/max(H-1,1), 'bbox_w': bbox_w/max(W-1,1),
            'boundary': boundary, 'interior': interior, 'dist_to_bnd': dist_to_bnd,
        }

    sizes = sorted(set(s['size'] for s in obj_stats.values()), reverse=True)
    size_to_rank = {sz: (0.0 if len(sizes)==1 else i/(len(sizes)-1))
                    for i,sz in enumerate(sizes)}
    centroids = {lbl: s['centroid'] for lbl,s in obj_stats.items()}

    for lbl, cells in components.items():
        other_cents = [(ol,c) for ol,c in centroids.items() if ol!=lbl]
        if other_cents:
            my_c = centroids[lbl]
            min_d = min(((my_c[0]-oc[0])**2+(my_c[1]-oc[1])**2)**0.5 for _,oc in other_cents)
            obj_stats[lbl]['nearest_other_dist'] = min_d / max(diag, 1.0)
        else:
            obj_stats[lbl]['nearest_other_dist'] = 0.0
        adj = set()
        for (r,c) in cells:
            for dr,dc in DIRS8:
                nr,nc = r+dr,c+dc
                if 0<=nr<H and 0<=nc<W:
                    nl = label_grid[nr][nc]
                    if nl != lbl: adj.add(nl)
        obj_stats[lbl]['n_adjacent'] = len(adj)/max(n_objs,1)
        obj_stats[lbl]['size_rank']  = size_to_rank[obj_stats[lbl]['size']]

    return {'H':H,'W':W,'bg_color':bg_color,'n_objs':n_objs,
            'total_cells':total_cells,'label_grid':label_grid,'obj_stats':obj_stats}

def cell_to_vector_v2(grid, r, c, pre):
    H, W = pre['H'], pre['W']
    color = grid[r][c]
    col_oh = [0.0]*10; col_oh[color] = 1.0
    bg_flag = [1.0 if color == pre['bg_color'] else 0.0]
    lbl = pre['label_grid'][r][c]
    os_ = pre['obj_stats'][lbl]
    obj_feats = [os_['size_frac'], os_['size_rank'], pre['n_objs']/max(pre['total_cells'],1)]
    d = os_['dist_to_bnd'].get((r,c), 0.0)
    pos_in_obj = [d, 1.0 if (r,c) in os_['boundary'] else 0.0,
                     1.0 if (r,c) in os_['interior'] else 0.0]
    ri = r/max(H-1,1) if H>1 else 0.5; ci = c/max(W-1,1) if W>1 else 0.5
    grid_pos = [ri, ci,
                np.sin(2*np.pi*r/H), np.cos(2*np.pi*r/H),
                np.sin(2*np.pi*c/W), np.cos(2*np.pi*c/W)]
    cent_r, cent_c = os_['centroid']
    obj_pos = [cent_r/max(H-1,1), cent_c/max(W-1,1), os_['bbox_h'], os_['bbox_w']]
    obj_rel = [os_['nearest_other_dist'], os_['n_adjacent']]
    return np.array(col_oh+bg_flag+obj_feats+pos_in_obj+grid_pos+obj_pos+obj_rel,
                    dtype=np.float32)

# ---------------------------------------------------------------------------
# Compute raw 29-dim transport data for all cells in a demo pair
# ---------------------------------------------------------------------------

def compute_raw(input_grid, output_grid):
    H, W = len(input_grid), len(input_grid[0])
    pre_in  = precompute(input_grid)
    pre_out = precompute(output_grid)
    cells = []
    for r in range(H):
        for c in range(W):
            in_v  = cell_to_vector_v2(input_grid,  r, c, pre_in)
            out_v = cell_to_vector_v2(output_grid, r, c, pre_out)
            lbl = pre_in['label_grid'][r][c]
            os_ = pre_in['obj_stats'][lbl]
            cells.append({
                'pos': (r,c),
                'input_color':  input_grid[r][c],
                'output_color': output_grid[r][c],
                'z_in':  in_v,
                'z_out': out_v,
                'changed': input_grid[r][c] != output_grid[r][c],
                # for failure diagnostic (computed on raw, not enriched)
                'is_boundary':      float((r,c) in os_['boundary']),
                'is_interior':      float((r,c) in os_['interior']),
                'obj_size_frac':    os_['size_frac'],
                'obj_size_rank':    os_['size_rank'],
                'nearest_other_dist': os_['nearest_other_dist'],
                'n_adjacent':       os_['n_adjacent'],
                'is_bg':            float(input_grid[r][c] == pre_in['bg_color']),
            })
    return cells

# ---------------------------------------------------------------------------
# Self-attention enrichment  (no learned weights, pure dot-product)
# ---------------------------------------------------------------------------

def self_attention_enrich(Z, n_layers):
    """
    Z: (N, D) float32 array  — one row per cell
    Applies n_layers rounds of:
        attended = softmax(Z @ Z.T / sqrt(D)) @ Z
        Z        = LayerNorm(Z + attended)
    Returns enriched (N, D) array, same shape.
    """
    if n_layers == 0:
        return Z.copy()

    E = Z.astype(np.float64)
    N, D = E.shape
    scale = D ** 0.5

    for _ in range(n_layers):
        scores = (E @ E.T) / scale          # (N, N)
        scores -= scores.max(axis=1, keepdims=True)  # numerical stability
        A = np.exp(scores)
        A /= A.sum(axis=1, keepdims=True)   # row-softmax

        attended = A @ E                    # (N, D)
        E = E + attended                    # residual

        # LayerNorm over features (axis=1)
        mu    = E.mean(axis=1, keepdims=True)
        sigma = E.std(axis=1,  keepdims=True) + 1e-8
        E = (E - mu) / sigma

    return E.astype(np.float32)

# ---------------------------------------------------------------------------
# Build enriched data list for one demo at a given k
# ---------------------------------------------------------------------------

def enrich_demo(raw_cells, n_layers):
    """
    raw_cells: list of dicts with z_in, z_out
    Returns list of dicts with enriched input_rep, output_rep, transport.
    """
    Z_in  = np.array([d['z_in']  for d in raw_cells])
    Z_out = np.array([d['z_out'] for d in raw_cells])

    E_in  = self_attention_enrich(Z_in,  n_layers)
    E_out = self_attention_enrich(Z_out, n_layers)

    enriched = []
    for i, d in enumerate(raw_cells):
        enriched.append({
            **d,
            'input_rep':  E_in[i],
            'output_rep': E_out[i],
            'transport':  E_out[i] - E_in[i],
        })
    return enriched

# ---------------------------------------------------------------------------
# NN prediction + failure diagnostic (same logic as v2 EXP4)
# ---------------------------------------------------------------------------

def run_nn(train_enriched_list, test_enriched):
    train_all = [d for data in train_enriched_list for d in data]
    train_X = np.array([d['input_rep']  for d in train_all])
    train_T = np.array([d['transport']  for d in train_all])

    correct = 0; baseline_correct = 0
    wrong_feats = []; right_feats = []

    for d in test_enriched:
        x = d['input_rep']
        dists   = np.linalg.norm(train_X - x, axis=1)
        nn_idx  = int(np.argmin(dists))
        pred_v  = x + train_T[nn_idx]
        # color decoded from first 10 dims (color one-hot signal)
        pred_color = int(np.argmax(pred_v[:10]))
        actual  = d['output_color']

        feat = {k: d[k] for k in ['is_boundary','is_interior','obj_size_frac',
                                    'obj_size_rank','nearest_other_dist',
                                    'n_adjacent','is_bg']}
        if pred_color == actual:
            correct += 1; right_feats.append(feat)
        else:
            wrong_feats.append(feat)
        if d['input_color'] == actual:
            baseline_correct += 1

    n = len(test_enriched)
    cell_acc = correct / n if n > 0 else 0.0
    base_acc = baseline_correct / n if n > 0 else 0.0
    exact    = 1.0 if correct == n else 0.0

    def mean_f(lst):
        if not lst: return {}
        keys = list(lst[0].keys())
        return {k: float(np.mean([f[k] for f in lst])) for k in keys}

    diag = {
        'n_wrong': len(wrong_feats), 'n_right': len(right_feats),
        'wrong_mean_feats': mean_f(wrong_feats),
        'right_mean_feats': mean_f(right_feats),
    }
    return cell_acc, exact, base_acc, diag

# ---------------------------------------------------------------------------
# Visualisation: PCA of enriched representations across k layers
# ---------------------------------------------------------------------------

def save_enrichment_pca(puzzle_id, raw_train, raw_test, out_path):
    """
    For k=0,1,2,3: PCA of enriched input representations (train demo 0 only).
    Colour = input_color. Shows how attention restructures the embedding.
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    ARC_COLORS = ['#000000','#0074D9','#FF4136','#2ECC40','#FFDC00',
                  '#AAAAAA','#F012BE','#FF851B','#7FDBFF','#870C25']

    for ax, k in zip(axes, [0,1,2,3]):
        Z_in = np.array([d['z_in'] for d in raw_train[0]])
        E    = self_attention_enrich(Z_in, k)
        if E.shape[0] < 3:
            ax.set_title(f'k={k}: too few cells'); ax.axis('off'); continue
        pca  = PCA(n_components=2, random_state=42)
        pts  = pca.fit_transform(E)
        colors_list = [ARC_COLORS[d['input_color']] for d in raw_train[0]]
        ax.scatter(pts[:,0], pts[:,1], c=colors_list, s=30, alpha=0.8, edgecolors='none')
        ax.set_title(f'k={k} attn layers\n(input repr, demo 0)', fontsize=8)
        ax.axis('off')

    plt.suptitle(f'{puzzle_id} — enriched input PCA by attention depth', fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()


def save_transport_pca(puzzle_id, raw_train, out_path):
    """
    For k=0,1,2,3: PCA of transport vectors (all train demos).
    Colour = input_color.  Shows whether attention separates transport clusters.
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    ARC_COLORS = ['#000000','#0074D9','#FF4136','#2ECC40','#FFDC00',
                  '#AAAAAA','#F012BE','#FF851B','#7FDBFF','#870C25']

    for ax, k in zip(axes, [0,1,2,3]):
        all_t = []; all_c = []
        for demo_raw in raw_train:
            E_in  = self_attention_enrich(np.array([d['z_in']  for d in demo_raw]), k)
            E_out = self_attention_enrich(np.array([d['z_out'] for d in demo_raw]), k)
            for i, d in enumerate(demo_raw):
                all_t.append(E_out[i] - E_in[i])
                all_c.append(ARC_COLORS[d['input_color']])
        T = np.array(all_t)
        if T.shape[0] < 3:
            ax.set_title(f'k={k}: too few'); ax.axis('off'); continue
        pca = PCA(n_components=2, random_state=42)
        pts = pca.fit_transform(T)
        ax.scatter(pts[:,0], pts[:,1], c=all_c, s=20, alpha=0.7, edgecolors='none')
        ax.set_title(f'k={k} attn layers\n(transport vectors, all demos)', fontsize=8)
        ax.axis('off')

    plt.suptitle(f'{puzzle_id} — transport PCA by attention depth', fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close()

# ---------------------------------------------------------------------------
# Per-puzzle runner
# ---------------------------------------------------------------------------

def run_puzzle(puzzle_id, puzzle_data, out_dir, dataset_label):
    os.makedirs(out_dir, exist_ok=True)
    demos = puzzle_data['train']
    n = len(demos)
    H = len(demos[0]['input']); W = len(demos[0]['input'][0])

    # compute raw 29-dim for all demos
    raw_demos = []
    for pair in demos:
        try:
            raw_demos.append(compute_raw(pair['input'], pair['output']))
        except Exception as e:
            print(f"    ERROR: {e}")
            raw_demos.append([])

    result = {'puzzle_id': puzzle_id, 'n_demos': n, 'grid': f"{H}x{W}",
              'dataset': dataset_label, 'results_by_k': {}}

    if n < 3 or not all(raw_demos[:3]):
        print(f"    skip (need >=3 demos)")
        return result

    raw_train = raw_demos[:2]
    raw_test  = raw_demos[2]

    # baseline (no-change) — same for all k
    base_correct = sum(1 for d in raw_test if d['input_color'] == d['output_color'])
    base_cell  = base_correct / len(raw_test)
    base_exact = 1.0 if base_correct == len(raw_test) else 0.0

    result['base_cell']  = base_cell
    result['base_exact'] = base_exact

    lines = [
        f"Puzzle: {puzzle_id}  ({dataset_label})  demos={n}  grid={H}x{W}",
        "",
        f"{'k':>4}  {'cell_acc':>10}  {'exact':>6}  {'Δcell':>8}  {'Δexact':>8}",
        "-" * 46,
    ]

    for k in ATTN_LAYERS:
        train_enr = [enrich_demo(rd, k) for rd in raw_train]
        test_enr  = enrich_demo(raw_test, k)

        cell_acc, exact, _, diag = run_nn(train_enr, test_enr)
        result['results_by_k'][k] = {
            'cell_acc': cell_acc, 'exact': exact,
            'delta_cell': cell_acc - base_cell,
            'delta_exact': exact - base_exact,
            'diag': diag,
        }
        label = 'v2-baseline' if k == 0 else f'attn-x{k}'
        lines.append(
            f"{k:>4} ({label:<12})  {cell_acc:>10.4f}  {exact:>6.1f}  "
            f"{cell_acc-base_cell:>+8.4f}  {exact-base_exact:>+8.4f}"
        )

    lines += ["", f"No-change baseline:  cell={base_cell:.4f}  exact={base_exact:.1f}"]

    # failure diagnostic table for each k
    lines += ["", "--- Failure Diagnostics (wrong_mean_feats) ---",
              f"{'feature':<26} " + "  ".join(f"k={k:>1}" for k in ATTN_LAYERS)]
    feat_keys = ['is_boundary','is_interior','obj_size_frac','obj_size_rank',
                 'nearest_other_dist','n_adjacent','is_bg']
    for fk in feat_keys:
        row = f"  {fk:<24}"
        for k in ATTN_LAYERS:
            wmf = result['results_by_k'][k]['diag'].get('wrong_mean_feats', {})
            val = wmf.get(fk, float('nan'))
            row += f"  {val:>5.3f}"
        lines.append(row)

    with open(os.path.join(out_dir, 'results.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    # PCA plots
    try:
        save_enrichment_pca(puzzle_id, raw_train, raw_test,
                            os.path.join(out_dir, 'enrichment_pca.png'))
        save_transport_pca(puzzle_id, raw_train,
                           os.path.join(out_dir, 'transport_pca.png'))
    except Exception as e:
        print(f"    plot error: {e}")

    return result

# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def print_and_save_summary(all_results, label, out_path):
    valid = [r for r in all_results if r['results_by_k']]
    print(f"\n{'='*72}")
    print(f"  {label}")
    print(f"{'='*72}")

    hdr = f"{'puzzle':<12} {'grid':>6} {'base':>7}"
    for k in ATTN_LAYERS:
        tag = 'v2' if k==0 else f'x{k}'
        hdr += f"  {tag+' cell':>9}  {tag+' Δ':>7}"
    print(hdr)
    print('-'*72)

    lines = [label, hdr, '-'*72]

    for r in all_results:
        if not r['results_by_k']:
            row = f"  {r['puzzle_id']:<12}  skipped"
            print(row); lines.append(row); continue
        row = f"  {r['puzzle_id']:<12} {r['grid']:>6} {r['base_cell']:>7.4f}"
        for k in ATTN_LAYERS:
            rk = r['results_by_k'][k]
            row += f"  {rk['cell_acc']:>9.4f}  {rk['delta_cell']:>+7.4f}"
        print(row); lines.append(row)

    if valid:
        print('-'*72)
        mean_base = np.mean([r['base_cell'] for r in valid])
        row = f"  {'MEAN':<12} {'':>6} {mean_base:>7.4f}"
        for k in ATTN_LAYERS:
            mc = np.mean([r['results_by_k'][k]['cell_acc'] for r in valid])
            md = np.mean([r['results_by_k'][k]['delta_cell'] for r in valid])
            row += f"  {mc:>9.4f}  {md:>+7.4f}"
        print(row); lines.append(row)

        # exact accuracy summary
        print(f"\n  Exact accuracy (full grid correct)")
        lines.append(""); lines.append("  Exact accuracy (full grid correct)")
        ehdr = f"{'puzzle':<12} {'base':>6}" + "".join(f"  {'k='+str(k):>6}" for k in ATTN_LAYERS)
        print(f"  {ehdr}"); lines.append(f"  {ehdr}")
        for r in valid:
            erow = f"  {r['puzzle_id']:<12} {r['base_exact']:>6.1f}"
            for k in ATTN_LAYERS:
                erow += f"  {r['results_by_k'][k]['exact']:>6.1f}"
            print(erow); lines.append(erow)
        emean = f"  {'MEAN':<12} {np.mean([r['base_exact'] for r in valid]):>6.4f}"
        for k in ATTN_LAYERS:
            emean += f"  {np.mean([r['results_by_k'][k]['exact'] for r in valid]):>6.4f}"
        print(emean); lines.append(emean)

        # delta summary
        print(f"\n  Mean Δcell vs baseline by k:")
        lines.append(""); lines.append("  Mean Δcell vs baseline by k:")
        for k in ATTN_LAYERS:
            tag = 'v2 (no attn)' if k==0 else f'attn x{k}'
            md = np.mean([r['results_by_k'][k]['delta_cell'] for r in valid])
            me = np.mean([r['results_by_k'][k]['exact']      for r in valid])
            msg = f"    k={k} ({tag:<12}):  Δcell={md:+.4f}   mean_exact={me:.4f}"
            print(msg); lines.append(msg)

    with open(out_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_BASE, exist_ok=True)

    with open(ARC1_PATH) as f: arc1 = json.load(f)
    with open(ARC2_PATH) as f: arc2 = json.load(f)

    # ARC-1
    print(f"\n{'='*60}\n  ARC-1  ({len(ARC1_IDS)} puzzles)\n{'='*60}")
    arc1_results = []
    for i, pid in enumerate(ARC1_IDS):
        if pid not in arc1:
            print(f"  [{i+1}/{len(ARC1_IDS)}] {pid} NOT FOUND"); continue
        n = len(arc1[pid]['train'])
        H = len(arc1[pid]['train'][0]['input'])
        W = len(arc1[pid]['train'][0]['input'][0])
        print(f"  [{i+1}/{len(ARC1_IDS)}] {pid} ({n} demos, {H}x{W})...", flush=True)
        out_dir = os.path.join(OUT_BASE, 'arc1', f'puzzle_{pid}')
        r = run_puzzle(pid, arc1[pid], out_dir, 'ARC-1')
        arc1_results.append(r)
        if r['results_by_k']:
            parts = "  ".join(
                f"k{k}={r['results_by_k'][k]['cell_acc']:.3f}(Δ{r['results_by_k'][k]['delta_cell']:+.3f})"
                for k in ATTN_LAYERS
            )
            print(f"    {parts}")

    # ARC-2
    print(f"\n{'='*60}\n  ARC-2  ({len(ARC2_IDS)} puzzles)\n{'='*60}")
    arc2_results = []
    for i, pid in enumerate(ARC2_IDS):
        if pid not in arc2:
            print(f"  [{i+1}/{len(ARC2_IDS)}] {pid} NOT FOUND"); continue
        n = len(arc2[pid]['train'])
        H = len(arc2[pid]['train'][0]['input'])
        W = len(arc2[pid]['train'][0]['input'][0])
        print(f"  [{i+1}/{len(ARC2_IDS)}] {pid} ({n} demos, {H}x{W})...", flush=True)
        out_dir = os.path.join(OUT_BASE, 'arc2', f'puzzle_{pid}')
        r = run_puzzle(pid, arc2[pid], out_dir, 'ARC-2')
        arc2_results.append(r)
        if r['results_by_k']:
            parts = "  ".join(
                f"k{k}={r['results_by_k'][k]['cell_acc']:.3f}(Δ{r['results_by_k'][k]['delta_cell']:+.3f})"
                for k in ATTN_LAYERS
            )
            print(f"    {parts}")

    # summaries
    print_and_save_summary(arc1_results, 'ARC-1 SUMMARY',
                           os.path.join(OUT_BASE, 'summary_arc1.txt'))
    print_and_save_summary(arc2_results, 'ARC-2 SUMMARY',
                           os.path.join(OUT_BASE, 'summary_arc2.txt'))

    # combined
    all_valid = [r for r in arc1_results+arc2_results if r['results_by_k']]
    if all_valid:
        print(f"\n{'='*72}")
        print(f"  COMBINED (ARC-1 + ARC-2, {len(all_valid)} puzzles)")
        print(f"{'='*72}")
        for k in ATTN_LAYERS:
            tag = 'v2 (no attn)' if k==0 else f'attn x{k}'
            md = np.mean([r['results_by_k'][k]['delta_cell'] for r in all_valid])
            me = np.mean([r['results_by_k'][k]['exact']      for r in all_valid])
            print(f"  k={k} ({tag:<12}):  mean Δcell={md:+.4f}   mean_exact={me:.4f}")

    print(f"\nResults: {OUT_BASE}/")

if __name__ == '__main__':
    main()
