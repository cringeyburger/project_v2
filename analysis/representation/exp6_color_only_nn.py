"""
EXP 6: Color-Only NN vs Full 29-dim NN.

Hypothesis: the non-color dims (position, object structure) in the 29-dim
representation pollute the NN distance metric, causing wrong neighbor matches
even when the correct neighbor is identifiable by color alone.

For each puzzle, runs NN prediction with:
  A) Color dims only  (dims 0-9, 10-dim one-hot)
  B) Full 29-dim (v2 baseline, for direct comparison)

Reports cell accuracy and exact accuracy for both.
Also flags which puzzles are pure color-permutation puzzles
(cross_demo_consistency ≈ 1.0) — those are where color-only NN should
be near-perfect, and where full-29 failure confirms the noise diagnosis.
"""

import json
import os
import warnings
from collections import Counter, deque

import numpy as np

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARC1_PATH = os.path.join(BASE_DIR, "kaggle/combined/arc-agi_training_challenges.json")
ARC2_PATH = os.path.join(BASE_DIR, "kaggle/combined/arc-agi_training2_challenges.json")
OUT_BASE  = os.path.join(BASE_DIR, "analysis/results/exp6_color_only_nn")

ARC1_IDS = [
    "0d3d703e", "aedd82e4", "3618c87e", "4258a5f9", "aabf363d",
    "1f0c79e5", "28e73c20", "e48d4e1a", "d2abd087", "fcc82909",
]
ARC2_IDS = [
    "2685904e", "f3e62deb", "6df30ad6", "e5790162", "09629e4f",
    "4acc7107", "84db8fc4", "2bcee788", "522fdd07", "f9d67f8b",
]

DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

# ---------------------------------------------------------------------------
# Representation (same as v2)
# ---------------------------------------------------------------------------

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

def compute_demo_data(input_grid, output_grid):
    H, W = len(input_grid), len(input_grid[0])
    pre_in  = precompute(input_grid)
    pre_out = precompute(output_grid)
    cells = []
    for r in range(H):
        for c in range(W):
            z_in  = cell_to_vector_v2(input_grid,  r, c, pre_in)
            z_out = cell_to_vector_v2(output_grid, r, c, pre_out)
            cells.append({
                'input_color':  input_grid[r][c],
                'output_color': output_grid[r][c],
                'z_in':  z_in,
                'z_out': z_out,
            })
    return cells

# ---------------------------------------------------------------------------
# Cross-demo color consistency (how reliably does each input color → same output)
# ---------------------------------------------------------------------------

def color_consistency(all_demo_data):
    mapping = {}   # input_color -> list of output_colors seen
    for demo in all_demo_data:
        for cell in demo:
            mapping.setdefault(cell['input_color'], []).append(cell['output_color'])
    per_color = {}
    for ic, ocs in mapping.items():
        mode = Counter(ocs).most_common(1)[0][0]
        per_color[ic] = sum(1 for o in ocs if o == mode) / len(ocs)
    return float(np.mean(list(per_color.values()))) if per_color else 0.0

# ---------------------------------------------------------------------------
# NN prediction with selectable feature slice
# ---------------------------------------------------------------------------

def run_nn(train_demos, test_demo, dims):
    """
    dims: slice or list of indices into the 29-dim vector to use for matching.
    Transport is always applied in the SAME subspace (dims only).
    Color is decoded from the predicted subspace (argmax of first 10 dims of prediction).
    """
    # build training pool
    train_X = []   # input repr (selected dims)
    train_T = []   # transport in selected dims
    for demo in train_demos:
        for cell in demo:
            z_in  = cell['z_in'][dims]
            z_out = cell['z_out'][dims]
            train_X.append(z_in)
            train_T.append(z_out - z_in)
    train_X = np.array(train_X)
    train_T = np.array(train_T)

    correct = 0; baseline_correct = 0
    for cell in test_demo:
        x      = cell['z_in'][dims]
        dists  = np.linalg.norm(train_X - x, axis=1)
        nn_idx = int(np.argmin(dists))
        pred   = x + train_T[nn_idx]
        # color from first 10 dims of the prediction subspace
        # (for color-only, pred is 10-dim; for full-29, pred[:10])
        pred_color = int(np.argmax(pred[:10]))
        actual = cell['output_color']
        if pred_color == actual: correct += 1
        if cell['input_color'] == actual: baseline_correct += 1

    n = len(test_demo)
    return correct/n, (1.0 if correct==n else 0.0), baseline_correct/n

# ---------------------------------------------------------------------------
# Per-puzzle runner
# ---------------------------------------------------------------------------

COLOR_DIMS = list(range(10))       # dims 0-9 only
FULL_DIMS  = list(range(29))       # all 29 dims

def run_puzzle(puzzle_id, puzzle_data):
    demos = puzzle_data['train']
    n = len(demos)

    all_data = []
    for pair in demos:
        try:
            all_data.append(compute_demo_data(pair['input'], pair['output']))
        except Exception as e:
            print(f"    ERROR: {e}")
            all_data.append([])

    consist = color_consistency([d for d in all_data if d])
    H = len(demos[0]['input']); W = len(demos[0]['input'][0])
    pct_changed = 100 * sum(
        1 for d in all_data[0] if d['input_color'] != d['output_color']
    ) / len(all_data[0]) if all_data[0] else 0.0

    result = {
        'puzzle_id': puzzle_id, 'n_demos': n, 'grid': f"{H}x{W}",
        'pct_changed': pct_changed, 'consistency': consist,
    }

    if n < 3 or not all(all_data[:3]):
        result['skipped'] = True
        return result

    train = all_data[:2]
    test  = all_data[2]

    color_cell, color_exact, base = run_nn(train, test, COLOR_DIMS)
    full_cell,  full_exact,  _    = run_nn(train, test, FULL_DIMS)

    result.update({
        'base':        base,
        'color_cell':  color_cell,  'color_exact':  color_exact,
        'full_cell':   full_cell,   'full_exact':   full_exact,
        'color_delta': color_cell - base,
        'full_delta':  full_cell  - base,
        'color_vs_full_cell': color_cell - full_cell,
    })
    return result

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_BASE, exist_ok=True)
    with open(ARC1_PATH) as f: arc1 = json.load(f)
    with open(ARC2_PATH) as f: arc2 = json.load(f)

    all_results = []

    for label, ids, data in [('ARC-1', ARC1_IDS, arc1), ('ARC-2', ARC2_IDS, arc2)]:
        print(f"\n{'='*70}")
        print(f"  {label}")
        print(f"{'='*70}")
        hdr = (f"  {'puzzle':<12} {'grid':>6} {'%chg':>6} {'consist':>8} │ "
               f"{'base':>7} │ {'col_c':>7} {'col_e':>6} {'col_Δ':>7} │ "
               f"{'full_c':>7} {'full_e':>6} {'full_Δ':>7} │ {'col>full':>8}")
        print(hdr)
        print('  ' + '-'*len(hdr.strip()))

        for pid in ids:
            if pid not in data:
                print(f"  {pid}: NOT FOUND"); continue
            r = run_puzzle(pid, data[pid])
            all_results.append({**r, 'dataset': label})

            if r.get('skipped'):
                print(f"  {pid:<12}  skipped (<3 demos)")
                continue

            # flag high-consistency puzzles
            flag = ' ◀ color-perm' if r['consistency'] >= 0.95 else ''
            print(
                f"  {pid:<12} {r['grid']:>6} {r['pct_changed']:>5.1f}% "
                f"{r['consistency']:>8.3f} │ "
                f"{r['base']:>7.4f} │ "
                f"{r['color_cell']:>7.4f} {r['color_exact']:>6.1f} {r['color_delta']:>+7.4f} │ "
                f"{r['full_cell']:>7.4f} {r['full_exact']:>6.1f} {r['full_delta']:>+7.4f} │ "
                f"{r['color_vs_full_cell']:>+8.4f}"
                f"{flag}"
            )

    # aggregate
    valid = [r for r in all_results if not r.get('skipped')]
    color_perms = [r for r in valid if r['consistency'] >= 0.95]
    rest        = [r for r in valid if r['consistency'] <  0.95]

    print(f"\n{'='*70}")
    print(f"  AGGREGATE")
    print(f"{'='*70}")
    for subset, name in [(valid, 'All valid'), (color_perms, 'Color-perm (consist≥0.95)'), (rest, 'Non-color-perm')]:
        if not subset: continue
        mc = np.mean([r['color_cell']  for r in subset])
        mf = np.mean([r['full_cell']   for r in subset])
        mb = np.mean([r['base']        for r in subset])
        mcd = np.mean([r['color_delta'] for r in subset])
        mfd = np.mean([r['full_delta']  for r in subset])
        mcvf = np.mean([r['color_vs_full_cell'] for r in subset])
        mce = np.mean([r['color_exact'] for r in subset])
        mfe = np.mean([r['full_exact']  for r in subset])
        print(f"\n  {name}  (n={len(subset)})")
        print(f"    base:          {mb:.4f}")
        print(f"    color-only:    cell={mc:.4f}  exact={mce:.4f}  Δ={mcd:+.4f}")
        print(f"    full-29dim:    cell={mf:.4f}  exact={mfe:.4f}  Δ={mfd:+.4f}")
        print(f"    color vs full: {mcvf:+.4f}  ({'color better' if mcvf>0 else 'full better'})")

    # save results
    lines = ['EXP 6: Color-Only NN vs Full 29-dim NN', '='*70,
             f"{'puzzle':<12} {'dataset':>7} {'consist':>8} {'base':>7} "
             f"{'col_c':>7} {'col_e':>6} {'full_c':>7} {'full_e':>6} {'col>full':>8}"]
    for r in valid:
        lines.append(
            f"{r['puzzle_id']:<12} {r['dataset']:>7} {r['consistency']:>8.3f} "
            f"{r['base']:>7.4f} {r['color_cell']:>7.4f} {r['color_exact']:>6.1f} "
            f"{r['full_cell']:>7.4f} {r['full_exact']:>6.1f} "
            f"{r['color_vs_full_cell']:>+8.4f}"
        )
    with open(os.path.join(OUT_BASE, 'results.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"\nResults: {OUT_BASE}/results.txt")

if __name__ == '__main__':
    main()
