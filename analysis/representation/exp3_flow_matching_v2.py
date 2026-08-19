"""
EXP 3 v2: Flow Matching with improved 29-dim cell representation.
Runs on same 10 ARC-1 and 10 ARC-2 puzzles as v1. Compares directly.
Adds failure diagnostic for EXP4 wrong predictions.
"""

import json
import os
import warnings
from collections import Counter, deque

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARC1_PATH = os.path.join(BASE_DIR, "kaggle/combined/arc-agi_training_challenges.json")
ARC2_PATH = os.path.join(BASE_DIR, "kaggle/combined/arc-agi_training2_challenges.json")
OUT_BASE  = os.path.join(BASE_DIR, "analysis/results/exp3_flow_matching_v2")
OLD_ARC1  = os.path.join(BASE_DIR, "analysis/results/exp3_flow_matching/summary_table.json")
OLD_ARC2  = os.path.join(BASE_DIR, "analysis/results/exp3_flow_matching_arc2/summary_table.json")

ARC_COLORS = ['#000000','#0074D9','#FF4136','#2ECC40','#FFDC00',
              '#AAAAAA','#F012BE','#FF851B','#7FDBFF','#870C25']
ARC_CMAP   = mcolors.ListedColormap(ARC_COLORS)
MARKERS    = ['o','s','^','D','v','<','>','p','*','h']
DEMO_PAL   = plt.cm.tab10.colors

ARC1_IDS = [
    "0d3d703e", "aedd82e4", "3618c87e", "4258a5f9", "aabf363d",
    "1f0c79e5",  "28e73c20", "e48d4e1a", "d2abd087", "fcc82909",
]
ARC2_IDS = [
    "2685904e", "f3e62deb", "6df30ad6", "e5790162", "09629e4f",
    "4acc7107",  "84db8fc4", "2bcee788", "522fdd07", "f9d67f8b",
]

# ---------------------------------------------------------------------------
# 8-connected component labeling
# ---------------------------------------------------------------------------

def connected_components_8(grid):
    H, W = len(grid), len(grid[0])
    labels = [[-1]*W for _ in range(H)]
    components = {}   # label -> list[(r,c)]
    label = 0
    DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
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
                        nr,nc = cr+dr, cc+dc
                        if 0<=nr<H and 0<=nc<W and labels[nr][nc]==-1 and grid[nr][nc]==color:
                            labels[nr][nc] = label
                            q.append((nr,nc))
                components[label] = cells
                label += 1
    return labels, components

# ---------------------------------------------------------------------------
# Precompute all grid-level features once per grid
# ---------------------------------------------------------------------------

def precompute(grid):
    H, W = len(grid), len(grid[0])
    total_cells = H * W
    diag = (H*H + W*W) ** 0.5

    # background = most common color
    flat = [grid[r][c] for r in range(H) for c in range(W)]
    bg_color = Counter(flat).most_common(1)[0][0]

    # 8-connected components
    label_grid, components = connected_components_8(grid)
    n_objs = len(components)

    # per-object stats
    obj_stats = {}   # label -> dict
    for lbl, cells in components.items():
        rows = [c[0] for c in cells]
        cols = [c[1] for c in cells]
        size = len(cells)
        r_min, r_max = min(rows), max(rows)
        c_min, c_max = min(cols), max(cols)
        centroid = (sum(rows)/size, sum(cols)/size)
        bbox_h = r_max - r_min
        bbox_w = c_max - c_min
        diameter = (bbox_h**2 + bbox_w**2)**0.5
        if diameter == 0:
            diameter = 1.0

        # boundary cells: at least one 8-neighbor different color or OOB
        DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
        cell_color = grid[cells[0][0]][cells[0][1]]
        boundary = set()
        interior = set()
        for (r,c) in cells:
            is_bnd = False
            for dr,dc in DIRS8:
                nr,nc = r+dr, c+dc
                if not (0<=nr<H and 0<=nc<W) or grid[nr][nc] != cell_color:
                    is_bnd = True
                    break
            if is_bnd:
                boundary.add((r,c))
            else:
                interior.add((r,c))

        # distance from each cell to nearest boundary (Euclidean), normalized by diameter
        bnd_list = list(boundary) if boundary else cells[:1]
        dist_to_bnd = {}
        for (r,c) in cells:
            if (r,c) in boundary:
                dist_to_bnd[(r,c)] = 0.0
            else:
                d = min(((r-br)**2+(c-bc)**2)**0.5 for br,bc in bnd_list)
                dist_to_bnd[(r,c)] = d / diameter

        obj_stats[lbl] = {
            'size': size,
            'size_frac': size / total_cells,
            'centroid': centroid,
            'bbox_h': bbox_h / max(H-1, 1),
            'bbox_w': bbox_w / max(W-1, 1),
            'boundary': boundary,
            'interior': interior,
            'dist_to_bnd': dist_to_bnd,
        }

    # size rank: largest=0, smallest=1
    sizes = sorted(set(s['size'] for s in obj_stats.values()), reverse=True)
    size_to_rank = {}
    if len(sizes) == 1:
        size_to_rank[sizes[0]] = 0.0
    else:
        for i, sz in enumerate(sizes):
            size_to_rank[sz] = i / (len(sizes)-1)

    # inter-object relations
    centroids = {lbl: s['centroid'] for lbl, s in obj_stats.items()}
    DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

    for lbl, cells in components.items():
        # nearest other centroid distance (normalized by diagonal)
        other_cents = [(ol, c) for ol, c in centroids.items() if ol != lbl]
        if other_cents:
            my_c = centroids[lbl]
            min_d = min(((my_c[0]-oc[0])**2+(my_c[1]-oc[1])**2)**0.5 for _,oc in other_cents)
            obj_stats[lbl]['nearest_other_dist'] = min_d / max(diag, 1.0)
        else:
            obj_stats[lbl]['nearest_other_dist'] = 0.0

        # adjacent objects (share 8-adjacent cell)
        adj = set()
        for (r,c) in cells:
            for dr,dc in DIRS8:
                nr,nc = r+dr, c+dc
                if 0<=nr<H and 0<=nc<W:
                    nl = label_grid[nr][nc]
                    if nl != lbl:
                        adj.add(nl)
        obj_stats[lbl]['n_adjacent'] = len(adj) / max(n_objs, 1)
        obj_stats[lbl]['size_rank'] = size_to_rank[obj_stats[lbl]['size']]

    return {
        'H': H, 'W': W,
        'bg_color': bg_color,
        'n_objs': n_objs,
        'total_cells': total_cells,
        'label_grid': label_grid,
        'obj_stats': obj_stats,
    }

# ---------------------------------------------------------------------------
# New 29-dim cell representation
# ---------------------------------------------------------------------------

def cell_to_vector_v2(grid, r, c, pre):
    H, W = pre['H'], pre['W']
    color = grid[r][c]

    # 1. color one-hot (10)
    col_oh = [0.0]*10
    col_oh[color] = 1.0

    # 2. background flag (1)
    bg_flag = [1.0 if color == pre['bg_color'] else 0.0]

    lbl = pre['label_grid'][r][c]
    os = pre['obj_stats'][lbl]

    # 3. object size features (3)
    obj_feats = [
        os['size_frac'],
        os['size_rank'],
        pre['n_objs'] / max(pre['total_cells'], 1),
    ]

    # 4. position within object (3)
    d = os['dist_to_bnd'].get((r,c), 0.0)
    on_bnd = 1.0 if (r,c) in os['boundary'] else 0.0
    in_int  = 1.0 if (r,c) in os['interior'] else 0.0
    pos_in_obj = [d, on_bnd, in_int]

    # 5. grid position (6)
    ri = r / max(H-1, 1) if H > 1 else 0.5
    ci = c / max(W-1, 1) if W > 1 else 0.5
    grid_pos = [
        ri, ci,
        np.sin(2*np.pi*r/H), np.cos(2*np.pi*r/H),
        np.sin(2*np.pi*c/W), np.cos(2*np.pi*c/W),
    ]

    # 6. object position in grid (4)
    cent_r, cent_c = os['centroid']
    obj_pos = [
        cent_r / max(H-1, 1),
        cent_c / max(W-1, 1),
        os['bbox_h'],
        os['bbox_w'],
    ]

    # 7. object relations (2)
    obj_rel = [os['nearest_other_dist'], os['n_adjacent']]

    vec = col_oh + bg_flag + obj_feats + pos_in_obj + grid_pos + obj_pos + obj_rel
    # total: 10+1+3+3+6+4+2 = 29
    return np.array(vec, dtype=np.float32)

# ---------------------------------------------------------------------------
# Transport vector computation
# ---------------------------------------------------------------------------

def compute_transport(input_grid, output_grid):
    H, W = len(input_grid), len(input_grid[0])
    pre_in  = precompute(input_grid)
    pre_out = precompute(output_grid)
    results = []
    for r in range(H):
        for c in range(W):
            in_v  = cell_to_vector_v2(input_grid,  r, c, pre_in)
            out_v = cell_to_vector_v2(output_grid, r, c, pre_out)
            transport = out_v - in_v
            lbl = pre_in['label_grid'][r][c]
            os  = pre_in['obj_stats'][lbl]
            results.append({
                'pos': (r,c),
                'input_color':  input_grid[r][c],
                'output_color': output_grid[r][c],
                'input_rep':  in_v,
                'output_rep': out_v,
                'transport':  transport,
                'changed':    input_grid[r][c] != output_grid[r][c],
                'transport_norm': float(np.linalg.norm(transport)),
                # object-level features for failure analysis
                'is_boundary': float((r,c) in os['boundary']),
                'is_interior': float((r,c) in os['interior']),
                'obj_size_frac': os['size_frac'],
                'obj_size_rank': os['size_rank'],
                'nearest_other_dist': os['nearest_other_dist'],
                'n_adjacent': os['n_adjacent'],
                'is_bg': float(input_grid[r][c] == pre_in['bg_color']),
            })
    return results

# ---------------------------------------------------------------------------
# Clustering (same as v1)
# ---------------------------------------------------------------------------

def cluster_transports(data):
    vecs = np.array([d['transport'] for d in data])
    results = {}
    for k in range(2, 7):
        try:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            lbl = km.fit_predict(vecs)
            if len(set(lbl)) < 2:
                results[f'k{k}'] = {'silhouette': 0.0}
            else:
                results[f'k{k}'] = {'silhouette': float(silhouette_score(vecs, lbl))}
        except Exception:
            results[f'k{k}'] = {'silhouette': 0.0}
    best_k = max(range(2,7), key=lambda k: results[f'k{k}']['silhouette'])
    results['best_k'] = best_k
    results['best_silhouette'] = results[f'k{best_k}']['silhouette']
    try:
        db = DBSCAN(eps=0.3, min_samples=3).fit_predict(vecs)
        results['dbscan_n_clusters'] = len(set(db)) - (1 if -1 in db else 0)
    except Exception:
        results['dbscan_n_clusters'] = 0
    return results

# ---------------------------------------------------------------------------
# Cross-demo consistency
# ---------------------------------------------------------------------------

def cross_demo_consistency(demo_data_list):
    color_groups = {}
    for data in demo_data_list:
        for d in data:
            ic = d['input_color']
            oc = d['output_color']
            color_groups.setdefault(ic, []).append(oc)
    per_color = {}
    for ic, ocs in color_groups.items():
        mode = Counter(ocs).most_common(1)[0][0]
        per_color[str(ic)] = sum(1 for o in ocs if o == mode) / len(ocs)
    mean = float(np.mean(list(per_color.values()))) if per_color else 0.0
    return {'per_color': per_color, 'mean': mean}

# ---------------------------------------------------------------------------
# Experiment 4: NN prediction + failure diagnostic
# ---------------------------------------------------------------------------

def exp4(train_data_list, test_data):
    train_all = [d for data in train_data_list for d in data]
    train_X = np.array([d['input_rep'] for d in train_all])
    train_t = np.array([d['transport'] for d in train_all])
    train_colors = np.array([d['output_color'] for d in train_all])

    correct = 0
    baseline_correct = 0
    wrong_feats = []   # features of wrong predictions
    right_feats = []

    for d in test_data:
        x = d['input_rep']
        dists = np.linalg.norm(train_X - x, axis=1)
        nn_idx = int(np.argmin(dists))
        pred_out = x + train_t[nn_idx]
        pred_color = int(np.argmax(pred_out[:10]))
        actual = d['output_color']
        input_c = d['input_color']

        feat = {
            'is_boundary': d['is_boundary'],
            'is_interior': d['is_interior'],
            'obj_size_frac': d['obj_size_frac'],
            'obj_size_rank': d['obj_size_rank'],
            'nearest_other_dist': d['nearest_other_dist'],
            'n_adjacent': d['n_adjacent'],
            'is_bg': d['is_bg'],
        }

        if pred_color == actual:
            correct += 1
            right_feats.append(feat)
        else:
            wrong_feats.append(feat)
        if input_c == actual:
            baseline_correct += 1

    n = len(test_data)
    pred_acc  = correct / n if n > 0 else 0.0
    base_acc  = baseline_correct / n if n > 0 else 0.0

    # failure diagnostic: mean of each feature for wrong vs right
    def mean_feats(flist):
        if not flist:
            return {}
        keys = list(flist[0].keys())
        return {k: float(np.mean([f[k] for f in flist])) for k in keys}

    diag = {
        'n_wrong': len(wrong_feats),
        'n_right': len(right_feats),
        'wrong_mean_feats': mean_feats(wrong_feats),
        'right_mean_feats': mean_feats(right_feats),
        'pct_wrong_on_boundary': float(np.mean([f['is_boundary'] for f in wrong_feats])) if wrong_feats else None,
        'pct_wrong_on_bg_cells': float(np.mean([f['is_bg'] for f in wrong_feats])) if wrong_feats else None,
        'pct_right_on_boundary': float(np.mean([f['is_boundary'] for f in right_feats])) if right_feats else None,
    }

    return pred_acc, base_acc, diag

# ---------------------------------------------------------------------------
# Visualisations (same 5 as v1)
# ---------------------------------------------------------------------------

def save_grids_fig(puzzle_id, demos, out_path):
    n = len(demos)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3*n))
    if n == 1: axes = [axes]
    for i, (inp, out) in enumerate(demos):
        inp_a = np.array(inp); out_a = np.array(out)
        diff = (inp_a != out_a).astype(float)
        for ax, grid, title in zip(axes[i], [inp_a, out_a, diff], ['Input','Output','Diff']):
            if title == 'Diff':
                ax.imshow(diff, cmap='Reds', vmin=0, vmax=1)
            else:
                ax.imshow(grid, cmap=ARC_CMAP, vmin=0, vmax=9, interpolation='nearest')
            ax.set_title(f'Demo {i} {title}', fontsize=8)
            ax.axis('off')
    plt.suptitle(puzzle_id, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100); plt.close()

def save_change_map(puzzle_id, demo_transport_list, out_path):
    n = len(demo_transport_list)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 4))
    if n == 1: axes = [axes]
    for i, data in enumerate(demo_transport_list):
        if not data: continue
        H = max(d['pos'][0] for d in data)+1
        W = max(d['pos'][1] for d in data)+1
        changed = [d for d in data if d['changed']]
        grid_img = np.full((H, W, 3), 1.0)
        if changed:
            vecs = np.array([d['transport'] for d in changed])
            km = KMeans(n_clusters=min(3, len(changed)), random_state=42, n_init=5)
            lbls = km.fit_predict(vecs) if len(changed) > 1 else [0]*len(changed)
            cmap = plt.cm.Set1.colors
            for d, lbl in zip(changed, lbls):
                r,c = d['pos']
                grid_img[r,c] = cmap[lbl % len(cmap)][:3]
        axes[i].imshow(grid_img, interpolation='nearest')
        axes[i].set_title(f'Demo {i} change map', fontsize=8)
        axes[i].axis('off')
    plt.suptitle(puzzle_id, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100); plt.close()

def save_transport_pca(puzzle_id, demo_transport_list, out_path):
    n = len(demo_transport_list)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 4))
    if n == 1: axes = [axes]
    for i, data in enumerate(demo_transport_list):
        changed = [d for d in data if d['changed']]
        if len(changed) < 3:
            axes[i].set_title(f'Demo {i}: too few changed'); axes[i].axis('off'); continue
        vecs = np.array([d['transport'] for d in changed])
        pca = PCA(n_components=2, random_state=42)
        pts = pca.fit_transform(vecs)
        k = min(3, len(changed))
        km = KMeans(n_clusters=k, random_state=42, n_init=5)
        lbls = km.fit_predict(vecs) if len(changed) > 1 else [0]*len(changed)
        axes[i].scatter(pts[:,0], pts[:,1], c=lbls, cmap='Set1', s=20, alpha=0.7)
        axes[i].set_title(f'Demo {i} PCA', fontsize=8)
    plt.suptitle(puzzle_id, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100); plt.close()

def save_cross_demo_pca(puzzle_id, demo_transport_list, out_path):
    all_vecs = []; all_demo = []
    for i, data in enumerate(demo_transport_list):
        for d in data:
            all_vecs.append(d['transport']); all_demo.append(i)
    if len(all_vecs) < 3:
        return
    vecs = np.array(all_vecs)
    pca = PCA(n_components=2, random_state=42)
    pts = pca.fit_transform(vecs)
    fig, ax = plt.subplots(figsize=(6,5))
    for i in range(len(demo_transport_list)):
        idx = [j for j,d in enumerate(all_demo) if d==i]
        if idx:
            ax.scatter(pts[idx,0], pts[idx,1], c=[DEMO_PAL[i%10]], marker=MARKERS[i%len(MARKERS)],
                       s=20, alpha=0.6, label=f'Demo {i}')
    ax.legend(fontsize=7); ax.set_title(f'{puzzle_id} cross-demo PCA', fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100); plt.close()

def save_heatmap(puzzle_id, demo_transport_list, out_path):
    n = len(demo_transport_list)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 4))
    if n == 1: axes = [axes]
    for i, data in enumerate(demo_transport_list):
        if not data: continue
        H = max(d['pos'][0] for d in data)+1
        W = max(d['pos'][1] for d in data)+1
        hm = np.zeros((H,W))
        for d in data: hm[d['pos']] = d['transport_norm']
        axes[i].imshow(hm, cmap='hot', interpolation='nearest')
        axes[i].set_title(f'Demo {i} |transport|', fontsize=8)
        axes[i].axis('off')
    plt.suptitle(puzzle_id, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100); plt.close()

# ---------------------------------------------------------------------------
# Per-puzzle runner
# ---------------------------------------------------------------------------

def run_puzzle(puzzle_id, puzzle_data, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    demos = puzzle_data['train']
    n = len(demos)

    demo_transports = []
    for pair in demos:
        try:
            t = compute_transport(pair['input'], pair['output'])
            demo_transports.append(t)
        except Exception as e:
            print(f"    ERROR computing transport: {e}")
            demo_transports.append([])

    H = len(demos[0]['input']); W = len(demos[0]['input'][0])

    # clustering per demo
    demo_results = []
    for i, data in enumerate(demo_transports):
        if not data:
            demo_results.append({}); continue
        n_changed = sum(1 for d in data if d['changed'])
        pct = 100*n_changed/len(data)
        color_changes = {}
        for d in data:
            if d['changed']:
                k = f"({d['input_color']},{d['output_color']})"
                color_changes[k] = color_changes.get(k, 0)+1
        clust = cluster_transports(data) if len(data) >= 2 else {}
        demo_results.append({
            'demo_idx': i,
            'n_cells': len(data),
            'n_changed': n_changed,
            'pct_changed': round(pct,2),
            'color_changes': color_changes,
            'clustering': clust,
        })

    # cross-demo consistency
    consistency = cross_demo_consistency([d for d in demo_transports if d]) if n >= 2 else {'mean': None}

    # zero transport fraction
    all_data = [d for dt in demo_transports for d in dt]
    zero_frac = sum(1 for d in all_data if d['transport_norm'] < 1e-6) / max(len(all_data),1)

    # EXP4
    exp4_pred, exp4_base, exp4_diag = None, None, None
    if n >= 3:
        train_demos = [demo_transports[0], demo_transports[1]]
        test_demo   = demo_transports[2]
        if all(train_demos) and test_demo:
            exp4_pred, exp4_base, exp4_diag = exp4(train_demos, test_demo)

    # analysis.json
    analysis = {
        'puzzle_id': puzzle_id,
        'n_demos': n,
        'grid_size': f'{H}x{W}',
        'demos': demo_results,
        'cross_demo_consistency': consistency,
        'zero_transport_fraction': round(zero_frac, 4),
        'exp4_pred_accuracy': round(exp4_pred,4) if exp4_pred is not None else None,
        'exp4_baseline_accuracy': round(exp4_base,4) if exp4_base is not None else None,
        'exp4_failure_diagnostic': exp4_diag,
    }
    with open(os.path.join(out_dir, 'analysis.json'), 'w') as f:
        json.dump(analysis, f, indent=2)

    # prediction_accuracy.txt
    if exp4_pred is not None:
        with open(os.path.join(out_dir, 'prediction_accuracy.txt'), 'w') as f:
            f.write(f"Puzzle: {puzzle_id}\n")
            f.write(f"Experiment 4 — Nearest-Neighbour Transport Prediction (v2 repr)\n")
            f.write(f"Train demos: 0, 1   |   Test demo: 2\n")
            f.write(f"Prediction accuracy:  {exp4_pred:.4f}\n")
            f.write(f"No-change baseline:   {exp4_base:.4f}\n")
            f.write(f"Improvement over baseline: {exp4_pred-exp4_base:+.4f}\n\n")
            f.write(f"--- Failure Diagnostic ---\n")
            f.write(f"Wrong predictions: {exp4_diag['n_wrong']} / {exp4_diag['n_wrong']+exp4_diag['n_right']}\n")
            if exp4_diag['wrong_mean_feats']:
                wf = exp4_diag['wrong_mean_feats']
                rf = exp4_diag['right_mean_feats']
                f.write(f"\nFeature means: WRONG vs RIGHT predictions\n")
                for key in wf:
                    f.write(f"  {key:30s}  wrong={wf[key]:.3f}  right={rf.get(key,float('nan')):.3f}\n")
            f.write(f"\n% wrong preds on boundary cells: {100*exp4_diag['pct_wrong_on_boundary']:.1f}%\n" if exp4_diag['pct_wrong_on_boundary'] is not None else '')
            f.write(f"% wrong preds on bg cells:       {100*exp4_diag['pct_wrong_on_bg_cells']:.1f}%\n" if exp4_diag['pct_wrong_on_bg_cells'] is not None else '')

    # figures
    try:
        save_grids_fig(puzzle_id,
                       [(d['input'], d['output']) for d in demos],
                       os.path.join(out_dir, 'grids.png'))
    except Exception as e:
        print(f"    grids.png failed: {e}")
    try:
        save_change_map(puzzle_id, demo_transports, os.path.join(out_dir, 'change_map.png'))
    except Exception as e:
        print(f"    change_map.png failed: {e}")
    try:
        save_transport_pca(puzzle_id, demo_transports, os.path.join(out_dir, 'transport_pca.png'))
    except Exception as e:
        print(f"    transport_pca.png failed: {e}")
    if n >= 2:
        try:
            save_cross_demo_pca(puzzle_id, demo_transports, os.path.join(out_dir, 'cross_demo_pca.png'))
        except Exception as e:
            print(f"    cross_demo_pca.png failed: {e}")
    try:
        save_heatmap(puzzle_id, demo_transports, os.path.join(out_dir, 'transport_heatmap.png'))
    except Exception as e:
        print(f"    heatmap.png failed: {e}")

    # summary row
    best_sil = None
    best_k   = None
    if demo_results and demo_results[0].get('clustering'):
        best_sil = demo_results[0]['clustering'].get('best_silhouette')
        best_k   = demo_results[0]['clustering'].get('best_k')
    mean_pct = float(np.mean([r['pct_changed'] for r in demo_results if r])) if demo_results else 0.0

    return {
        'puzzle_id': puzzle_id,
        'n_demos': n,
        'grid_size': f'{H}x{W}',
        'pct_cells_changed': round(mean_pct,2),
        'best_k': best_k,
        'best_silhouette': round(best_sil,4) if best_sil is not None else None,
        'cross_demo_consistency': round(consistency['mean'],4) if consistency.get('mean') is not None else None,
        'zero_transport_fraction': round(zero_frac,4),
        'exp4_pred_accuracy': round(exp4_pred,4) if exp4_pred is not None else None,
        'exp4_baseline_accuracy': round(exp4_base,4) if exp4_base is not None else None,
        'exp4_delta': round(exp4_pred-exp4_base,4) if exp4_pred is not None else None,
    }

# ---------------------------------------------------------------------------
# Comparison against v1 results
# ---------------------------------------------------------------------------

def load_old(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        rows = json.load(f)
    return {r['puzzle_id']: r for r in rows}

def write_comparison(new_rows, old_map, out_path, label):
    lines = [f"=== Comparison: v2 (29-dim) vs v1 (58-dim) — {label} ===\n"]
    hdr = f"{'puzzle_id':12s}  {'%chg':>6}  {'sil_v1':>7} {'sil_v2':>7}  {'consist_v1':>10} {'consist_v2':>10}  {'acc_v1':>7} {'acc_v2':>7} {'delta_v1':>8} {'delta_v2':>8}"
    lines.append(hdr)
    lines.append('-'*len(hdr))
    for r in new_rows:
        pid = r['puzzle_id']
        o = old_map.get(pid, {})
        def fmt(v): return f"{v:7.4f}" if v is not None else "    N/A"
        def fmtd(v): return f"{v:+8.4f}" if v is not None else "     N/A"
        old_delta = None
        if o.get('exp4_pred_accuracy') is not None and o.get('exp4_baseline_accuracy') is not None:
            old_delta = o['exp4_pred_accuracy'] - o['exp4_baseline_accuracy']
        lines.append(
            f"{pid:12s}  {r['pct_cells_changed']:5.1f}%"
            f"  {fmt(o.get('best_silhouette'))} {fmt(r['best_silhouette'])}"
            f"  {fmt(o.get('cross_demo_consistency'))} {fmt(r['cross_demo_consistency'])}"
            f"  {fmt(o.get('exp4_pred_accuracy'))} {fmt(r['exp4_pred_accuracy'])}"
            f"  {fmtd(old_delta)} {fmtd(r['exp4_delta'])}"
        )
    lines.append("")
    # aggregate
    v1_deltas = [v for r in new_rows for v in [(old_map.get(r['puzzle_id'],{}).get('exp4_pred_accuracy') or 0) - (old_map.get(r['puzzle_id'],{}).get('exp4_baseline_accuracy') or 0)] if old_map.get(r['puzzle_id'],{}).get('exp4_pred_accuracy') is not None]
    v2_deltas = [r['exp4_delta'] for r in new_rows if r['exp4_delta'] is not None]
    if v1_deltas: lines.append(f"Mean EXP4 delta v1: {np.mean(v1_deltas):+.4f}")
    if v2_deltas: lines.append(f"Mean EXP4 delta v2: {np.mean(v2_deltas):+.4f}")
    v1_sils = [o.get('best_silhouette') for o in old_map.values() if o.get('best_silhouette') is not None]
    v2_sils = [r['best_silhouette'] for r in new_rows if r['best_silhouette'] is not None]
    if v1_sils: lines.append(f"Mean silhouette v1:  {np.mean(v1_sils):.4f}")
    if v2_sils: lines.append(f"Mean silhouette v2:  {np.mean(v2_sils):.4f}")
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines)+'\n')
    print('\n'.join(lines))

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_dataset(challenge_path, puzzle_ids, out_dir, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    os.makedirs(out_dir, exist_ok=True)

    with open(challenge_path) as f:
        all_data = json.load(f)

    summary = []
    for idx, pid in enumerate(puzzle_ids):
        if pid not in all_data:
            print(f"  [{idx+1}/{len(puzzle_ids)}] {pid}: NOT FOUND — skipping")
            continue
        puzzle = all_data[pid]
        demos = puzzle['train']
        # validate same-size
        valid = True
        for pair in demos:
            if (len(pair['input']) != len(pair['output']) or
                    len(pair['input'][0]) != len(pair['output'][0])):
                valid = False; break
        if not valid:
            print(f"  [{idx+1}/{len(puzzle_ids)}] {pid}: size-changing — skipping")
            continue

        print(f"  [{idx+1}/{len(puzzle_ids)}] {pid} ({len(demos)} demos, "
              f"{len(demos[0]['input'])}x{len(demos[0]['input'][0])})...")
        puz_dir = os.path.join(out_dir, f'puzzle_{pid}')
        row = run_puzzle(pid, puzzle, puz_dir)
        summary.append(row)
        print(f"    sil={row['best_silhouette']}  consist={row['cross_demo_consistency']}"
              f"  exp4={row['exp4_pred_accuracy']} (base={row['exp4_baseline_accuracy']},"
              f" delta={row['exp4_delta']})")

    with open(os.path.join(out_dir, 'summary_table.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    return summary

def main():
    os.makedirs(OUT_BASE, exist_ok=True)

    # ARC-1
    arc1_out = os.path.join(OUT_BASE, 'arc1')
    arc1_rows = run_dataset(ARC1_PATH, ARC1_IDS, arc1_out, "ARC-1 (10 puzzles)")
    old_arc1  = load_old(OLD_ARC1)
    write_comparison(arc1_rows, old_arc1, os.path.join(OUT_BASE, 'comparison_arc1.txt'), "ARC-1")

    # ARC-2
    arc2_out = os.path.join(OUT_BASE, 'arc2')
    arc2_rows = run_dataset(ARC2_PATH, ARC2_IDS, arc2_out, "ARC-2 (10 puzzles)")
    old_arc2  = load_old(OLD_ARC2)
    write_comparison(arc2_rows, old_arc2, os.path.join(OUT_BASE, 'comparison_arc2.txt'), "ARC-2")

    # final report
    all_rows = arc1_rows + arc2_rows
    all_v2_deltas = [r['exp4_delta'] for r in all_rows if r['exp4_delta'] is not None]
    all_v2_sils   = [r['best_silhouette'] for r in all_rows if r['best_silhouette'] is not None]

    report = [
        "=== EXP 3 v2: Flow Matching — 29-dim Object-Aware Representation ===",
        "",
        "ARC-1 SUMMARY TABLE",
        f"{'puzzle_id':12s}  {'n_demos':>7}  {'grid':>7}  {'%chg':>7}  {'sil':>7}  {'consist':>8}  {'exp4':>6}  {'base':>6}  {'delta':>7}",
        "-"*80,
    ]
    for r in arc1_rows:
        report.append(
            f"{r['puzzle_id']:12s}  {r['n_demos']:7d}  {r['grid_size']:>7}  {r['pct_cells_changed']:6.1f}%"
            f"  {(r['best_silhouette'] or 0):7.4f}  {(r['cross_demo_consistency'] or 0):8.4f}"
            f"  {(r['exp4_pred_accuracy'] or 0):6.4f}  {(r['exp4_baseline_accuracy'] or 0):6.4f}"
            f"  {(r['exp4_delta'] or 0):+7.4f}"
        )
    report += ["", "ARC-2 SUMMARY TABLE",
               f"{'puzzle_id':12s}  {'n_demos':>7}  {'grid':>7}  {'%chg':>7}  {'sil':>7}  {'consist':>8}  {'exp4':>6}  {'base':>6}  {'delta':>7}",
               "-"*80]
    for r in arc2_rows:
        report.append(
            f"{r['puzzle_id']:12s}  {r['n_demos']:7d}  {r['grid_size']:>7}  {r['pct_cells_changed']:6.1f}%"
            f"  {(r['best_silhouette'] or 0):7.4f}  {(r['cross_demo_consistency'] or 0):8.4f}"
            f"  {(r['exp4_pred_accuracy'] or 0):6.4f}  {(r['exp4_baseline_accuracy'] or 0):6.4f}"
            f"  {(r['exp4_delta'] or 0):+7.4f}"
        )
    report += [
        "",
        "AGGREGATE (both datasets, 20 puzzles)",
        f"  Mean silhouette v2:      {np.mean(all_v2_sils):.4f}" if all_v2_sils else "",
        f"  Mean EXP4 delta v2:      {np.mean(all_v2_deltas):+.4f}" if all_v2_deltas else "",
        "",
        "See comparison_arc1.txt and comparison_arc2.txt for direct v1 vs v2 comparison.",
        "See puzzle_*/prediction_accuracy.txt for per-puzzle failure diagnostics.",
    ]

    report_path = os.path.join(OUT_BASE, 'final_report.txt')
    with open(report_path, 'w') as f:
        f.write('\n'.join(report)+'\n')
    print('\n' + '\n'.join(report))

if __name__ == '__main__':
    main()
