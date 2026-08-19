"""
Re-generates enrichment PCA plots for EXP 5 with improved layout:
  - 2 rows x 4 cols: top=input, bottom=output, cols=k=0,1,2,3
  - Black background per subplot
  - Visible spine borders (white)
  - Fit PCA on input+output jointly so both rows share the same axes
  - Runs for all ARC-1 and ARC-2 puzzles
Saves as enrichment_pca_v2.png in each puzzle's existing results folder.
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

# ARC canonical colors — color 0 (black) replaced with bright white for black bg
ARC_COLORS_DARK = [
    '#FFFFFF',  # 0: black → white on dark bg
    '#0074D9',  # 1: blue
    '#FF4136',  # 2: red
    '#2ECC40',  # 3: green
    '#FFDC00',  # 4: yellow
    '#AAAAAA',  # 5: gray
    '#F012BE',  # 6: magenta
    '#FF851B',  # 7: orange
    '#7FDBFF',  # 8: light blue
    '#FF6B8A',  # 9: dark red → lighter pink for visibility
]

DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

# ---------------------------------------------------------------------------
# Representation code (same as exp5)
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

def get_grid_vectors(grid):
    H, W = len(grid), len(grid[0])
    pre = precompute(grid)
    vecs, colors = [], []
    for r in range(H):
        for c in range(W):
            vecs.append(cell_to_vector_v2(grid, r, c, pre))
            colors.append(grid[r][c])
    return np.array(vecs, dtype=np.float32), colors

def self_attention_enrich(Z, n_layers):
    if n_layers == 0:
        return Z.copy()
    E = Z.astype(np.float64)
    N, D = E.shape
    scale = D ** 0.5
    for _ in range(n_layers):
        scores = (E @ E.T) / scale
        scores -= scores.max(axis=1, keepdims=True)
        A = np.exp(scores)
        A /= A.sum(axis=1, keepdims=True)
        attended = A @ E
        E = E + attended
        mu    = E.mean(axis=1, keepdims=True)
        sigma = E.std(axis=1,  keepdims=True) + 1e-8
        E = (E - mu) / sigma
    return E.astype(np.float32)

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def style_ax(ax, title):
    """Apply dark background, white spines, title."""
    ax.set_facecolor('#111111')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor('#555555')
        spine.set_linewidth(0.8)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    ax.set_title(title, fontsize=8, color='white', pad=4)


def make_enrichment_plot(puzzle_id, input_grid, output_grid, out_path):
    Z_in,  colors_in  = get_grid_vectors(input_grid)
    Z_out, colors_out = get_grid_vectors(output_grid)

    # changed mask (for colouring transport row)
    changed = [ci != co for ci, co in zip(colors_in, colors_out)]

    fig, axes = plt.subplots(3, 4, figsize=(20, 13))
    fig.patch.set_facecolor('#0a0a0a')
    fig.suptitle(
        f'{puzzle_id}  —  input (row 1) / output (row 2) / transport (row 3)  ×  attention depth',
        fontsize=11, color='white', y=0.99)

    col_labels = ['k=0  (no attn)', 'k=1  (×1)', 'k=2  (×2)', 'k=3  (×3)']

    for col, k in enumerate([0, 1, 2, 3]):
        E_in  = self_attention_enrich(Z_in,  k)
        E_out = self_attention_enrich(Z_out, k)
        T     = E_out - E_in                    # transport in enriched space

        # PCA for input/output: fit jointly so rows 1 & 2 share axes
        both_io = np.vstack([E_in, E_out])
        # PCA for transport: fit on transport vectors alone
        if both_io.shape[0] < 3:
            for row in range(3):
                axes[row][col].set_facecolor('#111111')
            continue

        pca_io = PCA(n_components=2, random_state=42)
        pca_io.fit(both_io)
        pts_in  = pca_io.transform(E_in)
        pts_out = pca_io.transform(E_out)

        pca_t  = PCA(n_components=2, random_state=42)
        pts_t  = pca_t.fit_transform(T)

        c_in  = [ARC_COLORS_DARK[c] for c in colors_in]
        c_out = [ARC_COLORS_DARK[c] for c in colors_out]
        # transport row: changed cells bright (input color), unchanged cells dim gray
        c_t   = [ARC_COLORS_DARK[ci] if ch else '#2a2a2a'
                 for ci, ch in zip(colors_in, changed)]
        # marker: changed = circle, unchanged = small dot
        sizes_t = [40 if ch else 10 for ch in changed]

        # --- row 0: input ---
        ax = axes[0][col]
        ax.scatter(pts_in[:,0], pts_in[:,1],
                   c=c_in, s=28, alpha=0.9,
                   edgecolors='#333333', linewidths=0.3)
        style_ax(ax, f'{col_labels[col]}\nINPUT')

        # --- row 1: output ---
        ax = axes[1][col]
        ax.scatter(pts_out[:,0], pts_out[:,1],
                   c=c_out, s=28, alpha=0.9,
                   edgecolors='#333333', linewidths=0.3)
        style_ax(ax, f'{col_labels[col]}\nOUTPUT')

        # --- row 2: transport (z_out - z_in) ---
        ax = axes[2][col]
        # plot unchanged cells first (background), changed on top
        unch_idx = [i for i,ch in enumerate(changed) if not ch]
        ch_idx   = [i for i,ch in enumerate(changed) if ch]
        if unch_idx:
            ax.scatter(pts_t[unch_idx, 0], pts_t[unch_idx, 1],
                       c='#2a2a2a', s=8, alpha=0.6, edgecolors='none')
        if ch_idx:
            ax.scatter(pts_t[ch_idx, 0], pts_t[ch_idx, 1],
                       c=[ARC_COLORS_DARK[colors_in[i]] for i in ch_idx],
                       s=45, alpha=0.95,
                       edgecolors='#888888', linewidths=0.4)
        n_ch = sum(changed)
        style_ax(ax, f'{col_labels[col]}\nTRANSPORT  ({n_ch} changed)')

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=120, facecolor='#0a0a0a')
    plt.close()
    print(f"  saved: {os.path.basename(out_path)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    with open(ARC1_PATH) as f: arc1 = json.load(f)
    with open(ARC2_PATH) as f: arc2 = json.load(f)

    for label, ids, data in [('arc1', ARC1_IDS, arc1), ('arc2', ARC2_IDS, arc2)]:
        print(f"\n=== {label.upper()} ===")
        for pid in ids:
            if pid not in data:
                print(f"  {pid}: NOT FOUND"); continue
            demos = data[pid]['train']
            # use demo 0 input and output
            inp = demos[0]['input']
            out = demos[0]['output']
            out_dir  = os.path.join(OUT_BASE, label, f'puzzle_{pid}')
            out_path = os.path.join(out_dir, 'enrichment_pca_v2.png')
            if not os.path.isdir(out_dir):
                print(f"  {pid}: results dir not found, skipping"); continue
            print(f"  {pid} ({len(inp)}x{len(inp[0])})...", end=' ', flush=True)
            try:
                make_enrichment_plot(pid, inp, out, out_path)
            except Exception as e:
                print(f"ERROR: {e}")

if __name__ == '__main__':
    main()
