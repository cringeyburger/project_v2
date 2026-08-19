"""
EXP 4: Flow Matching with learned MLP velocity field.
Uses the same 29-dim representation as EXP 3 v2.
Trains one MLP v(z, t) per puzzle on train demos (conditional flow matching loss).
Integrates at test time with Euler steps.

Reports:
  - Cell-level accuracy (per-cell correct)
  - Exact grid accuracy (entire grid correct: 0 or 1)

Compares three methods:
  1. MLP flow (this experiment)
  2. NN transport (same as EXP 3 v2)
  3. No-change baseline

Also visualises trajectories in PCA space: linear interpolation vs MLP integration.
"""

import json
import os
import warnings
from collections import Counter, deque

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARC1_PATH = os.path.join(BASE_DIR, "kaggle/combined/arc-agi_training_challenges.json")
ARC2_PATH = os.path.join(BASE_DIR, "kaggle/combined/arc-agi_training2_challenges.json")
OUT_BASE  = os.path.join(BASE_DIR, "analysis/results/exp4_flow_mlp")

ARC1_IDS = [
    "0d3d703e", "aedd82e4", "3618c87e", "4258a5f9", "aabf363d",
    "1f0c79e5",  "28e73c20", "e48d4e1a", "d2abd087", "fcc82909",
]
ARC2_IDS = [
    "2685904e", "f3e62deb", "6df30ad6", "e5790162", "09629e4f",
    "4acc7107",  "84db8fc4", "2bcee788", "522fdd07", "f9d67f8b",
]

DEVICE = torch.device('cpu')

# ---------------------------------------------------------------------------
# 8-connected component labeling (same as v2)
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
                        nr,nc = cr+dr, cc+dc
                        if 0<=nr<H and 0<=nc<W and labels[nr][nc]==-1 and grid[nr][nc]==color:
                            labels[nr][nc] = label
                            q.append((nr,nc))
                components[label] = cells
                label += 1
    return labels, components

# ---------------------------------------------------------------------------
# Precompute (same as v2)
# ---------------------------------------------------------------------------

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
    size_to_rank = {sz: (0.0 if len(sizes)==1 else i/(len(sizes)-1)) for i, sz in enumerate(sizes)}
    centroids = {lbl: s['centroid'] for lbl, s in obj_stats.items()}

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
                nr,nc = r+dr, c+dc
                if 0<=nr<H and 0<=nc<W:
                    nl = label_grid[nr][nc]
                    if nl != lbl: adj.add(nl)
        obj_stats[lbl]['n_adjacent'] = len(adj)/max(n_objs,1)
        obj_stats[lbl]['size_rank'] = size_to_rank[obj_stats[lbl]['size']]

    return {'H':H,'W':W,'bg_color':bg_color,'n_objs':n_objs,
            'total_cells':total_cells,'label_grid':label_grid,'obj_stats':obj_stats}

# ---------------------------------------------------------------------------
# 29-dim cell representation (same as v2)
# ---------------------------------------------------------------------------

def cell_to_vector_v2(grid, r, c, pre):
    H, W = pre['H'], pre['W']
    color = grid[r][c]
    col_oh = [0.0]*10; col_oh[color] = 1.0
    bg_flag = [1.0 if color == pre['bg_color'] else 0.0]
    lbl = pre['label_grid'][r][c]
    os_ = pre['obj_stats'][lbl]
    obj_feats = [os_['size_frac'], os_['size_rank'], pre['n_objs']/max(pre['total_cells'],1)]
    d = os_['dist_to_bnd'].get((r,c), 0.0)
    pos_in_obj = [d, 1.0 if (r,c) in os_['boundary'] else 0.0, 1.0 if (r,c) in os_['interior'] else 0.0]
    ri = r/max(H-1,1) if H>1 else 0.5; ci = c/max(W-1,1) if W>1 else 0.5
    grid_pos = [ri, ci, np.sin(2*np.pi*r/H), np.cos(2*np.pi*r/H),
                np.sin(2*np.pi*c/W), np.cos(2*np.pi*c/W)]
    cent_r, cent_c = os_['centroid']
    obj_pos = [cent_r/max(H-1,1), cent_c/max(W-1,1), os_['bbox_h'], os_['bbox_w']]
    obj_rel = [os_['nearest_other_dist'], os_['n_adjacent']]
    return np.array(col_oh+bg_flag+obj_feats+pos_in_obj+grid_pos+obj_pos+obj_rel, dtype=np.float32)

def compute_transport(input_grid, output_grid):
    H, W = len(input_grid), len(input_grid[0])
    pre_in  = precompute(input_grid)
    pre_out = precompute(output_grid)
    results = []
    for r in range(H):
        for c in range(W):
            in_v  = cell_to_vector_v2(input_grid,  r, c, pre_in)
            out_v = cell_to_vector_v2(output_grid, r, c, pre_out)
            results.append({
                'pos': (r,c),
                'input_color':  input_grid[r][c],
                'output_color': output_grid[r][c],
                'input_rep':  in_v,
                'output_rep': out_v,
                'transport':  out_v - in_v,
                'changed':    input_grid[r][c] != output_grid[r][c],
            })
    return results

# ---------------------------------------------------------------------------
# MLP velocity field
# ---------------------------------------------------------------------------

class VelocityMLP(nn.Module):
    """v(z, t) -> dz/dt.  Input: 29-dim z + 1-dim t = 30 dims."""
    def __init__(self, z_dim=29, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, z, t):
        # z: (B, 29), t: (B, 1) or scalar
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(z.shape[0], 1)
        elif t.dim() == 1:
            t = t.unsqueeze(1)
        inp = torch.cat([z, t], dim=1)
        return self.net(inp)


def train_flow_mlp(train_data_list, epochs=600, lr=1e-3, hidden=128):
    """
    Conditional flow matching: sample t ~ U(0,1), form z(t) = (1-t)*z_in + t*z_out,
    minimise ||v(z(t), t) - (z_out - z_in)||^2.
    """
    # pool all (z_in, z_out) pairs from all train demos
    z_in_list, z_out_list = [], []
    for data in train_data_list:
        for d in data:
            z_in_list.append(d['input_rep'])
            z_out_list.append(d['output_rep'])

    z_in  = torch.tensor(np.array(z_in_list),  dtype=torch.float32)
    z_out = torch.tensor(np.array(z_out_list), dtype=torch.float32)
    velocity_target = z_out - z_in   # constant conditional velocity

    model = VelocityMLP(z_dim=29, hidden=hidden).to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        t = torch.rand(z_in.shape[0], 1)
        z_t = (1 - t) * z_in + t * z_out
        v_pred = model(z_t, t)
        loss = ((v_pred - velocity_target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    model.eval()
    return model


def integrate_flow(model, z_in_np, steps=20):
    """Euler integration from t=0 to t=1."""
    z = torch.tensor(z_in_np, dtype=torch.float32).unsqueeze(0)  # (1, 29)
    dt = 1.0 / steps
    with torch.no_grad():
        for i in range(steps):
            t = torch.tensor([[i * dt]], dtype=torch.float32)
            v = model(z, t)
            z = z + dt * v
    return z.squeeze(0).numpy()


def integrate_trajectory(model, z_in_np, steps=20, checkpoints=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """Return intermediate z values at specified checkpoints (for visualisation)."""
    z = torch.tensor(z_in_np, dtype=torch.float32).unsqueeze(0)
    dt = 1.0 / steps
    records = {}
    t_current = 0.0
    for cp in sorted(checkpoints):
        if abs(cp) < 1e-9:
            records[cp] = z.squeeze(0).numpy().copy()
    with torch.no_grad():
        for i in range(steps):
            t_val = i * dt
            t = torch.tensor([[t_val]], dtype=torch.float32)
            v = model(z, t)
            z = z + dt * v
            t_current = (i + 1) * dt
            for cp in checkpoints:
                if abs(t_current - cp) < dt * 0.6 and cp not in records:
                    records[cp] = z.squeeze(0).numpy().copy()
    if 1.0 not in records:
        records[1.0] = z.squeeze(0).numpy().copy()
    return records

# ---------------------------------------------------------------------------
# NN predictor (same logic as v2 EXP4)
# ---------------------------------------------------------------------------

def predict_nn(train_data_list, test_data):
    train_all = [d for data in train_data_list for d in data]
    train_X = np.array([d['input_rep'] for d in train_all])
    train_t = np.array([d['transport']  for d in train_all])

    preds = []
    for d in test_data:
        x = d['input_rep']
        dists = np.linalg.norm(train_X - x, axis=1)
        nn_idx = int(np.argmin(dists))
        pred_z = x + train_t[nn_idx]
        preds.append(int(np.argmax(pred_z[:10])))
    return preds

# ---------------------------------------------------------------------------
# Accuracy helpers
# ---------------------------------------------------------------------------

def cell_accuracy(preds, actuals):
    return sum(p == a for p, a in zip(preds, actuals)) / len(preds)

def exact_accuracy(preds, actuals):
    """1 if all cells match, else 0."""
    return 1.0 if all(p == a for p, a in zip(preds, actuals)) else 0.0

def baseline_preds(test_data):
    return [d['input_color'] for d in test_data]

# ---------------------------------------------------------------------------
# Trajectory PCA visualisation
# ---------------------------------------------------------------------------

def save_trajectory_pca(puzzle_id, train_data_list, test_data, model, out_path, n_sample=30):
    """
    PCA over z_in and z_out of ALL demos.
    For n_sample cells from train demo 0: plot linear interpolation trajectory (dashed)
    and MLP integration trajectory (solid) at t=0,0.25,0.5,0.75,1.0.
    Also scatter all input/output points coloured by demo.
    """
    # collect all endpoint vectors for PCA fit
    all_vecs = []
    all_labels = []   # (demo_idx, 'in'/'out')
    demo_colors = plt.cm.tab10.colors
    for i, data in enumerate(train_data_list):
        for d in data:
            all_vecs.append(d['input_rep'])
            all_labels.append((i, 'in'))
            all_vecs.append(d['output_rep'])
            all_labels.append((i, 'out'))
    for d in test_data:
        all_vecs.append(d['input_rep'])
        all_labels.append((-1, 'in'))
        all_vecs.append(d['output_rep'])
        all_labels.append((-1, 'out'))

    if len(all_vecs) < 3:
        return

    pca = PCA(n_components=2, random_state=42)
    pca.fit(np.array(all_vecs))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Left: all demo endpoints coloured by demo ---
    ax = axes[0]
    for i, data in enumerate(train_data_list):
        ins  = pca.transform(np.array([d['input_rep']  for d in data]))
        outs = pca.transform(np.array([d['output_rep'] for d in data]))
        c = demo_colors[i % 10]
        ax.scatter(ins[:,0],  ins[:,1],  color=c, marker='o', s=15, alpha=0.5, label=f'D{i} in')
        ax.scatter(outs[:,0], outs[:,1], color=c, marker='x', s=15, alpha=0.5, label=f'D{i} out')
    test_ins  = pca.transform(np.array([d['input_rep']  for d in test_data]))
    test_outs = pca.transform(np.array([d['output_rep'] for d in test_data]))
    ax.scatter(test_ins[:,0],  test_ins[:,1],  color='k', marker='o', s=15, alpha=0.4, label='test in')
    ax.scatter(test_outs[:,0], test_outs[:,1], color='k', marker='x', s=15, alpha=0.4, label='test out')
    ax.set_title('All demo input/output points (PCA)', fontsize=9)
    ax.legend(fontsize=6, ncol=2)

    # --- Right: trajectory comparison on a sample of cells ---
    ax = axes[1]
    # sample cells from first train demo (varied colors for interest)
    sample_data = train_data_list[0]
    changed = [d for d in sample_data if d['changed']]
    sample = changed[:n_sample] if len(changed) >= n_sample else changed
    if not sample:
        sample = sample_data[:n_sample]

    CHECKPOINTS = [0.0, 0.25, 0.5, 0.75, 1.0]

    for idx, d in enumerate(sample):
        z_in_np  = d['input_rep']
        z_out_np = d['output_rep']

        # linear interpolation at checkpoints
        lin_pts = np.array([(1-t)*z_in_np + t*z_out_np for t in CHECKPOINTS])
        lin_proj = pca.transform(lin_pts)

        # MLP integration trajectory
        traj = integrate_trajectory(model, z_in_np, steps=20, checkpoints=tuple(CHECKPOINTS))
        mlp_pts  = np.array([traj[t] for t in CHECKPOINTS])
        mlp_proj = pca.transform(mlp_pts)

        color = plt.cm.tab20.colors[idx % 20]

        ax.plot(lin_proj[:,0], lin_proj[:,1], '--', color=color, alpha=0.5, linewidth=0.8)
        ax.plot(mlp_proj[:,0], mlp_proj[:,1], '-',  color=color, alpha=0.9, linewidth=1.0)
        ax.scatter(lin_proj[[0,-1],0], lin_proj[[0,-1],1], color=color, s=20, zorder=5)

    # legend proxies
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0],[0], linestyle='--', color='gray', label='Linear interp'),
        Line2D([0],[0], linestyle='-',  color='gray', label='MLP flow'),
    ], fontsize=8)
    ax.set_title('Trajectories: linear (dashed) vs MLP (solid)', fontsize=9)

    plt.suptitle(f'{puzzle_id} — trajectory PCA', fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()

# ---------------------------------------------------------------------------
# Per-puzzle runner
# ---------------------------------------------------------------------------

def run_puzzle(puzzle_id, puzzle_data, out_dir, dataset_label):
    os.makedirs(out_dir, exist_ok=True)
    demos = puzzle_data['train']
    n = len(demos)

    H = len(demos[0]['input']); W = len(demos[0]['input'][0])
    grid_str = f"{H}x{W}"

    # compute transport for all demos
    demo_transports = []
    for pair in demos:
        try:
            demo_transports.append(compute_transport(pair['input'], pair['output']))
        except Exception as e:
            print(f"    ERROR: {e}")
            demo_transports.append([])

    result = {
        'puzzle_id': puzzle_id,
        'n_demos': n,
        'grid': grid_str,
        'dataset': dataset_label,
        'mlp_cell': None, 'mlp_exact': None,
        'nn_cell':  None, 'nn_exact':  None,
        'base_cell': None,'base_exact': None,
    }

    if n < 3 or not all(demo_transports[:3]):
        print(f"    skip (need >= 3 demos)  n={n}")
        return result

    train_data = demo_transports[:2]
    test_data  = demo_transports[2]
    actuals = [d['output_color'] for d in test_data]

    # --- baseline ---
    base = baseline_preds(test_data)
    result['base_cell']  = cell_accuracy(base, actuals)
    result['base_exact'] = exact_accuracy(base, actuals)

    # --- NN ---
    nn_preds = predict_nn(train_data, test_data)
    result['nn_cell']  = cell_accuracy(nn_preds, actuals)
    result['nn_exact'] = exact_accuracy(nn_preds, actuals)

    # --- MLP flow ---
    model = train_flow_mlp(train_data, epochs=600, lr=1e-3, hidden=128)

    mlp_preds = []
    for d in test_data:
        z_pred = integrate_flow(model, d['input_rep'], steps=20)
        mlp_preds.append(int(np.argmax(z_pred[:10])))

    result['mlp_cell']  = cell_accuracy(mlp_preds, actuals)
    result['mlp_exact'] = exact_accuracy(mlp_preds, actuals)

    # --- trajectory visualisation ---
    save_trajectory_pca(
        puzzle_id, train_data, test_data, model,
        os.path.join(out_dir, 'trajectory_pca.png')
    )

    # --- text report ---
    lines = [
        f"Puzzle: {puzzle_id}  ({dataset_label})  demos={n}  grid={grid_str}",
        "",
        f"{'Method':<20} {'Cell acc':>10} {'Exact acc':>10}",
        "-" * 42,
        f"{'MLP flow':<20} {result['mlp_cell']:>10.4f} {result['mlp_exact']:>10.4f}",
        f"{'NN transport':<20} {result['nn_cell']:>10.4f} {result['nn_exact']:>10.4f}",
        f"{'Baseline (no-chg)':<20} {result['base_cell']:>10.4f} {result['base_exact']:>10.4f}",
        "",
        f"MLP  delta vs baseline:  cell {result['mlp_cell']-result['base_cell']:+.4f}  "
        f"exact {result['mlp_exact']-result['base_exact']:+.4f}",
        f"NN   delta vs baseline:  cell {result['nn_cell']-result['base_cell']:+.4f}  "
        f"exact {result['nn_exact']-result['base_exact']:+.4f}",
        f"MLP  delta vs NN:        cell {result['mlp_cell']-result['nn_cell']:+.4f}  "
        f"exact {result['mlp_exact']-result['nn_exact']:+.4f}",
    ]
    with open(os.path.join(out_dir, 'results.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    return result

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(results, label):
    valid = [r for r in results if r['mlp_cell'] is not None]
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    hdr = f"{'puzzle':<12} {'grid':>6} {'base_c':>8} {'nn_c':>8} {'mlp_c':>8} {'base_e':>8} {'nn_e':>8} {'mlp_e':>8}"
    print(hdr)
    print('-'*70)
    for r in results:
        if r['mlp_cell'] is None:
            print(f"  {r['puzzle_id']:<12}  -- skipped (< 3 demos)")
            continue
        print(
            f"  {r['puzzle_id']:<12} {r['grid']:>6} "
            f"{r['base_cell']:>8.4f} {r['nn_cell']:>8.4f} {r['mlp_cell']:>8.4f} "
            f"{r['base_exact']:>8.1f} {r['nn_exact']:>8.1f} {r['mlp_exact']:>8.1f}"
        )
    if valid:
        print('-'*70)
        print(
            f"  {'MEAN':<12} {'':>6} "
            f"{np.mean([r['base_cell'] for r in valid]):>8.4f} "
            f"{np.mean([r['nn_cell']   for r in valid]):>8.4f} "
            f"{np.mean([r['mlp_cell']  for r in valid]):>8.4f} "
            f"{np.mean([r['base_exact'] for r in valid]):>8.4f} "
            f"{np.mean([r['nn_exact']   for r in valid]):>8.4f} "
            f"{np.mean([r['mlp_exact']  for r in valid]):>8.4f} "
        )
        mlp_cell_delta  = np.mean([r['mlp_cell']  - r['base_cell']  for r in valid])
        nn_cell_delta   = np.mean([r['nn_cell']   - r['base_cell']  for r in valid])
        mlp_exact_delta = np.mean([r['mlp_exact'] - r['base_exact'] for r in valid])
        nn_exact_delta  = np.mean([r['nn_exact']  - r['base_exact'] for r in valid])
        print(f"\n  MLP mean cell delta vs baseline:  {mlp_cell_delta:+.4f}")
        print(f"  NN  mean cell delta vs baseline:  {nn_cell_delta:+.4f}")
        print(f"  MLP mean exact delta vs baseline: {mlp_exact_delta:+.4f}")
        print(f"  NN  mean exact delta vs baseline: {nn_exact_delta:+.4f}")
    return valid

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_BASE, exist_ok=True)

    with open(ARC1_PATH) as f: arc1 = json.load(f)
    with open(ARC2_PATH) as f: arc2 = json.load(f)

    all_results = []

    # --- ARC-1 ---
    print(f"\n{'='*60}")
    print(f"  ARC-1  ({len(ARC1_IDS)} puzzles)")
    print(f"{'='*60}")
    arc1_results = []
    for i, pid in enumerate(ARC1_IDS):
        if pid not in arc1:
            print(f"  [{i+1}/{len(ARC1_IDS)}] {pid} NOT FOUND — skipping")
            continue
        n = len(arc1[pid]['train'])
        H = len(arc1[pid]['train'][0]['input'])
        W = len(arc1[pid]['train'][0]['input'][0])
        print(f"  [{i+1}/{len(ARC1_IDS)}] {pid} ({n} demos, {H}x{W})...", flush=True)
        out_dir = os.path.join(OUT_BASE, 'arc1', f'puzzle_{pid}')
        r = run_puzzle(pid, arc1[pid], out_dir, 'ARC-1')
        arc1_results.append(r)
        if r['mlp_cell'] is not None:
            print(f"    mlp_cell={r['mlp_cell']:.4f}  nn_cell={r['nn_cell']:.4f}  base={r['base_cell']:.4f}  "
                  f"mlp_exact={r['mlp_exact']:.1f}  nn_exact={r['nn_exact']:.1f}")

    # --- ARC-2 ---
    print(f"\n{'='*60}")
    print(f"  ARC-2  ({len(ARC2_IDS)} puzzles)")
    print(f"{'='*60}")
    arc2_results = []
    for i, pid in enumerate(ARC2_IDS):
        if pid not in arc2:
            print(f"  [{i+1}/{len(ARC2_IDS)}] {pid} NOT FOUND — skipping")
            continue
        n = len(arc2[pid]['train'])
        H = len(arc2[pid]['train'][0]['input'])
        W = len(arc2[pid]['train'][0]['input'][0])
        print(f"  [{i+1}/{len(ARC2_IDS)}] {pid} ({n} demos, {H}x{W})...", flush=True)
        out_dir = os.path.join(OUT_BASE, 'arc2', f'puzzle_{pid}')
        r = run_puzzle(pid, arc2[pid], out_dir, 'ARC-2')
        arc2_results.append(r)
        if r['mlp_cell'] is not None:
            print(f"    mlp_cell={r['mlp_cell']:.4f}  nn_cell={r['nn_cell']:.4f}  base={r['base_cell']:.4f}  "
                  f"mlp_exact={r['mlp_exact']:.1f}  nn_exact={r['nn_exact']:.1f}")

    # summaries
    valid1 = print_summary(arc1_results, 'ARC-1 SUMMARY  (cell=per-cell acc, exact=full grid correct)')
    valid2 = print_summary(arc2_results, 'ARC-2 SUMMARY  (cell=per-cell acc, exact=full grid correct)')

    # write summary file
    summary_lines = ['EXP 4: MLP Flow Matching vs NN vs Baseline', '='*70, '']
    for label, results in [('ARC-1', arc1_results), ('ARC-2', arc2_results)]:
        summary_lines.append(f'{label}')
        summary_lines.append(f"{'puzzle':<12} {'grid':>6} {'base_c':>8} {'nn_c':>8} {'mlp_c':>8} {'base_e':>8} {'nn_e':>8} {'mlp_e':>8}")
        summary_lines.append('-'*70)
        for r in results:
            if r['mlp_cell'] is None:
                summary_lines.append(f"  {r['puzzle_id']:<12}  skipped")
            else:
                summary_lines.append(
                    f"  {r['puzzle_id']:<12} {r['grid']:>6} "
                    f"{r['base_cell']:>8.4f} {r['nn_cell']:>8.4f} {r['mlp_cell']:>8.4f} "
                    f"{r['base_exact']:>8.1f} {r['nn_exact']:>8.1f} {r['mlp_exact']:>8.1f}"
                )
        summary_lines.append('')

    with open(os.path.join(OUT_BASE, 'summary.txt'), 'w') as f:
        f.write('\n'.join(summary_lines))

    print(f"\nResults: {OUT_BASE}/")

if __name__ == '__main__':
    main()
