"""
Experiment 3: Flow Matching / Velocity Fields
Treat ARC transformations as transport maps. Analyse clustering, cross-demo
consistency, and nearest-neighbour predictability of transport vectors.

No model training — pure visualisation + analysis.
"""

import json
import os
import sys
import warnings
from collections import defaultdict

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
CHALLENGES_PATH = os.path.join(BASE_DIR, "kaggle/combined/arc-agi_training2_challenges.json")
OUT_DIR = os.path.join(BASE_DIR, "analysis/results/exp3_flow_matching_arc2")

# ---------------------------------------------------------------------------
# ARC colour palette
# ---------------------------------------------------------------------------
ARC_COLORS = [
    '#000000', '#0074D9', '#FF4136', '#2ECC40', '#FFDC00',
    '#AAAAAA', '#F012BE', '#FF851B', '#7FDBFF', '#870C25'
]
ARC_CMAP = mcolors.ListedColormap(ARC_COLORS)

# Marker cycle for cross-demo PCA
MARKERS = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
DEMO_PALETTE = plt.cm.tab10.colors  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Puzzle selection
# ---------------------------------------------------------------------------
PUZZLE_IDS = [
    "2685904e",   # 6 demos, 10x10,  8% changed  (sparse)
    "f3e62deb",   # 6 demos, 10x10, 16% changed
    "6df30ad6",   # 5 demos, 10x10, 17% changed
    "e5790162",   # 5 demos,  6x6,  18% changed
    "09629e4f",   # 4 demos, 11x11, 47% changed
    "4acc7107",   # 4 demos, 10x10, 37% changed
    "84db8fc4",   # 4 demos, 10x10, 41% changed
    "2bcee788",   # 4 demos, 10x10, 96% changed  (nearly all cells)
    "522fdd07",   # 4 demos, 16x16, 34% changed  (larger grid)
    "f9d67f8b",   # 4 demos, 30x30,  5% changed  (very large, sparse)
]

MIN_PUZZLES = 6

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_challenges():
    with open(CHALLENGES_PATH) as f:
        return json.load(f)


def grids_same_shape(puzzle):
    """Return True if ALL demo pairs have identical input/output shape and >=3x3."""
    for demo in puzzle['train']:
        ig = demo['input']
        og = demo['output']
        if len(ig) != len(og) or len(ig[0]) != len(og[0]):
            return False
        if len(ig) < 3 or len(ig[0]) < 3:
            return False
    return True


# ---------------------------------------------------------------------------
# Step 1: Cell representation (58-dim)
# ---------------------------------------------------------------------------

def cell_to_vector(grid, i, j):
    H, W = len(grid), len(grid[0])

    # 10-dim one-hot color
    color_vec = [0] * 10
    color_vec[grid[i][j]] = 1

    # 2-dim normalised position
    norm_pos = [i / max(H - 1, 1), j / max(W - 1, 1)]

    # 2-dim centred position
    cent_pos = [i / max(H - 1, 1) - 0.5, j / max(W - 1, 1) - 0.5]

    # 44-dim neighbourhood (4 neighbours × 11 dims: 10 colors + 1 boundary)
    neighbors = []
    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ni, nj = i + di, j + dj
        n_vec = [0] * 11
        if 0 <= ni < H and 0 <= nj < W:
            n_vec[grid[ni][nj]] = 1
        else:
            n_vec[10] = 1
        neighbors.extend(n_vec)

    return np.array(color_vec + norm_pos + cent_pos + neighbors, dtype=np.float32)


# ---------------------------------------------------------------------------
# Step 2: Transport vectors
# ---------------------------------------------------------------------------

def compute_transport_vectors(input_grid, output_grid):
    """Returns list of dicts per cell."""
    H, W = len(input_grid), len(input_grid[0])
    results = []
    for i in range(H):
        for j in range(W):
            in_vec = cell_to_vector(input_grid, i, j)
            out_vec = cell_to_vector(output_grid, i, j)
            transport = out_vec - in_vec
            results.append({
                'pos': (i, j),
                'input_color': input_grid[i][j],
                'output_color': output_grid[i][j],
                'input_rep': in_vec,
                'output_rep': out_vec,
                'transport': transport,
                'changed': input_grid[i][j] != output_grid[i][j],
                'transport_norm': float(np.linalg.norm(transport))
            })
    return results


# ---------------------------------------------------------------------------
# Experiment 3a: Clustering per demo
# ---------------------------------------------------------------------------

def run_clustering(transport_matrix):
    """
    transport_matrix: (N, 58) array of ALL cell transport vectors.
    Returns dict with per-k silhouette and best_k, best_silhouette, dbscan_n_clusters.
    """
    N = transport_matrix.shape[0]
    result = {}

    for k in range(2, 7):
        if N < k + 1:
            result[f'k{k}'] = {'silhouette': 0.0}
            continue
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(transport_matrix)
        try:
            sil = float(silhouette_score(transport_matrix, labels))
        except Exception:
            sil = 0.0
        result[f'k{k}'] = {'silhouette': sil, 'labels': labels.tolist()}

    # Best k
    best_k = max(range(2, 7), key=lambda k: result.get(f'k{k}', {}).get('silhouette', 0.0))
    best_sil = result.get(f'k{best_k}', {}).get('silhouette', 0.0)
    result['best_k'] = best_k
    result['best_silhouette'] = best_sil

    # DBSCAN
    try:
        db = DBSCAN(eps=0.3, min_samples=3)
        db_labels = db.fit_predict(transport_matrix)
        n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    except Exception:
        n_clusters = 0
        db_labels = np.zeros(N, dtype=int)
    result['dbscan_n_clusters'] = n_clusters
    result['dbscan_labels'] = db_labels.tolist()

    return result


# ---------------------------------------------------------------------------
# Experiment 3b: Cross-demo consistency
# ---------------------------------------------------------------------------

def cross_demo_consistency(all_demo_cells):
    """
    all_demo_cells: list of lists of cell dicts (one list per demo).
    Returns dict: per_color consistency fraction and mean.
    """
    # Group by input_color across demos
    color_pairs = defaultdict(list)  # input_color -> list of output_colors
    for demo_cells in all_demo_cells:
        for cell in demo_cells:
            color_pairs[cell['input_color']].append(cell['output_color'])

    per_color = {}
    for ic, oc_list in color_pairs.items():
        if len(oc_list) == 0:
            continue
        from collections import Counter
        most_common_count = Counter(oc_list).most_common(1)[0][1]
        per_color[str(ic)] = most_common_count / len(oc_list)

    mean_consistency = float(np.mean(list(per_color.values()))) if per_color else 0.0
    return {'per_color': per_color, 'mean': mean_consistency}


# ---------------------------------------------------------------------------
# Experiment 4: Nearest-neighbour predictive test
# ---------------------------------------------------------------------------

def run_exp4(demo_cells_list):
    """
    demo_cells_list: list of cell-dict lists, one per demo.
    Requires >=3 demos. Trains on demos 0+1, tests on demo 2.
    Returns pred_accuracy, baseline_accuracy.
    """
    train_cells = demo_cells_list[0] + demo_cells_list[1]
    test_cells = demo_cells_list[2]

    train_reps = np.array([c['input_rep'] for c in train_cells])   # (N_train, 58)
    train_colors = np.array([c['output_color'] for c in train_cells])

    test_reps = np.array([c['input_rep'] for c in test_cells])     # (N_test, 58)
    test_true = np.array([c['output_color'] for c in test_cells])
    test_input_colors = np.array([c['input_color'] for c in test_cells])

    # Nearest neighbour (manual L2)
    # For each test cell find closest train cell by input_rep distance
    pred_colors = []
    for rep in test_reps:
        dists = np.linalg.norm(train_reps - rep, axis=1)
        nn_idx = int(np.argmin(dists))
        # Predicted transport applied to test input_rep
        predicted_transport = demo_cells_list[0][0]['transport'] * 0  # placeholder shape
        # Actually: use the nn train cell's transport vector
        nn_transport = train_cells[nn_idx]['transport']
        pred_out_rep = rep + nn_transport
        # Extract predicted color from first 10 dims
        pred_color = int(np.argmax(pred_out_rep[:10]))
        pred_colors.append(pred_color)

    pred_colors = np.array(pred_colors)
    pred_accuracy = float(np.mean(pred_colors == test_true))
    baseline_accuracy = float(np.mean(test_input_colors == test_true))

    return pred_accuracy, baseline_accuracy


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def draw_grid(ax, grid, title=''):
    arr = np.array(grid)
    ax.imshow(arr, cmap=ARC_CMAP, vmin=0, vmax=9, interpolation='nearest')
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def save_grids_png(puzzle_dir, demos):
    n = len(demos)
    fig, axes = plt.subplots(n, 3, figsize=(4 * 3, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    for r, demo in enumerate(demos):
        ig = np.array(demo['input'])
        og = np.array(demo['output'])
        diff = (ig != og).astype(np.uint8)

        draw_grid(axes[r, 0], ig, f'Demo {r} Input')
        draw_grid(axes[r, 1], og, f'Demo {r} Output')
        # Diff: white=same, red=changed
        diff_img = np.ones((*diff.shape, 3))
        diff_img[diff == 1] = [1.0, 0.0, 0.0]
        axes[r, 2].imshow(diff_img, interpolation='nearest')
        axes[r, 2].set_title(f'Demo {r} Diff', fontsize=8)
        axes[r, 2].set_xticks([])
        axes[r, 2].set_yticks([])

    plt.tight_layout()
    fig.savefig(os.path.join(puzzle_dir, 'grids.png'), dpi=100)
    plt.close(fig)


def save_change_map_png(puzzle_dir, demos, clustering_results_per_demo):
    """
    For each demo: grid where unchanged cells are white, changed cells are
    coloured by KMeans cluster assignment (best k).
    """
    n = len(demos)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for d_idx, (demo, cl_res) in enumerate(zip(demos, clustering_results_per_demo)):
        ig = np.array(demo['input'])
        H, W = ig.shape
        cell_order = [(i, j) for i in range(H) for j in range(W)]

        best_k = cl_res.get('best_k', 2)
        labels_key = f'k{best_k}'
        labels = cl_res.get(labels_key, {}).get('labels', None)

        # Build RGBA image
        img = np.ones((H, W, 4))  # white
        img[:, :, 3] = 1.0

        if labels is not None:
            changed_mask = [
                demo['input'][i][j] != demo['output'][i][j]
                for (i, j) in cell_order
            ]
            changed_indices = [idx for idx, ch in enumerate(changed_mask) if ch]
            tab10 = plt.cm.tab10.colors  # type: ignore[attr-defined]
            # labels here are per ALL cells (transport_matrix rows)
            for cell_idx, (i, j) in enumerate(cell_order):
                if changed_mask[cell_idx]:
                    label = labels[cell_idx]
                    color = tab10[label % len(tab10)]
                    img[i, j, :3] = color
        else:
            # Mark changed cells red
            changed = np.array(demo['input']) != np.array(demo['output'])
            img[changed, :3] = [1, 0, 0]

        axes[d_idx].imshow(img, interpolation='nearest')
        axes[d_idx].set_title(f'Demo {d_idx} Change Map', fontsize=8)
        axes[d_idx].set_xticks([])
        axes[d_idx].set_yticks([])

    plt.tight_layout()
    fig.savefig(os.path.join(puzzle_dir, 'change_map.png'), dpi=100)
    plt.close(fig)


def save_transport_pca_png(puzzle_dir, demos, all_demo_cells, clustering_results_per_demo):
    """PCA scatter of transport vectors from CHANGED cells, coloured by KMeans cluster."""
    n = len(demos)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for d_idx, (demo, cells, cl_res) in enumerate(
            zip(demos, all_demo_cells, clustering_results_per_demo)):
        changed_cells = [c for c in cells if c['changed']]
        ax = axes[d_idx]
        ax.set_title(f'Demo {d_idx} Transport PCA', fontsize=8)

        if len(changed_cells) < 2:
            ax.text(0.5, 0.5, 'No changed cells', ha='center', va='center',
                    transform=ax.transAxes, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        tvecs = np.array([c['transport'] for c in changed_cells])
        best_k = cl_res.get('best_k', 2)
        labels_key = f'k{best_k}'
        all_labels = cl_res.get(labels_key, {}).get('labels', None)

        # Recover labels for changed cells only
        # all_labels covers ALL cells in order; changed_cells subset
        if all_labels is not None:
            # Rebuild cell order
            ig = np.array(demo['input'])
            H, W = ig.shape
            changed_mask = [
                demo['input'][i][j] != demo['output'][i][j]
                for i in range(H) for j in range(W)
            ]
            ch_labels = [all_labels[idx] for idx, m in enumerate(changed_mask) if m]
        else:
            ch_labels = [0] * len(changed_cells)

        n_components = min(2, tvecs.shape[0], tvecs.shape[1])
        if n_components < 2:
            ax.text(0.5, 0.5, 'Not enough variance', ha='center', va='center',
                    transform=ax.transAxes, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        pca = PCA(n_components=2)
        coords = pca.fit_transform(tvecs)
        tab10 = plt.cm.tab10.colors  # type: ignore[attr-defined]
        scatter_colors = [tab10[l % len(tab10)] for l in ch_labels]
        ax.scatter(coords[:, 0], coords[:, 1], c=scatter_colors, s=20, alpha=0.7)
        ax.set_xlabel('PC1', fontsize=7)
        ax.set_ylabel('PC2', fontsize=7)

    plt.tight_layout()
    fig.savefig(os.path.join(puzzle_dir, 'transport_pca.png'), dpi=100)
    plt.close(fig)


def save_cross_demo_pca_png(puzzle_dir, all_demo_cells, n_demos):
    """Single PCA on all demo transport vectors together, coloured by demo index."""
    all_tvecs = []
    demo_indices = []
    for d_idx, cells in enumerate(all_demo_cells):
        for c in cells:
            all_tvecs.append(c['transport'])
            demo_indices.append(d_idx)

    all_tvecs = np.array(all_tvecs)
    demo_indices = np.array(demo_indices)

    if all_tvecs.shape[0] < 2:
        return

    n_components = min(2, all_tvecs.shape[0], all_tvecs.shape[1])
    if n_components < 2:
        return

    pca = PCA(n_components=2)
    coords = pca.fit_transform(all_tvecs)

    fig, ax = plt.subplots(figsize=(5, 4))
    for d_idx in range(n_demos):
        mask = demo_indices == d_idx
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=[DEMO_PALETTE[d_idx % len(DEMO_PALETTE)]],
            marker=MARKERS[d_idx % len(MARKERS)],
            s=20, alpha=0.6, label=f'Demo {d_idx}'
        )

    ax.set_title('Cross-Demo Transport PCA', fontsize=9)
    ax.set_xlabel('PC1', fontsize=8)
    ax.set_ylabel('PC2', fontsize=8)
    ax.legend(fontsize=7, markerscale=1.5)
    plt.tight_layout()
    fig.savefig(os.path.join(puzzle_dir, 'cross_demo_pca.png'), dpi=100)
    plt.close(fig)


def save_transport_heatmap_png(puzzle_dir, demos, all_demo_cells):
    """Heatmap of transport vector L2 norm over the grid."""
    n = len(demos)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for d_idx, (demo, cells) in enumerate(zip(demos, all_demo_cells)):
        ig = np.array(demo['input'])
        H, W = ig.shape
        heatmap = np.zeros((H, W))
        for c in cells:
            i, j = c['pos']
            heatmap[i, j] = c['transport_norm']

        im = axes[d_idx].imshow(heatmap, cmap='hot', interpolation='nearest')
        axes[d_idx].set_title(f'Demo {d_idx} Transport Norm', fontsize=8)
        axes[d_idx].set_xticks([])
        axes[d_idx].set_yticks([])
        plt.colorbar(im, ax=axes[d_idx], fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(os.path.join(puzzle_dir, 'transport_heatmap.png'), dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main per-puzzle processing
# ---------------------------------------------------------------------------

def process_puzzle(puzzle_id, puzzle, puzzle_idx, total):
    print(f"\nProcessing puzzle {puzzle_id} ({puzzle_idx}/{total})...")

    puzzle_dir = os.path.join(OUT_DIR, f'puzzle_{puzzle_id}')
    os.makedirs(puzzle_dir, exist_ok=True)

    demos = puzzle['train']
    n_demos = len(demos)
    H = len(demos[0]['input'])
    W = len(demos[0]['input'][0])
    grid_size = f'{H}x{W}'

    # Compute transport vectors for each demo
    all_demo_cells = []
    for demo in demos:
        cells = compute_transport_vectors(demo['input'], demo['output'])
        all_demo_cells.append(cells)

    # --- Exp 3a: Clustering ---
    clustering_results_per_demo = []
    for d_idx, cells in enumerate(all_demo_cells):
        transport_matrix = np.array([c['transport'] for c in cells])
        n_changed = sum(1 for c in cells if c['changed'])

        if n_changed < 2:
            print(f"  Demo {d_idx}: only {n_changed} changed cells — skipping clustering")
            cl_res = {
                'best_k': 2, 'best_silhouette': 0.0, 'dbscan_n_clusters': 0
            }
        else:
            cl_res = run_clustering(transport_matrix)
            print(f"  Demo {d_idx}: best_k={cl_res['best_k']}, "
                  f"silhouette={cl_res['best_silhouette']:.3f}, "
                  f"dbscan_clusters={cl_res['dbscan_n_clusters']}, "
                  f"changed={n_changed}/{len(cells)}")

        # Attach change info
        cl_res['n_cells'] = len(cells)
        cl_res['n_changed'] = n_changed
        cl_res['pct_changed'] = 100.0 * n_changed / max(len(cells), 1)

        # Color change counts
        color_change_counts = defaultdict(int)
        for c in cells:
            if c['changed']:
                key = f"({c['input_color']},{c['output_color']})"
                color_change_counts[key] += 1
        cl_res['color_changes'] = dict(color_change_counts)

        clustering_results_per_demo.append(cl_res)

    # Aggregate across demos
    all_pct_changed = np.mean([r['pct_changed'] for r in clustering_results_per_demo])
    all_silhouettes = [r['best_silhouette'] for r in clustering_results_per_demo]
    best_overall_silhouette = float(np.max(all_silhouettes)) if all_silhouettes else 0.0
    best_k_for_summary = clustering_results_per_demo[0]['best_k']

    dbscan_clusters_list = [r['dbscan_n_clusters'] for r in clustering_results_per_demo]
    dbscan_summary = int(np.round(np.mean(dbscan_clusters_list))) if dbscan_clusters_list else 0

    # Zero-transport fraction
    all_cells_flat = [c for cells in all_demo_cells for c in cells]
    zero_transport_fraction = float(
        np.mean([c['transport_norm'] < 1e-6 for c in all_cells_flat])
    )

    # --- Exp 3b: Cross-demo consistency ---
    cross_demo_result = None
    if n_demos >= 2:
        cross_demo_result = cross_demo_consistency(all_demo_cells)
        print(f"  Cross-demo consistency mean: {cross_demo_result['mean']:.3f}")
    cross_demo_mean = cross_demo_result['mean'] if cross_demo_result else None

    # --- Exp 4: Predictive test ---
    exp4_pred_acc = None
    exp4_base_acc = None
    if n_demos >= 3:
        exp4_pred_acc, exp4_base_acc = run_exp4(all_demo_cells)
        print(f"  Exp4: pred_acc={exp4_pred_acc:.3f}, baseline={exp4_base_acc:.3f}")

    # --- Visualisations ---
    save_grids_png(puzzle_dir, demos)
    save_change_map_png(puzzle_dir, demos, clustering_results_per_demo)
    save_transport_pca_png(puzzle_dir, demos, all_demo_cells, clustering_results_per_demo)
    if n_demos >= 2:
        save_cross_demo_pca_png(puzzle_dir, all_demo_cells, n_demos)
    save_transport_heatmap_png(puzzle_dir, demos, all_demo_cells)

    # --- analysis.json ---
    demos_json = []
    for d_idx, (cells, cl_res) in enumerate(zip(all_demo_cells, clustering_results_per_demo)):
        demo_entry = {
            'demo_idx': d_idx,
            'n_cells': cl_res['n_cells'],
            'n_changed': cl_res['n_changed'],
            'pct_changed': cl_res['pct_changed'],
            'color_changes': cl_res['color_changes'],
            'clustering': {
                k: {'silhouette': v['silhouette']}
                for k, v in cl_res.items()
                if k.startswith('k') and isinstance(v, dict) and 'silhouette' in v
            }
        }
        demo_entry['clustering']['best_k'] = cl_res['best_k']
        demo_entry['clustering']['best_silhouette'] = cl_res['best_silhouette']
        demo_entry['clustering']['dbscan_n_clusters'] = cl_res['dbscan_n_clusters']
        demos_json.append(demo_entry)

    analysis = {
        'puzzle_id': puzzle_id,
        'n_demos': n_demos,
        'grid_size': grid_size,
        'demos': demos_json,
        'cross_demo_consistency': cross_demo_result,
        'zero_transport_fraction': zero_transport_fraction,
        'exp4_pred_accuracy': exp4_pred_acc,
        'exp4_baseline_accuracy': exp4_base_acc,
    }

    with open(os.path.join(puzzle_dir, 'analysis.json'), 'w') as f:
        json.dump(analysis, f, indent=2)

    # --- prediction_accuracy.txt ---
    if n_demos >= 3:
        lines = [
            f"Puzzle: {puzzle_id}",
            f"Experiment 4 — Nearest-Neighbour Transport Prediction",
            f"Train demos: 0, 1   |   Test demo: 2",
            f"Prediction accuracy:  {exp4_pred_acc:.4f}",
            f"No-change baseline:   {exp4_base_acc:.4f}",
            f"Improvement over baseline: {exp4_pred_acc - exp4_base_acc:+.4f}",
        ]
        with open(os.path.join(puzzle_dir, 'prediction_accuracy.txt'), 'w') as f:
            f.write('\n'.join(lines) + '\n')

    # Return summary row
    return {
        'puzzle_id': puzzle_id,
        'n_demos': n_demos,
        'grid_size': grid_size,
        'pct_cells_changed': round(all_pct_changed, 2),
        'best_k': best_k_for_summary,
        'best_silhouette': round(best_overall_silhouette, 4),
        'dbscan_n_clusters': dbscan_summary,
        'cross_demo_consistency': round(cross_demo_mean, 4) if cross_demo_mean is not None else None,
        'zero_transport_fraction': round(zero_transport_fraction, 4),
        'exp4_pred_accuracy': round(exp4_pred_acc, 4) if exp4_pred_acc is not None else None,
        'exp4_baseline_accuracy': round(exp4_base_acc, 4) if exp4_base_acc is not None else None,
    }


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_summary_csv(rows, out_dir):
    import csv
    path = os.path.join(out_dir, 'summary_table.csv')
    fieldnames = [
        'puzzle_id', 'n_demos', 'grid_size', 'pct_cells_changed',
        'best_k', 'best_silhouette', 'dbscan_n_clusters',
        'cross_demo_consistency', 'zero_transport_fraction',
        'exp4_pred_accuracy', 'exp4_baseline_accuracy'
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {path}")


def write_summary_json(rows, out_dir):
    path = os.path.join(out_dir, 'summary_table.json')
    with open(path, 'w') as f:
        json.dump(rows, f, indent=2)
    print(f"Saved: {path}")


def write_final_report(rows, out_dir):
    path = os.path.join(out_dir, 'final_report.txt')

    # Header
    lines = [
        "=== EXP 3: Flow Matching / Velocity Fields ===",
        "",
        "SUMMARY TABLE",
        "{:<14} {:>7} {:>7} {:>9} {:>7} {:>11} {:>20} {:>9} {:>9}".format(
            "puzzle_id", "n_demos", "grid", "%changed",
            "best_k", "silhouette", "cross_demo_consist", "exp4_acc", "baseline"
        ),
        "-" * 100,
    ]
    for r in rows:
        consist = f"{r['cross_demo_consistency']:.4f}" if r['cross_demo_consistency'] is not None else "N/A"
        exp4 = f"{r['exp4_pred_accuracy']:.4f}" if r['exp4_pred_accuracy'] is not None else "N/A"
        base = f"{r['exp4_baseline_accuracy']:.4f}" if r['exp4_baseline_accuracy'] is not None else "N/A"
        lines.append(
            "{:<14} {:>7} {:>7} {:>9} {:>7} {:>11} {:>20} {:>9} {:>9}".format(
                r['puzzle_id'], r['n_demos'], r['grid_size'],
                f"{r['pct_cells_changed']:.1f}%", r['best_k'],
                f"{r['best_silhouette']:.4f}", consist, exp4, base
            )
        )

    lines += ["", "KEY FINDINGS"]

    # Puzzles with silhouette > 0.5
    high_sil = [r['puzzle_id'] for r in rows if r['best_silhouette'] > 0.5]
    lines.append(f"- Puzzles with clean cluster structure (silhouette > 0.5): "
                 f"{', '.join(high_sil) if high_sil else 'None'}")

    # Cross-demo consistency > 0.8
    high_consist = [
        r['puzzle_id'] for r in rows
        if r['cross_demo_consistency'] is not None and r['cross_demo_consistency'] > 0.8
    ]
    lines.append(f"- Puzzles with strong cross-demo consistency (> 0.8): "
                 f"{', '.join(high_consist) if high_consist else 'None'}")

    # Exp 4 results
    exp4_rows = [r for r in rows if r['exp4_pred_accuracy'] is not None]
    if exp4_rows:
        for r in exp4_rows:
            delta = r['exp4_pred_accuracy'] - r['exp4_baseline_accuracy']
            lines.append(
                f"- Exp4 [{r['puzzle_id']}]: pred={r['exp4_pred_accuracy']:.4f}, "
                f"baseline={r['exp4_baseline_accuracy']:.4f}, delta={delta:+.4f}"
            )
    else:
        lines.append("- Experiment 4: No puzzles had >=3 demo pairs.")

    lines += ["", "OVERALL ASSESSMENT"]

    # Build assessment paragraph
    mean_sil = np.mean([r['best_silhouette'] for r in rows]) if rows else 0.0
    mean_consist = np.mean(
        [r['cross_demo_consistency'] for r in rows if r['cross_demo_consistency'] is not None]
    ) if any(r['cross_demo_consistency'] is not None for r in rows) else None
    exp4_improvements = [
        r['exp4_pred_accuracy'] - r['exp4_baseline_accuracy']
        for r in exp4_rows
    ]
    mean_improvement = float(np.mean(exp4_improvements)) if exp4_improvements else None

    assessment = (
        f"Analysed {len(rows)} ARC training puzzles using transport/velocity-field representations. "
        f"Mean best silhouette score across puzzles: {mean_sil:.3f} "
        f"({'good cluster structure' if mean_sil > 0.4 else 'weak cluster structure'}). "
    )
    if mean_consist is not None:
        assessment += (
            f"Mean cross-demo consistency: {mean_consist:.3f} "
            f"({'high' if mean_consist > 0.8 else 'moderate' if mean_consist > 0.6 else 'low'}). "
        )
    if mean_improvement is not None:
        assessment += (
            f"Nearest-neighbour transport prediction (Exp4) achieved mean accuracy improvement of "
            f"{mean_improvement:+.3f} over the no-change baseline. "
        )
        if mean_improvement > 0.05:
            assessment += (
                "This suggests that transport vectors carry transferable structure between demos, "
                "supporting the velocity-field hypothesis."
            )
        elif mean_improvement > 0:
            assessment += (
                "Marginal improvement suggests partial structure; further investigation needed."
            )
        else:
            assessment += (
                "No consistent improvement over baseline indicates transport vectors may not "
                "generalise well across demos in current representation."
            )
    else:
        assessment += (
            "Insufficient puzzles with >=3 demos to evaluate Exp4 predictive power."
        )

    lines.append(assessment)
    lines.append("")

    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    warnings.filterwarnings('ignore')
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading challenges...")
    challenges = load_challenges()
    print(f"Total puzzles in file: {len(challenges)}")

    # Validate and select puzzles
    valid_ids = []
    for pid in PUZZLE_IDS:
        if pid not in challenges:
            print(f"WARNING: puzzle {pid} not found in challenges file — skipping")
            continue
        puzzle = challenges[pid]
        if not grids_same_shape(puzzle):
            print(f"WARNING: puzzle {pid} has size-changing pairs — skipping")
            continue
        valid_ids.append(pid)

    print(f"\nValid puzzles: {len(valid_ids)} / {len(PUZZLE_IDS)}")
    if len(valid_ids) < MIN_PUZZLES:
        print(f"ERROR: Only {len(valid_ids)} valid puzzles, need at least {MIN_PUZZLES}. Aborting.")
        sys.exit(1)

    print(f"Running on: {valid_ids}")

    summary_rows = []
    total = len(valid_ids)
    for idx, pid in enumerate(valid_ids, 1):
        try:
            row = process_puzzle(pid, challenges[pid], idx, total)
            summary_rows.append(row)
        except Exception as e:
            print(f"ERROR processing {pid}: {e}")
            import traceback
            traceback.print_exc()

    # Write outputs
    print("\n" + "=" * 60)
    print("Writing summary files...")
    write_summary_csv(summary_rows, OUT_DIR)
    write_summary_json(summary_rows, OUT_DIR)
    write_final_report(summary_rows, OUT_DIR)

    print("\nDone. Results in:", OUT_DIR)


if __name__ == '__main__':
    main()
