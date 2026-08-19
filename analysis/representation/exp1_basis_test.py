"""
EXP 1: Hand-designed basis test for ARC puzzle solving.

Tests whether a library of ~185 primitive operations (and their compositions
up to depth 3) can solve ARC puzzles by exact input->output matching.
"""

import json
import math
import time
import os
import sys
import numpy as np
from collections import deque, Counter
from math import floor

# ---------------------------------------------------------------------------
# ARC40 puzzle IDs
# ---------------------------------------------------------------------------
ARC40_IDS_RAW = [
    '007bbfb7','08ed6ac7','0d3d703e','1f0c79e5','2281f1f4','28bf18c6','28e73c20',
    '3618c87e','3906de3d','3bdb4ada','41e4d17e','4258a5f9','4612dd53','49d1d64f',
    '4be741c5','4c5c2cf0','54d9e175','57aa92db','62c24649','6b9890af','7fe24cdd',
    '8be77c9e','8d5021e8','941d9a10','97999447','97a05b5b','a85d4709','a87f7484',
    'aabf363d','aedd82e4','aedd82e4','b2862040','b548a754','d2abd087','d8c310e9',
    'e48d4e1a','eb5a1d5d','f2829549','f8c80d96','fcb5c309','fcc82909'
]
ARC40_IDS = list(dict.fromkeys(ARC40_IDS_RAW))  # deduplicate, preserve order

# ---------------------------------------------------------------------------
# Primitive library
# ---------------------------------------------------------------------------

def _safe_wrap(fn):
    """Wrap an operation to return input unchanged on error or empty output."""
    def wrapper(arr):
        try:
            result = fn(arr)
            if result is None or result.size == 0:
                return arr
            return result
        except Exception:
            return arr
    wrapper.__name__ = fn.__name__
    return wrapper


def identity(arr):
    return arr.copy()


def rot90(arr):
    return np.rot90(arr, k=1).copy()


def rot180(arr):
    return np.rot90(arr, k=2).copy()


def rot270(arr):
    return np.rot90(arr, k=3).copy()


def flip_h(arr):
    return np.fliplr(arr).copy()


def flip_v(arr):
    return np.flipud(arr).copy()


def crop_to_content(arr):
    rows = np.any(arr != 0, axis=1)
    cols = np.any(arr != 0, axis=0)
    if not rows.any():
        return arr.copy()
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return arr[rmin:rmax+1, cmin:cmax+1].copy()


def make_translate(dx, dy):
    def translate(arr):
        H, W = arr.shape
        out = np.zeros_like(arr)
        # dy = row shift, dx = col shift
        r_src_start = max(0, -dy)
        r_src_end   = min(H, H - dy)
        c_src_start = max(0, -dx)
        c_src_end   = min(W, W - dx)
        r_dst_start = max(0, dy)
        r_dst_end   = min(H, H + dy)
        c_dst_start = max(0, dx)
        c_dst_end   = min(W, W + dx)
        if r_src_end > r_src_start and c_src_end > c_src_start:
            out[r_dst_start:r_dst_end, c_dst_start:c_dst_end] = \
                arr[r_src_start:r_src_end, c_src_start:c_src_end]
        return out
    translate.__name__ = f"translate_{dx}_{dy}"
    return translate


def make_tile(N, M):
    def tile(arr):
        return np.tile(arr, (N, M)).copy()
    tile.__name__ = f"tile_{N}x{M}"
    return tile


def make_recolor(A, B):
    def recolor(arr):
        out = arr.copy()
        out[arr == A] = B
        return out
    recolor.__name__ = f"recolor_{A}_to_{B}"
    return recolor


def make_mask_by_color(A):
    def mask(arr):
        out = np.zeros_like(arr)
        out[arr == A] = A
        return out
    mask.__name__ = f"mask_by_color_{A}"
    return mask


def make_flood_fill_boundary(C):
    def flood_fill(arr):
        H, W = arr.shape
        out = arr.copy()
        visited = np.zeros((H, W), dtype=bool)
        queue = deque()
        # Seed from all boundary 0-cells
        for r in range(H):
            for c in [0, W-1]:
                if out[r, c] == 0 and not visited[r, c]:
                    visited[r, c] = True
                    queue.append((r, c))
        for c in range(W):
            for r in [0, H-1]:
                if out[r, c] == 0 and not visited[r, c]:
                    visited[r, c] = True
                    queue.append((r, c))
        while queue:
            r, c = queue.popleft()
            out[r, c] = C
            for nr, nc in [(r-1,c),(r+1,c),(r,c-1),(r,c+1)]:
                if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc] and out[nr, nc] == 0:
                    visited[nr, nc] = True
                    queue.append((nr, nc))
        return out
    flood_fill.__name__ = f"flood_fill_boundary_to_{C}"
    return flood_fill


def extract_largest_object(arr):
    H, W = arr.shape
    visited = np.zeros((H, W), dtype=bool)
    components = []
    for r in range(H):
        for c in range(W):
            if arr[r, c] != 0 and not visited[r, c]:
                # BFS
                comp = []
                queue = deque([(r, c)])
                visited[r, c] = True
                while queue:
                    cr, cc = queue.popleft()
                    comp.append((cr, cc))
                    for nr, nc in [(cr-1,cc),(cr+1,cc),(cr,cc-1),(cr,cc+1)]:
                        if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc] and arr[nr, nc] != 0:
                            visited[nr, nc] = True
                            queue.append((nr, nc))
                components.append(comp)
    if not components:
        return arr.copy()
    largest = max(components, key=len)
    rows = [p[0] for p in largest]
    cols = [p[1] for p in largest]
    rmin, rmax = min(rows), max(rows)
    cmin, cmax = min(cols), max(cols)
    return arr[rmin:rmax+1, cmin:cmax+1].copy()


def build_library():
    ops = []
    # Geometric
    ops.append(("identity", identity))
    ops.append(("rot90", rot90))
    ops.append(("rot180", rot180))
    ops.append(("rot270", rot270))
    ops.append(("flip_h", flip_h))
    ops.append(("flip_v", flip_v))
    ops.append(("crop_to_content", crop_to_content))

    # Parameterized geometric: translate
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            if dx == 0 and dy == 0:
                continue
            fn = make_translate(dx, dy)
            ops.append((fn.__name__, fn))

    # Tile
    for N, M in [(1,2),(2,1),(2,2),(1,3),(3,1),(2,3),(3,2),(3,3)]:
        fn = make_tile(N, M)
        ops.append((fn.__name__, fn))

    # Recolor A->B
    for A in range(10):
        for B in range(10):
            if A != B:
                fn = make_recolor(A, B)
                ops.append((fn.__name__, fn))

    # Mask by color
    for A in range(10):
        fn = make_mask_by_color(A)
        ops.append((fn.__name__, fn))

    # Flood fill boundary
    for C in range(1, 10):
        fn = make_flood_fill_boundary(C)
        ops.append((fn.__name__, fn))

    # Extract largest object
    ops.append(("extract_largest_object", extract_largest_object))

    return ops


# ---------------------------------------------------------------------------
# Search helpers
# ---------------------------------------------------------------------------

def arrays_equal(a, b):
    return a.shape == b.shape and np.array_equal(a, b)


def eval_op_on_pairs(op_fn, pairs):
    """Apply op to each pair input; return list of (result_arr, match_bool)."""
    results = []
    for inp, out in pairs:
        res = op_fn(inp)
        match = arrays_equal(res, out)
        results.append((res, match))
    return results


def query_exact_fraction(op_fn, query_pairs):
    matches = 0
    for inp, out in query_pairs:
        res = op_fn(inp)
        if arrays_equal(res, out):
            matches += 1
    return matches / len(query_pairs) if query_pairs else 0.0


def count_matching_cells(result, expected):
    """How many cells in result match expected (shape must match)."""
    if result.shape != expected.shape:
        return 0
    return int(np.sum(result == expected))


# ---------------------------------------------------------------------------
# Main puzzle solver
# ---------------------------------------------------------------------------

def solve_puzzle(puzzle_id, train_pairs, library):
    """
    Returns a dict with all required fields.
    """
    N = len(train_pairs)
    n_support = floor(N / 2)
    if N == 1:
        n_support = 1
    n_query = N - n_support
    if N == 1:
        support = [(np.array(train_pairs[0]['input']), np.array(train_pairs[0]['output']))]
        query   = support
    else:
        support = [(np.array(p['input']), np.array(p['output'])) for p in train_pairs[:n_support]]
        query   = [(np.array(p['input']), np.array(p['output'])) for p in train_pairs[n_support:]]

    result = {
        "puzzle_id": puzzle_id,
        "n_demo_pairs": N,
        "n_support": len(support),
        "n_query": len(query),
        "depth_1_support_solved": False,
        "depth_1_query_exact": 0.0,
        "depth_1_best_op": None,
        "depth_2_support_solved": False,
        "depth_2_query_exact": 0.0,
        "depth_2_best_ops": None,
        "depth_3_support_solved": False,
        "depth_3_query_exact": 0.0,
        "depth_3_best_ops": None,
        "per_cell_coverage": 0.0,
        "best_depth": None,
        "best_query_exact": 0.0,
    }

    op_names  = [name for name, _ in library]
    op_fns    = [fn   for _, fn   in library]
    n_ops = len(op_fns)

    # -----------------------------------------------------------------------
    # DEPTH 1
    # -----------------------------------------------------------------------
    depth1_solved = False
    depth1_best_op = None
    depth1_best_qe = 0.0

    # Precompute support outputs for all ops
    # support_results[op_idx] = list of (result_arr, match) per support pair
    support_results = []
    for fn in op_fns:
        res_list = eval_op_on_pairs(fn, support)
        support_results.append(res_list)

    for i, (name, fn) in enumerate(library):
        if all(m for _, m in support_results[i]):
            qe = query_exact_fraction(fn, query)
            if not depth1_solved or qe > depth1_best_qe:
                depth1_best_op = name
                depth1_best_qe = qe
            depth1_solved = True

    result["depth_1_support_solved"] = depth1_solved
    result["depth_1_query_exact"] = depth1_best_qe
    result["depth_1_best_op"] = depth1_best_op

    if depth1_solved and depth1_best_qe >= 1.0:
        result["best_depth"] = 1
        result["best_query_exact"] = depth1_best_qe

    # -----------------------------------------------------------------------
    # Per-cell coverage (step 4) — do this for all puzzles
    # -----------------------------------------------------------------------
    # For each cell (r,c) in output, find consistent op across support pairs
    if len(support) > 0:
        out_shape = support[0][1].shape
        total_cells = out_shape[0] * out_shape[1]
        consistent_cells = 0

        if all(p[1].shape == out_shape for p in support):
            for r in range(out_shape[0]):
                for c in range(out_shape[1]):
                    for i, fn in enumerate(op_fns):
                        # Check if op_fns[i] produces correct value at (r,c) for all support pairs
                        consistent = True
                        for s_idx, (inp, out) in enumerate(support):
                            res, _ = support_results[i][s_idx]
                            if res.shape != out_shape:
                                consistent = False
                                break
                            if res[r, c] != out[r, c]:
                                consistent = False
                                break
                        if consistent:
                            consistent_cells += 1
                            break  # found a consistent op for this cell

        result["per_cell_coverage"] = consistent_cells / total_cells if total_cells > 0 else 0.0

    # -----------------------------------------------------------------------
    # DEPTH 2
    # -----------------------------------------------------------------------
    # Only run if depth-1 didn't fully solve (or we always run depth 2 for more info)
    depth2_solved = False
    depth2_best_ops = None
    depth2_best_qe = 0.0

    # Pruning: find "useful" first ops: result shape == input shape OR == expected output shape
    support_input_shapes  = set(p[0].shape for p in support)
    support_output_shapes = set(p[1].shape for p in support)
    useful_shapes = support_input_shapes | support_output_shapes

    # first_op_candidates: ops whose output on ALL support inputs has useful shape
    first_op_candidates = []
    for i in range(n_ops):
        shapes_ok = all(
            support_results[i][s_idx][0].shape in useful_shapes
            for s_idx in range(len(support))
        )
        if shapes_ok:
            first_op_candidates.append(i)

    for i in first_op_candidates:
        fn_i = op_fns[i]
        intermediates = [support_results[i][s_idx][0] for s_idx in range(len(support))]

        for j in range(n_ops):
            fn_j = op_fns[j]
            # Apply fn_j to each intermediate
            match_all = True
            results_j = []
            for s_idx, (_, out) in enumerate(support):
                res = fn_j(intermediates[s_idx])
                if not arrays_equal(res, out):
                    match_all = False
                    break
                results_j.append(res)

            if match_all:
                # Compose fn_i then fn_j
                def composed_fn(inp, _i=i, _j=j):
                    return op_fns[_j](op_fns[_i](inp))

                qe = query_exact_fraction(composed_fn, query)
                if not depth2_solved or qe > depth2_best_qe:
                    depth2_best_ops = [op_names[i], op_names[j]]
                    depth2_best_qe = qe
                depth2_solved = True

    result["depth_2_support_solved"] = depth2_solved
    result["depth_2_query_exact"] = depth2_best_qe
    result["depth_2_best_ops"] = depth2_best_ops

    # Update best
    if depth2_solved and depth2_best_qe >= 1.0:
        if result["best_depth"] is None:
            result["best_depth"] = 2
            result["best_query_exact"] = depth2_best_qe

    # -----------------------------------------------------------------------
    # DEPTH 3 (only if not solved)
    # -----------------------------------------------------------------------
    already_solved = (depth1_solved and depth1_best_qe >= 1.0) or (depth2_solved and depth2_best_qe >= 1.0)

    depth3_solved = False
    depth3_best_ops = None
    depth3_best_qe = 0.0
    depth3_timeout = False

    if not already_solved:
        t_start = time.time()
        TIME_LIMIT = 60.0  # seconds per puzzle for depth-3

        # Pruning: top-100 first ops by "matching cells" on support[0]
        if len(support) > 0:
            inp0, out0 = support[0]
            cell_scores = []
            for i in range(n_ops):
                res = support_results[i][0][0]
                score = count_matching_cells(res, out0)
                cell_scores.append((score, i))
            cell_scores.sort(reverse=True)
            top100_first_ops = [i for _, i in cell_scores[:100]]
        else:
            top100_first_ops = list(range(n_ops))

        # Filter top100 to only first-op candidates (useful shapes)
        top100_first_ops = [i for i in top100_first_ops if i in set(first_op_candidates)]

        outer_break = False
        for i in top100_first_ops:
            if outer_break:
                break
            fn_i = op_fns[i]
            intermediates_i = [support_results[i][s_idx][0] for s_idx in range(len(support))]

            # Check shapes of intermediates_i
            inter_i_shapes = set(arr.shape for arr in intermediates_i)
            useful_shapes_2 = inter_i_shapes | support_input_shapes | support_output_shapes

            for j in range(n_ops):
                if outer_break:
                    break
                fn_j = op_fns[j]
                intermediates_j = []
                shapes_ok = True
                for arr in intermediates_i:
                    res = fn_j(arr)
                    if res.shape not in useful_shapes_2:
                        shapes_ok = False
                        break
                    intermediates_j.append(res)
                if not shapes_ok:
                    continue

                for k in range(n_ops):
                    if time.time() - t_start > TIME_LIMIT:
                        depth3_timeout = True
                        outer_break = True
                        break
                    fn_k = op_fns[k]
                    match_all = True
                    for s_idx, (_, out) in enumerate(support):
                        res = fn_k(intermediates_j[s_idx])
                        if not arrays_equal(res, out):
                            match_all = False
                            break
                    if match_all:
                        def composed3(inp, _i=i, _j=j, _k=k):
                            return op_fns[_k](op_fns[_j](op_fns[_i](inp)))
                        qe = query_exact_fraction(composed3, query)
                        if not depth3_solved or qe > depth3_best_qe:
                            depth3_best_ops = [op_names[i], op_names[j], op_names[k]]
                            depth3_best_qe = qe
                        depth3_solved = True

    result["depth_3_support_solved"] = depth3_solved
    result["depth_3_query_exact"] = depth3_best_qe
    result["depth_3_best_ops"] = depth3_best_ops

    # Update best
    if depth3_solved and depth3_best_qe >= 1.0:
        if result["best_depth"] is None:
            result["best_depth"] = 3
            result["best_query_exact"] = depth3_best_qe

    # Final best_query_exact (best across all depths, even if < 1.0)
    candidates = []
    if depth1_solved:
        candidates.append((depth1_best_qe, 1))
    if depth2_solved:
        candidates.append((depth2_best_qe, 2))
    if depth3_solved:
        candidates.append((depth3_best_qe, 3))
    if candidates:
        best_qe, best_d = max(candidates, key=lambda x: x[0])
        if result["best_depth"] is None:
            # No perfect solution found, but record best partial
            result["best_depth"] = best_d
            result["best_query_exact"] = best_qe
        else:
            result["best_query_exact"] = max(result["best_query_exact"], best_qe)

    return result


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def compute_summary(results):
    total = len(results)
    if total == 0:
        return {}

    solved_d1_full = sum(1 for r in results if r['depth_1_support_solved'] and r['depth_1_query_exact'] >= 1.0)
    solved_d1_support = sum(1 for r in results if r['depth_1_support_solved'])
    solved_d2_full = sum(1 for r in results
                         if (r['depth_1_support_solved'] and r['depth_1_query_exact'] >= 1.0) or
                            (r['depth_2_support_solved'] and r['depth_2_query_exact'] >= 1.0))
    solved_d3_full = sum(1 for r in results
                         if (r['depth_1_support_solved'] and r['depth_1_query_exact'] >= 1.0) or
                            (r['depth_2_support_solved'] and r['depth_2_query_exact'] >= 1.0) or
                            (r['depth_3_support_solved'] and r['depth_3_query_exact'] >= 1.0))

    # Partial: support solved at best depth, but query < 1.0
    partial = sum(1 for r in results
                  if r['best_depth'] is not None and r['best_query_exact'] < 1.0 and
                  any([r['depth_1_support_solved'], r['depth_2_support_solved'], r['depth_3_support_solved']]))

    solved_all = [r for r in results if r['best_query_exact'] >= 1.0]
    mean_best_qe_solved = float(np.mean([r['best_query_exact'] for r in solved_all])) if solved_all else 0.0
    mean_per_cell = float(np.mean([r['per_cell_coverage'] for r in results]))

    # Top 10 ops used in depth-1 solved puzzles
    op_counter = Counter()
    for r in results:
        if r['depth_1_support_solved'] and r['depth_1_best_op']:
            op_counter[r['depth_1_best_op']] += 1
    top10_ops = op_counter.most_common(10)

    return {
        "total_puzzles": total,
        "solved_depth1_support_and_query": solved_d1_full,
        "solved_depth1_support_and_query_pct": round(100.0 * solved_d1_full / total, 1),
        "solved_depth1_support_only": solved_d1_support,
        "solved_depth1_support_only_pct": round(100.0 * solved_d1_support / total, 1),
        "solved_depth_le2_support_and_query": solved_d2_full,
        "solved_depth_le2_pct": round(100.0 * solved_d2_full / total, 1),
        "solved_depth_le3_support_and_query": solved_d3_full,
        "solved_depth_le3_pct": round(100.0 * solved_d3_full / total, 1),
        "partial_solved": partial,
        "partial_solved_pct": round(100.0 * partial / total, 1),
        "mean_best_query_exact_over_solved": mean_best_qe_solved,
        "mean_per_cell_coverage": mean_per_cell,
        "top10_single_ops": [{"op": op, "count": cnt} for op, cnt in top10_ops],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    data_path = "kaggle/combined/arc-agi_training_challenges.json"
    out_dir = "analysis/results/exp1_basis_test"
    os.makedirs(out_dir, exist_ok=True)

    print("Loading ARC data...")
    with open(data_path) as f:
        all_puzzles = json.load(f)

    print(f"Loaded {len(all_puzzles)} puzzles total")
    print(f"ARC40 has {len(ARC40_IDS)} puzzles")

    library = build_library()
    print(f"Library size: {len(library)} operations")

    # -----------------------------------------------------------------------
    # Run on arc40 only
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Running on arc40...")
    print("="*60)

    results_arc40 = []
    t0 = time.time()

    for pid in ARC40_IDS:
        if pid not in all_puzzles:
            print(f"  [SKIP] {pid} not found in dataset")
            continue
        puzzle_data = all_puzzles[pid]
        train_pairs = puzzle_data['train']

        t_puz = time.time()
        res = solve_puzzle(pid, train_pairs, library)
        elapsed = time.time() - t_puz

        results_arc40.append(res)
        status = "SOLVED" if res['best_query_exact'] >= 1.0 else (
            "PARTIAL" if res['best_depth'] is not None else "NONE"
        )
        print(f"  {pid} | {status} | depth={res['best_depth']} | "
              f"d1_sup={res['depth_1_support_solved']} d1_q={res['depth_1_query_exact']:.2f} | "
              f"d2_sup={res['depth_2_support_solved']} d2_q={res['depth_2_query_exact']:.2f} | "
              f"d3_sup={res['depth_3_support_solved']} d3_q={res['depth_3_query_exact']:.2f} | "
              f"cell_cov={res['per_cell_coverage']:.2f} | {elapsed:.1f}s")
        sys.stdout.flush()

    total_elapsed = time.time() - t0
    print(f"\narc40 done in {total_elapsed:.1f}s")

    # Save results
    with open(os.path.join(out_dir, "results_arc40.json"), "w") as f:
        json.dump(results_arc40, f, indent=2)

    summary_arc40 = compute_summary(results_arc40)
    with open(os.path.join(out_dir, "summary_arc40.json"), "w") as f:
        json.dump(summary_arc40, f, indent=2)

    print("\n=== ARC40 SUMMARY ===")
    for k, v in summary_arc40.items():
        print(f"  {k}: {v}")

    print("\nDone. Results saved to:", out_dir)


if __name__ == "__main__":
    main()
