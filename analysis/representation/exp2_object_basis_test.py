"""
EXP 2: Object-level basis test for ARC puzzle solving.

Same compositional search as EXP 1, but instead of whole-grid operations on raw pixel grids,
we parse each ARC grid into connected-component objects, apply object-level operations,
reconstruct grids, and compare to targets.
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
ARC40_IDS = sorted(set([
    '007bbfb7','08ed6ac7','0d3d703e','1f0c79e5','2281f1f4','28bf18c6','28e73c20',
    '3618c87e','3906de3d','3bdb4ada','41e4d17e','4258a5f9','4612dd53','49d1d64f',
    '4be741c5','4c5c2cf0','54d9e175','57aa92db','62c24649','6b9890af','7fe24cdd',
    '8be77c9e','8d5021e8','941d9a10','97999447','97a05b5b','a85d4709','a87f7484',
    'aabf363d','aedd82e4','b2862040','b548a754','d2abd087','d8c310e9',
    'e48d4e1a','eb5a1d5d','f2829549','f8c80d96','fcb5c309','fcc82909'
]))

DATA_PATH = "kaggle/combined/arc-agi_training_challenges.json"
OUT_DIR = "analysis/results/exp2_object_basis_test"


# ---------------------------------------------------------------------------
# Object utilities
# ---------------------------------------------------------------------------

def connected_components(grid):
    """
    Parse grid into list of objects (4-connected BFS), skipping background (color 0).
    Returns list of {'color': int, 'pixels': frozenset of (row, col)}.
    """
    grid = np.array(grid, dtype=int)
    H, W = grid.shape
    visited = np.zeros((H, W), dtype=bool)
    objects = []
    for r in range(H):
        for c in range(W):
            color = grid[r, c]
            if color == 0 or visited[r, c]:
                continue
            # BFS
            pixels = []
            queue = deque([(r, c)])
            visited[r, c] = True
            while queue:
                cr, cc = queue.popleft()
                pixels.append((cr, cc))
                for nr, nc in [(cr-1, cc), (cr+1, cc), (cr, cc-1), (cr, cc+1)]:
                    if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc] and grid[nr, nc] == color:
                        visited[nr, nc] = True
                        queue.append((nr, nc))
            objects.append({'color': color, 'pixels': frozenset(pixels)})
    return objects


def objects_to_grid(objects, H, W):
    """Reconstruct numpy grid from objects list. Last writer wins for overlapping pixels."""
    out = np.zeros((H, W), dtype=int)
    for obj in objects:
        color = obj['color']
        for r, c in obj['pixels']:
            if 0 <= r < H and 0 <= c < W:
                out[r, c] = color
    return out


def obj_bbox(obj):
    """Return (r_min, r_max, c_min, c_max) for an object."""
    pixels = obj['pixels']
    rows = [p[0] for p in pixels]
    cols = [p[1] for p in pixels]
    return min(rows), max(rows), min(cols), max(cols)


def rotate_pixels(pixels, degrees):
    """
    Rotate pixel set by degrees (90/180/270 CW), anchored at bbox top-left.
    Extracts local binary grid, applies numpy rotation, re-anchors at original top-left.
    """
    if not pixels:
        return frozenset()
    pixels = list(pixels)
    rows = [p[0] for p in pixels]
    cols = [p[1] for p in pixels]
    r_min, c_min = min(rows), min(cols)
    r_max, c_max = max(rows), max(cols)
    lH = r_max - r_min + 1
    lW = c_max - c_min + 1
    # Build local grid
    local = np.zeros((lH, lW), dtype=bool)
    for r, c in pixels:
        local[r - r_min, c - c_min] = True
    # Rotate: k=1 is 90 CW in numpy's rot90 (which rotates CCW), so use negated k
    # np.rot90(k=1) rotates 90 degrees CCW; for CW we use k=3 for 90 CW, k=2 for 180, k=1 for 270 CW
    k = {90: 3, 180: 2, 270: 1}[degrees]
    rotated = np.rot90(local, k=k)
    result = set()
    rH, rW = rotated.shape
    for r in range(rH):
        for c in range(rW):
            if rotated[r, c]:
                result.add((r_min + r, c_min + c))
    return frozenset(result)


def flip_pixels(pixels, axis):
    """
    Flip pixel set. axis='h' flips left-right, axis='v' flips top-bottom.
    Anchored at bbox top-left.
    """
    if not pixels:
        return frozenset()
    pixels = list(pixels)
    rows = [p[0] for p in pixels]
    cols = [p[1] for p in pixels]
    r_min, c_min = min(rows), min(cols)
    r_max, c_max = max(rows), max(cols)
    lH = r_max - r_min + 1
    lW = c_max - c_min + 1
    local = np.zeros((lH, lW), dtype=bool)
    for r, c in pixels:
        local[r - r_min, c - c_min] = True
    if axis == 'h':
        flipped = np.fliplr(local)
    else:
        flipped = np.flipud(local)
    result = set()
    fH, fW = flipped.shape
    for r in range(fH):
        for c in range(fW):
            if flipped[r, c]:
                result.add((r_min + r, c_min + c))
    return frozenset(result)


def scale_pixels(pixels, factor):
    """
    Scale pixel set by factor (each pixel becomes factor×factor block).
    Anchored at bbox top-left.
    """
    if not pixels:
        return frozenset()
    pixels = list(pixels)
    rows = [p[0] for p in pixels]
    cols = [p[1] for p in pixels]
    r_min, c_min = min(rows), min(cols)
    result = set()
    for r, c in pixels:
        lr = r - r_min
        lc = c - c_min
        for dr in range(factor):
            for dc in range(factor):
                result.add((r_min + lr * factor + dr, c_min + lc * factor + dc))
    return frozenset(result)


# ---------------------------------------------------------------------------
# Operation library
# ---------------------------------------------------------------------------

def make_identity():
    def fn(state):
        objects, H, W = state
        return (list(objects), H, W)
    fn.__name__ = 'identity'
    return fn


def make_recolor(src, dst):
    def fn(state):
        try:
            objects, H, W = state
            new_objects = []
            for obj in objects:
                if obj['color'] == src:
                    new_objects.append({'color': dst, 'pixels': obj['pixels']})
                else:
                    new_objects.append(obj)
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'recolor_{src}_to_{dst}'
    return fn


def make_delete_color(c):
    def fn(state):
        try:
            objects, H, W = state
            new_objects = [obj for obj in objects if obj['color'] != c]
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'delete_color_{c}'
    return fn


def make_keep_only_color(c):
    def fn(state):
        try:
            objects, H, W = state
            new_objects = [obj for obj in objects if obj['color'] == c]
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'keep_only_color_{c}'
    return fn


def make_rotate_color(c, degrees):
    def fn(state):
        try:
            objects, H, W = state
            new_objects = []
            for obj in objects:
                if obj['color'] == c:
                    new_pixels = rotate_pixels(obj['pixels'], degrees)
                    new_objects.append({'color': obj['color'], 'pixels': new_pixels})
                else:
                    new_objects.append(obj)
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'rotate_{degrees}_color_{c}'
    return fn


def make_flip_color(c, axis):
    def fn(state):
        try:
            objects, H, W = state
            new_objects = []
            for obj in objects:
                if obj['color'] == c:
                    new_pixels = flip_pixels(obj['pixels'], axis)
                    new_objects.append({'color': obj['color'], 'pixels': new_pixels})
                else:
                    new_objects.append(obj)
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'flip_{axis}_color_{c}'
    return fn


def make_scale_color(c, factor):
    def fn(state):
        try:
            objects, H, W = state
            new_objects = []
            for obj in objects:
                if obj['color'] == c:
                    new_pixels = scale_pixels(obj['pixels'], factor)
                    new_objects.append({'color': obj['color'], 'pixels': new_pixels})
                else:
                    new_objects.append(obj)
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'scale_{factor}x_color_{c}'
    return fn


def make_fill_bbox_color(c):
    def fn(state):
        try:
            objects, H, W = state
            new_objects = []
            for obj in objects:
                if obj['color'] == c:
                    r_min, r_max, c_min, c_max = obj_bbox(obj)
                    new_pixels = frozenset(
                        (r, col)
                        for r in range(r_min, r_max + 1)
                        for col in range(c_min, c_max + 1)
                    )
                    new_objects.append({'color': obj['color'], 'pixels': new_pixels})
                else:
                    new_objects.append(obj)
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'fill_bbox_color_{c}'
    return fn


def _apply_gravity_to_objects(moving_objects, fixed_objects, H, W, direction):
    """
    Slide each moving object in direction until hitting wall or fixed pixel.
    Returns list of updated moving objects.
    """
    dr_map = {'up': -1, 'down': 1, 'left': 0, 'right': 0}
    dc_map = {'up': 0,  'down': 0, 'left': -1, 'right': 1}
    dr = dr_map[direction]
    dc = dc_map[direction]

    # Fixed pixels: all pixels from fixed objects
    fixed_pixels = set()
    for obj in fixed_objects:
        fixed_pixels.update(obj['pixels'])

    result = []
    for obj in moving_objects:
        pixels = set(obj['pixels'])
        while True:
            next_pixels = {(r + dr, c + dc) for r, c in pixels}
            # Check bounds
            if any(r < 0 or r >= H or c < 0 or c >= W for r, c in next_pixels):
                break
            # Check overlap with fixed pixels
            if next_pixels & fixed_pixels:
                break
            pixels = next_pixels
        result.append({'color': obj['color'], 'pixels': frozenset(pixels)})
    return result


def make_gravity_all(direction):
    def fn(state):
        try:
            objects, H, W = state
            if not objects:
                return state
            # All objects move; no fixed pixels except walls
            moved = _apply_gravity_to_objects(objects, [], H, W, direction)
            return (moved, H, W)
        except Exception:
            return state
    fn.__name__ = f'gravity_all_{direction}'
    return fn


def make_gravity_color(c, direction):
    def fn(state):
        try:
            objects, H, W = state
            moving = [obj for obj in objects if obj['color'] == c]
            fixed = [obj for obj in objects if obj['color'] != c]
            if not moving:
                return state
            moved = _apply_gravity_to_objects(moving, fixed, H, W, direction)
            return (fixed + moved, H, W)
        except Exception:
            return state
    fn.__name__ = f'gravity_color_{c}_{direction}'
    return fn


def make_recolor_by_size_rank():
    def fn(state):
        try:
            objects, H, W = state
            if not objects:
                return state
            sorted_objs = sorted(objects, key=lambda o: len(o['pixels']))
            new_objects = []
            for rank, obj in enumerate(sorted_objs, start=1):
                new_color = min(rank, 9)
                new_objects.append({'color': new_color, 'pixels': obj['pixels']})
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = 'recolor_by_size_rank'
    return fn


def make_recolor_largest_to(dst):
    def fn(state):
        try:
            objects, H, W = state
            if not objects:
                return state
            largest = max(objects, key=lambda o: len(o['pixels']))
            new_objects = []
            for obj in objects:
                if obj is largest:
                    new_objects.append({'color': dst, 'pixels': obj['pixels']})
                else:
                    new_objects.append(obj)
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'recolor_largest_to_{dst}'
    return fn


def make_recolor_smallest_to(dst):
    def fn(state):
        try:
            objects, H, W = state
            if not objects:
                return state
            smallest = min(objects, key=lambda o: len(o['pixels']))
            new_objects = []
            for obj in objects:
                if obj is smallest:
                    new_objects.append({'color': dst, 'pixels': obj['pixels']})
                else:
                    new_objects.append(obj)
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'recolor_smallest_to_{dst}'
    return fn


def make_add_mirror_h():
    def fn(state):
        try:
            objects, H, W = state
            new_objects = list(objects)
            for obj in objects:
                mirrored_pixels = frozenset((r, W - 1 - c) for r, c in obj['pixels'])
                if mirrored_pixels != obj['pixels']:
                    new_objects.append({'color': obj['color'], 'pixels': mirrored_pixels})
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = 'add_mirror_h'
    return fn


def make_add_mirror_v():
    def fn(state):
        try:
            objects, H, W = state
            new_objects = list(objects)
            for obj in objects:
                mirrored_pixels = frozenset((H - 1 - r, c) for r, c in obj['pixels'])
                if mirrored_pixels != obj['pixels']:
                    new_objects.append({'color': obj['color'], 'pixels': mirrored_pixels})
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = 'add_mirror_v'
    return fn


def make_reflect_all_h():
    def fn(state):
        try:
            objects, H, W = state
            new_objects = []
            for obj in objects:
                new_pixels = frozenset((r, W - 1 - c) for r, c in obj['pixels'])
                new_objects.append({'color': obj['color'], 'pixels': new_pixels})
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = 'reflect_all_h'
    return fn


def make_reflect_all_v():
    def fn(state):
        try:
            objects, H, W = state
            new_objects = []
            for obj in objects:
                new_pixels = frozenset((H - 1 - r, c) for r, c in obj['pixels'])
                new_objects.append({'color': obj['color'], 'pixels': new_pixels})
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = 'reflect_all_v'
    return fn


def make_copy_src_to_positions_of_ref(src, ref):
    def fn(state):
        try:
            objects, H, W = state
            src_objs = [obj for obj in objects if obj['color'] == src]
            ref_objs = [obj for obj in objects if obj['color'] == ref]
            if not src_objs or not ref_objs:
                return state
            template = src_objs[0]
            t_r_min, _, t_c_min, _ = obj_bbox(template)
            new_objects = [obj for obj in objects if obj['color'] != src]
            for ref_obj in ref_objs:
                ref_r_min, _, ref_c_min, _ = obj_bbox(ref_obj)
                dr = ref_r_min - t_r_min
                dc = ref_c_min - t_c_min
                new_pixels = frozenset((r + dr, c + dc) for r, c in template['pixels'])
                new_objects.append({'color': src, 'pixels': new_pixels})
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'copy_{src}_to_positions_of_{ref}'
    return fn


def make_move_to_origin_color(c):
    def fn(state):
        try:
            objects, H, W = state
            new_objects = []
            for obj in objects:
                if obj['color'] == c:
                    r_min, _, c_min, _ = obj_bbox(obj)
                    new_pixels = frozenset((r - r_min, col - c_min) for r, col in obj['pixels'])
                    new_objects.append({'color': obj['color'], 'pixels': new_pixels})
                else:
                    new_objects.append(obj)
            return (new_objects, H, W)
        except Exception:
            return state
    fn.__name__ = f'move_to_origin_color_{c}'
    return fn


def build_library():
    """Build the full object-level operation library. ~335 ops total."""
    ops = []

    # Group 1: identity (1)
    ops.append(('identity', make_identity()))

    # Group 2: recolor src -> dst (90)
    for src in range(10):
        for dst in range(10):
            if src != dst:
                fn = make_recolor(src, dst)
                ops.append((fn.__name__, fn))

    # Group 3: delete/keep (20)
    for c in range(10):
        fn = make_delete_color(c)
        ops.append((fn.__name__, fn))
    for c in range(10):
        fn = make_keep_only_color(c)
        ops.append((fn.__name__, fn))

    # Group 4: per-color shape transforms (70)
    for c in range(10):
        for degrees in [90, 180, 270]:
            fn = make_rotate_color(c, degrees)
            ops.append((fn.__name__, fn))
        for axis in ['h', 'v']:
            fn = make_flip_color(c, axis)
            ops.append((fn.__name__, fn))
        for factor in [2, 3]:
            fn = make_scale_color(c, factor)
            ops.append((fn.__name__, fn))

    # Group 5: fill bbox (10)
    for c in range(10):
        fn = make_fill_bbox_color(c)
        ops.append((fn.__name__, fn))

    # Group 6: gravity (40)
    for direction in ['up', 'down', 'left', 'right']:
        fn = make_gravity_all(direction)
        ops.append((fn.__name__, fn))
    for c in range(1, 10):
        for direction in ['up', 'down', 'left', 'right']:
            fn = make_gravity_color(c, direction)
            ops.append((fn.__name__, fn))

    # Group 7: attribute-based recolor (19)
    ops.append(('recolor_by_size_rank', make_recolor_by_size_rank()))
    for dst in range(1, 10):
        fn = make_recolor_largest_to(dst)
        ops.append((fn.__name__, fn))
    for dst in range(1, 10):
        fn = make_recolor_smallest_to(dst)
        ops.append((fn.__name__, fn))

    # Group 8: mirror/reflect (4)
    ops.append(('add_mirror_h', make_add_mirror_h()))
    ops.append(('add_mirror_v', make_add_mirror_v()))
    ops.append(('reflect_all_h', make_reflect_all_h()))
    ops.append(('reflect_all_v', make_reflect_all_v()))

    # Group 9: copy to positions (72)
    for src in range(1, 10):
        for ref in range(1, 10):
            if src != ref:
                fn = make_copy_src_to_positions_of_ref(src, ref)
                ops.append((fn.__name__, fn))

    # Group 10: move to origin (9)
    for c in range(1, 10):
        fn = make_move_to_origin_color(c)
        ops.append((fn.__name__, fn))

    return ops


# ---------------------------------------------------------------------------
# Search helpers
# ---------------------------------------------------------------------------

def state_from_grid(grid):
    """Parse numpy grid to (objects, H, W) state."""
    arr = np.array(grid, dtype=int)
    H, W = arr.shape
    objects = connected_components(arr)
    return (objects, H, W)


def render_state(state, H, W):
    """Render state to numpy grid using given (H, W) dimensions."""
    objects, _, _ = state
    return objects_to_grid(objects, H, W)


def grids_equal(a, b):
    return a.shape == b.shape and np.array_equal(a, b)


def eval_op_on_support(op_fn, support_states, support_targets):
    """
    Apply op_fn to each support input state and check if rendered result matches target.
    Returns (all_match: bool, rendered_results: list[np.ndarray])
    """
    rendered = []
    for state, target in zip(support_states, support_targets):
        result_state = op_fn(state)
        eH, eW = target.shape
        grid = render_state(result_state, eH, eW)
        rendered.append((result_state, grid))
        if not grids_equal(grid, target):
            return False, rendered
    return True, rendered


def query_exact_fraction(op_fn, query_states, query_targets):
    """Fraction of query pairs where op_fn(state) matches target exactly."""
    matches = 0
    for state, target in zip(query_states, query_targets):
        result_state = op_fn(state)
        eH, eW = target.shape
        grid = render_state(result_state, eH, eW)
        if grids_equal(grid, target):
            matches += 1
    return matches / len(query_targets) if query_targets else 0.0


def count_matching_cells(grid, expected):
    """How many cells match between grid and expected (shapes must match)."""
    if grid.shape != expected.shape:
        return 0
    return int(np.sum(grid == expected))


# ---------------------------------------------------------------------------
# Main puzzle solver
# ---------------------------------------------------------------------------

def solve_puzzle(puzzle_id, train_pairs, library, puzzle_idx, total_puzzles):
    N = len(train_pairs)
    n_support = floor(N / 2)
    if N == 1:
        n_support = 1
    n_query = N - n_support

    raw_support = train_pairs[:n_support] if N > 1 else train_pairs[:1]
    raw_query = train_pairs[n_support:] if N > 1 else train_pairs[:1]

    support_states = [state_from_grid(p['input']) for p in raw_support]
    support_targets = [np.array(p['output'], dtype=int) for p in raw_support]
    query_states = [state_from_grid(p['input']) for p in raw_query]
    query_targets = [np.array(p['output'], dtype=int) for p in raw_query]

    n_support_actual = len(support_states)
    n_query_actual = len(query_states)

    print(f"[{puzzle_idx}/{total_puzzles}] {puzzle_id} ({N} demos, {n_support_actual} support, {n_query_actual} query) ...")
    sys.stdout.flush()

    result = {
        "puzzle_id": puzzle_id,
        "n_demo_pairs": N,
        "n_support": n_support_actual,
        "n_query": n_query_actual,
        "depth_1_support_solved": False,
        "depth_1_query_exact": 0.0,
        "depth_1_best_op": None,
        "depth_2_support_solved": False,
        "depth_2_query_exact": 0.0,
        "depth_2_best_ops": None,
        "depth_3_support_solved": False,
        "depth_3_query_exact": 0.0,
        "depth_3_best_ops": None,
        "depth_3_timeout": False,
        "per_cell_coverage": 0.0,
        "best_depth": None,
        "best_query_exact": 0.0,
    }

    op_names = [name for name, _ in library]
    op_fns   = [fn   for _, fn   in library]
    n_ops = len(op_fns)

    # -----------------------------------------------------------------------
    # Precompute: for each op, apply to each support state and cache
    # (result_state, rendered_grid, match_bool)
    # -----------------------------------------------------------------------
    support_op_results = []  # [op_idx] -> list of (result_state, rendered_grid, match_bool)
    for fn in op_fns:
        op_res = []
        for state, target in zip(support_states, support_targets):
            result_state = fn(state)
            eH, eW = target.shape
            grid = render_state(result_state, eH, eW)
            match = grids_equal(grid, target)
            op_res.append((result_state, grid, match))
        support_op_results.append(op_res)

    # -----------------------------------------------------------------------
    # DEPTH 1
    # -----------------------------------------------------------------------
    depth1_solved = False
    depth1_best_op = None
    depth1_best_qe = 0.0

    for i, (name, fn) in enumerate(library):
        if all(op_res[2] for op_res in support_op_results[i]):
            qe = query_exact_fraction(fn, query_states, query_targets)
            if not depth1_solved or qe > depth1_best_qe:
                depth1_best_op = name
                depth1_best_qe = qe
            depth1_solved = True

    result["depth_1_support_solved"] = depth1_solved
    result["depth_1_query_exact"] = depth1_best_qe
    result["depth_1_best_op"] = depth1_best_op

    if depth1_solved:
        if depth1_best_qe >= 1.0:
            result["best_depth"] = 1
            result["best_query_exact"] = depth1_best_qe
            print(f"  *** SOLVED *** depth=1 op={depth1_best_op} query={depth1_best_qe:.3f}")
        else:
            print(f"  depth1: support solved, query={depth1_best_qe:.3f} op={depth1_best_op}")
    else:
        print(f"  depth1: no hit")
    sys.stdout.flush()

    # -----------------------------------------------------------------------
    # Per-cell coverage
    # -----------------------------------------------------------------------
    if n_support_actual > 0:
        out_shape = support_targets[0].shape
        total_cells = out_shape[0] * out_shape[1]
        consistent_cells = 0

        if all(t.shape == out_shape for t in support_targets):
            for r in range(out_shape[0]):
                for c in range(out_shape[1]):
                    for i in range(n_ops):
                        consistent = True
                        for s_idx, target in enumerate(support_targets):
                            grid = support_op_results[i][s_idx][1]
                            if grid.shape != out_shape or grid[r, c] != target[r, c]:
                                consistent = False
                                break
                        if consistent:
                            consistent_cells += 1
                            break

        result["per_cell_coverage"] = consistent_cells / total_cells if total_cells > 0 else 0.0

    # -----------------------------------------------------------------------
    # DEPTH 2
    # -----------------------------------------------------------------------
    # viable_first: ops whose intermediate result on support[0] has shape == input H,W OR output H,W
    input_HW_set = set()
    output_HW_set = set()
    for state, target in zip(support_states, support_targets):
        _, H_in, W_in = state
        H_out, W_out = target.shape
        input_HW_set.add((H_in, W_in))
        output_HW_set.add((H_out, W_out))
    useful_HW = input_HW_set | output_HW_set

    viable_first = []
    for i in range(n_ops):
        # Check intermediate result on support[0]
        inter_state = support_op_results[i][0][0]
        _, iH, iW = inter_state
        if (iH, iW) in useful_HW:
            viable_first.append(i)

    depth2_solved = False
    depth2_best_ops = None
    depth2_best_qe = 0.0

    for i in viable_first:
        fn_i = op_fns[i]
        intermediates_i = [support_op_results[i][s_idx][0] for s_idx in range(n_support_actual)]

        for j in range(n_ops):
            fn_j = op_fns[j]
            match_all = True
            for s_idx, target in enumerate(support_targets):
                inter = intermediates_i[s_idx]
                result_state = fn_j(inter)
                eH, eW = target.shape
                grid = render_state(result_state, eH, eW)
                if not grids_equal(grid, target):
                    match_all = False
                    break

            if match_all:
                def composed2(st, _i=i, _j=j):
                    return op_fns[_j](op_fns[_i](st))
                qe = query_exact_fraction(composed2, query_states, query_targets)
                if not depth2_solved or qe > depth2_best_qe:
                    depth2_best_ops = [op_names[i], op_names[j]]
                    depth2_best_qe = qe
                depth2_solved = True

    result["depth_2_support_solved"] = depth2_solved
    result["depth_2_query_exact"] = depth2_best_qe
    result["depth_2_best_ops"] = depth2_best_ops

    if depth2_solved and depth2_best_qe >= 1.0 and result["best_depth"] is None:
        result["best_depth"] = 2
        result["best_query_exact"] = depth2_best_qe
        print(f"  *** SOLVED *** depth=2 ops={depth2_best_ops} query={depth2_best_qe:.3f}")
    elif depth2_solved:
        print(f"  depth2: support solved, query={depth2_best_qe:.3f} ops={depth2_best_ops}")
    else:
        print(f"  depth2: no hit")
    sys.stdout.flush()

    # -----------------------------------------------------------------------
    # DEPTH 3 (only if not fully solved yet)
    # -----------------------------------------------------------------------
    already_solved = (depth1_solved and depth1_best_qe >= 1.0) or (depth2_solved and depth2_best_qe >= 1.0)

    depth3_solved = False
    depth3_best_ops = None
    depth3_best_qe = 0.0
    depth3_timeout = False

    if not already_solved:
        t_start = time.time()
        TIME_LIMIT = 90.0

        # Top 30 first ops by cell match score on support[0]
        target0 = support_targets[0]
        cell_scores = []
        for i in range(n_ops):
            grid = support_op_results[i][0][1]
            score = count_matching_cells(grid, target0)
            cell_scores.append((score, i))
        cell_scores.sort(reverse=True)

        viable_first_set = set(viable_first)
        top30_first = [i for _, i in cell_scores if i in viable_first_set][:30]

        outer_break = False
        for i in top30_first:
            if outer_break:
                break
            fn_i = op_fns[i]
            intermediates_i = [support_op_results[i][s_idx][0] for s_idx in range(n_support_actual)]

            # Score second ops by cell match on support[0] after applying first op
            inter0 = intermediates_i[0]
            cell_scores_j = []
            for j in range(n_ops):
                res_state = op_fns[j](inter0)
                eH, eW = target0.shape
                grid = render_state(res_state, eH, eW)
                score = count_matching_cells(grid, target0)
                cell_scores_j.append((score, j))
            cell_scores_j.sort(reverse=True)
            top30_second = [j for _, j in cell_scores_j[:30]]

            for j in top30_second:
                if outer_break:
                    break
                fn_j = op_fns[j]
                intermediates_j = []
                for arr in intermediates_i:
                    intermediates_j.append(fn_j(arr))

                for k in range(n_ops):
                    if time.time() - t_start > TIME_LIMIT:
                        depth3_timeout = True
                        outer_break = True
                        break
                    fn_k = op_fns[k]
                    match_all = True
                    for s_idx, target in enumerate(support_targets):
                        result_state = fn_k(intermediates_j[s_idx])
                        eH, eW = target.shape
                        grid = render_state(result_state, eH, eW)
                        if not grids_equal(grid, target):
                            match_all = False
                            break
                    if match_all:
                        def composed3(st, _i=i, _j=j, _k=k):
                            return op_fns[_k](op_fns[_j](op_fns[_i](st)))
                        qe = query_exact_fraction(composed3, query_states, query_targets)
                        if not depth3_solved or qe > depth3_best_qe:
                            depth3_best_ops = [op_names[i], op_names[j], op_names[k]]
                            depth3_best_qe = qe
                        depth3_solved = True

    result["depth_3_support_solved"] = depth3_solved
    result["depth_3_query_exact"] = depth3_best_qe
    result["depth_3_best_ops"] = depth3_best_ops
    result["depth_3_timeout"] = depth3_timeout

    if depth3_solved and depth3_best_qe >= 1.0 and result["best_depth"] is None:
        result["best_depth"] = 3
        result["best_query_exact"] = depth3_best_qe
        print(f"  *** SOLVED *** depth=3 ops={depth3_best_ops} query={depth3_best_qe:.3f}")
    elif depth3_solved:
        print(f"  depth3: support solved, query={depth3_best_qe:.3f} timeout={depth3_timeout}")
    else:
        print(f"  depth3: no hit (timeout={depth3_timeout})")
    sys.stdout.flush()

    print(f"  per_cell_coverage: {result['per_cell_coverage']:.3f}")
    sys.stdout.flush()

    # Update best_query_exact for partial solves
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

    solved_d1_full = sum(
        1 for r in results
        if r['depth_1_support_solved'] and r['depth_1_query_exact'] >= 1.0
    )
    solved_d1_support = sum(1 for r in results if r['depth_1_support_solved'])
    solved_d2_full = sum(
        1 for r in results
        if (r['depth_1_support_solved'] and r['depth_1_query_exact'] >= 1.0) or
           (r['depth_2_support_solved'] and r['depth_2_query_exact'] >= 1.0)
    )
    solved_d3_full = sum(
        1 for r in results
        if (r['depth_1_support_solved'] and r['depth_1_query_exact'] >= 1.0) or
           (r['depth_2_support_solved'] and r['depth_2_query_exact'] >= 1.0) or
           (r['depth_3_support_solved'] and r['depth_3_query_exact'] >= 1.0)
    )
    partial = sum(
        1 for r in results
        if r['best_depth'] is not None and r['best_query_exact'] < 1.0 and
        any([r['depth_1_support_solved'], r['depth_2_support_solved'], r['depth_3_support_solved']])
    )
    mean_per_cell = float(np.mean([r['per_cell_coverage'] for r in results]))

    op_counter = Counter()
    for r in results:
        if r['depth_1_support_solved'] and r['depth_1_best_op']:
            op_counter[r['depth_1_best_op']] += 1
    top10_ops = [op for op, _ in op_counter.most_common(10)]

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
        "partial_support_only": partial,
        "mean_per_cell_coverage": round(mean_per_cell, 4),
        "top10_single_ops": top10_ops,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=== EXP 2: Object-level basis test ===")
    sys.stdout.flush()

    with open(DATA_PATH) as f:
        all_puzzles = json.load(f)

    library = build_library()
    print(f"Library size: {len(library)} ops")
    sys.stdout.flush()

    print(f"Running arc40 ({len(ARC40_IDS)} puzzles)...")
    sys.stdout.flush()

    results = []
    t0 = time.time()

    for idx, pid in enumerate(ARC40_IDS, start=1):
        if pid not in all_puzzles:
            print(f"[{idx}/{len(ARC40_IDS)}] {pid} SKIP (not found)")
            sys.stdout.flush()
            continue
        train_pairs = all_puzzles[pid]['train']
        res = solve_puzzle(pid, train_pairs, library, idx, len(ARC40_IDS))
        results.append(res)

    total_elapsed = time.time() - t0

    # Save results
    with open(os.path.join(OUT_DIR, "results_arc40.json"), "w") as f:
        json.dump(results, f, indent=2)

    summary = compute_summary(results)
    with open(os.path.join(OUT_DIR, "summary_arc40.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== arc40 SUMMARY ===")
    print(f"Total: {summary['total_puzzles']}")
    print(f"Solved (support+query) depth<=1: {summary['solved_depth1_support_and_query']} ({summary['solved_depth1_support_and_query_pct']}%)")
    print(f"Solved (support+query) depth<=2: {summary['solved_depth_le2_support_and_query']} ({summary['solved_depth_le2_pct']}%)")
    print(f"Solved (support+query) depth<=3: {summary['solved_depth_le3_support_and_query']} ({summary['solved_depth_le3_pct']}%)")
    print(f"Support-only solves: {summary['solved_depth1_support_only']}")
    print(f"Mean per-cell coverage: {summary['mean_per_cell_coverage']:.3f}")
    print(f"\nDone in {total_elapsed:.1f}s. Results saved to: {OUT_DIR}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
