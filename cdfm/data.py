"""
CDFM Data Pipeline
==================
Supports three data sources:
  1. RE-ARC    — 400 ARC-1 tasks, unlimited procedural (input, output) pairs per task
  2. ARC-1     — 400 kaggle training tasks + 400 eval tasks (official demo pairs)
  3. ARC-2     — 1000 kaggle training tasks + 120 eval tasks

Each training sample is a puzzle context:
  - k demo pairs  (input_i, output_i)
  - 1 test pair   (test_input, test_output)

The dataset returns raw (demos, test_input, test_output) tuples.
The collator handles bridge sampling and sequence construction.

Sequence format (flat, bidirectional):
  <demo> [d1_in] <grid> [d1_out]  <demo> [d2_in] <grid> [d2_out]  ...  <test> [x_in] <grid> [x_t]

Each grid [g] is unrolled row-major:
  cell(0,0) cell(0,1) ... cell(0,W-1) <row>  cell(1,0) ... <row>  ...  cell(H-1,W-1) <row>
  followed by <pad> rows to fill up to MAX_H rows of MAX_W cells each.

Outputs per batch element (all LongTensors of shape L):
  token_ids     — vocabulary indices
  region_ids    — which section each token belongs to (see Region enum)
  pos_row       — row index within its grid (-1 for separator/pad tokens)
  pos_col       — col index within its grid (-1 for separator/pad tokens)
  bridge_mask   — True at bridge-state positions (loss computed here)
  target_ids    — x_out color token at bridge positions, -100 elsewhere
  t             — float, bridge time for this sample
  attn_mask     — True for real tokens (False for sequence-level padding)
"""

import json
import os
import sys
import random
from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

class Vocab:
    PAD   = 0   # sequence-level padding (outside grid)
    MASK  = 1   # bridge mask token (x_hat_0 for cells not yet flipped)
    # colors: color c  →  token c + 2   (so color 0 → 2, color 9 → 11)
    COLOR_OFFSET = 2
    ROW   = 12  # row delimiter within a grid
    GRID  = 13  # separator between input and output within a demo/test
    DEMO  = 14  # prefix before each demo pair
    TEST  = 15  # prefix before test pair
    SIZE  = 16

    @staticmethod
    def color(c: int) -> int:
        return c + Vocab.COLOR_OFFSET

    @staticmethod
    def is_color(tok: int) -> bool:
        return Vocab.COLOR_OFFSET <= tok < Vocab.COLOR_OFFSET + 10

    @staticmethod
    def token_to_color(tok: int) -> int:
        return tok - Vocab.COLOR_OFFSET


class Region(IntEnum):
    """Grid-region embedding index. Each token belongs to one region."""
    SEP       = 0   # separator tokens: <demo>, <grid>, <test>, <row>
    DEMO_IN   = 1   # demo input grid cells
    DEMO_OUT  = 2   # demo output grid cells
    TEST_IN   = 3   # test input grid cells
    BRIDGE    = 4   # bridge state cells (x_t)
    PAD_TOK   = 5   # sequence-level padding
    N_REGIONS = 6


# ---------------------------------------------------------------------------
# Grid constants
# ---------------------------------------------------------------------------

MAX_H = 32
MAX_W = 32

# ---------------------------------------------------------------------------
# Grid ↔ token utilities
# ---------------------------------------------------------------------------

def grid_to_numpy(grid) -> np.ndarray:
    """Convert list-of-lists or tuple-of-tuples grid to uint8 numpy (H, W)."""
    return np.array([[int(c) for c in row] for row in grid], dtype=np.uint8)


def tokenize_grid(grid_np: np.ndarray) -> Tuple[List[int], List[int], List[int]]:
    """
    Flatten a grid into token ids, row indices, col indices.
    Each row ends with a <row> token (pos -1, -1).
    Rows are padded to MAX_W with <pad> (pos -1, -1).
    Grid is padded to MAX_H rows.

    Returns:
        tokens  : list of token ids, length MAX_H * (MAX_W + 1)
        rows    : list of row indices (-1 for <row> and <pad> tokens)
        cols    : list of col indices (-1 for <row> and <pad> tokens)
    """
    H, W = grid_np.shape
    tokens, rows, cols = [], [], []

    for r in range(MAX_H):
        for c in range(MAX_W):
            if r < H and c < W:
                tokens.append(Vocab.color(int(grid_np[r, c])))
                rows.append(r)
                cols.append(c)
            else:
                tokens.append(Vocab.PAD)
                rows.append(-1)
                cols.append(-1)
        # <row> delimiter after every row (including padded rows)
        tokens.append(Vocab.ROW)
        rows.append(-1)
        cols.append(-1)

    return tokens, rows, cols


def grid_tokens_len() -> int:
    """Number of tokens for one grid: MAX_H rows × (MAX_W cells + 1 <row>)."""
    return MAX_H * (MAX_W + 1)   # 32 × 33 = 1056


def build_sequence(
    demos: List[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    bridge_state: np.ndarray,   # x_t, same shape as test output
) -> Tuple[List[int], List[int], List[int], List[int], List[bool], List[int]]:
    """
    Build the full flat sequence for one CDFM sample.

    Returns six parallel lists (all same length L):
        token_ids    : token indices
        region_ids   : Region enum values
        pos_rows     : row within grid (-1 for separators)
        pos_cols     : col within grid (-1 for separators)
        bridge_mask  : True at bridge-state positions
        target_ids   : x_out color token at bridge, -100 elsewhere
    """
    token_ids, region_ids, pos_rows, pos_cols = [], [], [], []
    bridge_mask: List[bool] = []
    target_ids: List[int] = []

    def _append(tok, region, row=-1, col=-1, is_bridge=False, target=-100):
        token_ids.append(tok)
        region_ids.append(int(region))
        pos_rows.append(row)
        pos_cols.append(col)
        bridge_mask.append(is_bridge)
        target_ids.append(target)

    def _append_grid(grid_np, region, is_bridge=False, target_np=None):
        toks, rows, cols = tokenize_grid(grid_np)
        H, W = grid_np.shape
        for i, (tok, r, c) in enumerate(zip(toks, rows, cols)):
            # bridge and target only for real (non-pad) grid cells
            real = (r >= 0 and c >= 0 and r < H and c < W)
            br = is_bridge and real
            tgt = (Vocab.color(int(target_np[r, c])) if (br and target_np is not None) else -100)
            _append(tok, region, r, c, br, tgt)

    # --- demo pairs ---
    for inp_np, out_np in demos:
        _append(Vocab.DEMO, Region.SEP)
        _append_grid(inp_np, Region.DEMO_IN)
        _append(Vocab.GRID, Region.SEP)
        _append_grid(out_np, Region.DEMO_OUT)

    # --- test pair ---
    _append(Vocab.TEST, Region.SEP)
    _append_grid(test_input, Region.TEST_IN)
    _append(Vocab.GRID, Region.SEP)
    _append_grid(bridge_state, Region.BRIDGE, is_bridge=True, target_np=bridge_state)

    return token_ids, region_ids, pos_rows, pos_cols, bridge_mask, target_ids


# ---------------------------------------------------------------------------
# Bridge sampling
# ---------------------------------------------------------------------------

def embed_into_output_shape(test_input: np.ndarray, h_out: int, w_out: int) -> np.ndarray:
    """
    Construct x_hat_0: the source for the bridge.
    Places test_input in the top-left of a (h_out, w_out) grid.
    Cells outside test_input shape get MASK token value (encoded as 255 here;
    the tokenizer will map them to Vocab.MASK).
    """
    MASK_VAL = 255
    x_hat = np.full((h_out, w_out), MASK_VAL, dtype=np.uint8)
    h_in, w_in = test_input.shape
    h_copy = min(h_in, h_out)
    w_copy = min(w_in, w_out)
    x_hat[:h_copy, :w_copy] = test_input[:h_copy, :w_copy]
    return x_hat


def sample_bridge(x_hat_0: np.ndarray, x_out: np.ndarray, t: float) -> np.ndarray:
    """
    Sample bridge state x_t from the closed-form discrete bridge.
    Each cell independently:
        x_t[i] = x_out[i]   with prob t
        x_t[i] = x_hat_0[i] with prob (1-t)

    Handles MASK_VAL (255) cells: they stay as 255 if not flipped.
    The tokenizer turns 255 → Vocab.MASK.
    """
    flip = np.random.random(x_hat_0.shape) < t
    return np.where(flip, x_out, x_hat_0).astype(np.uint8)


def tokenize_bridge_grid(grid_np: np.ndarray) -> Tuple[List[int], List[int], List[int]]:
    """
    Like tokenize_grid but maps MASK_VAL (255) cells to Vocab.MASK.
    Used for the bridge state.
    """
    MASK_VAL = 255
    H, W = grid_np.shape
    tokens, rows, cols = [], [], []
    for r in range(MAX_H):
        for c in range(MAX_W):
            if r < H and c < W:
                v = int(grid_np[r, c])
                tok = Vocab.MASK if v == MASK_VAL else Vocab.color(v)
                tokens.append(tok)
                rows.append(r)
                cols.append(c)
            else:
                tokens.append(Vocab.PAD)
                rows.append(-1)
                cols.append(-1)
        tokens.append(Vocab.ROW)
        rows.append(-1)
        cols.append(-1)
    return tokens, rows, cols


def build_sequence_with_bridge(
    demos: List[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    x_hat_0: np.ndarray,
    x_t: np.ndarray,
    x_out: np.ndarray,
) -> Tuple[List[int], List[int], List[int], List[int], List[bool], List[int]]:
    """
    Full sequence builder that uses the bridge state x_t for the last grid
    and sets targets to x_out (color tokens) at bridge-state real cell positions.

    The bridge state grid uses MASK_VAL→Vocab.MASK mapping.
    """
    token_ids, region_ids, pos_rows, pos_cols = [], [], [], []
    bridge_mask: List[bool] = []
    target_ids: List[int] = []

    def _append(tok, region, row=-1, col=-1, is_bridge=False, target=-100):
        token_ids.append(tok)
        region_ids.append(int(region))
        pos_rows.append(row)
        pos_cols.append(col)
        bridge_mask.append(is_bridge)
        target_ids.append(target)

    def _append_grid_normal(grid_np, region):
        toks, rows, cols = tokenize_grid(grid_np)
        for tok, r, c in zip(toks, rows, cols):
            _append(tok, region, r, c, False, -100)

    def _append_bridge_grid(xt_np, xout_np, h_out, w_out):
        toks, rows, cols = tokenize_bridge_grid(xt_np)
        for tok, r, c in zip(toks, rows, cols):
            real = (r >= 0 and c >= 0 and r < h_out and c < w_out)
            tgt = Vocab.color(int(xout_np[r, c])) if real else -100
            _append(tok, Region.BRIDGE, r, c, real, tgt)

    h_out, w_out = x_out.shape

    for inp_np, out_np in demos:
        _append(Vocab.DEMO, Region.SEP)
        _append_grid_normal(inp_np, Region.DEMO_IN)
        _append(Vocab.GRID, Region.SEP)
        _append_grid_normal(out_np, Region.DEMO_OUT)

    _append(Vocab.TEST, Region.SEP)
    _append_grid_normal(test_input, Region.TEST_IN)
    _append(Vocab.GRID, Region.SEP)
    _append_bridge_grid(x_t, x_out, h_out, w_out)

    return token_ids, region_ids, pos_rows, pos_cols, bridge_mask, target_ids


# ---------------------------------------------------------------------------
# Inference batch builder  (bypasses bridge sampling — x_t provided directly)
# ---------------------------------------------------------------------------

def make_inference_batch(
    demos: List[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    x_hat_0: np.ndarray,
    x_t: np.ndarray,            # current bridge state (cells at source or flipped)
    t: float,
    device: 'torch.device',
) -> 'CDFMBatch':
    """
    Build a single-sample CDFMBatch for one inference step.
    x_out is unknown, so target_ids are all -100 (loss not computed at inference).
    """
    import torch
    h_out, w_out = x_t.shape

    toks, regions, rows, cols, bmask, _ = build_sequence_with_bridge(
        demos, test_input, x_hat_0, x_t, x_t   # x_t as dummy target (targets unused)
    )
    # override targets to -100 (inference — no loss)
    targets = [-100] * len(toks)
    L = len(toks)

    return CDFMBatch(
        token_ids   = torch.tensor(toks,    dtype=torch.long).unsqueeze(0).to(device),
        region_ids  = torch.tensor(regions, dtype=torch.long).unsqueeze(0).to(device),
        pos_row     = torch.tensor(rows,    dtype=torch.long).unsqueeze(0).to(device),
        pos_col     = torch.tensor(cols,    dtype=torch.long).unsqueeze(0).to(device),
        bridge_mask = torch.tensor(bmask,   dtype=torch.bool).unsqueeze(0).to(device),
        target_ids  = torch.tensor(targets, dtype=torch.long).unsqueeze(0).to(device),
        attn_mask   = torch.ones(1, L,      dtype=torch.bool).to(device),
        t           = torch.tensor([t],     dtype=torch.float).to(device),
    )


def decode_predictions_to_grid(
    preds: 'torch.Tensor',       # (L,) token ids, -1 at non-bridge
    bridge_mask: 'torch.Tensor', # (L,) bool
    pos_row: 'torch.Tensor',     # (L,)
    pos_col: 'torch.Tensor',     # (L,)
    h_out: int,
    w_out: int,
) -> np.ndarray:
    """
    Decode model predictions at bridge positions back to a (h_out, w_out) color grid.
    Non-color predictions (e.g. if model outputs a separator token) are mapped to 0.
    """
    grid = np.zeros((h_out, w_out), dtype=np.uint8)
    bm   = bridge_mask.cpu().numpy()
    pr   = pos_row.cpu().numpy()
    pc   = pos_col.cpu().numpy()
    pd   = preds.cpu().numpy()
    for i in range(len(pd)):
        if bm[i] and 0 <= pr[i] < h_out and 0 <= pc[i] < w_out:
            tok = int(pd[i])
            grid[pr[i], pc[i]] = Vocab.token_to_color(tok) if Vocab.is_color(tok) else 0
    return grid


# ---------------------------------------------------------------------------
# Augmentations
# ---------------------------------------------------------------------------

def apply_dihedral(grid: np.ndarray, k: int) -> np.ndarray:
    """Apply one of 8 dihedral transforms. k in 0..7."""
    g = grid.copy()
    if k >= 4:
        g = np.fliplr(g)
        k -= 4
    return np.rot90(g, k)


def apply_color_perm(grid: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Apply color permutation. perm[old_color] = new_color."""
    return perm[grid.astype(np.int32)].astype(np.uint8)


def augment_puzzle(
    demos: List[Tuple[np.ndarray, np.ndarray]],
    test_input: np.ndarray,
    test_output: np.ndarray,
    do_dihedral: bool = True,
    do_color_perm: bool = True,
    do_demo_shuffle: bool = True,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """Apply augmentations consistently across all grids in a puzzle."""
    dih_k = random.randint(0, 7) if do_dihedral else 0
    perm = np.random.permutation(10).astype(np.uint8) if do_color_perm else np.arange(10, dtype=np.uint8)

    def transform(g: np.ndarray) -> np.ndarray:
        g = apply_dihedral(g, dih_k)
        g = apply_color_perm(g, perm)
        return g

    aug_demos = [(transform(inp), transform(out)) for inp, out in demos]
    if do_demo_shuffle:
        random.shuffle(aug_demos)
    return aug_demos, transform(test_input), transform(test_output)


# ---------------------------------------------------------------------------
# RE-ARC Dataset
# ---------------------------------------------------------------------------

class REARCDataset(Dataset):
    """
    Generates training samples on-the-fly from RE-ARC generators.
    Each __getitem__ call samples a random task and generates n_demos+1
    (input, output) pairs from that task's generator.

    Args:
        rearc_dir   : path to re-arc/ directory (must contain generators.py)
        n_demos     : number of demo pairs per sample (spec §6.0: start with 1)
        n_samples   : virtual dataset length (each index generates fresh data)
        diff_lb/ub  : difficulty range for generators
        augment     : apply dihedral + color perm + demo shuffle
    """
    def __init__(
        self,
        rearc_dir: str,
        n_demos: int = 1,
        n_samples: int = 100_000,
        diff_lb: float = 0.0,
        diff_ub: float = 1.0,
        augment: bool = True,
    ):
        self.n_demos  = n_demos
        self.n_samples = n_samples
        self.diff_lb  = diff_lb
        self.diff_ub  = diff_ub
        self.augment  = augment

        # load generators from re-arc repo
        if rearc_dir not in sys.path:
            sys.path.insert(0, rearc_dir)
        from main import get_generators  # type: ignore
        self.generators = get_generators()
        self.task_ids   = list(self.generators.keys())
        print(f"[REARCDataset] Loaded {len(self.task_ids)} generators. "
              f"n_demos={n_demos}, n_samples={n_samples}")

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, _idx: int) -> dict:
        # retry loop: generator may fail on edge-case difficulty settings
        for _ in range(20):
            try:
                task_id = random.choice(self.task_ids)
                gen     = self.generators[task_id]
                pairs   = [gen(self.diff_lb, self.diff_ub) for _ in range(self.n_demos + 1)]
                demos   = [(grid_to_numpy(p['input']), grid_to_numpy(p['output'])) for p in pairs[:-1]]
                test_in = grid_to_numpy(pairs[-1]['input'])
                test_out= grid_to_numpy(pairs[-1]['output'])

                if self.augment:
                    demos, test_in, test_out = augment_puzzle(demos, test_in, test_out)

                return {'demos': demos, 'test_input': test_in, 'test_output': test_out,
                        'task_id': task_id, 'source': 'rearc'}
            except Exception:
                continue
        raise RuntimeError(f"RE-ARC generator failed 20 times in a row.")


# ---------------------------------------------------------------------------
# ARC Kaggle Dataset
# ---------------------------------------------------------------------------

class ARCKaggleDataset(Dataset):
    """
    Dataset over ARC-AGI-1 or ARC-AGI-2 official Kaggle files.
    Each task's train pairs are used as the demo pool; we sample n_demos
    from them and use one remaining pair as the test pair.
    Tasks with fewer than n_demos+1 train pairs are skipped.

    For evaluation: set eval_mode=True to use the official test input
    and test output (from solutions file). In eval mode the dataset
    returns one item per task (no bridge sampling — handled separately).

    Args:
        challenges_path : path to arc-agi_training_challenges.json (or eval)
        solutions_path  : path to corresponding solutions .json (optional)
        n_demos         : number of demo pairs per sample
        augment         : apply augmentations (train only; False for eval)
        eval_mode       : if True, use official test input/output directly
        repeat          : how many times to repeat the dataset per epoch
                          (to increase variety from demo subsampling)
    """
    def __init__(
        self,
        challenges_path: str,
        solutions_path: Optional[str] = None,
        n_demos: int = 1,
        augment: bool = True,
        eval_mode: bool = False,
        repeat: int = 10,
    ):
        self.n_demos   = n_demos
        self.augment   = augment
        self.eval_mode = eval_mode
        self.repeat    = repeat

        with open(challenges_path) as f:
            challenges = json.load(f)

        solutions = {}
        if solutions_path and os.path.exists(solutions_path):
            with open(solutions_path) as f:
                solutions = json.load(f)

        self.tasks = []
        skipped = 0
        for tid, task in challenges.items():
            train_pairs = task.get('train', [])
            test_pairs  = task.get('test', [])

            if eval_mode:
                # eval: use all train pairs as demos, official test as target
                if not test_pairs:
                    skipped += 1; continue
                sol = solutions.get(tid)
                if sol is None:
                    skipped += 1; continue
                demos = [(grid_to_numpy(p['input']), grid_to_numpy(p['output']))
                         for p in train_pairs]
                test_in  = grid_to_numpy(test_pairs[0]['input'])
                test_out = grid_to_numpy(sol[0])
                self.tasks.append({
                    'task_id': tid,
                    'demos':   demos,
                    'test_input':  test_in,
                    'test_output': test_out,
                })
            else:
                # train: need at least n_demos+1 train pairs to sample from
                if len(train_pairs) < n_demos + 1:
                    skipped += 1; continue
                self.tasks.append({
                    'task_id':    tid,
                    'train_pairs': train_pairs,
                })

        tag = 'eval' if eval_mode else 'train'
        print(f"[ARCKaggleDataset] {tag}: {len(self.tasks)} tasks loaded, "
              f"{skipped} skipped. source={os.path.basename(challenges_path)}")

    def __len__(self) -> int:
        return len(self.tasks) * (1 if self.eval_mode else self.repeat)

    def __getitem__(self, idx: int) -> dict:
        task = self.tasks[idx % len(self.tasks)]

        if self.eval_mode:
            demos    = task['demos'][-self.n_demos:] if len(task['demos']) >= self.n_demos else task['demos']
            test_in  = task['test_input']
            test_out = task['test_output']
        else:
            pairs = task['train_pairs']
            chosen = random.sample(range(len(pairs)), self.n_demos + 1)
            demo_idx, test_idx = chosen[:-1], chosen[-1]
            demos   = [(grid_to_numpy(pairs[i]['input']),
                        grid_to_numpy(pairs[i]['output'])) for i in demo_idx]
            test_in  = grid_to_numpy(pairs[test_idx]['input'])
            test_out = grid_to_numpy(pairs[test_idx]['output'])

        if self.augment and not self.eval_mode:
            demos, test_in, test_out = augment_puzzle(demos, test_in, test_out)

        return {'demos': demos, 'test_input': test_in, 'test_output': test_out,
                'task_id': task['task_id'], 'source': 'kaggle'}


# ---------------------------------------------------------------------------
# Collator: bridge sampling + sequence building + batching
# ---------------------------------------------------------------------------

@dataclass
class CDFMBatch:
    token_ids:   torch.Tensor   # (B, L) long
    region_ids:  torch.Tensor   # (B, L) long
    pos_row:     torch.Tensor   # (B, L) long  (-1 for non-grid)
    pos_col:     torch.Tensor   # (B, L) long  (-1 for non-grid)
    bridge_mask: torch.Tensor   # (B, L) bool
    target_ids:  torch.Tensor   # (B, L) long  (-100 at non-bridge)
    attn_mask:   torch.Tensor   # (B, L) bool  (True = real token)
    t:           torch.Tensor   # (B,)   float


class CDFMCollator:
    """
    Collates a list of raw samples into a CDFMBatch.
    Handles:
      - bridge sampling (sample t, construct x_hat_0, sample x_t)
      - sequence building (tokenize + flatten into full sequence)
      - variable-length padding to max L in batch
    """
    def __init__(self, t_min: float = 0.0, t_max: float = 1.0):
        self.t_min = t_min
        self.t_max = t_max

    def __call__(self, samples: List[dict]) -> CDFMBatch:
        all_seqs = []

        for s in samples:
            demos    = s['demos']
            test_in  = s['test_input']
            test_out = s['test_output']

            # sample bridge time (np.random for single PRNG source)
            t = float(np.random.uniform(self.t_min, self.t_max))

            # construct x_hat_0 (source of bridge)
            h_out, w_out = test_out.shape
            x_hat_0 = embed_into_output_shape(test_in, h_out, w_out)

            # sample bridge state x_t
            x_t = sample_bridge(x_hat_0, test_out, t)

            # build flat sequence
            toks, regions, rows, cols, bmask, targets = build_sequence_with_bridge(
                demos, test_in, x_hat_0, x_t, test_out
            )

            all_seqs.append({
                'token_ids':   toks,
                'region_ids':  regions,
                'pos_row':     rows,
                'pos_col':     cols,
                'bridge_mask': bmask,
                'target_ids':  targets,
                't':           t,
            })

        # pad to max length in batch
        L_max = max(len(s['token_ids']) for s in all_seqs)
        B = len(all_seqs)

        token_ids   = torch.full((B, L_max), Vocab.PAD,        dtype=torch.long)
        region_ids  = torch.full((B, L_max), Region.PAD_TOK,   dtype=torch.long)
        pos_row     = torch.full((B, L_max), -1,               dtype=torch.long)
        pos_col     = torch.full((B, L_max), -1,               dtype=torch.long)
        bridge_mask = torch.zeros((B, L_max),                  dtype=torch.bool)
        target_ids  = torch.full((B, L_max), -100,             dtype=torch.long)
        attn_mask   = torch.zeros((B, L_max),                  dtype=torch.bool)
        t_vec       = torch.zeros(B,                           dtype=torch.float)

        for i, s in enumerate(all_seqs):
            L = len(s['token_ids'])
            token_ids[i, :L]   = torch.tensor(s['token_ids'],   dtype=torch.long)
            region_ids[i, :L]  = torch.tensor(s['region_ids'],  dtype=torch.long)
            pos_row[i, :L]     = torch.tensor(s['pos_row'],     dtype=torch.long)
            pos_col[i, :L]     = torch.tensor(s['pos_col'],     dtype=torch.long)
            bridge_mask[i, :L] = torch.tensor(s['bridge_mask'], dtype=torch.bool)
            target_ids[i, :L]  = torch.tensor(s['target_ids'],  dtype=torch.long)
            attn_mask[i, :L]   = True
            t_vec[i]           = s['t']

        return CDFMBatch(
            token_ids=token_ids, region_ids=region_ids,
            pos_row=pos_row, pos_col=pos_col,
            bridge_mask=bridge_mask, target_ids=target_ids,
            attn_mask=attn_mask, t=t_vec,
        )


# ---------------------------------------------------------------------------
# Convenience: build_dataloader
# ---------------------------------------------------------------------------

def build_dataloader(
    source: str,                   # 'rearc' | 'arc1_train' | 'arc2_train' | 'arc1_eval' | 'arc2_eval'
    project_root: str,
    n_demos: int = 1,
    batch_size: int = 32,
    num_workers: int = 4,
    augment: bool = True,
    n_rearc_samples: int = 100_000,
    diff_lb: float = 0.0,
    diff_ub: float = 1.0,
    repeat: int = 20,
) -> DataLoader:
    """
    Build a DataLoader for CDFM training or evaluation.

    source options:
        'rearc'      — RE-ARC procedural generators (unlimited, train only)
        'arc1_train' — ARC-AGI-1 training challenges (400 tasks)
        'arc1_eval'  — ARC-AGI-1 evaluation challenges (400 tasks, eval mode)
        'arc2_train' — ARC-AGI-2 training challenges (1000 tasks)
        'arc2_eval'  — ARC-AGI-2 evaluation challenges (120 tasks, eval mode)
    """
    kaggle = os.path.join(project_root, 'kaggle', 'combined')

    SOURCE_MAP = {
        'rearc':      (None, None, False),
        'arc1_train': ('arc-agi_training_challenges.json',  'arc-agi_training_solutions.json',  False),
        'arc1_eval':  ('arc-agi_evaluation_challenges.json','arc-agi_evaluation_solutions.json', True),
        'arc2_train': ('arc-agi_training2_challenges.json', 'arc-agi_training2_solutions.json',  False),
        'arc2_eval':  ('arc-agi_evaluation2_challenges.json','arc-agi_evaluation2_solutions.json',True),
    }

    if source not in SOURCE_MAP:
        raise ValueError(f"Unknown source '{source}'. Choose from: {list(SOURCE_MAP)}")

    chall_file, sol_file, eval_mode = SOURCE_MAP[source]

    if source == 'rearc':
        dataset = REARCDataset(
            rearc_dir=os.path.join(project_root, 're-arc'),
            n_demos=n_demos,
            n_samples=n_rearc_samples,
            diff_lb=diff_lb,
            diff_ub=diff_ub,
            augment=augment,
        )
    else:
        dataset = ARCKaggleDataset(
            challenges_path=os.path.join(kaggle, chall_file),
            solutions_path=os.path.join(kaggle, sol_file) if sol_file else None,
            n_demos=n_demos,
            augment=augment and not eval_mode,
            eval_mode=eval_mode,
            repeat=repeat,
        )

    collator = CDFMCollator()

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=not eval_mode,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
        drop_last=not eval_mode,
    )


# ---------------------------------------------------------------------------
# Sequence length reference
# ---------------------------------------------------------------------------

def max_sequence_length(n_demos: int) -> int:
    """
    Upper bound on sequence length for n_demos at MAX_H × MAX_W grids.
    n_demo_pairs = n_demos (demo) + 1 (test) = n_demos + 1
    Each pair has 2 grids + 2 separator tokens (<demo>/<test> + <grid>).
    Each grid has MAX_H × (MAX_W + 1) tokens.
    """
    n_pairs = n_demos + 1
    tokens_per_grid = MAX_H * (MAX_W + 1)   # 1056
    separators = n_pairs * 2                 # <demo>/<test> + <grid> per pair
    return n_pairs * 2 * tokens_per_grid + separators


if __name__ == '__main__':
    # Quick smoke test
    import pathlib
    root = str(pathlib.Path(__file__).parent.parent)

    print(f"Sequence length (k=1 demo): {max_sequence_length(1):,} tokens")
    print(f"Sequence length (k=3 demos): {max_sequence_length(3):,} tokens")

    print("\n--- Testing RE-ARC dataset ---")
    ds = REARCDataset(rearc_dir=os.path.join(root, 're-arc'), n_demos=1, n_samples=10)
    sample = ds[0]
    print(f"task_id: {sample['task_id']}")
    print(f"n_demos: {len(sample['demos'])}")
    print(f"demo[0] input shape:  {sample['demos'][0][0].shape}")
    print(f"demo[0] output shape: {sample['demos'][0][1].shape}")
    print(f"test_input shape:     {sample['test_input'].shape}")
    print(f"test_output shape:    {sample['test_output'].shape}")

    print("\n--- Testing collator ---")
    collator = CDFMCollator()
    batch = collator([ds[i] for i in range(4)])
    print(f"token_ids shape:   {batch.token_ids.shape}")
    print(f"region_ids shape:  {batch.region_ids.shape}")
    print(f"bridge_mask shape: {batch.bridge_mask.shape}")
    print(f"target_ids shape:  {batch.target_ids.shape}")
    print(f"attn_mask shape:   {batch.attn_mask.shape}")
    print(f"t: {batch.t}")
    print(f"bridge cells per sample: {batch.bridge_mask.sum(dim=1).tolist()}")
    print(f"Unique region_ids: {batch.region_ids.unique().tolist()}")

    print("\n--- Testing ARC-1 Kaggle dataset ---")
    ds2 = ARCKaggleDataset(
        challenges_path=os.path.join(root, 'kaggle/combined/arc-agi_training_challenges.json'),
        solutions_path=os.path.join(root, 'kaggle/combined/arc-agi_training_solutions.json'),
        n_demos=1, augment=False, eval_mode=False, repeat=1,
    )
    s2 = ds2[0]
    print(f"task_id: {s2['task_id']}, test_input: {s2['test_input'].shape}, test_output: {s2['test_output'].shape}")

    print("\n--- build_dataloader smoke test ---")
    loader = build_dataloader('arc1_train', root, n_demos=1, batch_size=4, num_workers=0, repeat=1)
    batch2 = next(iter(loader))
    print(f"Batch token_ids: {batch2.token_ids.shape}, t: {batch2.t}")

    print("\nAll smoke tests passed.")
