"""
EXP C v6b: THINK Token Compression Test
========================================
De-risking experiment for Phase 2. Tests whether THINK tokens can learn to compress
removed demo information via verification loss.

Stage 0: Reproduce v6 — bidirectional transformer, RoPE, all demos visible, masked
         parallel prediction on test output. Train 50K steps until 100% exact. Save
         checkpoint.

Stage 1: Load Stage 0 weights. Remove last min(2, n_demos-1) demo pairs from the
         visible context (replace demo_out with VERIFY_MASK tokens). Insert K=16
         THINK tokens after test_in|SEP. Add verification loss (λ=0.5) on
         VERIFY_MASK positions. Train 30K steps. T=1 (no iterative refinement).

Question: can THINK tokens learn to compress removed demo information?
Pass criterion: test exact > 30% (any meaningful recovery from demo removal).
Also track: verification exact (are THINK tokens actually reconstructing removed demos?)
            attention weights from THINK tokens to each sequence region.

Vocab (14 tokens):
  0-9: color tokens
  10:  SEP       — demo pair / section separator
  11:  MASK      — test output + verify mask positions
  12:  PAD       — dynamic padding (not in input during eval/analysis)
  13:  THINK_ID  — THINK token type marker

Sequence formats:
  Stage 0: [demo_in|SEP|demo_out|SEP|...|test_in|MASK×N]
  Stage 1: [demo_in_i|SEP|demo_out_i|SEP|...]    <- n_keep visible demos
           [demo_in_j|SEP|MASK×M|SEP|...]         <- n_remove removed demos (demo_out masked)
           [test_in|SEP|THINK×K|MASK×N]           <- test + THINK tokens

Output directory: analysis/results/expC_v6b/
  config.json, stage0_metrics.jsonl, stage0_per_puzzle.json,
  stage0_checkpoint.pt, stage1_metrics.jsonl, stage1_per_puzzle.json,
  stage1_attention.json
"""

import os, sys, math, random, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

# ─── CONFIG ───────────────────────────────────────────────────────────────────

DATA_PATH    = "data/arc40-1000aug/test_puzzles.json"
OUT_DIR      = "analysis/results/expC_v6b"

# Stage 0: reproduce v6
N_STAGE0_STEPS  = 50_000
LR_STAGE0       = 3e-4

# Stage 1: THINK + verification loss
N_STAGE1_STEPS  = 30_000
LR_STAGE1       = 1e-4
K_THINK         = 16        # number of THINK tokens
N_REMOVE        = 2         # demo pairs to remove (last N; capped at n_demos-1)
LAMBDA_VERIFY   = 0.5       # weight on verification loss

# Shared
EVAL_EVERY  = 1_000
DIAG_EVERY  = 5_000
BATCH_SIZE  = 8

# Model (identical to v6)
D_MODEL    = 256
N_HEADS    = 4
N_LAYERS   = 4
MLP_WIDTH  = 1024

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Vocabulary
SEP_ID     = 10
MASK_ID    = 11   # used for BOTH test output MASKs AND verify MASKs
PAD_ID     = 12
THINK_ID   = 13
VOCAB_SIZE = 14   # 0–13

LOG10 = math.log(10)  # 2.3026 — uniform distribution floor

# ─── DATA LOADING ─────────────────────────────────────────────────────────────

def load_puzzles(path):
    with open(path) as f:
        raw = json.load(f)
    puzzles = {}
    for name, data in raw.items():
        train_pairs = [
            (np.array(p["input"],  dtype=np.int8),
             np.array(p["output"], dtype=np.int8))
            for p in data["train"]
        ]
        test_pair = (
            np.array(data["test"][0]["input"],  dtype=np.int8),
            np.array(data["test"][0]["output"], dtype=np.int8),
        )
        puzzles[name] = {"train": train_pairs, "test": test_pair}
    return puzzles

def random_color_perm():
    p = list(range(10)); random.shuffle(p); return p

def apply_perm_grid(grid, perm):
    out = np.empty_like(grid)
    for c in range(10):
        out[grid == c] = perm[c]
    return out

# ─── SEQUENCE BUILDERS ────────────────────────────────────────────────────────

def make_stage0_sequence(puzzle, perm=None):
    """
    Stage 0: all demos visible, no THINK tokens.
    Format: [demo_in|SEP|demo_out|SEP|...|test_in|MASK×N]
    Labels: -100 everywhere except test MASK positions.
    """
    if perm is None:
        perm = list(range(10))
    tokens, labels = [], []
    for demo_in, demo_out in puzzle["train"]:
        d_in  = apply_perm_grid(demo_in,  perm).flatten().tolist()
        d_out = apply_perm_grid(demo_out, perm).flatten().tolist()
        tokens += d_in + [SEP_ID] + d_out + [SEP_ID]
        labels += [-100] * (len(d_in) + 1 + len(d_out) + 1)
    test_in, test_out = puzzle["test"]
    t_in  = apply_perm_grid(test_in,  perm).flatten().tolist()
    t_out = apply_perm_grid(test_out, perm).flatten().tolist()
    tokens += t_in + [MASK_ID] * len(t_out)
    labels += [-100] * len(t_in) + t_out
    return tokens, labels


def make_stage1_sequence(puzzle, perm=None, n_remove=2, K=16):
    """
    Stage 1: last min(n_remove, n_demos-1) demo pairs removed (demo_out → MASK),
    K THINK tokens inserted after test_in|SEP.

    Returns: (tokens, test_labels, verify_labels, regions)
      test_labels:   -100 everywhere except test MASK positions (true test output)
      verify_labels: -100 everywhere except VERIFY_MASK positions (true removed demo_out)
      regions: dict of named position ranges used for attention analysis
    """
    if perm is None:
        perm = list(range(10))

    n_demos = len(puzzle["train"])
    # Keep at least 1 visible demo
    n_remove_actual = max(0, min(n_remove, n_demos - 1))
    n_keep = n_demos - n_remove_actual

    tokens, test_labels, verify_labels = [], [], []
    pos = 0
    regions = {
        "visible_demo":     [],  # list of (start, end) per visible demo pair
        "removed_demo_in":  [],  # list of (start, end) per removed demo_in
        "removed_demo_out": [],  # list of (start, end) per VERIFY_MASK block
    }

    # ── Visible demos ──────────────────────────────────────────────────────────
    for i in range(n_keep):
        demo_in, demo_out = puzzle["train"][i]
        d_in  = apply_perm_grid(demo_in,  perm).flatten().tolist()
        d_out = apply_perm_grid(demo_out, perm).flatten().tolist()
        seg_start = pos
        tokens        += d_in + [SEP_ID] + d_out + [SEP_ID]
        test_labels   += [-100] * (len(d_in) + 1 + len(d_out) + 1)
        verify_labels += [-100] * (len(d_in) + 1 + len(d_out) + 1)
        pos += len(d_in) + 1 + len(d_out) + 1
        regions["visible_demo"].append((seg_start, pos))

    # ── Removed demos (demo_in visible, demo_out → VERIFY_MASK) ───────────────
    for i in range(n_keep, n_demos):
        demo_in, demo_out = puzzle["train"][i]
        d_in  = apply_perm_grid(demo_in,  perm).flatten().tolist()
        d_out = apply_perm_grid(demo_out, perm).flatten().tolist()

        in_start = pos
        tokens        += d_in + [SEP_ID]
        test_labels   += [-100] * (len(d_in) + 1)
        verify_labels += [-100] * (len(d_in) + 1)
        pos += len(d_in) + 1
        regions["removed_demo_in"].append((in_start, pos))

        out_start = pos
        # VERIFY_MASK: same MASK_ID, but verify_labels carries the true colors
        tokens        += [MASK_ID] * len(d_out) + [SEP_ID]
        test_labels   += [-100] * (len(d_out) + 1)
        verify_labels += d_out + [-100]          # true labels for verify; ignore SEP
        pos += len(d_out) + 1
        regions["removed_demo_out"].append((out_start, out_start + len(d_out)))

    # ── test_in ────────────────────────────────────────────────────────────────
    test_in, test_out = puzzle["test"]
    t_in  = apply_perm_grid(test_in,  perm).flatten().tolist()
    t_out = apply_perm_grid(test_out, perm).flatten().tolist()

    tin_start = pos
    tokens        += t_in + [SEP_ID]
    test_labels   += [-100] * (len(t_in) + 1)
    verify_labels += [-100] * (len(t_in) + 1)
    pos += len(t_in) + 1
    regions["test_in"] = (tin_start, pos)

    # ── THINK tokens ───────────────────────────────────────────────────────────
    think_start = pos
    tokens        += [THINK_ID] * K
    test_labels   += [-100] * K
    verify_labels += [-100] * K
    pos += K
    regions["think"] = (think_start, think_start + K)

    # ── test output MASKs ──────────────────────────────────────────────────────
    tmask_start = pos
    tokens        += [MASK_ID] * len(t_out)
    test_labels   += t_out
    verify_labels += [-100] * len(t_out)
    pos += len(t_out)
    regions["test_mask"] = (tmask_start, pos)

    return tokens, test_labels, verify_labels, regions

# ─── BATCH GENERATORS ─────────────────────────────────────────────────────────

def gen_stage0_batch(puzzles, puzzle_names, batch_size, device):
    all_inp, all_lbl = [], []
    for _ in range(batch_size):
        name = random.choice(puzzle_names)
        perm = random_color_perm()
        inp, lbl = make_stage0_sequence(puzzles[name], perm)
        all_inp.append(torch.tensor(inp, dtype=torch.long))
        all_lbl.append(torch.tensor(lbl, dtype=torch.long))
    inp_pad = pad_sequence(all_inp, batch_first=True, padding_value=PAD_ID)
    lbl_pad = pad_sequence(all_lbl, batch_first=True, padding_value=-100)
    pad_mask = (inp_pad == PAD_ID)
    return inp_pad.to(device), lbl_pad.to(device), pad_mask.to(device)


def gen_stage1_batch(puzzles, puzzle_names, batch_size, device, n_remove=2, K=16):
    all_inp, all_tlbl, all_vlbl = [], [], []
    for _ in range(batch_size):
        name = random.choice(puzzle_names)
        perm = random_color_perm()
        inp, tlbl, vlbl, _ = make_stage1_sequence(puzzles[name], perm, n_remove, K)
        all_inp.append(torch.tensor(inp,  dtype=torch.long))
        all_tlbl.append(torch.tensor(tlbl, dtype=torch.long))
        all_vlbl.append(torch.tensor(vlbl, dtype=torch.long))
    inp_pad  = pad_sequence(all_inp,  batch_first=True, padding_value=PAD_ID)
    tlbl_pad = pad_sequence(all_tlbl, batch_first=True, padding_value=-100)
    vlbl_pad = pad_sequence(all_vlbl, batch_first=True, padding_value=-100)
    pad_mask = (inp_pad == PAD_ID)
    return (inp_pad.to(device), tlbl_pad.to(device),
            vlbl_pad.to(device), pad_mask.to(device))

# ─── EVAL SET GENERATORS ──────────────────────────────────────────────────────

def gen_stage0_eval_set(puzzles, puzzle_names, n_per_puzzle=20):
    all_inp, all_lbl, all_names = [], [], []
    for name in puzzle_names:
        for _ in range(n_per_puzzle):
            perm = random_color_perm()
            inp, lbl = make_stage0_sequence(puzzles[name], perm)
            all_inp.append(torch.tensor(inp, dtype=torch.long))
            all_lbl.append(torch.tensor(lbl, dtype=torch.long))
            all_names.append(name)
    return all_inp, all_lbl, all_names


def gen_stage1_eval_set(puzzles, puzzle_names, n_per_puzzle=20, n_remove=2, K=16):
    all_inp, all_tlbl, all_vlbl, all_regions, all_names = [], [], [], [], []
    for name in puzzle_names:
        for _ in range(n_per_puzzle):
            perm = random_color_perm()
            inp, tlbl, vlbl, regions = make_stage1_sequence(
                puzzles[name], perm, n_remove, K)
            all_inp.append(torch.tensor(inp,  dtype=torch.long))
            all_tlbl.append(torch.tensor(tlbl, dtype=torch.long))
            all_vlbl.append(torch.tensor(vlbl, dtype=torch.long))
            all_regions.append(regions)
            all_names.append(name)
    return all_inp, all_tlbl, all_vlbl, all_regions, all_names

# ─── MODEL ────────────────────────────────────────────────────────────────────

def build_rope_cache(seq_len, head_dim, device, base=10000):
    half  = head_dim // 2
    theta = 1.0 / (base ** (
        torch.arange(0, half, dtype=torch.float32, device=device) / half))
    freqs = torch.outer(
        torch.arange(seq_len, dtype=torch.float32, device=device), theta)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()

def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

def apply_rope(q, k, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class RoPEAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.qkv      = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin, pad_mask=None, return_attn=False):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(2)]
        q, k    = apply_rope(q, k, cos, sin)
        scores  = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if pad_mask is not None:
            scores = scores.masked_fill(
                pad_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        attn_w = scores.softmax(-1)
        attn_w = torch.nan_to_num(attn_w, nan=0.0)
        out    = torch.matmul(attn_w, v).transpose(1, 2).reshape(B, T, -1)
        out    = self.out_proj(out)
        return out, (attn_w if return_attn else None)


class RoPELayer(nn.Module):
    def __init__(self, d_model, n_heads, mlp_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = RoPEAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp   = nn.Sequential(
            nn.Linear(d_model, mlp_width),
            nn.GELU(),
            nn.Linear(mlp_width, d_model),
        )

    def forward(self, x, cos, sin, pad_mask=None, return_attn=False):
        attn_out, attn_w = self.attn(self.norm1(x), cos, sin, pad_mask, return_attn)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_w


class RoPETransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, mlp_width,
                 max_len=4096):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.layers    = nn.ModuleList([
            RoPELayer(d_model, n_heads, mlp_width) for _ in range(n_layers)
        ])
        self.norm    = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_embed.weight
        hd = d_model // n_heads
        cos, sin = build_rope_cache(max_len, hd, 'cpu')
        self.register_buffer('rope_cos', cos)
        self.register_buffer('rope_sin', sin)

    def forward(self, input_ids, pad_mask=None, return_attn=False):
        B, T  = input_ids.shape
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x    = self.tok_embed(input_ids)
        attn_list = [] if return_attn else None
        for layer in self.layers:
            x, attn_w = layer(x, cos, sin, pad_mask, return_attn)
            if return_attn:
                attn_list.append(attn_w)   # [B, n_heads, T, T]
        logits = self.lm_head(self.norm(x))
        return logits, attn_list

# ─── METRICS ──────────────────────────────────────────────────────────────────

def compute_metrics(logits, labels):
    """Token accuracy + exact match for all labeled positions."""
    mask = labels != -100
    total = mask.sum()
    if total == 0:
        return 0.0, 0.0
    preds   = logits.argmax(-1)
    correct = ((preds == labels) & mask).float()
    tok_acc = correct.sum() / total

    # Per-sequence exact: only count sequences with ≥1 labeled position
    seq_labeled = mask.sum(-1)     # [B]
    has_labels  = seq_labeled > 0
    if not has_labels.any():
        return tok_acc.item(), 0.0
    seq_correct = correct.sum(-1)  # [B]
    exact = (seq_correct[has_labels] ==
             seq_labeled[has_labels].float()).float().mean()
    return tok_acc.item(), exact.item()

# ─── EVAL FUNCTIONS ───────────────────────────────────────────────────────────

@torch.no_grad()
def eval_stage0_global(model, eval_inp, eval_lbl, batch_size=4):
    model.eval()
    toks, exs, losses = [], [], []
    for i in range(0, len(eval_inp), batch_size):
        bi  = eval_inp[i:i+batch_size]
        bl  = eval_lbl[i:i+batch_size]
        inp = pad_sequence(bi, batch_first=True, padding_value=PAD_ID).to(DEVICE)
        lbl = pad_sequence(bl, batch_first=True, padding_value=-100).to(DEVICE)
        pm  = (inp == PAD_ID)
        logits, _ = model(inp, pm)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE),
                               lbl.view(-1), ignore_index=-100)
        t, e = compute_metrics(logits, lbl)
        toks.append(t); exs.append(e); losses.append(loss.item())
    return float(np.mean(losses)), float(np.mean(toks)), float(np.mean(exs))


@torch.no_grad()
def eval_stage0_per_puzzle(model, eval_inp, eval_lbl, eval_names, puzzle_names):
    model.eval()
    per = {n: {"toks": [], "exs": []} for n in puzzle_names}
    for i in range(len(eval_inp)):
        inp = eval_inp[i].unsqueeze(0).to(DEVICE)
        lbl = eval_lbl[i].unsqueeze(0).to(DEVICE)
        logits, _ = model(inp)
        t, e = compute_metrics(logits, lbl)
        per[eval_names[i]]["toks"].append(t)
        per[eval_names[i]]["exs"].append(e)
    return {n: {"tok": float(np.mean(per[n]["toks"])),
                "ex":  float(np.mean(per[n]["exs"]))}
            for n in puzzle_names}


@torch.no_grad()
def eval_stage1_global(model, eval_inp, eval_tlbl, eval_vlbl, batch_size=4):
    model.eval()
    out = {"test_tok": [], "test_exact": [], "verify_tok": [], "verify_exact": [],
           "test_loss": [], "verify_loss": [], "total_loss": []}

    for i in range(0, len(eval_inp), batch_size):
        bi   = eval_inp [i:i+batch_size]
        btl  = eval_tlbl[i:i+batch_size]
        bvl  = eval_vlbl[i:i+batch_size]
        inp  = pad_sequence(bi,  batch_first=True, padding_value=PAD_ID).to(DEVICE)
        tlbl = pad_sequence(btl, batch_first=True, padding_value=-100).to(DEVICE)
        vlbl = pad_sequence(bvl, batch_first=True, padding_value=-100).to(DEVICE)
        pm   = (inp == PAD_ID)
        logits, _ = model(inp, pm)

        tl = F.cross_entropy(logits.view(-1, VOCAB_SIZE),
                             tlbl.view(-1), ignore_index=-100)
        has_verify = (vlbl != -100).any()
        vl = (F.cross_entropy(logits.view(-1, VOCAB_SIZE),
                              vlbl.view(-1), ignore_index=-100)
              if has_verify else torch.tensor(0.0))
        total = tl + LAMBDA_VERIFY * vl

        tt, te = compute_metrics(logits, tlbl)
        vt, ve = compute_metrics(logits, vlbl)

        out["test_loss"].append(tl.item())
        out["verify_loss"].append(vl.item())
        out["total_loss"].append(total.item())
        out["test_tok"].append(tt);   out["test_exact"].append(te)
        out["verify_tok"].append(vt); out["verify_exact"].append(ve)

    return {k: float(np.mean(v)) for k, v in out.items()}


@torch.no_grad()
def eval_stage1_per_puzzle(model, eval_inp, eval_tlbl, eval_vlbl,
                            eval_names, puzzle_names):
    model.eval()
    per = {n: {"tt": [], "te": [], "vt": [], "ve": []} for n in puzzle_names}
    for i in range(len(eval_inp)):
        inp  = eval_inp[i].unsqueeze(0).to(DEVICE)
        tlbl = eval_tlbl[i].unsqueeze(0).to(DEVICE)
        vlbl = eval_vlbl[i].unsqueeze(0).to(DEVICE)
        logits, _ = model(inp)
        tt, te = compute_metrics(logits, tlbl)
        vt, ve = compute_metrics(logits, vlbl)
        n = eval_names[i]
        per[n]["tt"].append(tt); per[n]["te"].append(te)
        per[n]["vt"].append(vt); per[n]["ve"].append(ve)
    return {n: {
        "test_tok":     float(np.mean(per[n]["tt"])),
        "test_exact":   float(np.mean(per[n]["te"])),
        "verify_tok":   float(np.mean(per[n]["vt"])),
        "verify_exact": float(np.mean(per[n]["ve"])),
    } for n in puzzle_names}

# ─── ATTENTION ANALYSIS ───────────────────────────────────────────────────────

REGION_NAMES = [
    "visible_demo", "removed_demo_in", "removed_demo_out",
    "think", "test_in", "test_mask", "other",
]

@torch.no_grad()
def analyze_think_attention(model, puzzles, puzzle_names,
                             n_examples=8, n_remove=2, K=16):
    """
    For n_examples random puzzles, compute mean attention from each THINK token
    to each region type. Averaged over all heads. Reported per layer and mean
    over all layers.

    Returns a dict suitable for JSON logging.
    """
    model.eval()

    # Per-layer stats: layer → list of [K, n_regions] arrays (one per example)
    layer_fracs = {l: [] for l in range(N_LAYERS)}
    # Last-layer per-THINK-token: list of [K, n_regions] arrays
    per_token_fracs_last = []

    sampled = random.choices(puzzle_names, k=n_examples)

    for name in sampled:
        perm = random_color_perm()
        inp_list, _, _, regions = make_stage1_sequence(
            puzzles[name], perm, n_remove, K)
        inp_t = torch.tensor(inp_list, dtype=torch.long).unsqueeze(0).to(DEVICE)
        T = inp_t.shape[1]

        logits, all_attn = model(inp_t, return_attn=True)
        # all_attn: list of [1, n_heads, T, T] per layer

        # Build boolean region masks (length T each)
        rmasks = {}

        vis = torch.zeros(T, dtype=torch.bool)
        for s, e in regions.get("visible_demo", []):
            vis[s:e] = True
        rmasks["visible_demo"] = vis

        rem_in = torch.zeros(T, dtype=torch.bool)
        for s, e in regions.get("removed_demo_in", []):
            rem_in[s:e] = True
        rmasks["removed_demo_in"] = rem_in

        rem_out = torch.zeros(T, dtype=torch.bool)
        for s, e in regions.get("removed_demo_out", []):
            rem_out[s:e] = True
        rmasks["removed_demo_out"] = rem_out

        ts, te = regions.get("think", (0, 0))
        think_m = torch.zeros(T, dtype=torch.bool); think_m[ts:te] = True
        rmasks["think"] = think_m

        tins, tine = regions.get("test_in", (0, 0))
        tin_m = torch.zeros(T, dtype=torch.bool); tin_m[tins:tine] = True
        rmasks["test_in"] = tin_m

        tms, tme = regions.get("test_mask", (0, 0))
        tm_m = torch.zeros(T, dtype=torch.bool); tm_m[tms:tme] = True
        rmasks["test_mask"] = tm_m

        assigned = vis | rem_in | rem_out | think_m | tin_m | tm_m
        rmasks["other"] = ~assigned

        for layer_idx, attn_w in enumerate(all_attn):
            # attn_w: [1, n_heads, T, T] — average over heads → [T, T]
            attn = attn_w[0].mean(0).cpu()  # [T, T]
            think_attn = attn[ts:te]        # [K, T]  — rows for THINK positions

            # Fraction of attention going to each region, per THINK token
            ex_fracs = np.zeros((K, len(REGION_NAMES)))
            for r_idx, rname in enumerate(REGION_NAMES):
                mask = rmasks[rname].cpu().numpy()
                # sum attention over region positions for each THINK token
                ex_fracs[:, r_idx] = think_attn[:, mask].sum(-1).numpy()
            layer_fracs[layer_idx].append(ex_fracs)

            if layer_idx == N_LAYERS - 1:
                per_token_fracs_last.append(ex_fracs)

        del all_attn  # free GPU memory

    # Aggregate
    result = {
        "n_examples":   n_examples,
        "K":            K,
        "region_names": REGION_NAMES,
        "layers":       {},
    }

    # Per-layer: mean over examples and THINK tokens for each region
    for layer_idx in range(N_LAYERS):
        arr = np.stack(layer_fracs[layer_idx])  # [n_ex, K, n_regions]
        mean_over_k = arr.mean(1)               # [n_ex, n_regions]
        mean_fracs  = mean_over_k.mean(0)       # [n_regions]
        result["layers"][str(layer_idx)] = {
            rname: float(mean_fracs[r]) for r, rname in enumerate(REGION_NAMES)
        }

    # Mean over all layers
    all_arr = np.stack([
        np.stack(layer_fracs[l]).mean(1).mean(0)
        for l in range(N_LAYERS)
    ])  # [n_layers, n_regions]
    result["mean_over_layers"] = {
        rname: float(all_arr[:, r].mean()) for r, rname in enumerate(REGION_NAMES)
    }

    # Per-THINK-token (mean over examples, last layer)
    last_arr = np.stack(per_token_fracs_last)  # [n_ex, K, n_regions]
    mean_per_token = last_arr.mean(0)           # [K, n_regions]
    result["per_think_token_last_layer"] = [
        {rname: float(mean_per_token[k, r]) for r, rname in enumerate(REGION_NAMES)}
        for k in range(K)
    ]

    return result

# ─── JSON LOGGERS ─────────────────────────────────────────────────────────────

class JSONLineLogger:
    """JSON Lines logger — one JSON object per line. Efficient for time-series."""
    def __init__(self, path):
        self.f = open(path, 'w')

    def log(self, entry):
        self.f.write(json.dumps(entry) + '\n')
        self.f.flush()

    def close(self):
        self.f.close()


class JSONDictLogger:
    """Snapshot logger — grows a dict, writes complete JSON on each update."""
    def __init__(self, path):
        self.path = path
        self.data = {}
        self._save()

    def log(self, key, value):
        self.data[key] = value
        self._save()

    def _save(self):
        with open(self.path, 'w') as f:
            json.dump(self.data, f, indent=2)

# ─── STAGE 0 TRAINING ─────────────────────────────────────────────────────────

def train_stage0(model, puzzles, puzzle_names, ckpt_path, log_dir):
    print("\n" + "=" * 70)
    print("STAGE 0 — All demos visible (reproducing v6)")
    print(f"  {N_STAGE0_STEPS} steps  |  lr={LR_STAGE0}  |  batch={BATCH_SIZE}")
    print("=" * 70)

    eval_inp, eval_lbl, eval_names = gen_stage0_eval_set(puzzles, puzzle_names)
    print(f"Eval set: {len(eval_inp)} examples "
          f"({len(puzzle_names)} puzzles × 20 perms)")

    metrics_log   = JSONLineLogger(os.path.join(log_dir, "stage0_metrics.jsonl"))
    per_puz_log   = JSONDictLogger(os.path.join(log_dir, "stage0_per_puzzle.json"))

    opt   = torch.optim.AdamW(model.parameters(), lr=LR_STAGE0, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STAGE0_STEPS)

    running_loss = 0.0
    best_exact   = 0.0
    first_below_floor = None

    hdr = f"{'Step':>6}  {'EvalLoss':>9}  {'TokAcc':>7}  {'Exact':>7}"
    print(hdr)
    print("─" * len(hdr))

    pbar = tqdm(range(1, N_STAGE0_STEPS + 1), desc="Stage 0",
                unit="step", dynamic_ncols=True)

    for step in pbar:
        model.train()
        inp, lbl, pad_mask = gen_stage0_batch(
            puzzles, puzzle_names, BATCH_SIZE, DEVICE)
        logits, _ = model(inp, pad_mask)
        loss = F.cross_entropy(
            logits.view(-1, VOCAB_SIZE), lbl.view(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        running_loss += loss.item()

        if step % EVAL_EVERY == 0:
            eval_loss, tok_acc, exact = eval_stage0_global(model, eval_inp, eval_lbl)
            avg_train = running_loss / EVAL_EVERY
            running_loss = 0.0
            best_exact = max(best_exact, exact)

            note = ""
            if eval_loss < LOG10 and first_below_floor is None:
                first_below_floor = step
                note = "  ← BELOW LOG(10) FLOOR"

            metrics_log.log({
                "step": step, "train_loss": round(avg_train, 6),
                "eval_loss": round(eval_loss, 6),
                "tok_acc":   round(tok_acc, 6),
                "exact":     round(exact, 6),
            })

            pbar.set_postfix(
                loss=f"{eval_loss:.4f}",
                exact=f"{exact:.4f}",
                tok=f"{tok_acc:.4f}",
            )
            tqdm.write(
                f"{step:>6}  {eval_loss:>9.4f}  {tok_acc:>7.4f}  "
                f"{exact:>7.4f}{note}"
            )

        if step % DIAG_EVERY == 0:
            per_puz = eval_stage0_per_puzzle(
                model, eval_inp, eval_lbl, eval_names, puzzle_names)
            per_puz_log.log(f"step_{step}", per_puz)
            sorted_puz = sorted(per_puz.items(), key=lambda x: -x[1]["ex"])
            tqdm.write(f"\n  ── Per-puzzle @ step {step} "
                       f"(top 5 / bottom 5) ──")
            tqdm.write(f"  {'Puzzle':<20} {'Exact':>6}  {'Tok':>6}  {'SeqLen':>7}")
            for name, r in sorted_puz[:5]:
                sl = len(make_stage0_sequence(puzzles[name])[0])
                tqdm.write(f"  {name:<20} {r['ex']:>6.3f}  {r['tok']:>6.3f}  {sl:>7}")
            tqdm.write("  ...")
            for name, r in sorted_puz[-5:]:
                sl = len(make_stage0_sequence(puzzles[name])[0])
                tqdm.write(f"  {name:<20} {r['ex']:>6.3f}  {r['tok']:>6.3f}  {sl:>7}")
            tqdm.write("")

    metrics_log.close()

    # Save checkpoint
    torch.save({
        "model_state": model.state_dict(),
        "step":        N_STAGE0_STEPS,
        "best_exact":  best_exact,
        "config": {
            "d_model":    D_MODEL,  "n_heads": N_HEADS,
            "n_layers":   N_LAYERS, "mlp_width": MLP_WIDTH,
            "vocab_size": VOCAB_SIZE,
        },
    }, ckpt_path)

    tqdm.write(f"\n  Stage 0 done. best_exact={best_exact:.4f}, "
               f"first_below_floor=step_{first_below_floor or 'never'}")
    tqdm.write(f"  Checkpoint: {ckpt_path}\n")
    return best_exact

# ─── STAGE 1 TRAINING ─────────────────────────────────────────────────────────

def train_stage1(model, puzzles, puzzle_names, log_dir):
    print("\n" + "=" * 70)
    print("STAGE 1 — THINK tokens + removed demos + verification loss")
    print(f"  {N_STAGE1_STEPS} steps  |  lr={LR_STAGE1}  |  K={K_THINK}  "
          f"|  n_remove={N_REMOVE}  |  λ_verify={LAMBDA_VERIFY}")
    print("=" * 70)

    # Show per-puzzle demo counts
    print("\n  Demo removal plan:")
    print(f"  {'Puzzle':<20} {'n_demos':>7}  {'removing':>8}  {'keeping':>7}  {'s1_seqlen':>9}")
    print("  " + "─" * 56)
    for name in sorted(puzzle_names):
        n_demos = len(puzzles[name]["train"])
        n_rem   = max(0, min(N_REMOVE, n_demos - 1))
        n_keep  = n_demos - n_rem
        sl = len(make_stage1_sequence(puzzles[name], n_remove=N_REMOVE, K=K_THINK)[0])
        print(f"  {name:<20} {n_demos:>7}  {n_rem:>8}  {n_keep:>7}  {sl:>9}")

    # Stage 1 sequence length stats
    s1_lens = [
        len(make_stage1_sequence(puzzles[n], n_remove=N_REMOVE, K=K_THINK)[0])
        for n in puzzle_names
    ]
    print(f"\n  Stage 1 seq lengths: min={min(s1_lens)}  max={max(s1_lens)}  "
          f"mean={np.mean(s1_lens):.0f}  median={np.median(s1_lens):.0f}")

    # Eval set
    eval_inp, eval_tlbl, eval_vlbl, eval_regions, eval_names = \
        gen_stage1_eval_set(puzzles, puzzle_names, n_per_puzzle=20,
                            n_remove=N_REMOVE, K=K_THINK)
    print(f"  Eval set: {len(eval_inp)} examples\n")

    metrics_log  = JSONLineLogger(os.path.join(log_dir, "stage1_metrics.jsonl"))
    per_puz_log  = JSONDictLogger(os.path.join(log_dir, "stage1_per_puzzle.json"))
    attn_log     = JSONDictLogger(os.path.join(log_dir, "stage1_attention.json"))

    opt   = torch.optim.AdamW(model.parameters(), lr=LR_STAGE1, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STAGE1_STEPS)

    running_tl = running_vl = 0.0
    best_test_exact   = 0.0
    best_verify_exact = 0.0
    passed_criterion  = False

    hdr = (f"{'Step':>6}  {'TestLoss':>9}  {'VerLoss':>8}  "
           f"{'TestTok':>8}  {'TestEx':>7}  {'VerTok':>8}  {'VerEx':>7}")
    print(hdr)
    print("─" * len(hdr))

    pbar = tqdm(range(1, N_STAGE1_STEPS + 1), desc="Stage 1",
                unit="step", dynamic_ncols=True)

    for step in pbar:
        model.train()
        inp, tlbl, vlbl, pad_mask = gen_stage1_batch(
            puzzles, puzzle_names, BATCH_SIZE, DEVICE, N_REMOVE, K_THINK)

        logits, _ = model(inp, pad_mask)
        test_loss = F.cross_entropy(
            logits.view(-1, VOCAB_SIZE), tlbl.view(-1), ignore_index=-100)
        has_verify = (vlbl != -100).any()
        ver_loss   = (F.cross_entropy(
                          logits.view(-1, VOCAB_SIZE), vlbl.view(-1),
                          ignore_index=-100)
                      if has_verify else torch.tensor(0.0, device=DEVICE))
        loss = test_loss + LAMBDA_VERIFY * ver_loss

        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        running_tl += test_loss.item()
        running_vl += ver_loss.item() if has_verify else 0.0

        if step % EVAL_EVERY == 0:
            m = eval_stage1_global(model, eval_inp, eval_tlbl, eval_vlbl)
            avg_tl = running_tl / EVAL_EVERY
            avg_vl = running_vl / EVAL_EVERY
            running_tl = running_vl = 0.0

            best_test_exact   = max(best_test_exact,   m["test_exact"])
            best_verify_exact = max(best_verify_exact, m["verify_exact"])

            note = ""
            if m["test_exact"] >= 0.30 and not passed_criterion:
                passed_criterion = True
                note = "  ← PASS (test exact ≥ 30%)"

            metrics_log.log({
                "step": step,
                "train_test_loss":  round(avg_tl, 6),
                "train_ver_loss":   round(avg_vl, 6),
                **{k: round(v, 6) for k, v in m.items()},
            })

            pbar.set_postfix(
                t_ex=f"{m['test_exact']:.3f}",
                v_ex=f"{m['verify_exact']:.3f}",
                t_loss=f"{m['test_loss']:.4f}",
            )
            tqdm.write(
                f"{step:>6}  {m['test_loss']:>9.4f}  {m['verify_loss']:>8.4f}  "
                f"{m['test_tok']:>8.4f}  {m['test_exact']:>7.4f}  "
                f"{m['verify_tok']:>8.4f}  {m['verify_exact']:>7.4f}{note}"
            )

        if step % DIAG_EVERY == 0:
            # ── Per-puzzle breakdown ───────────────────────────────────────────
            per_puz = eval_stage1_per_puzzle(
                model, eval_inp, eval_tlbl, eval_vlbl, eval_names, puzzle_names)
            per_puz_log.log(f"step_{step}", per_puz)

            sorted_puz = sorted(per_puz.items(), key=lambda x: -x[1]["test_exact"])
            tqdm.write(f"\n  ── Stage 1 per-puzzle @ step {step} ──")
            tqdm.write(
                f"  {'Puzzle':<20} {'TestEx':>7}  {'VerEx':>7}  "
                f"{'TestTok':>8}  {'VerTok':>7}")
            tqdm.write("  " + "─" * 52)
            tqdm.write("  [TOP 5]")
            for name, r in sorted_puz[:5]:
                tqdm.write(
                    f"  {name:<20} {r['test_exact']:>7.3f}  "
                    f"{r['verify_exact']:>7.3f}  "
                    f"{r['test_tok']:>8.3f}  {r['verify_tok']:>7.3f}")
            tqdm.write("  ...")
            tqdm.write("  [BOTTOM 5]")
            for name, r in sorted_puz[-5:]:
                tqdm.write(
                    f"  {name:<20} {r['test_exact']:>7.3f}  "
                    f"{r['verify_exact']:>7.3f}  "
                    f"{r['test_tok']:>8.3f}  {r['verify_tok']:>7.3f}")

            # ── Attention analysis ─────────────────────────────────────────────
            tqdm.write(f"\n  Computing THINK attention analysis (8 examples)...")
            attn_stats = analyze_think_attention(
                model, puzzles, puzzle_names,
                n_examples=8, n_remove=N_REMOVE, K=K_THINK)
            attn_log.log(f"step_{step}", attn_stats)

            # Print attention summary (mean over layers)
            mean_s = attn_stats["mean_over_layers"]
            tqdm.write(f"  THINK attention (mean over {N_LAYERS} layers, 8 examples):")
            tqdm.write(f"  {'Region':<25}  {'Frac':>6}  {'Bar'}")
            tqdm.write("  " + "─" * 60)
            for rname in REGION_NAMES:
                frac = mean_s[rname]
                bar  = "█" * int(frac * 50)
                tqdm.write(f"  {rname:<25}  {frac:>6.4f}  {bar}")
            tqdm.write("")

    metrics_log.close()
    return best_test_exact, best_verify_exact

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt_path = os.path.join(OUT_DIR, "stage0_checkpoint.pt")

    print("=" * 70)
    print("EXP C v6b: THINK Token Compression Test")
    print("=" * 70)
    print(f"Device:   {DEVICE}")
    print(f"Model:    d={D_MODEL}, heads={N_HEADS}, layers={N_LAYERS}, mlp={MLP_WIDTH}")
    print(f"Vocab:    {VOCAB_SIZE} tokens "
          f"(0-9=colors, 10=SEP, 11=MASK, 12=PAD, 13=THINK)")
    print(f"Stage 0:  {N_STAGE0_STEPS} steps, lr={LR_STAGE0}")
    print(f"Stage 1:  {N_STAGE1_STEPS} steps, lr={LR_STAGE1}, "
          f"K={K_THINK}, n_remove={N_REMOVE}, λ_verify={LAMBDA_VERIFY}")
    print(f"Output:   {OUT_DIR}/")
    print()

    puzzles      = load_puzzles(DATA_PATH)
    puzzle_names = sorted(puzzles.keys())
    print(f"Loaded {len(puzzle_names)} puzzles from {DATA_PATH}")

    # Sequence length stats
    s0_lens = [len(make_stage0_sequence(puzzles[n])[0]) for n in puzzle_names]
    print(f"Stage 0 seq lengths: min={min(s0_lens)}  max={max(s0_lens)}  "
          f"mean={np.mean(s0_lens):.0f}  median={np.median(s0_lens):.0f}")
    print(f"Pass criterion (Stage 1): test exact > 30%")
    print()

    # Build model (VOCAB_SIZE=14 includes THINK_ID; unused in Stage 0 sequences)
    model    = RoPETransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params/1e6:.2f}M")
    print()

    # Save config
    config = {
        "data_path":      DATA_PATH,
        "n_stage0_steps": N_STAGE0_STEPS, "lr_stage0":     LR_STAGE0,
        "n_stage1_steps": N_STAGE1_STEPS, "lr_stage1":     LR_STAGE1,
        "K_think":        K_THINK,        "n_remove":      N_REMOVE,
        "lambda_verify":  LAMBDA_VERIFY,
        "eval_every":     EVAL_EVERY,     "diag_every":    DIAG_EVERY,
        "batch_size":     BATCH_SIZE,
        "d_model":        D_MODEL,        "n_heads":       N_HEADS,
        "n_layers":       N_LAYERS,       "mlp_width":     MLP_WIDTH,
        "vocab_size":     VOCAB_SIZE,
        "device":         DEVICE,         "n_params":      n_params,
    }
    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # ── Stage 0 ───────────────────────────────────────────────────────────────
    best_s0 = train_stage0(model, puzzles, puzzle_names, ckpt_path, OUT_DIR)

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    best_test_exact, best_verify_exact = train_stage1(
        model, puzzles, puzzle_names, OUT_DIR)

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"Stage 0: best exact          = {best_s0:.4f}")
    print(f"Stage 1: best test exact     = {best_test_exact:.4f}")
    print(f"Stage 1: best verify exact   = {best_verify_exact:.4f}")
    print()
    print(f"All logs in: {OUT_DIR}/")
    print(f"  stage0_metrics.jsonl       — step-by-step stage 0 metrics")
    print(f"  stage0_per_puzzle.json     — per-puzzle breakdown (stage 0)")
    print(f"  stage0_checkpoint.pt       — model weights after stage 0")
    print(f"  stage1_metrics.jsonl       — step-by-step stage 1 metrics")
    print(f"  stage1_per_puzzle.json     — per-puzzle breakdown (stage 1)")
    print(f"  stage1_attention.json      — THINK token attention analysis")
    print()

    if best_test_exact >= 0.30:
        print("VERDICT: PASS")
        print("  Test exact > 30%. THINK tokens compensate for removed demo information.")
        print("  Phase 2 curriculum mechanism is validated end-to-end.")
        print("  Check stage1_attention.json — THINK attn to 'removed_demo_out' should be high.")
    elif best_test_exact >= 0.10:
        print("VERDICT: MARGINAL")
        print("  Some recovery but below 30% threshold.")
        print("  Investigate: verify_exact trajectory. If verify_exact is also low,")
        print("  THINK tokens aren't encoding demo info — try increasing λ_verify or K.")
        print("  If verify_exact is high but test_exact is low, the bottleneck is")
        print("  test prediction given correct THINK tokens — try more Stage 1 steps.")
    else:
        print("VERDICT: FAIL")
        print("  Test exact near 0%. THINK tokens cannot compensate for removed demos.")
        print("  Check stage1_attention.json:")
        print("  - If 'removed_demo_out' attention ≈ 0: THINK tokens not attending to key positions.")
        print("  - If verify_exact ≈ 0: THINK tokens not encoding demo info at all.")
        print("  Next steps: try K=32, λ_verify=1.0, or Stage 1 for more steps.")


if __name__ == "__main__":
    main()
