"""
EXP C v6: Cold-start on real ARC tasks
=======================================
Tests whether Phase 2 Stage 0 is viable: can a small bidirectional transformer
learn ANYTHING from grid demos on actual ARC puzzles from cold start?

The key difference from v1-v5 (random permutations): ARC tasks have recurring
structural motifs (flood fill, rotation, color replacement, pattern completion).
A model training on 40 puzzles × augmentations sees the same rule types
repeatedly with different color surfaces. Cross-task feature transfer is possible.
Random permutations have no such structure — each task is an independent island.

Design:
  - All 40 puzzles from arc40-1000aug
  - Color permutation augmentation on-the-fly (same spatial structure, new colors)
  - Phase 2 sequence format: [demo_in|SEP|demo_out|SEP|...|test_in|MASK×output_size]
  - Actual grid sizes (no 30×30 padding), dynamic padding per batch
  - RoPE, cold start, streaming
  - 50K steps, batch 32

Pass criterion: any loss below ln(10) = 2.303 at any checkpoint.
  (This means the model is extracting something from demos — Phase 2 Stage 0 viable.)

Also tracked: per-puzzle token accuracy every 5K steps.
  (To see if small-grid / simple-rule puzzles learn while harder ones don't.)
"""

import os, sys, math, random, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

# ─── CONFIG ───────────────────────────────────────────────────────────────────

DATA_PATH   = "data/arc40-1000aug/test_puzzles.json"
N_STEPS     = 50_000
EVAL_EVERY  = 1_000
DIAG_EVERY  = 5_000
BATCH_SIZE  = 8
LR          = 3e-4

D_MODEL    = 256
N_HEADS    = 4
N_LAYERS   = 4
MLP_WIDTH  = 1024

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# Vocabulary: 0-9 colors, 10 SEP, 11 MASK, 12 PAD
VOCAB_SIZE = 13
SEP_ID     = 10
MASK_ID    = 11
PAD_ID     = 12

LOG10 = math.log(10)   # 2.302585 — the floor for uniform distribution

# ─── DATA ─────────────────────────────────────────────────────────────────────

def load_puzzles(path):
    with open(path) as f:
        raw = json.load(f)
    puzzles = {}
    for name, data in raw.items():
        train_pairs = [
            (np.array(p["input"], dtype=np.int8),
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
    """Random bijection on 0-9 colors."""
    p = list(range(10)); random.shuffle(p); return p

def apply_perm_grid(grid, perm):
    """Apply color permutation to a 2D grid (numpy array)."""
    out = np.empty_like(grid)
    for c in range(10):
        out[grid == c] = perm[c]
    return out

def make_arc_sequence(puzzle, perm=None):
    """
    Build Phase 2 sequence for one ARC puzzle with optional color permutation.
    Returns (input_ids, label_ids) as lists.

    Format: [demo_in|SEP|demo_out|SEP|...|test_in|MASK×output_size]
    Labels: -100 everywhere except MASK positions (which get true output colors).
    """
    if perm is None:
        perm = list(range(10))   # identity

    tokens, labels = [], []

    for demo_in, demo_out in puzzle["train"]:
        d_in  = apply_perm_grid(demo_in,  perm).flatten().tolist()
        d_out = apply_perm_grid(demo_out, perm).flatten().tolist()
        tokens += d_in  + [SEP_ID] + d_out + [SEP_ID]
        labels += [-100] * (len(d_in) + 1 + len(d_out) + 1)

    test_in, test_out = puzzle["test"]
    t_in  = apply_perm_grid(test_in,  perm).flatten().tolist()
    t_out = apply_perm_grid(test_out, perm).flatten().tolist()

    tokens += t_in + [MASK_ID] * len(t_out)
    labels += [-100] * len(t_in) + t_out

    return tokens, labels

def gen_batch(puzzles, puzzle_names, batch_size, device):
    """Generate one batch: random puzzles × random color permutations."""
    all_inp, all_lbl = [], []
    for _ in range(batch_size):
        name   = random.choice(puzzle_names)
        perm   = random_color_perm()
        inp, lbl = make_arc_sequence(puzzles[name], perm)
        all_inp.append(torch.tensor(inp, dtype=torch.long))
        all_lbl.append(torch.tensor(lbl, dtype=torch.long))

    # Dynamic padding: pad to max length in this batch
    inp_padded = pad_sequence(all_inp, batch_first=True, padding_value=PAD_ID)
    lbl_padded = pad_sequence(all_lbl, batch_first=True, padding_value=-100)
    pad_mask   = (inp_padded == PAD_ID)   # True where padding

    return inp_padded.to(device), lbl_padded.to(device), pad_mask.to(device)

def gen_eval_set(puzzles, puzzle_names, n_per_puzzle=20):
    """Fixed eval set: n_per_puzzle color-permuted examples per puzzle."""
    all_inp, all_lbl, all_names = [], [], []
    for name in puzzle_names:
        for _ in range(n_per_puzzle):
            perm = random_color_perm()
            inp, lbl = make_arc_sequence(puzzles[name], perm)
            all_inp.append(torch.tensor(inp, dtype=torch.long))
            all_lbl.append(torch.tensor(lbl, dtype=torch.long))
            all_names.append(name)
    return all_inp, all_lbl, all_names

# ─── ROPE + MODEL (with attention mask support) ───────────────────────────────

def build_rope_cache(seq_len, head_dim, device, base=10000):
    half  = head_dim // 2
    theta = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32, device=device), theta)
    emb   = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()

def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

def apply_rope(q, k, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return q*cos + rotate_half(q)*sin, k*cos + rotate_half(k)*sin

class RoPEAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.qkv      = nn.Linear(d_model, 3*d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin, pad_mask=None):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1,2) for t in qkv.unbind(2)]
        q, k    = apply_rope(q, k, cos, sin)
        scores  = torch.matmul(q, k.transpose(-2,-1)) * (self.head_dim**-0.5)
        if pad_mask is not None:
            # pad_mask: [B, T], True where padding — mask out as keys
            scores = scores.masked_fill(
                pad_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        attn_w = scores.softmax(-1)
        attn_w = torch.nan_to_num(attn_w, nan=0.0)   # handle all-inf rows
        out    = torch.matmul(attn_w, v).transpose(1,2).reshape(B, T, -1)
        return self.out_proj(out)

class RoPELayer(nn.Module):
    def __init__(self, d_model, n_heads, mlp_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = RoPEAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp   = nn.Sequential(
            nn.Linear(d_model, mlp_width), nn.GELU(), nn.Linear(mlp_width, d_model))

    def forward(self, x, cos, sin, pad_mask=None):
        x = x + self.attn(self.norm1(x), cos, sin, pad_mask)
        x = x + self.mlp(self.norm2(x))
        return x

class RoPETransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, mlp_width, max_len=4096):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.layers    = nn.ModuleList([
            RoPELayer(d_model, n_heads, mlp_width) for _ in range(n_layers)])
        self.norm    = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_embed.weight
        hd = d_model // n_heads
        cos, sin = build_rope_cache(max_len, hd, 'cpu')
        self.register_buffer('rope_cos', cos)
        self.register_buffer('rope_sin', sin)

    def forward(self, input_ids, pad_mask=None):
        B, T = input_ids.shape
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.tok_embed(input_ids)
        for layer in self.layers:
            x = layer(x, cos, sin, pad_mask)
        return self.lm_head(self.norm(x))

# ─── METRICS ──────────────────────────────────────────────────────────────────

def metrics(logits, labels):
    mask    = labels != -100
    if mask.sum() == 0:
        return 0.0, 0.0
    preds   = logits.argmax(-1)
    correct = ((preds == labels) & mask).float()
    tok_acc = correct.sum() / mask.sum()
    exact   = (correct.sum(-1) == mask.sum(-1).float()).float().mean()
    return tok_acc.item(), exact.item()

# ─── EVAL ─────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_global(model, eval_inp, eval_lbl, batch_size=4):
    """Global metrics over the full eval set."""
    model.eval()
    toks, exs, losses = [], [], []
    for i in range(0, len(eval_inp), batch_size):
        batch_inp = eval_inp[i:i+batch_size]
        batch_lbl = eval_lbl[i:i+batch_size]
        inp_pad = pad_sequence(batch_inp, batch_first=True, padding_value=PAD_ID).to(DEVICE)
        lbl_pad = pad_sequence(batch_lbl, batch_first=True, padding_value=-100).to(DEVICE)
        pad_mask = (inp_pad == PAD_ID)
        logits = model(inp_pad, pad_mask)
        loss   = F.cross_entropy(logits.view(-1, VOCAB_SIZE),
                                 lbl_pad.view(-1), ignore_index=-100)
        t, e   = metrics(logits, lbl_pad)
        toks.append(t); exs.append(e); losses.append(loss.item())
    return np.mean(losses), np.mean(toks), np.mean(exs)

@torch.no_grad()
def evaluate_per_puzzle(model, eval_inp, eval_lbl, eval_names, puzzle_names):
    """Per-puzzle token accuracy."""
    model.eval()
    per_puzzle = {n: {"toks": [], "exs": []} for n in puzzle_names}

    for i in range(len(eval_inp)):
        inp = eval_inp[i].unsqueeze(0).to(DEVICE)
        lbl = eval_lbl[i].unsqueeze(0).to(DEVICE)
        logits = model(inp)
        t, e = metrics(logits, lbl)
        name = eval_names[i]
        per_puzzle[name]["toks"].append(t)
        per_puzzle[name]["exs"].append(e)

    results = {}
    for name in puzzle_names:
        d = per_puzzle[name]
        results[name] = {
            "tok": np.mean(d["toks"]) if d["toks"] else 0.0,
            "ex":  np.mean(d["exs"])  if d["exs"]  else 0.0,
        }
    return results

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    print("=" * 65)
    print("EXP C v6: Cold-start on real ARC tasks (Phase 2 Stage 0 proxy)")
    print("=" * 65)
    print(f"Device: {DEVICE}")
    print(f"Model: d={D_MODEL}, heads={N_HEADS}, layers={N_LAYERS}, mlp={MLP_WIDTH}, RoPE")
    print(f"Pass criterion: loss < {LOG10:.4f} (ln(10) = uniform floor)")
    print()

    # Load puzzles
    puzzles      = load_puzzles(DATA_PATH)
    puzzle_names = sorted(puzzles.keys())
    print(f"Loaded {len(puzzle_names)} puzzles")

    # Print sequence length stats
    seq_lens = []
    for name in puzzle_names:
        inp, _ = make_arc_sequence(puzzles[name])
        seq_lens.append(len(inp))
    seq_lens = sorted(seq_lens)
    print(f"Sequence lengths (no augment): min={min(seq_lens)} max={max(seq_lens)} "
          f"mean={np.mean(seq_lens):.0f} median={np.median(seq_lens):.0f}")
    print()

    model = RoPETransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params/1e6:.2f}M")

    # Fixed eval set (generated once)
    print("Generating eval set (20 color-perm variants per puzzle)...")
    eval_inp, eval_lbl, eval_names = gen_eval_set(puzzles, puzzle_names, n_per_puzzle=20)
    print(f"Eval set: {len(eval_inp)} examples ({len(puzzle_names)} puzzles × 20 variants)")
    print()

    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS)

    print(f"{'Step':>6}  {'Loss':>8}  {'TokAcc':>7}  {'Exact':>7}  {'Note'}")
    print("─" * 55)

    running_loss = 0.0
    best_loss    = float('inf')
    first_below_floor_step = None
    best_exact   = 0.0

    for step in range(1, N_STEPS + 1):
        model.train()
        inp, lbl, pad_mask = gen_batch(puzzles, puzzle_names, BATCH_SIZE, DEVICE)
        logits = model(inp, pad_mask)
        loss   = F.cross_entropy(logits.view(-1, VOCAB_SIZE),
                                 lbl.view(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        running_loss += loss.item()

        if step % EVAL_EVERY == 0:
            eval_loss, tok_acc, exact = evaluate_global(model, eval_inp, eval_lbl)
            avg_loss = running_loss / EVAL_EVERY
            running_loss = 0.0
            best_loss  = min(best_loss, eval_loss)
            best_exact = max(best_exact, exact)

            note = ""
            if eval_loss < LOG10 and first_below_floor_step is None:
                first_below_floor_step = step
                note = "<-- BELOW LOG(10) FLOOR"

            print(f"{step:>6}  {eval_loss:>8.4f}  {tok_acc:>7.4f}  {exact:>7.4f}  {note}")

        if step % DIAG_EVERY == 0:
            per_puzzle = evaluate_per_puzzle(model, eval_inp, eval_lbl,
                                              eval_names, puzzle_names)
            print(f"\n  --- Per-puzzle tok accuracy @ step {step} ---")
            # Sort by accuracy descending
            sorted_puz = sorted(per_puzzle.items(), key=lambda x: -x[1]["tok"])
            for name, res in sorted_puz[:10]:   # top 10
                seq_len = len(make_arc_sequence(puzzles[name])[0])
                n_demos = len(puzzles[name]["train"])
                print(f"    {name:<20} tok={res['tok']:.3f}  ex={res['ex']:.3f}  "
                      f"(seq={seq_len}, {n_demos}demos)")
            if len(sorted_puz) > 10:
                print(f"    ... ({len(sorted_puz)-10} more)")
            # Bottom 5
            print(f"  --- Bottom 5 ---")
            for name, res in sorted_puz[-5:]:
                seq_len = len(make_arc_sequence(puzzles[name])[0])
                print(f"    {name:<20} tok={res['tok']:.3f}  ex={res['ex']:.3f}  "
                      f"(seq={seq_len})")
            print()

    # Final per-puzzle breakdown
    print("\n" + "=" * 65)
    print("FINAL PER-PUZZLE RESULTS")
    print("=" * 65)
    per_puzzle = evaluate_per_puzzle(model, eval_inp, eval_lbl, eval_names, puzzle_names)
    sorted_puz = sorted(per_puzzle.items(), key=lambda x: -x[1]["tok"])
    print(f"{'Puzzle':<22} {'TokAcc':>7}  {'Exact':>6}  {'SeqLen':>7}  {'Demos':>5}")
    print("─" * 55)
    for name, res in sorted_puz:
        seq_len = len(make_arc_sequence(puzzles[name])[0])
        n_demos = len(puzzles[name]["train"])
        print(f"  {name:<20} {res['tok']:>7.4f}  {res['ex']:>6.4f}  "
              f"{seq_len:>7}  {n_demos:>5}")

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print(f"Best eval loss:  {best_loss:.4f}  (floor = {LOG10:.4f})")
    print(f"Best exact:      {best_exact:.4f}")
    print(f"Below floor at:  step {first_below_floor_step or 'never'}")
    print()

    if first_below_floor_step is not None:
        print("VERDICT: PASS — model extracts signal from ARC demos cold-start.")
        print("  Phase 2 Stage 0 is viable. Proceed to Phase 2 build.")
    elif best_loss < LOG10 + 0.05:
        print("VERDICT: MARGINAL — loss very close to floor but never crossed.")
        print("  May need more steps or slightly larger model. Phase 2 worth trying.")
    else:
        print("VERDICT: FAIL — cold-start fails even on structured ARC tasks.")
        print("  The cold-start problem is task-structure-independent.")
        print("  Requires different approach before Phase 2 Stage 0.")

if __name__ == "__main__":
    main()
