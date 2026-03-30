"""
EXP C — Novel Puzzle Generalization
=====================================
Train on 30 puzzles, evaluate cold on 10 held-out puzzles never seen during
training. Uses the bottleneck architecture (MASK tokens can only attend to
THINK tokens + test_in + self). All demos visible — no removal, no verify loss.
Trains from scratch (no Stage 0 checkpoint).

Architecture:
  Sequence: [demo_1_in|SEP|demo_1_out|SEP|...|demo_n|SEP|test_in|SEP|THINK×K|MASK×N]
  Struct mask: MASK rows → only THINK + test_in + self allowed
  THINK rows → unrestricted (full bidirectional)

Split (30 train / 10 held-out):
  Held-out: 0d3d703e aabf363d 49d1d64f 62c24649 007bbfb7 41e4d17e
            57aa92db b548a754 08ed6ac7 54d9e175
  Rule types in held-out:
    Color:          0d3d703e (swap), aabf363d (recolor), 08ed6ac7 (by column depth)
    Spatial-simple: 49d1d64f (2x2→4x4), 62c24649 (3x3→6x6 mirror)
    Spatial-complex: 007bbfb7 (tiling), 41e4d17e (cross), 57aa92db (extend), b548a754 (resize)
    Pattern:        54d9e175 (color lookup table)

Pass criterion: any nonzero exact accuracy on held-out puzzles.
  Even 1/10 puzzles at > 0% = model learned general rule induction, not memorization.
  0d3d703e is the canary — if anything generalizes, it should be this.

Outputs: analysis/results/expC_novel/
  config.json
  metrics.jsonl            — per-step: train_exact, heldout_exact, losses
  per_puzzle.json          — per-puzzle at DIAG_EVERY steps (both sets)
  mask_attention.json      — where MASK attends (should: high THINK)
  think_attention.json     — where THINK reads (should: high demo)
  checkpoint.pt
  inference_ablations.json — THINK zero-out on held-out puzzles
"""

import os, random, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

# ─── CONFIG ───────────────────────────────────────────────────────────────────

DATA_PATH  = "data/arc40-1000aug/test_puzzles.json"
OUT_DIR    = "analysis/results/expC_novel"

N_STEPS    = 100_000
LR         = 3e-4
K_THINK    = 16
EVAL_EVERY = 2_000
DIAG_EVERY = 10_000
BATCH_SIZE = 4

D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH = 256, 4, 4, 1024
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

SEP_ID, MASK_ID, PAD_ID, THINK_ID = 10, 11, 12, 13
VOCAB_SIZE = 14

HELD_OUT = [
    "0d3d703e",   # color swap — trivial (canary)
    "aabf363d",   # recolor blob to corner — simple color
    "49d1d64f",   # 2x2→4x4 expand — simple spatial
    "62c24649",   # 3x3→6x6 mirror — spatial
    "007bbfb7",   # tile 3x3→9x9 — complex spatial
    "41e4d17e",   # cross through rect — complex spatial
    "57aa92db",   # extend shape by marker — complex spatial
    "b548a754",   # resize rect — complex spatial
    "08ed6ac7",   # color by column depth — complex color
    "54d9e175",   # color lookup table — complex pattern
]

REGION_NAMES = ["demo", "test_in", "think", "test_mask", "other"]

# ─── DATA ─────────────────────────────────────────────────────────────────────

def load_puzzles(path):
    with open(path) as f:
        raw = json.load(f)
    puzzles = {}
    for name, data in raw.items():
        puzzles[name] = {
            "train": [(np.array(p["input"],  dtype=np.int8),
                       np.array(p["output"], dtype=np.int8)) for p in data["train"]],
            "test":  (np.array(data["test"][0]["input"],  dtype=np.int8),
                      np.array(data["test"][0]["output"], dtype=np.int8)),
        }
    return puzzles

def random_color_perm():
    p = list(range(10)); random.shuffle(p); return p

def apply_perm_grid(grid, perm):
    out = np.empty_like(grid)
    for c in range(10):
        out[grid == c] = perm[c]
    return out

def make_sequence(puzzle, perm=None, K=16):
    """
    All demos visible. No removal, no verify labels.
    Sequence: [demo_1_in|SEP|demo_1_out|SEP|...|test_in|SEP|THINK×K|MASK×N]
    Labels: -100 for everything except test_mask positions.
    """
    if perm is None:
        perm = list(range(10))
    tokens, labels = [], []
    pos = 0
    regions = {"demo": [], "test_in": None, "think": None, "test_mask": None}

    for di, do_ in puzzle["train"]:
        d_in  = apply_perm_grid(di,  perm).flatten().tolist()
        d_out = apply_perm_grid(do_, perm).flatten().tolist()
        seg_start = pos
        tokens += d_in + [SEP_ID] + d_out + [SEP_ID]
        labels += [-100] * (len(d_in) + 1 + len(d_out) + 1)
        pos += len(d_in) + 1 + len(d_out) + 1
        regions["demo"].append((seg_start, pos))

    ti, to_ = puzzle["test"]
    t_in  = apply_perm_grid(ti,  perm).flatten().tolist()
    t_out = apply_perm_grid(to_, perm).flatten().tolist()
    tin_start = pos
    tokens += t_in + [SEP_ID]
    labels += [-100] * (len(t_in) + 1)
    pos += len(t_in) + 1
    regions["test_in"] = (tin_start, pos)

    think_start = pos
    tokens += [THINK_ID] * K
    labels += [-100] * K
    pos += K
    regions["think"] = (think_start, think_start + K)

    tmask_start = pos
    tokens += [MASK_ID] * len(t_out)
    labels += t_out
    pos += len(t_out)
    regions["test_mask"] = (tmask_start, pos)

    return tokens, labels, regions

# ─── STRUCTURAL MASK ──────────────────────────────────────────────────────────

def build_struct_mask(regions, T, device):
    """
    Additive float attention bias (T, T).
    MASK positions blocked from all demo positions.
    Only allowed: THINK + test_in + test_mask (self).
    """
    mask = torch.zeros(T, T, device=device)
    ts,  te  = regions.get("think",    (0, 0))
    tins, tine = regions.get("test_in",  (0, 0))
    tms, tme = regions.get("test_mask", (0, 0))
    if tme <= tms:
        return mask
    allowed = torch.zeros(T, dtype=torch.bool, device=device)
    allowed[ts:te]     = True
    allowed[tins:tine] = True
    allowed[tms:tme]   = True
    block_row = torch.where(
        allowed,
        torch.zeros(T, device=device),
        torch.full((T,), float('-inf'), device=device)
    )
    mask[tms:tme, :] = block_row.unsqueeze(0).expand(tme - tms, -1)
    return mask

# ─── BATCH GENERATORS ─────────────────────────────────────────────────────────

def gen_batch(puzzles, puzzle_names, batch_size, device):
    all_inp, all_lbl, all_regions = [], [], []
    for _ in range(batch_size):
        name = random.choice(puzzle_names)
        perm = random_color_perm()
        inp, lbl, regions = make_sequence(puzzles[name], perm, K_THINK)
        all_inp.append(torch.tensor(inp, dtype=torch.long))
        all_lbl.append(torch.tensor(lbl, dtype=torch.long))
        all_regions.append(regions)
    inp_pad = pad_sequence(all_inp, batch_first=True, padding_value=PAD_ID)
    lbl_pad = pad_sequence(all_lbl, batch_first=True, padding_value=-100)
    T = inp_pad.shape[1]
    smasks = torch.stack(
        [build_struct_mask(r, T, device) for r in all_regions], dim=0)
    return (inp_pad.to(device), lbl_pad.to(device),
            (inp_pad == PAD_ID).to(device), smasks)


def gen_eval_set(puzzles, puzzle_names, n_per_puzzle=20):
    all_inp, all_lbl, all_regions, all_names = [], [], [], []
    for name in puzzle_names:
        for _ in range(n_per_puzzle):
            perm = random_color_perm()
            inp, lbl, regions = make_sequence(puzzles[name], perm, K_THINK)
            all_inp.append(torch.tensor(inp, dtype=torch.long))
            all_lbl.append(torch.tensor(lbl, dtype=torch.long))
            all_regions.append(regions)
            all_names.append(name)
    return all_inp, all_lbl, all_regions, all_names

# ─── MODEL ────────────────────────────────────────────────────────────────────

def build_rope_cache(seq_len, head_dim, device, base=10000):
    half  = head_dim // 2
    theta = 1.0 / (base ** (
        torch.arange(0, half, dtype=torch.float32, device=device) / half))
    freqs = torch.outer(
        torch.arange(seq_len, dtype=torch.float32, device=device), theta)
    return torch.cat([freqs, freqs], dim=-1).cos(), torch.cat([freqs, freqs], dim=-1).sin()

def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

def apply_rope(q, k, cos, sin):
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s

class RoPEAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.qkv      = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin, pad_mask=None, struct_mask=None,
                return_attn=False):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(2)]
        q, k = apply_rope(q, k, cos, sin)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if struct_mask is not None:
            scores = scores + struct_mask.unsqueeze(1)  # (B,1,T,T)
        if pad_mask is not None:
            scores = scores.masked_fill(
                pad_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        attn_w = torch.nan_to_num(scores.softmax(-1), nan=0.0)
        out = self.out_proj(
            torch.matmul(attn_w, v).transpose(1, 2).reshape(B, T, -1))
        return out, (attn_w if return_attn else None)

class RoPELayer(nn.Module):
    def __init__(self, d_model, n_heads, mlp_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = RoPEAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp   = nn.Sequential(
            nn.Linear(d_model, mlp_width), nn.GELU(),
            nn.Linear(mlp_width, d_model))

    def forward(self, x, cos, sin, pad_mask=None, struct_mask=None,
                return_attn=False):
        ao, aw = self.attn(self.norm1(x), cos, sin, pad_mask, struct_mask,
                           return_attn)
        x = x + ao
        return x + self.mlp(self.norm2(x)), aw

class RoPETransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, mlp_width,
                 max_len=4096):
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

    def forward(self, input_ids, pad_mask=None, struct_mask=None,
                return_attn=False, zero_think_positions=None):
        B, T = input_ids.shape
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.tok_embed(input_ids)
        if zero_think_positions is not None:
            ts, te = zero_think_positions
            x[:, ts:te, :] = 0.0
        attn_list = [] if return_attn else None
        for layer in self.layers:
            x, aw = layer(x, cos, sin, pad_mask, struct_mask, return_attn)
            if return_attn:
                attn_list.append(aw)
        return self.lm_head(self.norm(x)), attn_list

# ─── METRICS ──────────────────────────────────────────────────────────────────

def compute_metrics(logits, labels):
    mask = labels != -100
    if mask.sum() == 0:
        return 0.0, 0.0
    preds   = logits.argmax(-1)
    correct = ((preds == labels) & mask).float()
    tok_acc = correct.sum() / mask.sum()
    seq_lab = mask.sum(-1); has_lbl = seq_lab > 0
    if not has_lbl.any():
        return tok_acc.item(), 0.0
    exact = (correct.sum(-1)[has_lbl] == seq_lab[has_lbl].float()).float().mean()
    return tok_acc.item(), exact.item()

@torch.no_grad()
def eval_set(model, eval_inp, eval_lbl, eval_regions, batch_size=4):
    model.eval()
    tok_list, ex_list, loss_list = [], [], []
    for i in range(0, len(eval_inp), batch_size):
        bi  = eval_inp[i:i+batch_size]
        bl  = eval_lbl[i:i+batch_size]
        br  = eval_regions[i:i+batch_size]
        inp  = pad_sequence(bi, batch_first=True, padding_value=PAD_ID).to(DEVICE)
        lbl  = pad_sequence(bl, batch_first=True, padding_value=-100).to(DEVICE)
        T    = inp.shape[1]
        sm   = torch.stack([build_struct_mask(r, T, DEVICE) for r in br], dim=0)
        logits, _ = model(inp, inp == PAD_ID, sm)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), lbl.view(-1),
                               ignore_index=-100)
        tt, te = compute_metrics(logits, lbl)
        tok_list.append(tt); ex_list.append(te); loss_list.append(loss.item())
    return {"tok": float(np.mean(tok_list)),
            "exact": float(np.mean(ex_list)),
            "loss":  float(np.mean(loss_list))}

@torch.no_grad()
def eval_per_puzzle(model, eval_inp, eval_lbl, eval_regions, eval_names,
                    puzzle_names):
    model.eval()
    per = {n: {"te": [], "tt": []} for n in puzzle_names}
    for i in range(len(eval_inp)):
        inp    = eval_inp[i].unsqueeze(0).to(DEVICE)
        lbl    = eval_lbl[i].unsqueeze(0).to(DEVICE)
        T      = inp.shape[1]
        sm     = build_struct_mask(eval_regions[i], T, DEVICE).unsqueeze(0)
        logits, _ = model(inp, struct_mask=sm)
        tt, te = compute_metrics(logits, lbl)
        n = eval_names[i]
        per[n]["te"].append(te); per[n]["tt"].append(tt)
    return {n: {"test_exact": float(np.mean(per[n]["te"])),
                "test_tok":   float(np.mean(per[n]["tt"]))}
            for n in puzzle_names}

# ─── ATTENTION ANALYSIS ───────────────────────────────────────────────────────

def _build_rmasks(regions, T):
    rmasks = {}
    demo_m = torch.zeros(T, dtype=torch.bool)
    for s, e in regions.get("demo", []):
        demo_m[s:e] = True
    rmasks["demo"] = demo_m

    tins, tine = regions.get("test_in", (0, 0))
    tin_m = torch.zeros(T, dtype=torch.bool); tin_m[tins:tine] = True
    rmasks["test_in"] = tin_m

    ts, te = regions.get("think", (0, 0))
    think_m = torch.zeros(T, dtype=torch.bool); think_m[ts:te] = True
    rmasks["think"] = think_m

    tms, tme = regions.get("test_mask", (0, 0))
    tm_m = torch.zeros(T, dtype=torch.bool); tm_m[tms:tme] = True
    rmasks["test_mask"] = tm_m

    assigned = demo_m | tin_m | think_m | tm_m
    rmasks["other"] = ~assigned
    return rmasks

def _extract_fracs(attn_mean, query_mask, rmasks):
    qattn = attn_mean[query_mask]
    if qattn.shape[0] == 0:
        return {r: 0.0 for r in REGION_NAMES}
    return {r: float(qattn[:, rmasks[r].cpu().numpy()].sum(-1).mean())
            for r in REGION_NAMES}

@torch.no_grad()
def analyze_attention(model, puzzles, puzzle_names, n_examples=8,
                      query_type="think"):
    """query_type: 'think' or 'test_mask'"""
    model.eval()
    layer_fracs = {l: [] for l in range(N_LAYERS)}

    for name in random.choices(puzzle_names, k=n_examples):
        perm    = random_color_perm()
        inp_list, _, regions = make_sequence(puzzles[name], perm, K_THINK)
        inp_t   = torch.tensor(inp_list, dtype=torch.long).unsqueeze(0).to(DEVICE)
        T       = inp_t.shape[1]
        sm      = build_struct_mask(regions, T, DEVICE).unsqueeze(0)
        _, attn = model(inp_t, struct_mask=sm, return_attn=True)
        rmasks  = _build_rmasks(regions, T)

        if query_type == "think":
            ts, te = regions.get("think", (0, 0))
            q_mask = torch.zeros(T, dtype=torch.bool); q_mask[ts:te] = True
        else:  # test_mask
            tms, tme = regions.get("test_mask", (0, 0))
            q_mask = torch.zeros(T, dtype=torch.bool); q_mask[tms:tme] = True

        for l, aw in enumerate(attn):
            fracs = _extract_fracs(aw[0].mean(0).cpu(), q_mask, rmasks)
            layer_fracs[l].append(list(fracs.values()))
        del attn

    result = {"query_type": query_type, "region_names": REGION_NAMES,
              "n_examples": n_examples, "layers": {}}
    for l in range(N_LAYERS):
        arr = np.array(layer_fracs[l])
        result["layers"][str(l)] = {
            r: float(arr[:, ri].mean()) for ri, r in enumerate(REGION_NAMES)
        }
    all_arr = np.array([np.array(layer_fracs[l]).mean(0)
                        for l in range(N_LAYERS)])
    result["mean_over_layers"] = {
        r: float(all_arr[:, ri].mean()) for ri, r in enumerate(REGION_NAMES)
    }
    return result

# ─── THINK ZERO-OUT ───────────────────────────────────────────────────────────

@torch.no_grad()
def eval_think_zeroed(model, eval_inp, eval_lbl, eval_regions, eval_names,
                      puzzle_names):
    model.eval()
    per_normal = {n: [] for n in puzzle_names}
    per_zeroed = {n: [] for n in puzzle_names}

    for i in range(len(eval_inp)):
        inp      = eval_inp[i].unsqueeze(0).to(DEVICE)
        lbl      = eval_lbl[i].unsqueeze(0).to(DEVICE)
        regions  = eval_regions[i]
        name     = eval_names[i]
        T        = inp.shape[1]
        sm       = build_struct_mask(regions, T, DEVICE).unsqueeze(0)
        think_r  = regions.get("think", (0, 0))

        logits_n, _ = model(inp, struct_mask=sm)
        _, ex_n = compute_metrics(logits_n, lbl)

        logits_z, _ = model(inp, struct_mask=sm, zero_think_positions=think_r)
        _, ex_z = compute_metrics(logits_z, lbl)

        per_normal[name].append(ex_n)
        per_zeroed[name].append(ex_z)

    return {n: {"normal_exact": float(np.mean(per_normal[n])),
                "zeroed_exact": float(np.mean(per_zeroed[n])),
                "delta":        round(float(np.mean(per_zeroed[n]))
                                      - float(np.mean(per_normal[n])), 4)}
            for n in puzzle_names}

# ─── LOGGERS ──────────────────────────────────────────────────────────────────

class JSONLineLogger:
    def __init__(self, p): self.f = open(p, 'w')
    def log(self, e): self.f.write(json.dumps(e) + '\n'); self.f.flush()
    def close(self): self.f.close()

class JSONDictLogger:
    def __init__(self, p): self.path = p; self.data = {}; self._save()
    def log(self, k, v): self.data[k] = v; self._save()
    def _save(self):
        with open(self.path, 'w') as f: json.dump(self.data, f, indent=2)

# ─── TRAINING ─────────────────────────────────────────────────────────────────

def train(model, puzzles, train_names, heldout_names, log_dir):
    train_eval_inp, train_eval_lbl, train_eval_reg, train_eval_names = \
        gen_eval_set(puzzles, train_names, n_per_puzzle=20)
    held_eval_inp, held_eval_lbl, held_eval_reg, held_eval_names = \
        gen_eval_set(puzzles, heldout_names, n_per_puzzle=20)

    metrics_log   = JSONLineLogger(os.path.join(log_dir, "metrics.jsonl"))
    per_puz_log   = JSONDictLogger(os.path.join(log_dir, "per_puzzle.json"))
    mask_attn_log = JSONDictLogger(os.path.join(log_dir, "mask_attention.json"))
    think_attn_log= JSONDictLogger(os.path.join(log_dir, "think_attention.json"))

    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS)

    running_loss = 0.0
    best_train   = 0.0
    best_held    = 0.0

    hdr = (f"{'Step':>6}  {'TrainLoss':>9}  {'TrainTok':>8}  "
           f"{'TrainEx':>8}  {'HeldTok':>8}  {'HeldEx':>8}")
    print(hdr); print("─" * len(hdr))

    pbar = tqdm(range(1, N_STEPS + 1), desc="Novel", unit="step",
                dynamic_ncols=True)

    for step in pbar:
        model.train()
        inp, lbl, pm, sm = gen_batch(puzzles, train_names, BATCH_SIZE, DEVICE)
        logits, _ = model(inp, pm, sm)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), lbl.view(-1),
                               ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        running_loss += loss.item()

        if step % EVAL_EVERY == 0:
            tr = eval_set(model, train_eval_inp, train_eval_lbl, train_eval_reg)
            ho = eval_set(model, held_eval_inp,  held_eval_lbl,  held_eval_reg)
            best_train = max(best_train, tr["exact"])
            best_held  = max(best_held,  ho["exact"])
            avg_loss = running_loss / EVAL_EVERY; running_loss = 0.0
            entry = {"step": step,
                     "train_loss": round(avg_loss,   6),
                     "train_tok":  round(tr["tok"],  6),
                     "train_exact":round(tr["exact"],6),
                     "held_tok":   round(ho["tok"],  6),
                     "held_exact": round(ho["exact"],6)}
            metrics_log.log(entry)
            pbar.set_postfix(tr=f"{tr['exact']:.3f}", ho=f"{ho['exact']:.3f}")
            tqdm.write(
                f"{step:>6}  {avg_loss:>9.4f}  {tr['tok']:>8.4f}  "
                f"{tr['exact']:>8.4f}  {ho['tok']:>8.4f}  {ho['exact']:>8.4f}")

        if step % DIAG_EVERY == 0:
            # Per-puzzle breakdown
            tr_pp = eval_per_puzzle(model, train_eval_inp, train_eval_lbl,
                                    train_eval_reg, train_eval_names,
                                    train_names)
            ho_pp = eval_per_puzzle(model, held_eval_inp,  held_eval_lbl,
                                    held_eval_reg,  held_eval_names,
                                    heldout_names)
            per_puz_log.log(f"step_{step}",
                            {"train": tr_pp, "heldout": ho_pp})

            # Sort and print training bottom 5 / heldout all
            sorted_tr = sorted(tr_pp.items(),
                               key=lambda x: x[1]["test_exact"])
            sorted_ho = sorted(ho_pp.items(),
                               key=lambda x: x[1]["test_exact"])

            tqdm.write(f"\n  ── @ step {step} ──")
            tqdm.write(f"  TRAINING bottom 5:")
            for n, r in sorted_tr[:5]:
                tqdm.write(f"    {n:<20} {r['test_exact']:.3f}")
            tqdm.write(f"  TRAINING top 3:")
            for n, r in sorted_tr[-3:]:
                tqdm.write(f"    {n:<20} {r['test_exact']:.3f}")

            tqdm.write(f"\n  HELD-OUT all (ordered by exact):")
            for n, r in sorted_ho:
                flag = "  *** NONZERO ***" if r["test_exact"] > 0 else ""
                tqdm.write(f"    {n:<20} {r['test_exact']:.3f}{flag}")

            tqdm.write(f"\n  best_train={best_train:.4f}  best_held={best_held:.4f}")

            # Attention analyses (on training puzzles)
            tqdm.write(f"\n  Attention analyses (8 training examples)...")
            ma = analyze_attention(model, puzzles, train_names, 8, "test_mask")
            mask_attn_log.log(f"step_{step}", ma)
            ta = analyze_attention(model, puzzles, train_names, 8, "think")
            think_attn_log.log(f"step_{step}", ta)

            tqdm.write(f"  MASK→region (key: THINK frac):")
            for r in REGION_NAMES:
                f = ma["mean_over_layers"][r]
                bar = "█" * int(f * 50)
                mk = " <<<" if r == "think" else ""
                tqdm.write(f"    {r:<12}  {f:.4f}  {bar}{mk}")
            tqdm.write(f"  THINK→region:")
            for r in ["demo", "test_mask", "test_in"]:
                f = ta["mean_over_layers"][r]
                tqdm.write(f"    {r:<12}  {f:.4f}")
            tqdm.write("")

    metrics_log.close()
    return (best_train, best_held,
            train_eval_inp, train_eval_lbl, train_eval_reg, train_eval_names,
            held_eval_inp,  held_eval_lbl,  held_eval_reg,  held_eval_names)

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    os.makedirs(OUT_DIR, exist_ok=True)

    puzzles      = load_puzzles(DATA_PATH)
    all_names    = sorted(puzzles.keys())
    heldout_names = HELD_OUT
    train_names  = [n for n in all_names if n not in set(HELD_OUT)]

    print("=" * 70)
    print("EXP C — Novel Puzzle Generalization")
    print("=" * 70)
    print(f"Device:  {DEVICE}")
    print(f"Train:   {len(train_names)} puzzles  (from scratch)")
    print(f"Held-out:{len(heldout_names)} puzzles  (never seen during training)")
    print(f"Arch:    bottleneck (MASK→THINK+test_in+self only)")
    print(f"Steps:   {N_STEPS}  LR: {LR}  K: {K_THINK}")
    print()
    print(f"Held-out puzzles:")
    labels = {
        "0d3d703e": "color swap (CANARY)",
        "aabf363d": "recolor blob",
        "49d1d64f": "2x2→4x4 expand",
        "62c24649": "3x3→6x6 mirror",
        "007bbfb7": "tile 3x3→9x9",
        "41e4d17e": "cross through rect",
        "57aa92db": "extend shape by marker",
        "b548a754": "resize rect to pixel",
        "08ed6ac7": "color by column depth",
        "54d9e175": "color lookup table",
    }
    for n in heldout_names:
        print(f"  {n}  {labels.get(n, '')}")
    print()
    print(f"Pass criterion: any held-out exact > 0%")
    print(f"  0d3d703e > 0% = any generalization at all")
    print(f"  ≥3 held-out puzzles > 0% = meaningful generalization")
    print()
    print(f"Output: {OUT_DIR}/")
    print()

    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump({
            "n_steps": N_STEPS, "lr": LR, "K_think": K_THINK,
            "batch_size": BATCH_SIZE,
            "train_puzzles": train_names,
            "heldout_puzzles": heldout_names,
            "attention_mask": "test_mask_sees_only_think_testin_self",
            "note": (
                "Novel puzzle generalization test. Train on 30, eval cold on 10. "
                "Bottleneck architecture from scratch. No verify loss."
            )
        }, f, indent=2)

    model = RoPETransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS,
                             MLP_WIDTH).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params/1e6:.2f}M params  (d={D_MODEL}, L={N_LAYERS}, "
          f"h={N_HEADS}, mlp={MLP_WIDTH})\n")

    # ── Training ──────────────────────────────────────────────────────────────
    print("=" * 70)
    print("TRAINING (100K steps, from scratch)")
    print("=" * 70)
    (best_train, best_held,
     tr_inp, tr_lbl, tr_reg, tr_names,
     ho_inp, ho_lbl, ho_reg, ho_names) = train(
        model, puzzles, train_names, heldout_names, OUT_DIR)

    # Save checkpoint
    ckpt_path = os.path.join(OUT_DIR, "checkpoint.pt")
    torch.save({"model_state": model.state_dict(), "step": N_STEPS,
                "best_train": best_train, "best_held": best_held,
                "train_puzzles": train_names,
                "heldout_puzzles": heldout_names}, ckpt_path)
    print(f"\n  Checkpoint: {ckpt_path}")

    # ── Final per-puzzle eval ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("FINAL PER-PUZZLE EVAL")
    print("=" * 70)

    tr_pp = eval_per_puzzle(model, tr_inp, tr_lbl, tr_reg,
                            tr_names, train_names)
    ho_pp = eval_per_puzzle(model, ho_inp, ho_lbl, ho_reg,
                            ho_names, heldout_names)

    print("\n  TRAINING puzzles:")
    print(f"  {'Puzzle':<20}  {'exact':>6}")
    for n, r in sorted(tr_pp.items(), key=lambda x: x[1]["test_exact"]):
        print(f"  {n:<20}  {r['test_exact']:>6.3f}")
    tr_mean = np.mean([v["test_exact"] for v in tr_pp.values()])
    print(f"  MEAN: {tr_mean:.4f}")

    print("\n  HELD-OUT puzzles (critical result):")
    print(f"  {'Puzzle':<20}  {'exact':>6}  {'label'}")
    any_nonzero = False
    for n in heldout_names:
        r = ho_pp[n]
        flag = "  *** GENERALIZES ***" if r["test_exact"] > 0 else ""
        if r["test_exact"] > 0:
            any_nonzero = True
        print(f"  {n:<20}  {r['test_exact']:>6.3f}  {labels.get(n,'')}{flag}")
    ho_mean = np.mean([v["test_exact"] for v in ho_pp.values()])
    print(f"  MEAN: {ho_mean:.4f}")

    # ── THINK zero-out on held-out ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("THINK ZERO-OUT (held-out puzzles only)")
    print("=" * 70)
    zero_results = eval_think_zeroed(
        model, ho_inp, ho_lbl, ho_reg, ho_names, heldout_names)

    with open(os.path.join(OUT_DIR, "inference_ablations.json"), "w") as f:
        json.dump(zero_results, f, indent=2)

    print(f"\n  {'Puzzle':<20}  {'Normal':>8}  {'Zeroed':>8}  {'Delta':>7}")
    print(f"  {'─'*20}  {'─'*8}  {'─'*8}  {'─'*7}")
    for n in heldout_names:
        v = zero_results[n]
        print(f"  {n:<20}  {v['normal_exact']:>8.3f}  {v['zeroed_exact']:>8.3f}"
              f"  {v['delta']:>7.3f}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Train exact (30 puzzles):    {tr_mean:.4f}  (best: {best_train:.4f})")
    print(f"  Held-out exact (10 puzzles): {ho_mean:.4f}  (best: {best_held:.4f})")
    print()

    if any_nonzero:
        nonzero = [(n, ho_pp[n]["test_exact"]) for n in heldout_names
                   if ho_pp[n]["test_exact"] > 0]
        print(f"  RESULT: GENERALIZATION DETECTED on {len(nonzero)}/10 held-out puzzles:")
        for n, ex in sorted(nonzero, key=lambda x: -x[1]):
            print(f"    {n}  ({labels.get(n,'')}):  {ex:.3f}")
        if len(nonzero) >= 3:
            print("\n  STRONG generalization (≥3 puzzles). THINK compression is")
            print("  learning general rule induction, not memorization.")
        else:
            print("\n  WEAK generalization (1-2 puzzles). Model has some general")
            print("  ability but mostly puzzle-specific. Promising for Phase 2.")
    else:
        print(f"  RESULT: NO generalization. Held-out exact = {ho_mean:.4f}")
        print(f"  The model memorized training rules rather than learning general")
        print(f"  in-context rule induction through THINK tokens.")
        print()
        if tr_mean < 0.5:
            print(f"  Note: Training exact = {tr_mean:.4f} < 50% — training also failed.")
            print(f"  The bottleneck from scratch may need more steps or higher LR.")
            print(f"  Consider extending to 200K steps.")
        else:
            print(f"  Training exact = {tr_mean:.4f}. Model learned training rules but")
            print(f"  cannot transfer to unseen rules at this scale/architecture.")

    print(f"\n  Output files: {OUT_DIR}/")


if __name__ == "__main__":
    main()
