"""
EXP C v6b — Deep Analysis
==========================
Re-trains Stage 1 from the Stage 0 checkpoint (30K steps, same config as v6b),
saves a Stage 1 checkpoint, then runs all diagnostic experiments:

1. MASK attention: where do test output MASK positions attend?
   Breakdown: THINK tokens vs visible demos vs removed demo positions vs test input.
   If MASK→THINK attention is low, the model reads visible demos directly for output
   and THINK tokens are passengers.

2. VERIFY_MASK attention: where do verify mask positions attend?
   If THINK tokens encode removed demo info, VERIFY_MASKs should attend strongly
   to THINK positions.

3. THINK zero-out at inference: zero out THINK token embeddings before the first
   layer. If test exact barely drops, the model's output path ignores THINK tokens.

4. Also logged during training: THINK attention analysis (same as v6b, for comparison).

Outputs: analysis/results/expC_v6b_deep/
  config.json
  stage1_metrics.jsonl       — step metrics during re-training
  stage1_per_puzzle.json     — per-puzzle at DIAG_EVERY steps
  stage1_think_attention.json
  stage1_mask_attention.json     — NEW: where MASK tokens attend
  stage1_verify_attention.json   — NEW: where VERIFY_MASK tokens attend
  stage1_checkpoint.pt           — final trained model
  inference_ablations.json       — THINK zero-out results per puzzle
"""

import os, math, random, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

# ─── CONFIG ───────────────────────────────────────────────────────────────────

STAGE0_CKPT  = "analysis/results/expC_v6b/stage0_checkpoint.pt"
DATA_PATH    = "data/arc40-1000aug/test_puzzles.json"
OUT_DIR      = "analysis/results/expC_v6b_deep"

N_STEPS      = 30_000
LR           = 1e-4
K_THINK      = 16
N_REMOVE     = 2
LAMBDA_VERIFY = 0.5
EVAL_EVERY   = 1_000
DIAG_EVERY   = 5_000
BATCH_SIZE   = 8

D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH = 256, 4, 4, 1024
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

SEP_ID, MASK_ID, PAD_ID, THINK_ID = 10, 11, 12, 13
VOCAB_SIZE = 14

REGION_NAMES = [
    "visible_demo", "removed_demo_in", "removed_demo_out",
    "think", "test_in", "test_mask", "other",
]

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

def make_stage1_sequence(puzzle, perm=None, n_remove=2, K=16):
    if perm is None:
        perm = list(range(10))
    n_demos = len(puzzle["train"])
    n_remove_actual = max(0, min(n_remove, n_demos - 1))
    n_keep = n_demos - n_remove_actual

    tokens, test_labels, verify_labels = [], [], []
    pos = 0
    regions = {"visible_demo": [], "removed_demo_in": [], "removed_demo_out": []}

    for i in range(n_keep):
        di, do_ = puzzle["train"][i]
        d_in  = apply_perm_grid(di,  perm).flatten().tolist()
        d_out = apply_perm_grid(do_, perm).flatten().tolist()
        seg_start = pos
        tokens        += d_in + [SEP_ID] + d_out + [SEP_ID]
        test_labels   += [-100] * (len(d_in) + 1 + len(d_out) + 1)
        verify_labels += [-100] * (len(d_in) + 1 + len(d_out) + 1)
        pos += len(d_in) + 1 + len(d_out) + 1
        regions["visible_demo"].append((seg_start, pos))

    for i in range(n_keep, n_demos):
        di, do_ = puzzle["train"][i]
        d_in  = apply_perm_grid(di,  perm).flatten().tolist()
        d_out = apply_perm_grid(do_, perm).flatten().tolist()
        in_start = pos
        tokens        += d_in + [SEP_ID]
        test_labels   += [-100] * (len(d_in) + 1)
        verify_labels += [-100] * (len(d_in) + 1)
        pos += len(d_in) + 1
        regions["removed_demo_in"].append((in_start, pos))
        out_start = pos
        tokens        += [MASK_ID] * len(d_out) + [SEP_ID]
        test_labels   += [-100] * (len(d_out) + 1)
        verify_labels += d_out + [-100]
        pos += len(d_out) + 1
        regions["removed_demo_out"].append((out_start, out_start + len(d_out)))

    ti, to_ = puzzle["test"]
    t_in  = apply_perm_grid(ti,  perm).flatten().tolist()
    t_out = apply_perm_grid(to_, perm).flatten().tolist()
    tin_start = pos
    tokens        += t_in + [SEP_ID]
    test_labels   += [-100] * (len(t_in) + 1)
    verify_labels += [-100] * (len(t_in) + 1)
    pos += len(t_in) + 1
    regions["test_in"] = (tin_start, pos)

    think_start = pos
    tokens        += [THINK_ID] * K
    test_labels   += [-100] * K
    verify_labels += [-100] * K
    pos += K
    regions["think"] = (think_start, think_start + K)

    tmask_start = pos
    tokens        += [MASK_ID] * len(t_out)
    test_labels   += t_out
    verify_labels += [-100] * len(t_out)
    pos += len(t_out)
    regions["test_mask"] = (tmask_start, pos)

    return tokens, test_labels, verify_labels, regions

def gen_batch(puzzles, puzzle_names, batch_size, device):
    all_inp, all_tlbl, all_vlbl = [], [], []
    for _ in range(batch_size):
        name = random.choice(puzzle_names)
        perm = random_color_perm()
        inp, tlbl, vlbl, _ = make_stage1_sequence(puzzles[name], perm, N_REMOVE, K_THINK)
        all_inp.append(torch.tensor(inp,  dtype=torch.long))
        all_tlbl.append(torch.tensor(tlbl, dtype=torch.long))
        all_vlbl.append(torch.tensor(vlbl, dtype=torch.long))
    inp_pad  = pad_sequence(all_inp,  batch_first=True, padding_value=PAD_ID)
    tlbl_pad = pad_sequence(all_tlbl, batch_first=True, padding_value=-100)
    vlbl_pad = pad_sequence(all_vlbl, batch_first=True, padding_value=-100)
    return (inp_pad.to(device), tlbl_pad.to(device),
            vlbl_pad.to(device), (inp_pad == PAD_ID).to(device))

def gen_eval_set(puzzles, puzzle_names, n_per_puzzle=20):
    all_inp, all_tlbl, all_vlbl, all_regions, all_names = [], [], [], [], []
    for name in puzzle_names:
        for _ in range(n_per_puzzle):
            perm = random_color_perm()
            inp, tlbl, vlbl, regions = make_stage1_sequence(
                puzzles[name], perm, N_REMOVE, K_THINK)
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
    return torch.cat([freqs, freqs], dim=-1).cos(), torch.cat([freqs, freqs], dim=-1).sin()

def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

def apply_rope(q, k, cos, sin):
    c, s = cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s

class RoPEAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads; self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin, pad_mask=None, return_attn=False):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(2)]
        q, k = apply_rope(q, k, cos, sin)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        attn_w = torch.nan_to_num(scores.softmax(-1), nan=0.0)
        out = self.out_proj(torch.matmul(attn_w, v).transpose(1, 2).reshape(B, T, -1))
        return out, (attn_w if return_attn else None)

class RoPELayer(nn.Module):
    def __init__(self, d_model, n_heads, mlp_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = RoPEAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp   = nn.Sequential(
            nn.Linear(d_model, mlp_width), nn.GELU(), nn.Linear(mlp_width, d_model))

    def forward(self, x, cos, sin, pad_mask=None, return_attn=False):
        ao, aw = self.attn(self.norm1(x), cos, sin, pad_mask, return_attn)
        x = x + ao
        return x + self.mlp(self.norm2(x)), aw

class RoPETransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, mlp_width, max_len=4096):
        super().__init__()
        self.d_model   = d_model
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

    def forward(self, input_ids, pad_mask=None, return_attn=False,
                zero_think_positions=None):
        B, T = input_ids.shape
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.tok_embed(input_ids)
        if zero_think_positions is not None:
            ts, te = zero_think_positions
            x[:, ts:te, :] = 0.0
        attn_list = [] if return_attn else None
        for layer in self.layers:
            x, aw = layer(x, cos, sin, pad_mask, return_attn)
            if return_attn:
                attn_list.append(aw)
        return self.lm_head(self.norm(x)), attn_list

# ─── METRICS & EVAL ───────────────────────────────────────────────────────────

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
def eval_global(model, eval_inp, eval_tlbl, eval_vlbl, batch_size=4):
    model.eval()
    out = {k: [] for k in ["test_tok","test_exact","verify_tok","verify_exact",
                             "test_loss","verify_loss"]}
    for i in range(0, len(eval_inp), batch_size):
        bi  = eval_inp[i:i+batch_size];  btl = eval_tlbl[i:i+batch_size]
        bvl = eval_vlbl[i:i+batch_size]
        inp  = pad_sequence(bi,  batch_first=True, padding_value=PAD_ID).to(DEVICE)
        tlbl = pad_sequence(btl, batch_first=True, padding_value=-100).to(DEVICE)
        vlbl = pad_sequence(bvl, batch_first=True, padding_value=-100).to(DEVICE)
        logits, _ = model(inp, inp == PAD_ID)
        tl = F.cross_entropy(logits.view(-1, VOCAB_SIZE), tlbl.view(-1), ignore_index=-100)
        hv = (vlbl != -100).any()
        vl = (F.cross_entropy(logits.view(-1, VOCAB_SIZE), vlbl.view(-1), ignore_index=-100)
              if hv else torch.tensor(0.0))
        tt, te = compute_metrics(logits, tlbl); vt, ve = compute_metrics(logits, vlbl)
        out["test_loss"].append(tl.item()); out["verify_loss"].append(vl.item())
        out["test_tok"].append(tt); out["test_exact"].append(te)
        out["verify_tok"].append(vt); out["verify_exact"].append(ve)
    return {k: float(np.mean(v)) for k, v in out.items()}

@torch.no_grad()
def eval_per_puzzle(model, eval_inp, eval_tlbl, eval_vlbl, eval_names, puzzle_names):
    model.eval()
    per = {n: {"tt":[],"te":[],"vt":[],"ve":[]} for n in puzzle_names}
    for i in range(len(eval_inp)):
        inp  = eval_inp[i].unsqueeze(0).to(DEVICE)
        tlbl = eval_tlbl[i].unsqueeze(0).to(DEVICE)
        vlbl = eval_vlbl[i].unsqueeze(0).to(DEVICE)
        logits, _ = model(inp)
        tt, te = compute_metrics(logits, tlbl); vt, ve = compute_metrics(logits, vlbl)
        n = eval_names[i]
        per[n]["tt"].append(tt); per[n]["te"].append(te)
        per[n]["vt"].append(vt); per[n]["ve"].append(ve)
    return {n: {"test_tok":float(np.mean(per[n]["tt"])),"test_exact":float(np.mean(per[n]["te"])),
                "verify_tok":float(np.mean(per[n]["vt"])),"verify_exact":float(np.mean(per[n]["ve"]))}
            for n in puzzle_names}

# ─── ATTENTION ANALYSIS ───────────────────────────────────────────────────────

def _build_region_masks(regions, T):
    """Build boolean position masks for each region type."""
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
    return rmasks


def _extract_region_fracs(attn_mean, query_mask, rmasks, T):
    """
    attn_mean: [T, T] mean-over-heads attention matrix
    query_mask: boolean [T] — which positions are the "from" tokens
    Returns dict of {region: mean_frac_of_attention}
    """
    qattn = attn_mean[query_mask]  # [n_queries, T]
    if qattn.shape[0] == 0:
        return {r: 0.0 for r in REGION_NAMES}
    fracs = {}
    for rname in REGION_NAMES:
        mask = rmasks[rname].cpu().numpy()
        fracs[rname] = float(qattn[:, mask].sum(-1).mean().item())
    return fracs


@torch.no_grad()
def analyze_attention(model, puzzles, puzzle_names, n_examples=8,
                      n_remove=2, K=16, query_type="think"):
    """
    Compute mean attention from query_type positions to each region.
    query_type: "think" | "test_mask" | "verify_mask"

    Returns dict suitable for JSON logging.
    """
    model.eval()
    layer_fracs = {l: [] for l in range(N_LAYERS)}
    per_token_fracs_last = []

    for name in random.choices(puzzle_names, k=n_examples):
        perm = random_color_perm()
        inp_list, _, _, regions = make_stage1_sequence(
            puzzles[name], perm, n_remove, K)
        inp_t = torch.tensor(inp_list, dtype=torch.long).unsqueeze(0).to(DEVICE)
        T = inp_t.shape[1]

        _, all_attn = model(inp_t, return_attn=True)
        rmasks = _build_region_masks(regions, T)

        # Determine query positions
        if query_type == "think":
            ts, te = regions.get("think", (0, 0))
            q_mask = torch.zeros(T, dtype=torch.bool); q_mask[ts:te] = True
        elif query_type == "test_mask":
            tms, tme = regions.get("test_mask", (0, 0))
            q_mask = torch.zeros(T, dtype=torch.bool); q_mask[tms:tme] = True
        elif query_type == "verify_mask":
            q_mask = torch.zeros(T, dtype=torch.bool)
            for s, e in regions.get("removed_demo_out", []):
                q_mask[s:e] = True
        else:
            raise ValueError(query_type)

        for layer_idx, aw in enumerate(all_attn):
            attn = aw[0].mean(0).cpu()  # [T, T]
            fracs = _extract_region_fracs(attn, q_mask, rmasks, T)
            # Also compute per-query-token fracs for the last layer
            if layer_idx == N_LAYERS - 1:
                qattn = attn[q_mask]  # [n_q, T]
                per_tok = []
                for ki in range(qattn.shape[0]):
                    tok_fracs = {}
                    for rname in REGION_NAMES:
                        mask = rmasks[rname].cpu().numpy()
                        tok_fracs[rname] = float(qattn[ki, mask].sum().item())
                    per_tok.append(tok_fracs)
                per_token_fracs_last.append(per_tok)
            layer_fracs[layer_idx].append(list(fracs.values()))
        del all_attn

    # Aggregate
    result = {"n_examples": n_examples, "query_type": query_type,
              "region_names": REGION_NAMES, "layers": {}}
    for layer_idx in range(N_LAYERS):
        arr = np.array(layer_fracs[layer_idx])  # [n_ex, n_regions]
        result["layers"][str(layer_idx)] = {
            r: float(arr[:, ri].mean()) for ri, r in enumerate(REGION_NAMES)
        }
    all_arr = np.array([
        np.array(layer_fracs[l]).mean(0) for l in range(N_LAYERS)
    ])
    result["mean_over_layers"] = {
        r: float(all_arr[:, ri].mean()) for ri, r in enumerate(REGION_NAMES)
    }
    # Per-query-token (last layer, averaged over examples)
    if per_token_fracs_last:
        # Different examples may have different numbers of query tokens
        # Take mean per position index (up to min length)
        max_tok = max(len(x) for x in per_token_fracs_last)
        per_tok_mean = []
        for ki in range(max_tok):
            valid = [x[ki] for x in per_token_fracs_last if ki < len(x)]
            per_tok_mean.append(
                {r: float(np.mean([v[r] for v in valid])) for r in REGION_NAMES})
        result["per_query_token_last_layer"] = per_tok_mean
    return result

# ─── THINK ZERO-OUT EXPERIMENT ────────────────────────────────────────────────

@torch.no_grad()
def eval_think_zeroed(model, eval_inp, eval_tlbl, eval_vlbl, eval_regions,
                      eval_names, puzzle_names):
    """
    Inference with THINK token embeddings replaced by zeros before first layer.
    The model still sees THINK positions (via RoPE positions), but their
    content representation is zero — so any THINK-token-specific computation
    must come from self-attention to other tokens (no initial content signal).

    Compare: normal inference vs zeroed-THINK inference.
    Metric: test exact for each.
    """
    model.eval()
    per_normal = {n: [] for n in puzzle_names}
    per_zeroed = {n: [] for n in puzzle_names}

    for i in range(len(eval_inp)):
        inp  = eval_inp[i].unsqueeze(0).to(DEVICE)
        tlbl = eval_tlbl[i].unsqueeze(0).to(DEVICE)
        regions = eval_regions[i]
        name = eval_names[i]
        think_range = regions.get("think", (0, 0))

        # Normal
        logits_n, _ = model(inp)
        _, ex_n = compute_metrics(logits_n, tlbl)

        # Zero out THINK embeddings
        logits_z, _ = model(inp, zero_think_positions=think_range)
        _, ex_z = compute_metrics(logits_z, tlbl)

        per_normal[name].append(ex_n)
        per_zeroed[name].append(ex_z)

    results = {}
    for name in puzzle_names:
        norm = float(np.mean(per_normal[name]))
        zero = float(np.mean(per_zeroed[name]))
        results[name] = {
            "normal_exact":  norm,
            "zeroed_exact":  zero,
            "delta":         round(zero - norm, 4),
        }
    return results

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

def train_stage1(model, puzzles, puzzle_names, log_dir):
    eval_inp, eval_tlbl, eval_vlbl, eval_regions, eval_names = \
        gen_eval_set(puzzles, puzzle_names, n_per_puzzle=20)

    metrics_log  = JSONLineLogger(os.path.join(log_dir, "stage1_metrics.jsonl"))
    per_puz_log  = JSONDictLogger(os.path.join(log_dir, "stage1_per_puzzle.json"))
    think_attn_log  = JSONDictLogger(os.path.join(log_dir, "stage1_think_attention.json"))
    mask_attn_log   = JSONDictLogger(os.path.join(log_dir, "stage1_mask_attention.json"))
    verify_attn_log = JSONDictLogger(os.path.join(log_dir, "stage1_verify_attention.json"))

    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS)

    running_tl = running_vl = 0.0
    best_test_exact = 0.0

    hdr = (f"{'Step':>6}  {'TestLoss':>9}  {'VerLoss':>8}  "
           f"{'TestTok':>8}  {'TestEx':>7}  {'VerTok':>8}  {'VerEx':>7}")
    print(hdr); print("─" * len(hdr))

    pbar = tqdm(range(1, N_STEPS + 1), desc="Stage 1", unit="step", dynamic_ncols=True)

    for step in pbar:
        model.train()
        inp, tlbl, vlbl, pm = gen_batch(puzzles, puzzle_names, BATCH_SIZE, DEVICE)
        logits, _ = model(inp, pm)
        tl = F.cross_entropy(logits.view(-1, VOCAB_SIZE), tlbl.view(-1), ignore_index=-100)
        hv = (vlbl != -100).any()
        vl = (F.cross_entropy(logits.view(-1, VOCAB_SIZE), vlbl.view(-1), ignore_index=-100)
              if hv else torch.tensor(0.0, device=DEVICE))
        loss = tl + LAMBDA_VERIFY * vl
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        running_tl += tl.item()
        running_vl += vl.item() if hv else 0.0

        if step % EVAL_EVERY == 0:
            m = eval_global(model, eval_inp, eval_tlbl, eval_vlbl)
            best_test_exact = max(best_test_exact, m["test_exact"])
            avg_tl, avg_vl = running_tl / EVAL_EVERY, running_vl / EVAL_EVERY
            running_tl = running_vl = 0.0
            metrics_log.log({"step": step, **{k: round(v,6) for k,v in m.items()}})
            pbar.set_postfix(t_ex=f"{m['test_exact']:.3f}", v_ex=f"{m['verify_exact']:.3f}")
            tqdm.write(f"{step:>6}  {m['test_loss']:>9.4f}  {m['verify_loss']:>8.4f}  "
                       f"{m['test_tok']:>8.4f}  {m['test_exact']:>7.4f}  "
                       f"{m['verify_tok']:>8.4f}  {m['verify_exact']:>7.4f}")

        if step % DIAG_EVERY == 0:
            # Per-puzzle
            per_puz = eval_per_puzzle(model, eval_inp, eval_tlbl, eval_vlbl,
                                      eval_names, puzzle_names)
            per_puz_log.log(f"step_{step}", per_puz)
            sorted_puz = sorted(per_puz.items(), key=lambda x: x[1]["test_exact"])
            tqdm.write(f"\n  Bottom 5 @ step {step}:")
            for name, r in sorted_puz[:5]:
                tqdm.write(f"    {name:<20} test={r['test_exact']:.3f}  "
                           f"verify={r['verify_exact']:.3f}")

            tqdm.write(f"\n  Computing attention analyses (8 examples each)...")
            # THINK attention
            ta = analyze_attention(model, puzzles, puzzle_names, 8, N_REMOVE,
                                   K_THINK, "think")
            think_attn_log.log(f"step_{step}", ta)

            # MASK attention (the key new experiment)
            ma = analyze_attention(model, puzzles, puzzle_names, 8, N_REMOVE,
                                   K_THINK, "test_mask")
            mask_attn_log.log(f"step_{step}", ma)

            # VERIFY_MASK attention
            va = analyze_attention(model, puzzles, puzzle_names, 8, N_REMOVE,
                                   K_THINK, "verify_mask")
            verify_attn_log.log(f"step_{step}", va)

            # Print MASK attention summary (the critical question)
            tqdm.write(f"\n  MASK attention (where test output attends to):")
            for rname in REGION_NAMES:
                frac = ma["mean_over_layers"][rname]
                bar = "█" * int(frac * 50)
                tqdm.write(f"    {rname:<25}  {frac:.4f}  {bar}")
            tqdm.write(f"\n  VERIFY_MASK attention (where verify positions attend to):")
            for rname in ["think", "visible_demo", "removed_demo_in"]:
                frac = va["mean_over_layers"][rname]
                bar = "█" * int(frac * 50)
                tqdm.write(f"    {rname:<25}  {frac:.4f}  {bar}")
            tqdm.write("")

    metrics_log.close()
    return best_test_exact, eval_inp, eval_tlbl, eval_vlbl, eval_regions, eval_names

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 70)
    print("EXP C v6b — Deep Analysis")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Step 1: Re-train Stage 1 (30K steps) → save checkpoint")
    print(f"Step 2: MASK attention, VERIFY_MASK attention, THINK zero-out")
    print(f"Output: {OUT_DIR}/")
    print()

    puzzles      = load_puzzles(DATA_PATH)
    puzzle_names = sorted(puzzles.keys())

    model = RoPETransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH).to(DEVICE)
    ckpt  = torch.load(STAGE0_CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded Stage 0 checkpoint (step {ckpt['step']}, exact={ckpt['best_exact']:.4f})")
    print(f"Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")
    print()

    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump({"n_steps": N_STEPS, "lr": LR, "K_think": K_THINK,
                   "n_remove": N_REMOVE, "lambda_verify": LAMBDA_VERIFY,
                   "experiments": ["mask_attention", "verify_attention", "think_zeroout"]},
                  f, indent=2)

    # ── Stage 1 training ──────────────────────────────────────────────────────
    print("=" * 70)
    print("STAGE 1 — Re-training (30K steps)")
    print("=" * 70)
    best_exact, eval_inp, eval_tlbl, eval_vlbl, eval_regions, eval_names = \
        train_stage1(model, puzzles, puzzle_names, OUT_DIR)

    # Save Stage 1 checkpoint
    ckpt_path = os.path.join(OUT_DIR, "stage1_checkpoint.pt")
    torch.save({"model_state": model.state_dict(), "step": N_STEPS,
                "best_exact": best_exact}, ckpt_path)
    print(f"\n  Stage 1 checkpoint saved: {ckpt_path}")
    print(f"  Best test exact: {best_exact:.4f}")

    # ── THINK zero-out experiment ─────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EXPERIMENT: THINK ZERO-OUT AT INFERENCE")
    print("=" * 70)
    print("Zeroing THINK token embeddings before first layer.")
    print("If test exact barely drops → model ignores THINK tokens.\n")

    zero_results = eval_think_zeroed(
        model, eval_inp, eval_tlbl, eval_vlbl, eval_regions, eval_names, puzzle_names)

    # Save results
    with open(os.path.join(OUT_DIR, "inference_ablations.json"), "w") as f:
        json.dump(zero_results, f, indent=2)

    normal_exacts = [v["normal_exact"] for v in zero_results.values()]
    zeroed_exacts = [v["zeroed_exact"] for v in zero_results.values()]
    deltas        = [v["delta"]        for v in zero_results.values()]

    print(f"  Mean normal exact:  {np.mean(normal_exacts):.4f}")
    print(f"  Mean zeroed exact:  {np.mean(zeroed_exacts):.4f}")
    print(f"  Mean delta:         {np.mean(deltas):+.4f}")
    print()
    print(f"  {'Puzzle':<20}  {'Normal':>7}  {'Zeroed':>7}  {'Delta':>7}")
    print("  " + "-" * 50)
    sorted_zero = sorted(zero_results.items(), key=lambda x: x[1]["delta"])
    for name, r in sorted_zero:
        flag = "  ← worst" if r["delta"] <= -0.5 else ("  ← best" if r["delta"] >= 0 else "")
        print(f"  {name:<20}  {r['normal_exact']:>7.3f}  {r['zeroed_exact']:>7.3f}  "
              f"{r['delta']:>+7.3f}{flag}")

    mean_delta = np.mean(deltas)
    print()
    if mean_delta <= -0.20:
        print(f"VERDICT: THINK tokens are CRITICAL. Zeroing drops {abs(mean_delta)*100:.1f}pp.")
        print("  The model's output path depends substantially on THINK token representations.")
    elif mean_delta <= -0.05:
        print(f"VERDICT: THINK tokens CONTRIBUTE. Zeroing drops {abs(mean_delta)*100:.1f}pp.")
        print("  Moderate dependence — THINK tokens help but aren't the only path.")
    else:
        print(f"VERDICT: THINK tokens are LARGELY BYPASSED. Only {abs(mean_delta)*100:.1f}pp drop.")
        print("  The output path routes mainly through visible demos, not THINK tokens.")
        print("  Check mask_attention.json: if MASK→THINK < 5%, confirms bypass route.")

    # ── Final attention summary ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("ATTENTION SUMMARY (final step)")
    print("=" * 70)

    mask_attn   = json.load(open(os.path.join(OUT_DIR, "stage1_mask_attention.json")))
    verify_attn = json.load(open(os.path.join(OUT_DIR, "stage1_verify_attention.json")))
    think_attn  = json.load(open(os.path.join(OUT_DIR, "stage1_think_attention.json")))

    last_step = max(mask_attn.keys(), key=lambda k: int(k.split("_")[1]))

    def print_attn(label, data, step_key):
        if step_key not in data: return
        m = data[step_key]["mean_over_layers"]
        print(f"\n  {label} (mean over {N_LAYERS} layers):")
        for rname in REGION_NAMES:
            frac = m.get(rname, 0)
            bar = "█" * int(frac * 40)
            print(f"    {rname:<25}  {frac:.4f}  {bar}")

    print_attn("THINK tokens attend TO:", think_attn, last_step)
    print_attn("MASK tokens attend TO:", mask_attn, last_step)
    print_attn("VERIFY_MASK tokens attend TO:", verify_attn, last_step)

    print("\n" + "=" * 70)
    print(f"All outputs in: {OUT_DIR}/")
    print("  stage1_think_attention.json   — THINK→region (reproduced)")
    print("  stage1_mask_attention.json    — MASK→region  [NEW]")
    print("  stage1_verify_attention.json  — VERIFY_MASK→region [NEW]")
    print("  inference_ablations.json      — zero-out results per puzzle [NEW]")
    print("=" * 70)

if __name__ == "__main__":
    main()
