"""
EXP C v6b — Attention Bottleneck
==================================
Same as v6b Stage 1, but with structural attention masking that eliminates
the bypass route. Test MASK tokens can ONLY attend to:
  - THINK tokens
  - test_in positions
  - other test_mask positions (self)

MASK tokens are BLOCKED from attending to:
  - visible_demo positions
  - removed_demo_in positions
  - removed_demo_out (VERIFY_MASK) positions

THINK tokens remain unrestricted — full bidirectional access to everything.
All other positions (visible_demo, removed_demo, etc.) also unrestricted.

Implementation: additive -inf bias to attention scores for blocked (query, key)
pairs. Applied identically at every layer. Built per-example from sequence
regions, stacked into (B, T, T) tensor, added before softmax.

This forces information to route test_mask ← THINK ← [everything].
If test_exact >> 0% under this constraint, the bottleneck architecture works
and THINK tokens ARE genuinely compressing demo info. If test_exact ≈ 0%,
the model cannot learn to use THINK as the sole information channel within
30K steps from the Stage 0 checkpoint.

Reference baselines:
  v6b Stage 1 (no bottleneck):  97.75%
  No-THINK ablation:            99.75%
  MASK→THINK attention (v6b):    5.7%  ← should be much higher here

Outputs: analysis/results/expC_v6b_bottleneck/
  config.json
  stage1_metrics.jsonl         — step metrics
  stage1_per_puzzle.json       — per-puzzle at DIAG_EVERY steps
  stage1_think_attention.json  — where THINK reads from (should: high rem_out)
  stage1_mask_attention.json   — where MASK reads from (should: high think)
  stage1_verify_attention.json
  stage1_checkpoint.pt
  inference_ablations.json     — THINK zero-out per puzzle
"""

import os, random, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

# ─── CONFIG ───────────────────────────────────────────────────────────────────

STAGE0_CKPT   = "analysis/results/expC_v6b/stage0_checkpoint.pt"
DATA_PATH     = "data/arc40-1000aug/test_puzzles.json"
OUT_DIR       = "analysis/results/expC_v6b_bottleneck"

N_STEPS       = 30_000
LR            = 1e-4
K_THINK       = 16
N_REMOVE      = 2
LAMBDA_VERIFY = 0.5
EVAL_EVERY    = 1_000
DIAG_EVERY    = 5_000
BATCH_SIZE    = 8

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

# ─── ATTENTION BOTTLENECK MASK ────────────────────────────────────────────────

def build_struct_mask(regions, T, device):
    """
    Additive float attention bias (T, T): 0.0 = allowed, -inf = blocked.

    Constraint: test_mask rows can only attend to THINK + test_in + test_mask.
    All other rows: unrestricted (0.0 everywhere).

    Applied identically at every attention layer. The -inf is added to scores
    before softmax so softmax(score + (-inf)) = 0.
    """
    mask = torch.zeros(T, T, device=device)

    ts,   te   = regions.get("think",    (0, 0))
    tins, tine = regions.get("test_in",  (0, 0))
    tms,  tme  = regions.get("test_mask", (0, 0))

    if tme <= tms:
        return mask

    allowed = torch.zeros(T, dtype=torch.bool, device=device)
    allowed[ts:te]     = True   # THINK tokens
    allowed[tins:tine] = True   # test_in positions
    allowed[tms:tme]   = True   # test_mask self-attention

    block_row = torch.where(
        allowed,
        torch.zeros(T, device=device),
        torch.full((T,), float('-inf'), device=device)
    )
    # Apply to all test_mask query rows
    mask[tms:tme, :] = block_row.unsqueeze(0).expand(tme - tms, -1)
    return mask


def gen_batch(puzzles, puzzle_names, batch_size, device):
    all_inp, all_tlbl, all_vlbl, all_regions = [], [], [], []
    for _ in range(batch_size):
        name = random.choice(puzzle_names)
        perm = random_color_perm()
        inp, tlbl, vlbl, regions = make_stage1_sequence(
            puzzles[name], perm, N_REMOVE, K_THINK)
        all_inp.append(torch.tensor(inp,  dtype=torch.long))
        all_tlbl.append(torch.tensor(tlbl, dtype=torch.long))
        all_vlbl.append(torch.tensor(vlbl, dtype=torch.long))
        all_regions.append(regions)
    inp_pad  = pad_sequence(all_inp,  batch_first=True, padding_value=PAD_ID)
    tlbl_pad = pad_sequence(all_tlbl, batch_first=True, padding_value=-100)
    vlbl_pad = pad_sequence(all_vlbl, batch_first=True, padding_value=-100)
    T = inp_pad.shape[1]
    smasks = torch.stack(
        [build_struct_mask(r, T, device) for r in all_regions], dim=0)
    return (inp_pad.to(device), tlbl_pad.to(device), vlbl_pad.to(device),
            (inp_pad == PAD_ID).to(device), smasks)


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
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s

class RoPEAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin, pad_mask=None, struct_mask=None,
                return_attn=False):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(2)]
        q, k = apply_rope(q, k, cos, sin)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if struct_mask is not None:
            # struct_mask: (B, T, T) → unsqueeze to (B, 1, T, T) for heads
            scores = scores + struct_mask.unsqueeze(1)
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
def eval_global(model, eval_inp, eval_tlbl, eval_vlbl, eval_regions,
                batch_size=4):
    model.eval()
    out = {k: [] for k in ["test_tok", "test_exact", "verify_tok",
                             "verify_exact", "test_loss", "verify_loss"]}
    for i in range(0, len(eval_inp), batch_size):
        bi  = eval_inp[i:i+batch_size];  btl = eval_tlbl[i:i+batch_size]
        bvl = eval_vlbl[i:i+batch_size]; br  = eval_regions[i:i+batch_size]
        inp  = pad_sequence(bi,  batch_first=True, padding_value=PAD_ID).to(DEVICE)
        tlbl = pad_sequence(btl, batch_first=True, padding_value=-100).to(DEVICE)
        vlbl = pad_sequence(bvl, batch_first=True, padding_value=-100).to(DEVICE)
        T = inp.shape[1]
        smasks = torch.stack(
            [build_struct_mask(r, T, DEVICE) for r in br], dim=0)
        logits, _ = model(inp, inp == PAD_ID, smasks)
        tl = F.cross_entropy(logits.view(-1, VOCAB_SIZE), tlbl.view(-1),
                             ignore_index=-100)
        hv = (vlbl != -100).any()
        vl = (F.cross_entropy(logits.view(-1, VOCAB_SIZE), vlbl.view(-1),
                              ignore_index=-100)
              if hv else torch.tensor(0.0))
        tt, te = compute_metrics(logits, tlbl)
        vt, ve = compute_metrics(logits, vlbl)
        out["test_loss"].append(tl.item()); out["verify_loss"].append(vl.item())
        out["test_tok"].append(tt); out["test_exact"].append(te)
        out["verify_tok"].append(vt); out["verify_exact"].append(ve)
    return {k: float(np.mean(v)) for k, v in out.items()}


@torch.no_grad()
def eval_per_puzzle(model, eval_inp, eval_tlbl, eval_vlbl, eval_regions,
                    eval_names, puzzle_names):
    model.eval()
    per = {n: {"tt": [], "te": [], "vt": [], "ve": []} for n in puzzle_names}
    for i in range(len(eval_inp)):
        inp  = eval_inp[i].unsqueeze(0).to(DEVICE)
        tlbl = eval_tlbl[i].unsqueeze(0).to(DEVICE)
        vlbl = eval_vlbl[i].unsqueeze(0).to(DEVICE)
        T = inp.shape[1]
        smask = build_struct_mask(eval_regions[i], T, DEVICE).unsqueeze(0)
        logits, _ = model(inp, struct_mask=smask)
        tt, te = compute_metrics(logits, tlbl)
        vt, ve = compute_metrics(logits, vlbl)
        n = eval_names[i]
        per[n]["tt"].append(tt); per[n]["te"].append(te)
        per[n]["vt"].append(vt); per[n]["ve"].append(ve)
    return {n: {"test_tok":     float(np.mean(per[n]["tt"])),
                "test_exact":   float(np.mean(per[n]["te"])),
                "verify_tok":   float(np.mean(per[n]["vt"])),
                "verify_exact": float(np.mean(per[n]["ve"]))}
            for n in puzzle_names}

# ─── ATTENTION ANALYSIS ───────────────────────────────────────────────────────

def _build_region_masks(regions, T):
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


def _extract_region_fracs(attn_mean, query_mask, rmasks):
    qattn = attn_mean[query_mask]
    if qattn.shape[0] == 0:
        return {r: 0.0 for r in REGION_NAMES}
    return {rname: float(qattn[:, rmasks[rname].cpu().numpy()].sum(-1).mean())
            for rname in REGION_NAMES}


@torch.no_grad()
def analyze_attention(model, puzzles, puzzle_names, n_examples=8,
                      n_remove=2, K=16, query_type="think"):
    model.eval()
    layer_fracs = {l: [] for l in range(N_LAYERS)}
    per_token_fracs_last = []

    for name in random.choices(puzzle_names, k=n_examples):
        perm = random_color_perm()
        inp_list, _, _, regions = make_stage1_sequence(
            puzzles[name], perm, n_remove, K)
        inp_t = torch.tensor(inp_list, dtype=torch.long).unsqueeze(0).to(DEVICE)
        T = inp_t.shape[1]
        smask = build_struct_mask(regions, T, DEVICE).unsqueeze(0)
        _, all_attn = model(inp_t, struct_mask=smask, return_attn=True)
        rmasks = _build_region_masks(regions, T)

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
            attn = aw[0].mean(0).cpu()
            fracs = _extract_region_fracs(attn, q_mask, rmasks)
            if layer_idx == N_LAYERS - 1:
                qattn = attn[q_mask]
                per_tok = []
                for ki in range(qattn.shape[0]):
                    per_tok.append({
                        rname: float(qattn[ki, rmasks[rname].cpu().numpy()].sum())
                        for rname in REGION_NAMES
                    })
                per_token_fracs_last.append(per_tok)
            layer_fracs[layer_idx].append(list(fracs.values()))
        del all_attn

    result = {"n_examples": n_examples, "query_type": query_type,
              "region_names": REGION_NAMES, "layers": {}}
    for layer_idx in range(N_LAYERS):
        arr = np.array(layer_fracs[layer_idx])
        result["layers"][str(layer_idx)] = {
            r: float(arr[:, ri].mean()) for ri, r in enumerate(REGION_NAMES)
        }
    all_arr = np.array([np.array(layer_fracs[l]).mean(0) for l in range(N_LAYERS)])
    result["mean_over_layers"] = {
        r: float(all_arr[:, ri].mean()) for ri, r in enumerate(REGION_NAMES)
    }
    if per_token_fracs_last:
        max_tok = max(len(x) for x in per_token_fracs_last)
        per_tok_mean = []
        for ki in range(max_tok):
            valid = [x[ki] for x in per_token_fracs_last if ki < len(x)]
            per_tok_mean.append(
                {r: float(np.mean([v[r] for v in valid])) for r in REGION_NAMES})
        result["per_query_token_last_layer"] = per_tok_mean
    return result

# ─── THINK ZERO-OUT ───────────────────────────────────────────────────────────

@torch.no_grad()
def eval_think_zeroed(model, eval_inp, eval_tlbl, eval_regions,
                      eval_names, puzzle_names):
    """
    Under the bottleneck, THINK is the only info channel for test output.
    Zeroing THINK should therefore hurt more than in v6b (where bypass routes
    existed). Compare normal vs zeroed per puzzle.
    """
    model.eval()
    per_normal = {n: [] for n in puzzle_names}
    per_zeroed = {n: [] for n in puzzle_names}

    for i in range(len(eval_inp)):
        inp     = eval_inp[i].unsqueeze(0).to(DEVICE)
        tlbl    = eval_tlbl[i].unsqueeze(0).to(DEVICE)
        regions = eval_regions[i]
        name    = eval_names[i]
        T = inp.shape[1]
        smask = build_struct_mask(regions, T, DEVICE).unsqueeze(0)
        think_range = regions.get("think", (0, 0))

        logits_n, _ = model(inp, struct_mask=smask)
        _, ex_n = compute_metrics(logits_n, tlbl)

        logits_z, _ = model(inp, struct_mask=smask,
                            zero_think_positions=think_range)
        _, ex_z = compute_metrics(logits_z, tlbl)

        per_normal[name].append(ex_n)
        per_zeroed[name].append(ex_z)

    results = {}
    for name in puzzle_names:
        norm = float(np.mean(per_normal[name]))
        zero = float(np.mean(per_zeroed[name]))
        results[name] = {
            "normal_exact": norm,
            "zeroed_exact": zero,
            "delta":        round(zero - norm, 4),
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

    metrics_log     = JSONLineLogger(os.path.join(log_dir, "stage1_metrics.jsonl"))
    per_puz_log     = JSONDictLogger(os.path.join(log_dir, "stage1_per_puzzle.json"))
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

    pbar = tqdm(range(1, N_STEPS + 1), desc="Bottleneck", unit="step",
                dynamic_ncols=True)

    for step in pbar:
        model.train()
        inp, tlbl, vlbl, pm, smasks = gen_batch(
            puzzles, puzzle_names, BATCH_SIZE, DEVICE)
        logits, _ = model(inp, pm, smasks)
        tl = F.cross_entropy(logits.view(-1, VOCAB_SIZE), tlbl.view(-1),
                             ignore_index=-100)
        hv = (vlbl != -100).any()
        vl = (F.cross_entropy(logits.view(-1, VOCAB_SIZE), vlbl.view(-1),
                              ignore_index=-100)
              if hv else torch.tensor(0.0, device=DEVICE))
        loss = tl + LAMBDA_VERIFY * vl
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        running_tl += tl.item()
        running_vl += vl.item() if hv else 0.0

        if step % EVAL_EVERY == 0:
            m = eval_global(model, eval_inp, eval_tlbl, eval_vlbl, eval_regions)
            best_test_exact = max(best_test_exact, m["test_exact"])
            running_tl = running_vl = 0.0
            metrics_log.log({"step": step, **{k: round(v, 6) for k, v in m.items()}})
            pbar.set_postfix(t_ex=f"{m['test_exact']:.3f}",
                             v_ex=f"{m['verify_exact']:.3f}")
            tqdm.write(f"{step:>6}  {m['test_loss']:>9.4f}  {m['verify_loss']:>8.4f}  "
                       f"{m['test_tok']:>8.4f}  {m['test_exact']:>7.4f}  "
                       f"{m['verify_tok']:>8.4f}  {m['verify_exact']:>7.4f}")

        if step % DIAG_EVERY == 0:
            per_puz = eval_per_puzzle(model, eval_inp, eval_tlbl, eval_vlbl,
                                      eval_regions, eval_names, puzzle_names)
            per_puz_log.log(f"step_{step}", per_puz)
            sorted_puz = sorted(per_puz.items(),
                                key=lambda x: x[1]["test_exact"])
            tqdm.write(f"\n  ── Per-puzzle @ step {step} ──")
            tqdm.write(f"  Bottom 5:")
            for name, r in sorted_puz[:5]:
                tqdm.write(f"    {name:<20} test={r['test_exact']:.3f}  "
                           f"verify={r['verify_exact']:.3f}")
            tqdm.write(f"  Top 3:")
            for name, r in sorted_puz[-3:]:
                tqdm.write(f"    {name:<20} test={r['test_exact']:.3f}  "
                           f"verify={r['verify_exact']:.3f}")

            tqdm.write(f"\n  Computing attention analyses (8 examples each)...")
            ta = analyze_attention(model, puzzles, puzzle_names, 8, N_REMOVE,
                                   K_THINK, "think")
            think_attn_log.log(f"step_{step}", ta)

            ma = analyze_attention(model, puzzles, puzzle_names, 8, N_REMOVE,
                                   K_THINK, "test_mask")
            mask_attn_log.log(f"step_{step}", ma)

            va = analyze_attention(model, puzzles, puzzle_names, 8, N_REMOVE,
                                   K_THINK, "verify_mask")
            verify_attn_log.log(f"step_{step}", va)

            # Key diagnostic: MASK attention (should show high THINK frac)
            tqdm.write(f"\n  MASK→region attention (key: THINK frac vs v6b baseline 0.057):")
            for rname in REGION_NAMES:
                frac = ma["mean_over_layers"][rname]
                bar  = "█" * int(frac * 50)
                marker = " <<<" if rname == "think" else ""
                tqdm.write(f"    {rname:<25}  {frac:.4f}  {bar}{marker}")

            tqdm.write(f"\n  THINK→region attention (should: high rem_out, high vis_demo):")
            for rname in ["visible_demo", "removed_demo_in", "removed_demo_out",
                          "test_mask", "test_in"]:
                frac = ta["mean_over_layers"][rname]
                bar  = "█" * int(frac * 50)
                tqdm.write(f"    {rname:<25}  {frac:.4f}  {bar}")
            tqdm.write("")

    metrics_log.close()
    return best_test_exact, eval_inp, eval_tlbl, eval_regions, eval_names

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 70)
    print("EXP C v6b — Attention Bottleneck")
    print("=" * 70)
    print(f"Device:    {DEVICE}")
    print(f"Mask rule: test_mask positions → THINK + test_in + self only")
    print(f"           THINK tokens → unrestricted (sees all demo positions)")
    print(f"Stage 0:   {STAGE0_CKPT}")
    print(f"Steps:     {N_STEPS}  LR: {LR}  K: {K_THINK}  n_remove: {N_REMOVE}")
    print(f"Output:    {OUT_DIR}/")
    print()
    print("Baselines:")
    print("  v6b Stage 1 (no mask):    97.75%")
    print("  No-THINK ablation:        99.75%")
    print("  MASK→THINK frac (v6b):     5.7%")
    print()

    puzzles      = load_puzzles(DATA_PATH)
    puzzle_names = sorted(puzzles.keys())

    model = RoPETransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS,
                             MLP_WIDTH).to(DEVICE)
    ckpt  = torch.load(STAGE0_CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded Stage 0 checkpoint  "
          f"(step {ckpt['step']}, best_exact={ckpt['best_exact']:.4f})")
    print(f"Model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params\n")

    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump({
            "n_steps": N_STEPS, "lr": LR, "K_think": K_THINK,
            "n_remove": N_REMOVE, "lambda_verify": LAMBDA_VERIFY,
            "attention_mask": "test_mask_sees_only_think_testin_self",
            "note": (
                "Structural bottleneck: MASK tokens blocked from all demo "
                "positions. Forces information routing through THINK tokens. "
                "THINK tokens remain unrestricted."
            )
        }, f, indent=2)

    # ── Training ──────────────────────────────────────────────────────────────
    print("=" * 70)
    print("STAGE 1 — Bottleneck Training (30K steps)")
    print("=" * 70)
    best_exact, eval_inp, eval_tlbl, eval_regions, eval_names = \
        train_stage1(model, puzzles, puzzle_names, OUT_DIR)

    ckpt_path = os.path.join(OUT_DIR, "stage1_checkpoint.pt")
    torch.save({"model_state": model.state_dict(), "step": N_STEPS,
                "best_exact": best_exact}, ckpt_path)
    print(f"\n  Checkpoint: {ckpt_path}")
    print(f"  Best test_exact: {best_exact:.4f}")

    # ── THINK zero-out ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EXPERIMENT: THINK ZERO-OUT AT INFERENCE (with bottleneck)")
    print("=" * 70)
    print("Under bottleneck, THINK is the ONLY demo info channel for test output.")
    print("Expected: zero-out should kill performance for all non-trivial puzzles.")
    print()

    zero_results = eval_think_zeroed(
        model, eval_inp, eval_tlbl, eval_regions, eval_names, puzzle_names)

    with open(os.path.join(OUT_DIR, "inference_ablations.json"), "w") as f:
        json.dump(zero_results, f, indent=2)

    normal_mean = np.mean([v["normal_exact"] for v in zero_results.values()])
    zeroed_mean = np.mean([v["zeroed_exact"] for v in zero_results.values()])
    delta_mean  = np.mean([v["delta"]        for v in zero_results.values()])

    print(f"\n  {'Puzzle':<20}  {'Normal':>8}  {'Zeroed':>8}  {'Delta':>7}")
    print(f"  {'─'*20}  {'─'*8}  {'─'*8}  {'─'*7}")
    for pid, v in sorted(zero_results.items()):
        flag = "  (immune)" if v["delta"] > -0.1 else ""
        print(f"  {pid:<20}  {v['normal_exact']:>8.3f}  {v['zeroed_exact']:>8.3f}"
              f"  {v['delta']:>7.3f}{flag}")
    print(f"\n  Mean: normal={normal_mean:.4f}  zeroed={zeroed_mean:.4f}"
          f"  delta={delta_mean:.4f}")

    n_immune = sum(1 for v in zero_results.values() if v["delta"] > -0.1)
    n_kill   = sum(1 for v in zero_results.values() if v["delta"] <= -0.9)
    print(f"\n  Immune (delta > -0.1):      {n_immune}/40 puzzles")
    print(f"  Catastrophic (delta ≤ -0.9): {n_kill}/40 puzzles")
    print(f"  v6b (no bottleneck) reference: immune=6, catastrophic=24")

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Best test_exact (bottleneck):  {best_exact:.4f}")
    print(f"  v6b Stage 1 (no bottleneck):   0.9775")
    print(f"  No-THINK ablation:             0.9975")
    print()

    gap = 0.9775 - best_exact
    if best_exact >= 0.85:
        verdict = (
            "STRONG PASS: THINK tokens ARE load-bearing under the bottleneck.\n"
            "  The architecture works. Forced routing through THINK is viable.\n"
            "  Recommendation: adopt this attention masking in Phase 2."
        )
    elif best_exact >= 0.50:
        verdict = (
            "PARTIAL: THINK tokens carry some information but model struggles.\n"
            "  Gap vs v6b: {:.2f}pp. Possible causes:\n"
            "  - 30K steps insufficient to adapt from Stage 0 init\n"
            "  - Bottleneck too strict (consider allowing visible_demo)\n"
            "  - K=16 THINK tokens not enough capacity for 2 removed demos"
        ).format(gap * 100)
    else:
        verdict = (
            "FAIL: Model cannot learn to use THINK as sole info channel.\n"
            "  test_exact ≈ {:.1f}% suggests routing through THINK doesn't\n"
            "  emerge within 30K steps from Stage 0. This means:\n"
            "  - Phase 2 needs careful warm-up strategy\n"
            "  - Or: weaker bottleneck (only block removed_demo_out, not all demos)\n"
            "  - Or: longer training / higher LR for adaptation"
        ).format(best_exact * 100)

    print(f"  VERDICT: {verdict}")
    print(f"\n  Output files: {OUT_DIR}/")


if __name__ == "__main__":
    main()
