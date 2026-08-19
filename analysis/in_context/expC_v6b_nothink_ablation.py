"""
EXP C v6b — No-THINK Ablation
==============================
Control experiment: same as v6b Stage 1 (same stage0 checkpoint, same 2 demos removed,
same verify loss on removed demo positions) but WITHOUT THINK tokens in the sequence.

Critical question: does the model achieve ~97% test exact WITHOUT THINK tokens?

If yes: THINK tokens are vestigial. The remaining visible demos are sufficient to
  induce the rule, and v6b didn't actually test compression — it tested "how well
  the model works with fewer demos."

If no (significantly lower): THINK tokens genuinely compensate for the missing demos.
  The model cannot recover from demo removal without them.

Sequence format (no THINK tokens):
  [demo_in_i|SEP|demo_out_i|SEP|...]    <- n_keep visible demos (same as v6b)
  [demo_in_j|SEP|MASK×M|SEP|...]         <- removed demos (demo_out → MASK, same as v6b)
  [test_in|MASK×N]                        <- test output directly (NO THINK tokens)

Outputs: analysis/results/expC_v6b_nothink/
  config.json, metrics.jsonl, per_puzzle.json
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
OUT_DIR      = "analysis/results/expC_v6b_nothink"

N_STEPS      = 30_000
LR           = 1e-4
LAMBDA_VERIFY = 0.5
N_REMOVE     = 2
EVAL_EVERY   = 1_000
DIAG_EVERY   = 5_000
BATCH_SIZE   = 8

D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH = 256, 4, 4, 1024
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

SEP_ID, MASK_ID, PAD_ID, THINK_ID = 10, 11, 12, 13
VOCAB_SIZE = 14
LOG10 = math.log(10)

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

def make_nothink_sequence(puzzle, perm=None, n_remove=2):
    """
    Identical to v6b Stage 1 sequence but WITHOUT THINK tokens.
    Returns (tokens, test_labels, verify_labels).
    """
    if perm is None:
        perm = list(range(10))

    n_demos = len(puzzle["train"])
    n_remove_actual = max(0, min(n_remove, n_demos - 1))
    n_keep = n_demos - n_remove_actual

    tokens, test_labels, verify_labels = [], [], []

    for i in range(n_keep):
        di, do_ = puzzle["train"][i]
        d_in  = apply_perm_grid(di,  perm).flatten().tolist()
        d_out = apply_perm_grid(do_, perm).flatten().tolist()
        tokens        += d_in + [SEP_ID] + d_out + [SEP_ID]
        test_labels   += [-100] * (len(d_in) + 1 + len(d_out) + 1)
        verify_labels += [-100] * (len(d_in) + 1 + len(d_out) + 1)

    for i in range(n_keep, n_demos):
        di, do_ = puzzle["train"][i]
        d_in  = apply_perm_grid(di,  perm).flatten().tolist()
        d_out = apply_perm_grid(do_, perm).flatten().tolist()
        tokens        += d_in + [SEP_ID] + [MASK_ID] * len(d_out) + [SEP_ID]
        test_labels   += [-100] * (len(d_in) + 1 + len(d_out) + 1)
        verify_labels += [-100] * (len(d_in) + 1) + d_out + [-100]

    ti, to_ = puzzle["test"]
    t_in  = apply_perm_grid(ti,  perm).flatten().tolist()
    t_out = apply_perm_grid(to_, perm).flatten().tolist()
    # NO THINK tokens — test output MASKs come directly after test_in
    tokens        += t_in + [MASK_ID] * len(t_out)
    test_labels   += [-100] * len(t_in) + t_out
    verify_labels += [-100] * (len(t_in) + len(t_out))

    return tokens, test_labels, verify_labels

def gen_batch(puzzles, puzzle_names, batch_size, device):
    all_inp, all_tlbl, all_vlbl = [], [], []
    for _ in range(batch_size):
        name = random.choice(puzzle_names)
        perm = random_color_perm()
        inp, tlbl, vlbl = make_nothink_sequence(puzzles[name], perm, N_REMOVE)
        all_inp.append(torch.tensor(inp,  dtype=torch.long))
        all_tlbl.append(torch.tensor(tlbl, dtype=torch.long))
        all_vlbl.append(torch.tensor(vlbl, dtype=torch.long))
    inp_pad  = pad_sequence(all_inp,  batch_first=True, padding_value=PAD_ID)
    tlbl_pad = pad_sequence(all_tlbl, batch_first=True, padding_value=-100)
    vlbl_pad = pad_sequence(all_vlbl, batch_first=True, padding_value=-100)
    return (inp_pad.to(device), tlbl_pad.to(device),
            vlbl_pad.to(device), (inp_pad == PAD_ID).to(device))

def gen_eval_set(puzzles, puzzle_names, n_per_puzzle=20):
    all_inp, all_tlbl, all_vlbl, all_names = [], [], [], []
    for name in puzzle_names:
        for _ in range(n_per_puzzle):
            perm = random_color_perm()
            inp, tlbl, vlbl = make_nothink_sequence(puzzles[name], perm, N_REMOVE)
            all_inp.append(torch.tensor(inp,  dtype=torch.long))
            all_tlbl.append(torch.tensor(tlbl, dtype=torch.long))
            all_vlbl.append(torch.tensor(vlbl, dtype=torch.long))
            all_names.append(name)
    return all_inp, all_tlbl, all_vlbl, all_names

# ─── MODEL (identical to v6b) ─────────────────────────────────────────────────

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
    c, s = cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s

class RoPEAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin, pad_mask=None):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(2)]
        q, k = apply_rope(q, k, cos, sin)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        attn_w = torch.nan_to_num(scores.softmax(-1), nan=0.0)
        return self.out_proj(torch.matmul(attn_w, v).transpose(1, 2).reshape(B, T, -1))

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
        return x + self.mlp(self.norm2(x))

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

# ─── METRICS & EVAL ───────────────────────────────────────────────────────────

def compute_metrics(logits, labels):
    mask = labels != -100
    if mask.sum() == 0:
        return 0.0, 0.0
    preds   = logits.argmax(-1)
    correct = ((preds == labels) & mask).float()
    tok_acc = correct.sum() / mask.sum()
    seq_lab = mask.sum(-1)
    has_lbl = seq_lab > 0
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
        bi   = eval_inp[i:i+batch_size]
        btl  = eval_tlbl[i:i+batch_size]
        bvl  = eval_vlbl[i:i+batch_size]
        inp  = pad_sequence(bi,  batch_first=True, padding_value=PAD_ID).to(DEVICE)
        tlbl = pad_sequence(btl, batch_first=True, padding_value=-100).to(DEVICE)
        vlbl = pad_sequence(bvl, batch_first=True, padding_value=-100).to(DEVICE)
        logits = model(inp, inp == PAD_ID)
        tl = F.cross_entropy(logits.view(-1, VOCAB_SIZE), tlbl.view(-1), ignore_index=-100)
        hv = (vlbl != -100).any()
        vl = (F.cross_entropy(logits.view(-1, VOCAB_SIZE), vlbl.view(-1), ignore_index=-100)
              if hv else torch.tensor(0.0))
        tt, te = compute_metrics(logits, tlbl)
        vt, ve = compute_metrics(logits, vlbl)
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
        logits = model(inp)
        tt, te = compute_metrics(logits, tlbl); vt, ve = compute_metrics(logits, vlbl)
        n = eval_names[i]
        per[n]["tt"].append(tt); per[n]["te"].append(te)
        per[n]["vt"].append(vt); per[n]["ve"].append(ve)
    return {n: {"test_tok":  float(np.mean(per[n]["tt"])),
                "test_exact":float(np.mean(per[n]["te"])),
                "verify_tok":float(np.mean(per[n]["vt"])),
                "verify_exact":float(np.mean(per[n]["ve"]))} for n in puzzle_names}

class JSONLineLogger:
    def __init__(self, path):
        self.f = open(path, 'w')
    def log(self, e):
        self.f.write(json.dumps(e) + '\n'); self.f.flush()
    def close(self):
        self.f.close()

class JSONDictLogger:
    def __init__(self, path):
        self.path = path; self.data = {}; self._save()
    def log(self, k, v):
        self.data[k] = v; self._save()
    def _save(self):
        with open(self.path, 'w') as f:
            json.dump(self.data, f, indent=2)

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 70)
    print("EXP C v6b — No-THINK Ablation (Control Experiment)")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Same as v6b Stage 1 but WITHOUT THINK tokens in the sequence.")
    print(f"n_remove={N_REMOVE}, λ_verify={LAMBDA_VERIFY}, lr={LR}, steps={N_STEPS}")
    print(f"Output: {OUT_DIR}/")
    print()

    puzzles      = load_puzzles(DATA_PATH)
    puzzle_names = sorted(puzzles.keys())

    # Compare sequence lengths
    s1_lens = [len(make_nothink_sequence(puzzles[n], n_remove=N_REMOVE)[0])
               for n in puzzle_names]
    print(f"No-THINK seq lengths: min={min(s1_lens)} max={max(s1_lens)} "
          f"mean={np.mean(s1_lens):.0f}")
    print(f"(v6b Stage 1 was 16 tokens longer per sequence — THINK tokens)")
    print()

    # Load Stage 0 checkpoint (same starting point as v6b Stage 1)
    model = RoPETransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH).to(DEVICE)
    ckpt  = torch.load(STAGE0_CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded Stage 0 checkpoint (step {ckpt['step']}, "
          f"best_exact={ckpt['best_exact']:.4f})")
    print(f"Model: {n_params/1e6:.2f}M params")
    print()

    # Eval set (same setup as v6b Stage 1)
    eval_inp, eval_tlbl, eval_vlbl, eval_names = gen_eval_set(puzzles, puzzle_names)
    print(f"Eval set: {len(eval_inp)} examples (20 per puzzle)")

    # Save config
    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump({"n_steps": N_STEPS, "lr": LR, "lambda_verify": LAMBDA_VERIFY,
                   "n_remove": N_REMOVE, "think_tokens": False,
                   "note": "Control: same as v6b Stage 1 but WITHOUT THINK tokens"}, f, indent=2)

    metrics_log  = JSONLineLogger(os.path.join(OUT_DIR, "metrics.jsonl"))
    per_puz_log  = JSONDictLogger(os.path.join(OUT_DIR, "per_puzzle.json"))

    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS)

    running_tl = running_vl = 0.0
    best_test_exact = 0.0
    passed_30  = passed_97 = False

    hdr = (f"{'Step':>6}  {'TestLoss':>9}  {'VerLoss':>8}  "
           f"{'TestTok':>8}  {'TestEx':>7}  {'VerTok':>8}  {'VerEx':>7}")
    print(hdr); print("─" * len(hdr))

    pbar = tqdm(range(1, N_STEPS + 1), desc="No-THINK", unit="step",
                dynamic_ncols=True)

    for step in pbar:
        model.train()
        inp, tlbl, vlbl, pad_mask = gen_batch(puzzles, puzzle_names, BATCH_SIZE, DEVICE)
        logits = model(inp, pad_mask)
        test_loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE),
                                    tlbl.view(-1), ignore_index=-100)
        hv = (vlbl != -100).any()
        ver_loss = (F.cross_entropy(logits.view(-1, VOCAB_SIZE), vlbl.view(-1), ignore_index=-100)
                    if hv else torch.tensor(0.0, device=DEVICE))
        loss = test_loss + LAMBDA_VERIFY * ver_loss
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        running_tl += test_loss.item()
        running_vl += ver_loss.item() if hv else 0.0

        if step % EVAL_EVERY == 0:
            m = eval_global(model, eval_inp, eval_tlbl, eval_vlbl)
            avg_tl, avg_vl = running_tl / EVAL_EVERY, running_vl / EVAL_EVERY
            running_tl = running_vl = 0.0
            best_test_exact = max(best_test_exact, m["test_exact"])

            note = ""
            if m["test_exact"] >= 0.30 and not passed_30:
                passed_30 = True; note = "  ← ≥30%"
            if m["test_exact"] >= 0.975 and not passed_97:
                passed_97 = True; note = "  ← ≥97.5% (matches v6b)"

            metrics_log.log({"step": step, **{k: round(v,6) for k,v in m.items()}})
            pbar.set_postfix(t_ex=f"{m['test_exact']:.3f}",
                             v_ex=f"{m['verify_exact']:.3f}")
            tqdm.write(f"{step:>6}  {m['test_loss']:>9.4f}  {m['verify_loss']:>8.4f}  "
                       f"{m['test_tok']:>8.4f}  {m['test_exact']:>7.4f}  "
                       f"{m['verify_tok']:>8.4f}  {m['verify_exact']:>7.4f}{note}")

        if step % DIAG_EVERY == 0:
            per_puz = eval_per_puzzle(model, eval_inp, eval_tlbl, eval_vlbl,
                                      eval_names, puzzle_names)
            per_puz_log.log(f"step_{step}", per_puz)
            sorted_puz = sorted(per_puz.items(), key=lambda x: x[1]["test_exact"])
            tqdm.write(f"\n  Bottom 5 @ step {step}:")
            for name, r in sorted_puz[:5]:
                tqdm.write(f"  {name:<20} test={r['test_exact']:.3f}  "
                           f"verify={r['verify_exact']:.3f}")
            tqdm.write("")

    metrics_log.close()

    # Final per-puzzle
    per_puz = eval_per_puzzle(model, eval_inp, eval_tlbl, eval_vlbl,
                              eval_names, puzzle_names)
    per_puz_log.log("step_final", per_puz)

    n_perfect = sum(1 for r in per_puz.values() if r["test_exact"] >= 0.99)
    n_high    = sum(1 for r in per_puz.values() if r["test_exact"] >= 0.80)
    mean_te   = np.mean([r["test_exact"] for r in per_puz.values()])
    mean_ve   = np.mean([r["verify_exact"] for r in per_puz.values()])

    print("\n" + "=" * 70)
    print("FINAL SUMMARY — No-THINK Ablation")
    print("=" * 70)
    print(f"Best test exact:    {best_test_exact:.4f}")
    print(f"Mean test exact:    {mean_te:.4f}")
    print(f"Mean verify exact:  {mean_ve:.4f}")
    print(f"Perfect (≥99%):     {n_perfect}/40")
    print(f"High    (≥80%):     {n_high}/40")
    print()
    print(f"v6b Stage 1 result: test_exact=0.9775 (with THINK tokens)")
    print(f"No-THINK result:    test_exact={mean_te:.4f} (without THINK tokens)")
    gap = 0.9775 - mean_te
    print(f"Gap: {gap:+.4f}")
    print()

    if gap >= 0.10:
        print("INTERPRETATION: THINK tokens are GENUINELY CONTRIBUTING.")
        print(f"  {gap*100:.1f}pp drop without THINK tokens. The model cannot compensate "
              "for removed demos")
        print("  using only visible demos. Compression is happening.")
    elif gap >= 0.03:
        print("INTERPRETATION: THINK tokens provide MODERATE BENEFIT.")
        print(f"  {gap*100:.1f}pp improvement from THINK tokens — meaningful but not dramatic.")
        print("  Model partially uses visible demos, THINK tokens add ~marginal signal.")
    elif gap >= 0.0:
        print("INTERPRETATION: THINK tokens provide MINIMAL BENEFIT.")
        print(f"  Only {gap*100:.1f}pp gap. Visible demos are largely sufficient.")
        print("  THINK tokens are doing little work in v6b setup.")
    else:
        print("INTERPRETATION: SURPRISING — No-THINK OUTPERFORMS v6b.")
        print("  THINK tokens may be adding noise or interfering with learning.")

if __name__ == "__main__":
    main()
