"""
EXP C v5: Two-stage curriculum
================================
Stage 0 — Explicit text format (42 tokens, trivial 1-hop lookup):
  [c0_in | SEP | c0_out | SEP | ... | c9_in | SEP | c9_out | SEP | test_in | MASK]
  Teaches the model: "find the entry in this table where input matches query, output the value."
  Should converge quickly — it's a direct 1-hop lookup from an explicit key-value table.

Stage 1 — Grid format, all demos visible, warm-started (570 tokens):
  [demo_in_1(25) | SEP | demo_out_1(25) | SEP | ... ×10 | test_in(25) | MASK×25]
  Same format as v4 cold-start (which got 0% across 960K tasks).
  Loads Stage 0 weights. Tests: does warm-start bridge the cold-start gap?

Pass criterion: Stage 1 exact > 0% at any checkpoint (v4 baseline = 0% throughout).
Key question answered: does format-transfer warm-start make grid lookup learnable?

NOTE: No THINK tokens in v5. This is a pure format-transfer test.
      THINK token compression is a separate question (v5b if this passes).
"""

import os, sys, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── CONFIG ───────────────────────────────────────────────────────────────────

GRID_H, GRID_W  = 5, 5
GRID_SIZE       = GRID_H * GRID_W   # 25
NUM_COLORS      = 10
NUM_DEMOS       = 10

# Stage 0
S0_MAX_STEPS    = 20_000
S0_TARGET_EXACT = 0.95
S0_EVAL_EVERY   = 500

# Stage 1
S1_STEPS        = 30_000
S1_EVAL_EVERY   = 500
S1_DIAG_AT      = {5_000, 10_000, 20_000, 30_000}

BATCH_SIZE = 64
LR         = 3e-4

D_MODEL    = 256
N_HEADS    = 4
N_LAYERS   = 4
MLP_WIDTH  = 1024

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB_SIZE = 12
SEP_ID     = 10
MASK_ID    = 11

# ─── DATA ─────────────────────────────────────────────────────────────────────

def random_permutation():
    p = list(range(NUM_COLORS)); random.shuffle(p); return p

# Stage 0: explicit text key-value table
# Sequence: [c0_in, SEP, c0_out, SEP, c1_in, SEP, c1_out, SEP, ..., test_in, MASK]
# Length: 10*4 + 2 = 42 tokens. Single MASK output.
def make_text_sequence(perm):
    tokens, labels = [], []
    for color_in in range(NUM_COLORS):
        tokens += [color_in, SEP_ID, perm[color_in], SEP_ID]
        labels += [-100, -100, -100, -100]
    test_in = random.randint(0, NUM_COLORS - 1)
    tokens += [test_in, MASK_ID]
    labels += [-100, perm[test_in]]
    return tokens, labels

# Stage 1: grid demo format (same as v1-v4)
# Sequence: [demo_in_1(25) | SEP | demo_out_1(25) | SEP | ... ×10 | test_in(25) | MASK×25]
# Length: 10*(25+1+25+1) + 25 + 25 = 570 tokens. 25 MASK outputs.
def make_grid_sequence(perm, n_demos=NUM_DEMOS):
    tokens, labels = [], []
    for _ in range(n_demos):
        g_in  = [random.randint(0, NUM_COLORS-1) for _ in range(GRID_SIZE)]
        g_out = [perm[c] for c in g_in]
        tokens += g_in + [SEP_ID] + g_out + [SEP_ID]
        labels += [-100] * (GRID_SIZE+1+GRID_SIZE+1)
    test_in  = [random.randint(0, NUM_COLORS-1) for _ in range(GRID_SIZE)]
    test_out = [perm[c] for c in test_in]
    tokens += test_in + [MASK_ID] * GRID_SIZE
    labels += [-100] * GRID_SIZE + test_out
    return tokens, labels

def gen_batch_text(bs, device):
    inps, lbls = [], []
    for _ in range(bs):
        i, l = make_text_sequence(random_permutation())
        inps.append(i); lbls.append(l)
    return (torch.tensor(inps, dtype=torch.long, device=device),
            torch.tensor(lbls, dtype=torch.long, device=device))

def gen_batch_grid(bs, device):
    inps, lbls = [], []
    for _ in range(bs):
        i, l = make_grid_sequence(random_permutation())
        inps.append(i); lbls.append(l)
    return (torch.tensor(inps, dtype=torch.long, device=device),
            torch.tensor(lbls, dtype=torch.long, device=device))

def gen_eval_set(n, mode):
    inps, lbls = [], []
    fn = make_text_sequence if mode == "text" else make_grid_sequence
    for _ in range(n):
        i, l = fn(random_permutation())
        inps.append(i); lbls.append(l)
    return (torch.tensor(inps, dtype=torch.long),
            torch.tensor(lbls, dtype=torch.long))

# ─── ROPE + MODEL (identical to v4) ──────────────────────────────────────────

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

    def forward(self, x, cos, sin, return_attn=False):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1,2) for t in qkv.unbind(2)]
        q, k    = apply_rope(q, k, cos, sin)
        scores  = torch.matmul(q, k.transpose(-2,-1)) * (self.head_dim**-0.5)
        attn_w  = scores.softmax(-1)
        out     = torch.matmul(attn_w, v).transpose(1,2).reshape(B, T, -1)
        return self.out_proj(out), (attn_w.mean(1) if return_attn else None)

class RoPELayer(nn.Module):
    def __init__(self, d_model, n_heads, mlp_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = RoPEAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp   = nn.Sequential(
            nn.Linear(d_model, mlp_width), nn.GELU(), nn.Linear(mlp_width, d_model))

    def forward(self, x, cos, sin, return_attn=False):
        a, w = self.attn(self.norm1(x), cos, sin, return_attn)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, w

class RoPETransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, mlp_width, max_len=2048):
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

    def forward(self, input_ids, return_last_attn=False):
        B, T   = input_ids.shape
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.tok_embed(input_ids)
        last_attn = None
        for i, layer in enumerate(self.layers):
            is_last = (i == len(self.layers)-1)
            x, w    = layer(x, cos, sin, return_attn=(return_last_attn and is_last))
            if is_last: last_attn = w
        return self.lm_head(self.norm(x)), last_attn

# ─── TRAIN / EVAL ─────────────────────────────────────────────────────────────

def metrics(logits, labels):
    mask    = labels != -100
    preds   = logits.argmax(-1)
    correct = ((preds == labels) & mask).float()
    tok_acc = correct.sum() / mask.sum().clamp(min=1)
    exact   = (correct.sum(-1) == mask.sum(-1).float()).float().mean()
    return tok_acc.item(), exact.item()

def train_step(model, inp, lbl, opt):
    model.train()
    logits, _ = model(inp)
    loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), lbl.view(-1), ignore_index=-100)
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

@torch.no_grad()
def evaluate(model, inp, lbl, bs=64):
    model.eval()
    toks, exs = [], []
    for i in range(0, len(inp), bs):
        logits, _ = model(inp[i:i+bs].to(DEVICE))
        t, e = metrics(logits, lbl[i:i+bs].to(DEVICE))
        toks.append(t); exs.append(e)
    return np.mean(toks), np.mean(exs)

# ─── ATTENTION DIAGNOSTIC (Stage 1 only) ─────────────────────────────────────

@torch.no_grad()
def attn_diagnostic(model, step_label, n=100):
    """
    For Stage 1: check where MASK_0 attends.
    MASK_0 is at position demo_end + GRID_SIZE = 520 + 25 = 545.
    Want to see: is model attending to demo regions (0-519)?
    Is attention content-sensitive (varies with query color)?
    """
    model.eval()
    demo_end  = NUM_DEMOS * (GRID_SIZE+1+GRID_SIZE+1)  # 520
    mask0_pos = demo_end + GRID_SIZE                     # 545
    pair_len  = GRID_SIZE+1+GRID_SIZE+1                  # 52

    color_attn = {c: [] for c in range(NUM_COLORS)}

    for _ in range(n):
        perm    = random_permutation()
        inp, _  = make_grid_sequence(perm)
        inp_t   = torch.tensor(inp, dtype=torch.long).unsqueeze(0).to(DEVICE)
        _, attn = model(inp_t, return_last_attn=True)
        row     = attn[0, mask0_pos].cpu().numpy()

        demo_mass = np.array([row[d*pair_len:(d+1)*pair_len].sum()
                               for d in range(NUM_DEMOS)])
        color_attn[inp[demo_end]].append(demo_mass)

    all_mass = np.array([m for ms in color_attn.values() for m in ms])
    mean_m   = all_mass.mean(0)
    entropy  = -np.sum(mean_m * np.log(mean_m + 1e-9))

    per_color_means = np.array([np.array(ms).mean(0)
                                 for ms in color_attn.values() if ms])
    content_std = per_color_means.std(0).mean() if len(per_color_means) > 1 else 0.0

    print(f"  [attn @ {step_label}] entropy={entropy:.3f}/max {math.log(NUM_DEMOS):.3f}  "
          f"content_std={content_std:.4f}")
    print(f"  demo mass: " +
          "  ".join(f"d{i}={mean_m[i]:.3f}" for i in range(NUM_DEMOS)))
    top2 = np.argsort(mean_m)[-2:][::-1]
    print(f"  top-2 demos: {list(top2)}  "
          f"({'proximity bias (d8/d9)' if set(top2) <= {8,9} else 'content-driven or varied'})")

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    print("=" * 60)
    print("EXP C v5: Two-stage curriculum")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Model: d={D_MODEL}, heads={N_HEADS}, layers={N_LAYERS}, mlp={MLP_WIDTH}, RoPE")
    model = RoPETransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params/1e6:.2f}M")

    # Pre-generate fixed eval sets (generated once, never changed)
    eval_text_inp, eval_text_lbl = gen_eval_set(500, "text")
    eval_grid_inp, eval_grid_lbl = gen_eval_set(500, "grid")

    # ── STAGE 0: explicit text format ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 0 — Explicit text format (42 tokens, 1-hop lookup)")
    print(f"  Sequence: [c_in SEP c_out SEP ×10 | test_in | MASK]")
    print(f"  Target: exact > {S0_TARGET_EXACT} or {S0_MAX_STEPS} steps")
    print("=" * 60)

    opt0   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt0, T_max=S0_MAX_STEPS)

    print(f"\n{'Step':>6}  {'Loss':>8}  {'TokAcc':>7}  {'Exact':>7}")
    print("─" * 35)

    s0_loss = 0.0
    s0_best = 0.0
    s0_converged_at = None

    for step in range(1, S0_MAX_STEPS + 1):
        inp, lbl  = gen_batch_text(BATCH_SIZE, DEVICE)
        s0_loss  += train_step(model, inp, lbl, opt0)
        sched0.step()

        if step % S0_EVAL_EVERY == 0:
            tok, ex = evaluate(model, eval_text_inp, eval_text_lbl)
            avg_loss = s0_loss / S0_EVAL_EVERY
            s0_loss  = 0.0
            s0_best  = max(s0_best, ex)
            print(f"{step:>6}  {avg_loss:>8.4f}  {tok:>7.4f}  {ex:>7.4f}")

            if ex >= S0_TARGET_EXACT and s0_converged_at is None:
                s0_converged_at = step
                print(f"\n  *** Stage 0 CONVERGED at step {step} (exact={ex:.4f}) ***")
                # Run a few more steps to stabilize, then stop
                if step >= 2000:   # don't stop too early
                    break

    print(f"\nStage 0 summary: best exact = {s0_best:.4f}  "
          f"converged at step = {s0_converged_at or 'never'}")

    # Also eval Stage 0 model on grid format (cold-start comparison)
    tok_grid, ex_grid = evaluate(model, eval_grid_inp, eval_grid_lbl)
    print(f"Stage 0 model on GRID format (before Stage 1): "
          f"tok={tok_grid:.4f}  exact={ex_grid:.4f}")
    print("(This is the 'zero-shot transfer' baseline — how much Stage 0 helps before any Stage 1 training)")

    # ── STAGE 1: grid format, warm-started ───────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 1 — Grid format, warm-started from Stage 0")
    print(f"  Sequence: [demo_in(25)|SEP|demo_out(25)|SEP ×10 | test_in(25) | MASK×25]")
    print(f"  All 10 demos visible. No THINK tokens.")
    print(f"  v4 baseline (cold-start): 0% exact throughout 15K steps")
    print(f"  Steps: {S1_STEPS}")
    print("=" * 60)

    # Fresh optimizer for Stage 1 (don't carry over Stage 0 momentum)
    opt1   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=S1_STEPS)

    attn_diagnostic(model, "Stage1-init (just after Stage0)")

    print(f"\n{'Step':>6}  {'Loss':>8}  {'TokAcc':>7}  {'Exact':>7}  {'Note':>20}")
    print("─" * 55)

    s1_loss  = 0.0
    s1_best  = 0.0
    first_nonzero_step = None

    for step in range(1, S1_STEPS + 1):
        inp, lbl  = gen_batch_grid(BATCH_SIZE, DEVICE)
        s1_loss  += train_step(model, inp, lbl, opt1)
        sched1.step()

        if step % S1_EVAL_EVERY == 0:
            tok, ex  = evaluate(model, eval_grid_inp, eval_grid_lbl)
            avg_loss = s1_loss / S1_EVAL_EVERY
            s1_loss  = 0.0
            s1_best  = max(s1_best, ex)

            note = ""
            if ex > 0 and first_nonzero_step is None:
                first_nonzero_step = step
                note = "<-- FIRST NONZERO"

            print(f"{step:>6}  {avg_loss:>8.4f}  {tok:>7.4f}  {ex:>7.4f}  {note:>20}")

            if step in S1_DIAG_AT:
                attn_diagnostic(model, f"step {step}")

    # ── FINAL RESULTS ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Stage 0 (text format):  best exact = {s0_best:.4f}")
    print(f"  Zero-shot to grid:    exact = {ex_grid:.4f}")
    print(f"Stage 1 (grid, warm):   best exact = {s1_best:.4f}")
    print(f"  First nonzero at:     step = {first_nonzero_step or 'never'}")
    print()
    print(f"v4 baseline (cold-start grid, 15K steps): exact = 0.0000")
    print()

    if s1_best > 0.30:
        verdict = "STRONG PASS — warm-start clearly helps grid-format lookup"
    elif s1_best > 0.0:
        verdict = "PARTIAL PASS — warm-start helps (improvement over cold-start 0%)"
    else:
        verdict = "FAIL — format gap too large; warm-start doesn't transfer to grids"

    print(f"VERDICT: {verdict}")
    print()
    print("Interpretation:")
    if s1_best > 0:
        print("  Format-transfer curriculum works. Phase 2 Stage 0 → Stage 1 is viable.")
        print("  Next: v5b (same setup but remove some demos + add THINK tokens)")
    else:
        print("  Stage 0 → Stage 1 gap is too large.")
        print("  Need intermediate step (e.g. show both text + grid demos simultaneously).")
        print("  Phase 2 curriculum should stay within the same format throughout — this")
        print("  is fine because Phase 2 never does a text→grid format jump.")

if __name__ == "__main__":
    main()
