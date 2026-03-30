"""
EXP C v4: RoPE + continuous data generation
=============================================
Two changes from v3:
  1. Continuous data: fresh random permutation + fresh random grids every batch.
     The model never sees the same task twice → cannot memorize → must learn
     the general in-context lookup algorithm.
  2. 15K training steps (vs 1240 in v3) with batch size 64 = ~1M unique tasks.

Also adds per-demo attention entropy diagnostic to track whether the model
is breaking out of the proximity shortcut (d8/d9 bias) as training progresses.

Attention entropy: computed over demo-level attention mass (10 values).
  - Entropy = log(10) ≈ 2.30: uniform over demos (no demo identity used)
  - Entropy = 0: all attention on one demo (extreme concentration)
  - We want: moderate entropy BUT content-specific per query color.
    As the model learns lookup, entropy should stay moderate but the WHICH
    demo gets attention should depend on query color, not just proximity.
"""

import os, sys, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── CONFIG ───────────────────────────────────────────────────────────────────

GRID_H, GRID_W = 5, 5
GRID_SIZE       = GRID_H * GRID_W   # 25
NUM_COLORS      = 10
NUM_DEMOS       = 10
N_STEPS         = 15000
EVAL_INTERVAL   = 500
EVAL_TASKS      = 200
BATCH_SIZE      = 64
LR              = 3e-4

D_MODEL    = 256
N_HEADS    = 4
N_LAYERS   = 4
MLP_WIDTH  = 1024

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB_SIZE = 12
SEP_ID     = 10
MASK_ID    = 11

# ─── DATA (on-the-fly generation) ─────────────────────────────────────────────

def random_permutation():
    p = list(range(NUM_COLORS)); random.shuffle(p); return p

def make_sequence(perm, n_demos):
    """Block format: [...demos... | test_in | MASK×25]. Labels on MASK only."""
    tokens, labels = [], []
    for _ in range(n_demos):
        g_in  = [random.randint(0, NUM_COLORS-1) for _ in range(GRID_SIZE)]
        g_out = [perm[c] for c in g_in]
        tokens += g_in + [SEP_ID] + g_out + [SEP_ID]
        labels += [-100] * (GRID_SIZE+1+GRID_SIZE+1)
    test_in  = [random.randint(0, NUM_COLORS-1) for _ in range(GRID_SIZE)]
    test_out = [perm[c] for c in test_in]
    tokens += test_in + [MASK_ID] * GRID_SIZE
    labels += [-100]  * GRID_SIZE + test_out
    return tokens, labels

def generate_batch(batch_size, n_demos, device):
    """Generate a fresh batch of tasks. Called every training step."""
    inputs, labels = [], []
    for _ in range(batch_size):
        perm = random_permutation()
        inp, lbl = make_sequence(perm, n_demos)
        inputs.append(inp); labels.append(lbl)
    return (torch.tensor(inputs, dtype=torch.long, device=device),
            torch.tensor(labels, dtype=torch.long, device=device))

def generate_eval_set(n, n_demos):
    """Fixed eval set generated once at startup."""
    inputs, labels = [], []
    for _ in range(n):
        perm = random_permutation()
        inp, lbl = make_sequence(perm, n_demos)
        inputs.append(inp); labels.append(lbl)
    return (torch.tensor(inputs, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long))

# ─── ROPE + MODEL (same as v3) ────────────────────────────────────────────────

def build_rope_cache(seq_len, head_dim, device, base=10000):
    half  = head_dim // 2
    theta = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos   = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, theta)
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
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)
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
        x    = x + a
        x    = x + self.mlp(self.norm2(x))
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
        head_dim = d_model // n_heads
        cos, sin = build_rope_cache(max_len, head_dim, device='cpu')
        self.register_buffer('rope_cos', cos)
        self.register_buffer('rope_sin', sin)

    def forward(self, input_ids, return_last_attn=False):
        B, T = input_ids.shape
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.tok_embed(input_ids)
        last_attn = None
        for i, layer in enumerate(self.layers):
            is_last = (i == len(self.layers)-1)
            x, w    = layer(x, cos, sin, return_attn=(return_last_attn and is_last))
            if is_last: last_attn = w
        return self.lm_head(self.norm(x)), last_attn

# ─── METRICS ──────────────────────────────────────────────────────────────────

def metrics(logits, labels):
    mask    = labels != -100
    preds   = logits.argmax(-1)
    correct = ((preds == labels) & mask).float()
    tok_acc = correct.sum() / mask.sum().clamp(min=1)
    exact   = (correct.sum(-1) == mask.sum(-1).float()).float().mean()
    return tok_acc.item(), exact.item()

@torch.no_grad()
def evaluate(model, eval_inp, eval_lbl, batch_size=64):
    model.eval()
    toks, exs = [], []
    for i in range(0, len(eval_inp), batch_size):
        inp = eval_inp[i:i+batch_size].to(DEVICE)
        lbl = eval_lbl[i:i+batch_size].to(DEVICE)
        logits, _ = model(inp)
        t, e = metrics(logits, lbl)
        toks.append(t); exs.append(e)
    return np.mean(toks), np.mean(exs)

# ─── ATTENTION ENTROPY DIAGNOSTIC ─────────────────────────────────────────────

@torch.no_grad()
def attention_diagnostic(model, n_examples=50, step_label=""):
    """
    For n_examples fresh tasks, compute:
    1. Per-demo attention mass (how much MASK_0 attends to each of 10 demos)
    2. Entropy over demo attention mass
    3. Whether attention pattern varies with query color (content-sensitivity check)

    Also checks if proximity bias (d8/d9) is still present or diminishing.
    """
    model.eval()
    demo_end  = NUM_DEMOS * (GRID_SIZE+1+GRID_SIZE+1)   # 520
    mask0_pos = demo_end + GRID_SIZE                      # 545
    pair_len  = GRID_SIZE+1+GRID_SIZE+1                   # 52

    # Group by query color (test_in[0] color)
    color_to_demo_attn = {c: [] for c in range(NUM_COLORS)}

    for _ in range(n_examples):
        perm = random_permutation()
        inp, _ = make_sequence(perm, NUM_DEMOS)
        inp_t  = torch.tensor(inp, dtype=torch.long).unsqueeze(0).to(DEVICE)
        _, attn_w = model(inp_t, return_last_attn=True)
        attn = attn_w[0, mask0_pos].cpu().numpy()

        demo_mass = np.array([attn[d*pair_len:(d+1)*pair_len].sum() for d in range(NUM_DEMOS)])
        query_color = inp[demo_end]   # color at test_in[0]
        color_to_demo_attn[query_color].append(demo_mass)

    # Overall stats
    all_masses = []
    for masses in color_to_demo_attn.values():
        all_masses.extend(masses)
    all_masses = np.array(all_masses)

    mean_mass    = all_masses.mean(0)
    entropy      = -np.sum(mean_mass * np.log(mean_mass + 1e-9))
    max_entropy  = math.log(NUM_DEMOS)

    print(f"\n--- Attention diagnostic @ step {step_label} ---")
    print(f"  Mean demo attention: " +
          "  ".join(f"d{i}={mean_mass[i]:.3f}" for i in range(NUM_DEMOS)))
    print(f"  Entropy: {entropy:.3f} / max {max_entropy:.3f}  "
          f"({'uniform' if entropy > 0.9*max_entropy else 'concentrated'})")

    # Content-sensitivity: does attention vary with query color?
    # Compare std of demo-0 attention across examples with same color vs different colors
    same_color_var, cross_color_var = [], []
    for c, masses in color_to_demo_attn.items():
        if len(masses) >= 2:
            arr = np.array(masses)
            same_color_var.append(arr.std(0).mean())   # variance within same color

    # Variance of mean demo mass across colors
    per_color_means = np.array([np.array(m).mean(0) for m in color_to_demo_attn.values()
                                if len(m) >= 1])
    cross_color_std = per_color_means.std(0).mean() if len(per_color_means) > 1 else 0.0

    print(f"  Content-sensitivity (cross-color std of demo attn): {cross_color_std:.4f}")
    print(f"  (near 0 = same pattern for all query colors; higher = content-sensitive)")

    # Proximity bias: is d8 or d9 still dominant?
    top2_demos = np.argsort(mean_mass)[-2:][::-1]
    print(f"  Top-2 demos by attention: {list(top2_demos)} "
          f"(proximity bias = d8/d9; breaking out = more varied)")

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("EXP C v4: RoPE + continuous data generation")
    print(f"Device: {DEVICE}")
    print(f"Training: {N_STEPS} steps × batch {BATCH_SIZE} = {N_STEPS*BATCH_SIZE:,} unique tasks")
    seq_len = NUM_DEMOS*(GRID_SIZE+1+GRID_SIZE+1) + GRID_SIZE*2
    print(f"Sequence: {seq_len} tokens  |  MASK: last {GRID_SIZE} positions")
    print(f"Model: d={D_MODEL}, heads={N_HEADS}, layers={N_LAYERS}, mlp={MLP_WIDTH}")

    model = RoPETransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params/1e6:.2f}M")
    print()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    # Fixed eval set (generated once)
    eval_inp, eval_lbl = generate_eval_set(EVAL_TASKS, NUM_DEMOS)

    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS)

    # Diagnostic before training
    attention_diagnostic(model, n_examples=50, step_label="0 (init)")

    print(f"\n{'Step':>6}  {'Loss':>8}  {'Tok Acc':>8}  {'Exact':>8}")
    print("─" * 42)

    running_loss = 0.0
    best_exact   = 0.0

    for step in range(1, N_STEPS+1):
        model.train()
        inp, lbl  = generate_batch(BATCH_SIZE, NUM_DEMOS, DEVICE)
        logits, _ = model(inp)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), lbl.view(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        running_loss += loss.item()

        if step % EVAL_INTERVAL == 0:
            tok_acc, exact = evaluate(model, eval_inp, eval_lbl)
            avg_loss = running_loss / EVAL_INTERVAL
            running_loss = 0.0
            best_exact = max(best_exact, exact)
            print(f"{step:>6}  {avg_loss:>8.4f}  {tok_acc:>8.4f}  {exact:>8.4f}")

            # Attention diagnostic at key milestones
            if step in (2000, 5000, 10000, 15000):
                attention_diagnostic(model, n_examples=100, step_label=str(step))

            if exact >= 0.95:
                print(f"\nPASS at step {step}!")
                break

    # Final diagnostics
    attention_diagnostic(model, n_examples=200, step_label="FINAL")

    # Few-shot curve
    print("\n=== FEW-SHOT CURVE (trained model, varying demo count) ===")
    for d in [1, 2, 3, 5, 7, 10]:
        inp2, lbl2 = generate_eval_set(200, d)
        t, e = evaluate(model, inp2, lbl2)
        print(f"  {d:>2} demos: tok={t:.4f}  exact={e:.4f}")

    print(f"\nFinal: best exact = {best_exact:.4f}")
    if best_exact >= 0.95:   print("VERDICT: PASS")
    elif best_exact >= 0.50: print("VERDICT: PARTIAL")
    else:                    print("VERDICT: FAIL — revisit architecture")

if __name__ == "__main__":
    main()
