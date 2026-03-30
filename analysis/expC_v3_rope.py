"""
EXP C v3: RoPE with block-MASK format
=======================================
Same original format as v1: [...demos... | test_in_block | MASK_block]
Fix: replace absolute learned position embeddings with RoPE (rotary position encoding).

RoPE encodes relative positions in Q/K dot products, not absolute positions in embeddings.
This means the model can naturally generalize "attend to token N positions back"
without needing to learn it from scratch with absolute position IDs.

This is also the positional encoding we plan to use in the final Phase 2 architecture.
So a pass here validates both: (a) in-context lookup is possible, and
(b) RoPE is the right choice for the new architecture.
"""

import os, sys, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ─── CONFIG ───────────────────────────────────────────────────────────────────

GRID_H, GRID_W = 5, 5
GRID_SIZE      = GRID_H * GRID_W
NUM_COLORS     = 10
NUM_DEMOS      = 10
N_TRAIN_TASKS  = 2000
N_EVAL_TASKS   = 200
EPOCHS         = 40
BATCH_SIZE     = 64
LR             = 1e-3

D_MODEL   = 256
N_HEADS   = 4
N_LAYERS  = 4
MLP_WIDTH = 1024

DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB_SIZE = 12
SEP_ID     = 10
MASK_ID    = 11

# ─── DATA (same block-MASK format as v1) ──────────────────────────────────────

def random_permutation():
    p = list(range(NUM_COLORS)); random.shuffle(p); return p

def apply_perm(grid, perm):
    return [perm[c] for c in grid]

def random_grid():
    return [random.randint(0, NUM_COLORS-1) for _ in range(GRID_SIZE)]

def make_sequence_block(perm, n_demos):
    """
    Original block format:
    [demo_in_1 | SEP | demo_out_1 | SEP | ... | test_in | MASK×25]
    Labels: -100 everywhere except the 25 MASK positions.
    """
    tokens, labels = [], []
    for _ in range(n_demos):
        g_in  = random_grid()
        g_out = apply_perm(g_in, perm)
        tokens += g_in + [SEP_ID] + g_out + [SEP_ID]
        labels += [-100] * (GRID_SIZE+1+GRID_SIZE+1)
    test_in  = random_grid()
    test_out = apply_perm(test_in, perm)
    tokens += test_in + [MASK_ID] * GRID_SIZE
    labels += [-100] * GRID_SIZE + test_out
    return tokens, labels

class PermDataset(Dataset):
    def __init__(self, n, n_demos):
        self.data = []
        for _ in range(n):
            perm = random_permutation()
            inp, lbl = make_sequence_block(perm, n_demos)
            self.data.append((
                torch.tensor(inp, dtype=torch.long),
                torch.tensor(lbl, dtype=torch.long),
            ))
    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]

# ─── ROPE ─────────────────────────────────────────────────────────────────────

def build_rope_cache(seq_len, head_dim, device, base=10000):
    """Precompute cos/sin for RoPE. Returns (seq_len, head_dim)."""
    assert head_dim % 2 == 0
    half = head_dim // 2
    theta = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, theta)          # [T, half]
    emb   = torch.cat([freqs, freqs], dim=-1)      # [T, head_dim]
    return emb.cos(), emb.sin()                    # both [T, head_dim]

def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

def apply_rope(q, k, cos, sin):
    """
    q, k: [B, n_heads, T, head_dim]
    cos, sin: [T, head_dim]
    """
    cos = cos.unsqueeze(0).unsqueeze(0)   # [1, 1, T, head_dim]
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot

# ─── MODEL ────────────────────────────────────────────────────────────────────

class RoPEAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.qkv      = nn.Linear(d_model, 3*d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin, return_attn=False):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)                        # each [B, T, H, D/H]
        q = q.transpose(1, 2)                           # [B, H, T, D/H]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        scale  = self.head_dim ** -0.5
        scores = torch.matmul(q, k.transpose(-2,-1)) * scale  # [B, H, T, T]
        attn_w = scores.softmax(-1)                            # [B, H, T, T]

        out = torch.matmul(attn_w, v)                  # [B, H, T, D/H]
        out = out.transpose(1, 2).reshape(B, T, -1)    # [B, T, D]
        out = self.out_proj(out)

        # Average over heads for visualization
        avg_attn = attn_w.mean(1) if return_attn else None
        return out, avg_attn

class RoPELayer(nn.Module):
    def __init__(self, d_model, n_heads, mlp_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = RoPEAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp   = nn.Sequential(
            nn.Linear(d_model, mlp_width), nn.GELU(), nn.Linear(mlp_width, d_model)
        )

    def forward(self, x, cos, sin, return_attn=False):
        attn_out, attn_w = self.attn(self.norm1(x), cos, sin, return_attn)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_w

class RoPETransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, mlp_width, max_len=2048):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        # NO position embedding table — positions encoded in Q/K via RoPE
        self.layers    = nn.ModuleList([
            RoPELayer(d_model, n_heads, mlp_width) for _ in range(n_layers)
        ])
        self.norm    = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_embed.weight

        # Cache RoPE tables
        head_dim = d_model // n_heads
        cos, sin = build_rope_cache(max_len, head_dim, device='cpu')
        self.register_buffer('rope_cos', cos)
        self.register_buffer('rope_sin', sin)

    def forward(self, input_ids, return_last_attn=False):
        B, T = input_ids.shape
        cos  = self.rope_cos[:T]
        sin  = self.rope_sin[:T]
        x    = self.tok_embed(input_ids)

        last_attn = None
        for i, layer in enumerate(self.layers):
            is_last   = (i == len(self.layers)-1)
            x, attn_w = layer(x, cos, sin, return_attn=(return_last_attn and is_last))
            if is_last:
                last_attn = attn_w

        x      = self.norm(x)
        logits = self.lm_head(x)
        return logits, last_attn

# ─── TRAIN / EVAL ─────────────────────────────────────────────────────────────

def metrics(logits, labels):
    mask    = labels != -100
    preds   = logits.argmax(-1)
    correct = ((preds == labels) & mask).float()
    tok_acc = correct.sum() / mask.sum().clamp(min=1)
    exact   = (correct.sum(-1) == mask.sum(-1).float()).float().mean()
    return tok_acc.item(), exact.item()

def train_epoch(model, loader, opt):
    model.train(); total = 0
    for inp, lbl in loader:
        inp, lbl  = inp.to(DEVICE), lbl.to(DEVICE)
        logits, _ = model(inp)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), lbl.view(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item()
    return total / len(loader)

@torch.no_grad()
def eval_epoch(model, loader):
    model.eval(); toks, exs = [], []
    for inp, lbl in loader:
        inp, lbl  = inp.to(DEVICE), lbl.to(DEVICE)
        logits, _ = model(inp)
        t, e = metrics(logits, lbl)
        toks.append(t); exs.append(e)
    return np.mean(toks), np.mean(exs)

# ─── ATTENTION VISUALIZATION ──────────────────────────────────────────────────

@torch.no_grad()
def visualize_attention(model, label, n_examples=3):
    """
    Block format: MASK_0 is at position demo_end + GRID_SIZE (= 520+25 = 545).
    test_in_0 is at position demo_end (= 520).
    """
    model.eval()
    demo_end   = NUM_DEMOS * (GRID_SIZE+1+GRID_SIZE+1)   # 520
    test_in_0  = demo_end                                  # 520
    mask0_pos  = demo_end + GRID_SIZE                      # 545

    print(f"\n=== ATTENTION VIZ [{label}] — MASK_0 at pos {mask0_pos} ===")
    print(f"Demo region: 0-{demo_end-1}  |  test_in block: {demo_end}-{demo_end+GRID_SIZE-1}"
          f"  |  MASK block: {demo_end+GRID_SIZE}-{demo_end+2*GRID_SIZE-1}")

    for ex_idx in range(n_examples):
        perm   = random_permutation()
        inp, _ = make_sequence_block(perm, NUM_DEMOS)
        inp_t  = torch.tensor(inp, dtype=torch.long).unsqueeze(0).to(DEVICE)

        _, attn_w = model(inp_t, return_last_attn=True)
        attn = attn_w[0, mask0_pos].cpu().numpy()

        attn_demos   = attn[:demo_end].sum()
        attn_test_in = attn[demo_end:demo_end+GRID_SIZE].sum()
        attn_masks   = attn[demo_end+GRID_SIZE:].sum()

        true_out = perm[inp[test_in_0]]
        top5 = [(int(p), f'{attn[p]:.3f}') for p in np.argsort(attn)[-5:][::-1]]

        print(f"  Ex {ex_idx+1}: test_in[0]={inp[test_in_0]}  true_out={true_out}")
        print(f"    Attn mass: demos={attn_demos:.3f}  test_in_block={attn_test_in:.3f}"
              f"  mask_block={attn_masks:.3f}")
        print(f"    Top-5 positions: {top5}")
        pair_len = GRID_SIZE+1+GRID_SIZE+1
        print(f"    Per demo:", end="")
        for d in range(NUM_DEMOS):
            s, e = d*pair_len, (d+1)*pair_len
            print(f"  d{d}={attn[s:e].sum():.3f}", end="")
        print()

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("EXP C v3: RoPE, block-MASK format (original layout)")
    print(f"Device: {DEVICE}")
    seq_len = NUM_DEMOS*(GRID_SIZE+1+GRID_SIZE+1) + GRID_SIZE*2
    print(f"Sequence length: {seq_len}  |  MASK block: positions {seq_len-GRID_SIZE}-{seq_len-1}")
    print(f"Model: d={D_MODEL}, heads={N_HEADS}, layers={N_LAYERS}, mlp={MLP_WIDTH}")

    model = RoPETransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params/1e6:.2f}M  (no position embedding table)")
    print()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    train_ds     = PermDataset(N_TRAIN_TASKS, NUM_DEMOS)
    eval_ds      = PermDataset(N_EVAL_TASKS,  NUM_DEMOS)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    eval_loader  = DataLoader(eval_ds,  batch_size=BATCH_SIZE, shuffle=False)

    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    visualize_attention(model, "BEFORE TRAINING", n_examples=1)

    print(f"\n{'Epoch':>5}  {'Loss':>8}  {'Tok Acc':>8}  {'Exact':>8}")
    print("─" * 40)

    best_exact = 0.0
    for epoch in range(1, EPOCHS+1):
        loss           = train_epoch(model, train_loader, opt)
        tok_acc, exact = eval_epoch(model, eval_loader)
        sched.step()
        best_exact = max(best_exact, exact)
        print(f"{epoch:>5}  {loss:>8.4f}  {tok_acc:>8.4f}  {exact:>8.4f}")
        if exact >= 0.95:
            print(f"\nPASS at epoch {epoch}")
            break

    visualize_attention(model, "AFTER TRAINING", n_examples=3)

    print("\n=== FEW-SHOT CURVE ===")
    for d in [1, 2, 3, 5, 7, 10]:
        ds = PermDataset(200, d)
        t, e = eval_epoch(model, DataLoader(ds, batch_size=64))
        print(f"  {d:>2} demos: tok={t:.4f}  exact={e:.4f}")

    print(f"\nFinal result: best exact = {best_exact:.4f}")
    if best_exact >= 0.95:   print("VERDICT: PASS")
    elif best_exact >= 0.50: print("VERDICT: PARTIAL")
    else:                    print("VERDICT: FAIL")

if __name__ == "__main__":
    main()
