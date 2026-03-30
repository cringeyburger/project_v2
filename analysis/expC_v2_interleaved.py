"""
EXP C v2: Interleaved format
=============================
Fix for v1: instead of [test_in_block | MASK_block], interleave them:
  [...demos... | test_in_0 | MASK_0 | test_in_1 | MASK_1 | ... | test_in_24 | MASK_24]

This makes the input/output correspondence explicit — MASK_i is always
immediately adjacent to its corresponding test_in_i. No implicit offset arithmetic.

Also adds attention weight visualization to confirm whether MASK positions
are actually attending to demo pairs or ignoring them.
"""

import os, sys, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ─── CONFIG ───────────────────────────────────────────────────────────────────

GRID_H, GRID_W = 5, 5
GRID_SIZE      = GRID_H * GRID_W   # 25
NUM_COLORS     = 10
NUM_DEMOS      = 10
N_TRAIN_TASKS  = 2000
N_EVAL_TASKS   = 200
EPOCHS         = 40
BATCH_SIZE     = 64
LR             = 1e-3

D_MODEL    = 256
N_HEADS    = 4
N_LAYERS   = 4
MLP_WIDTH  = 1024

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Vocab: 0-9 colors, 10 SEP, 11 MASK
VOCAB_SIZE = 12
SEP_ID     = 10
MASK_ID    = 11

# ─── DATA ─────────────────────────────────────────────────────────────────────

def random_permutation():
    p = list(range(NUM_COLORS)); random.shuffle(p); return p

def apply_perm(grid, perm):
    return [perm[c] for c in grid]

def random_grid():
    return [random.randint(0, NUM_COLORS-1) for _ in range(GRID_SIZE)]

def make_sequence_interleaved(perm, n_demos):
    """
    [demo_in_1 | SEP | demo_out_1 | SEP | ... |
     test_in_0 | MASK_0 | test_in_1 | MASK_1 | ... | test_in_24 | MASK_24]

    Labels: -100 everywhere except MASK positions (which get true output colors).
    """
    tokens, labels = [], []

    # demo pairs
    for _ in range(n_demos):
        g_in  = random_grid()
        g_out = apply_perm(g_in, perm)
        tokens += g_in  + [SEP_ID] + g_out + [SEP_ID]
        labels += [-100] * (GRID_SIZE + 1 + GRID_SIZE + 1)

    # interleaved test: test_in[i], MASK_i
    test_in  = random_grid()
    test_out = apply_perm(test_in, perm)
    for i in range(GRID_SIZE):
        tokens += [test_in[i], MASK_ID]
        labels += [-100, test_out[i]]

    return tokens, labels

class PermDataset(Dataset):
    def __init__(self, n, n_demos):
        self.data = []
        for _ in range(n):
            perm = random_permutation()
            inp, lbl = make_sequence_interleaved(perm, n_demos)
            self.data.append((
                torch.tensor(inp, dtype=torch.long),
                torch.tensor(lbl, dtype=torch.long),
            ))
    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]

# ─── MODEL with attention exposure ────────────────────────────────────────────

class TransformerLayer(nn.Module):
    """Single bidirectional transformer layer that can return attention weights."""
    def __init__(self, d_model, n_heads, mlp_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp   = nn.Sequential(
            nn.Linear(d_model, mlp_width),
            nn.GELU(),
            nn.Linear(mlp_width, d_model),
        )

    def forward(self, x, return_attn=False):
        normed = self.norm1(x)
        attn_out, attn_w = self.attn(normed, normed, normed, need_weights=True,
                                      average_attn_weights=True)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        if return_attn:
            return x, attn_w   # attn_w: [B, T, T]
        return x, None

class BiTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, mlp_width, max_len=2048):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)   # separate, not tied to tok_embed
        self.layers    = nn.ModuleList([
            TransformerLayer(d_model, n_heads, mlp_width) for _ in range(n_layers)
        ])
        self.norm    = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_embed.weight   # weight tying: output ↔ token embed only
                                                       # pos_embed is fully independent

    def forward(self, input_ids, return_last_attn=False):
        B, T = input_ids.shape
        pos  = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x    = self.tok_embed(input_ids) + self.pos_embed(pos)

        last_attn = None
        for i, layer in enumerate(self.layers):
            is_last = (i == len(self.layers) - 1)
            x, attn_w = layer(x, return_attn=(return_last_attn and is_last))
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
    model.train()
    total_loss = 0
    for inp, lbl in loader:
        inp, lbl = inp.to(DEVICE), lbl.to(DEVICE)
        logits, _ = model(inp)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), lbl.view(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        total_loss += loss.item()
    return total_loss / len(loader)

@torch.no_grad()
def eval_epoch(model, loader):
    model.eval()
    toks, exs = [], []
    for inp, lbl in loader:
        inp, lbl = inp.to(DEVICE), lbl.to(DEVICE)
        logits, _ = model(inp)
        t, e = metrics(logits, lbl)
        toks.append(t); exs.append(e)
    return np.mean(toks), np.mean(exs)

# ─── ATTENTION VISUALIZATION ──────────────────────────────────────────────────

@torch.no_grad()
def visualize_attention(model, n_examples=3):
    """
    For a few random tasks, show where MASK_0 (first test output position) attends.
    Sequence layout (interleaved):
      [0 .. demo_end-1] = demo tokens  (positions 0 .. NUM_DEMOS*52-1 = 519)
      [520, 521, 522, 523, ...] = test_in_0, MASK_0, test_in_1, MASK_1, ...
    MASK_0 is at absolute position 521.
    """
    model.eval()
    demo_end  = NUM_DEMOS * (GRID_SIZE + 1 + GRID_SIZE + 1)  # 520
    mask0_pos = demo_end + 1  # position of MASK_0 in interleaved format

    print(f"\n=== ATTENTION VISUALIZATION (last layer, MASK_0 at pos {mask0_pos}) ===")
    print(f"Demo region: positions 0-{demo_end-1}  |  "
          f"test_in_0: pos {demo_end}  |  MASK_0: pos {mask0_pos}")
    print()

    for ex_idx in range(n_examples):
        perm = random_permutation()
        inp, lbl = make_sequence_interleaved(perm, NUM_DEMOS)
        inp_t = torch.tensor(inp, dtype=torch.long).unsqueeze(0).to(DEVICE)

        _, attn_w = model(inp_t, return_last_attn=True)
        # attn_w: [1, T, T] — attn_w[0, query_pos, key_pos]
        attn = attn_w[0, mask0_pos].cpu().numpy()  # [T] attention from MASK_0 to all positions

        attn_to_demos    = attn[:demo_end].sum()
        attn_to_test_in0 = attn[demo_end]
        attn_to_mask0    = attn[mask0_pos]
        attn_to_rest     = 1.0 - attn_to_demos - attn_to_test_in0 - attn_to_mask0

        true_color = perm[inp[demo_end]]  # perm applied to test_in_0

        print(f"  Example {ex_idx+1}:")
        print(f"    test_in_0 color = {inp[demo_end]}  →  true output = {true_color}")
        print(f"    Attention mass: demos={attn_to_demos:.3f}  "
              f"test_in_0={attn_to_test_in0:.3f}  "
              f"self(MASK_0)={attn_to_mask0:.3f}  "
              f"other_test={attn_to_rest:.3f}")

        # Top-5 attended positions
        top5 = np.argsort(attn)[-5:][::-1]
        print(f"    Top-5 positions: {[(int(p), f'{attn[p]:.3f}') for p in top5]}")

        # Per-demo-pair breakdown: which demo gets most attention?
        pair_len = GRID_SIZE + 1 + GRID_SIZE + 1  # 52
        print(f"    Attention per demo pair:", end="")
        for d in range(NUM_DEMOS):
            start = d * pair_len
            end   = start + pair_len
            print(f"  demo{d}={attn[start:end].sum():.3f}", end="")
        print()

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("EXP C v2: Interleaved format")
    print(f"Device: {DEVICE}")
    seq_len = NUM_DEMOS * (GRID_SIZE+1+GRID_SIZE+1) + GRID_SIZE*2
    print(f"Sequence length: {seq_len}  |  MASK positions: every other token in test block")
    print(f"Model: d={D_MODEL}, heads={N_HEADS}, layers={N_LAYERS}, mlp={MLP_WIDTH}")

    model = BiTransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params/1e6:.2f}M")
    print(f"pos_embed tied to tok_embed? "
          f"{model.pos_embed.weight.data_ptr() == model.tok_embed.weight.data_ptr()}")
    print()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    train_ds = PermDataset(N_TRAIN_TASKS, NUM_DEMOS)
    eval_ds  = PermDataset(N_EVAL_TASKS,  NUM_DEMOS)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    eval_loader  = DataLoader(eval_ds,  batch_size=BATCH_SIZE, shuffle=False)

    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    # Attention before training (random weights baseline)
    visualize_attention(model, n_examples=1)

    print(f"\n{'Epoch':>5}  {'Loss':>8}  {'Tok Acc':>8}  {'Exact':>8}")
    print("─" * 40)

    best_exact = 0.0
    for epoch in range(1, EPOCHS+1):
        loss          = train_epoch(model, train_loader, opt)
        tok_acc, exact = eval_epoch(model, eval_loader)
        sched.step()
        best_exact = max(best_exact, exact)
        print(f"{epoch:>5}  {loss:>8.4f}  {tok_acc:>8.4f}  {exact:>8.4f}")
        if exact >= 0.95:
            print(f"\nPASS at epoch {epoch}")
            break

    # Attention after training
    visualize_attention(model, n_examples=3)

    # Few-shot curve (same trained model, varying demo count)
    print("\n=== FEW-SHOT CURVE (trained model, varying demo count at eval) ===")
    for d in [1, 2, 3, 5, 7, 10]:
        ds = PermDataset(200, d)
        loader = DataLoader(ds, batch_size=64)
        t, e = eval_epoch(model, loader)
        print(f"  {d:>2} demos: tok={t:.4f}  exact={e:.4f}")

    print(f"\nFinal result: best exact = {best_exact:.4f}")
    if best_exact >= 0.95:   print("VERDICT: PASS")
    elif best_exact >= 0.50: print("VERDICT: PARTIAL")
    else:                    print("VERDICT: FAIL")

if __name__ == "__main__":
    main()
