"""
EXP C: MLP Capacity Sanity Check
=================================
Q: Can a small bidirectional transformer memorize a random 10-color permutation
   mapping given all demo pairs explicitly in context?

Method:
  - Generate N_TASKS random color permutations (bijections on 10 colors 0-9)
  - For each task, generate grids: input grid has random colors, output grid applies permutation
  - Sequence: [demo_in_1 | SEP | demo_out_1 | SEP | ... | demo_in_D | SEP | demo_out_D | SEP | test_in | MASK...]
  - Train a small bidirectional transformer from scratch
  - Eval on held-out tasks (same rule structure, new random permutations + new grids)

Pass criterion: >95% exact on held-out tasks
Fail criterion: <50% after full training → MLP width insufficient, need to widen

Grid format: flat 1D sequence of color tokens (0-9)
Grid size: 5x5 = 25 tokens (small, so sequences stay short)
Demo count: 10 (enough examples to uniquely determine the permutation)

Usage:
  conda run --no-capture-output -n torch python -u analysis/expC_mlp_capacity.py
"""

import os
import sys
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─── CONFIG ───────────────────────────────────────────────────────────────────

GRID_H, GRID_W = 5, 5
GRID_SIZE = GRID_H * GRID_W          # 25 tokens per grid
NUM_COLORS = 10                       # colors 0-9
NUM_DEMOS = 10                        # demo pairs in context
N_TRAIN_TASKS = 2000
N_EVAL_TASKS  = 200
EPOCHS = 30
BATCH_SIZE = 64
LR = 3e-4

# Model
D_MODEL = 256
N_HEADS = 4
N_LAYERS = 4
MLP_WIDTH = 1024

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Vocabulary:
# 0-9: colors
# 10: SEP token
# 11: MASK token
VOCAB_SIZE = 12
SEP_ID  = 10
MASK_ID = 11

# ─── DATA ─────────────────────────────────────────────────────────────────────

def random_permutation():
    perm = list(range(NUM_COLORS))
    random.shuffle(perm)
    return perm

def apply_permutation(grid, perm):
    return [perm[c] for c in grid]

def random_grid(size):
    return [random.randint(0, NUM_COLORS - 1) for _ in range(size)]

def make_sequence(perm, n_demos, rng=None):
    """
    Build token sequence:
      [demo_in_1 | SEP | demo_out_1 | SEP | ... | demo_in_D | SEP | demo_out_D | SEP | test_in | test_out_MASK...]
    Returns (input_ids, label_ids) where label_ids=-100 everywhere except test_out positions.
    """
    tokens = []
    for _ in range(n_demos):
        grid_in  = random_grid(GRID_SIZE)
        grid_out = apply_permutation(grid_in, perm)
        tokens += grid_in + [SEP_ID] + grid_out + [SEP_ID]

    # test pair
    test_in  = random_grid(GRID_SIZE)
    test_out = apply_permutation(test_in, perm)
    tokens += test_in

    input_ids = tokens + [MASK_ID] * GRID_SIZE
    label_ids = [-100] * len(tokens) + test_out

    return input_ids, label_ids

class PermutationDataset(Dataset):
    def __init__(self, n_tasks, n_demos):
        self.samples = []
        for _ in range(n_tasks):
            perm = random_permutation()
            inp, lbl = make_sequence(perm, n_demos)
            self.samples.append((inp, lbl))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        inp, lbl = self.samples[idx]
        return torch.tensor(inp, dtype=torch.long), torch.tensor(lbl, dtype=torch.long)

# ─── MODEL ────────────────────────────────────────────────────────────────────

class BidirectionalTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, mlp_width, max_len=2048):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=mlp_width,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # weight tying

    def forward(self, input_ids):
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos_embed(pos)
        x = self.transformer(x)
        logits = self.lm_head(x)
        return logits

# ─── TRAIN / EVAL ─────────────────────────────────────────────────────────────

def compute_metrics(logits, labels):
    """Token accuracy and exact match on non-ignored positions."""
    mask = labels != -100
    if mask.sum() == 0:
        return 0.0, 0.0
    preds = logits.argmax(dim=-1)
    correct = ((preds == labels) & mask).float()
    token_acc = correct.sum() / mask.sum()
    exact = (correct.sum(dim=-1) == mask.sum(dim=-1).float()).float().mean()
    return token_acc.item(), exact.item()

def train_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for input_ids, labels in loader:
        input_ids, labels = input_ids.to(DEVICE), labels.to(DEVICE)
        logits = model(input_ids)
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), labels.view(-1), ignore_index=-100)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

@torch.no_grad()
def eval_epoch(model, loader):
    model.eval()
    all_tok, all_ex = [], []
    for input_ids, labels in loader:
        input_ids, labels = input_ids.to(DEVICE), labels.to(DEVICE)
        logits = model(input_ids)
        tok, ex = compute_metrics(logits, labels)
        all_tok.append(tok)
        all_ex.append(ex)
    return np.mean(all_tok), np.mean(all_ex)

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    print(f"Grid: {GRID_H}x{GRID_W}={GRID_SIZE} tokens | {NUM_DEMOS} demos | {NUM_COLORS} colors")
    seq_len = NUM_DEMOS * (GRID_SIZE + 1 + GRID_SIZE + 1) + GRID_SIZE + GRID_SIZE
    print(f"Sequence length: {seq_len} tokens")
    print(f"Model: d={D_MODEL}, heads={N_HEADS}, layers={N_LAYERS}, mlp={MLP_WIDTH}")
    param_count = sum(p.numel() for p in
        BidirectionalTransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH).parameters())
    print(f"Params: {param_count/1e6:.2f}M")
    print()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    train_ds = PermutationDataset(N_TRAIN_TASKS, NUM_DEMOS)
    eval_ds  = PermutationDataset(N_EVAL_TASKS,  NUM_DEMOS)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    eval_loader  = DataLoader(eval_ds,  batch_size=BATCH_SIZE, shuffle=False)

    model = BidirectionalTransformer(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, MLP_WIDTH).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    print(f"{'Epoch':>5}  {'Loss':>8}  {'Tok Acc':>8}  {'Exact':>8}")
    print("─" * 40)
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_loader, optimizer)
        tok_acc, exact = eval_epoch(model, eval_loader)
        scheduler.step()
        print(f"{epoch:>5}  {loss:>8.4f}  {tok_acc:>8.4f}  {exact:>8.4f}")

        if exact >= 0.95:
            print(f"\nPASS at epoch {epoch}: exact={exact:.4f} >= 0.95")
            break
    else:
        print(f"\nResult after {EPOCHS} epochs: exact={exact:.4f}")
        if exact >= 0.95:
            print("PASS")
        elif exact >= 0.50:
            print("PARTIAL — more epochs or tuning needed")
        else:
            print("FAIL — MLP capacity insufficient")

    # Also test: what if we give fewer demos?
    print("\n=== FEW-SHOT CURVE (same trained model, varying demo count at eval) ===")
    for d in [1, 2, 3, 5, 7, 10]:
        few_ds = PermutationDataset(200, d)
        few_loader = DataLoader(few_ds, batch_size=64, shuffle=False)
        tok, ex = eval_epoch(model, few_loader)
        print(f"  {d:>2} demos: token_acc={tok:.4f}  exact={ex:.4f}")

if __name__ == "__main__":
    main()
