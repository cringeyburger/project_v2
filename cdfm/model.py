"""
CDFM Model
==========
Bidirectional transformer denoiser for Conditional Discrete Flow Matching.

Architecture (V0 defaults ~60M params):
  - L=12 layers, d=512, h=8 heads, FFN=2048 (GeGLU), pre-norm (RMSNorm)
  - Token embedding + grid-region embedding
  - Time conditioning via AdaLN (DiT-style), sinusoidal time embedding
  - 2D RoPE on grid cell positions (row, col); separators get no rotation
  - Flash attention via F.scaled_dot_product_attention

Input  : CDFMBatch from data.py
Output : logits (B, L, vocab_size)

Loss   : cross_entropy(logits, target_ids, ignore_index=-100)
         computed only at bridge positions where target_ids != -100
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from cdfm.data import Vocab, Region, CDFMBatch


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class CDFMConfig:
    vocab_size:   int   = Vocab.SIZE          # 16
    n_regions:    int   = Region.N_REGIONS    # 6
    d_model:      int   = 512
    n_heads:      int   = 8
    n_layers:     int   = 12
    ffn_mult:     int   = 4                   # FFN hidden = d_model * ffn_mult (GeGLU uses 2×)
    max_h:        int   = 32
    max_w:        int   = 32
    rope_base:    float = 10_000.0
    time_emb_dim: int   = 256                 # sinusoidal embedding dim (before MLP)
    dropout:      float = 0.0

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def ffn_hidden(self) -> int:
        return self.d_model * self.ffn_mult


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps   = eps
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.scale


# ---------------------------------------------------------------------------
# Time embedding  t ∈ [0,1]  →  (B, d_model)
# ---------------------------------------------------------------------------

def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    t: (B,) float in [0,1]
    Returns: (B, dim) sinusoidal features.
    Half sin, half cos over log-spaced frequencies.
    """
    assert dim % 2 == 0
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device, dtype=t.dtype) / (half - 1)
    )
    args  = t[:, None] * freqs[None]          # (B, half)
    return torch.cat([args.sin(), args.cos()], dim=-1)   # (B, dim)


class TimeEmbedding(nn.Module):
    """Sinusoidal → two-layer MLP → d_model."""
    def __init__(self, sin_dim: int, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sin_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.sin_dim = sin_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,)
        sin = sinusoidal_embedding(t, self.sin_dim)
        return self.net(sin)   # (B, d_model)


# ---------------------------------------------------------------------------
# 2D RoPE
# ---------------------------------------------------------------------------

class RoPE2D(nn.Module):
    """
    Precomputed 2D rotary position embeddings.

    Head dimension is split in half:
      - First half  (head_dim//2 dims): row positions
      - Second half (head_dim//2 dims): col positions

    Each half applies standard 1D RoPE (interleaved cos/sin pairs).
    Tokens with pos_row=-1 (separators/pad) get position 0 → identity rotation.
    """
    def __init__(self, head_dim: int, max_h: int, max_w: int, base: float = 10_000.0):
        super().__init__()
        assert head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
        half    = head_dim // 2   # dims per spatial axis
        n_pairs = half // 2       # (cos, sin) pairs per axis

        # Frequencies: θ_i = base^(-2i / half) for i in 0..n_pairs-1
        freq = 1.0 / (base ** (torch.arange(0, n_pairs, dtype=torch.float32) / n_pairs))
        # Precompute cos/sin tables  →  (max_pos, n_pairs)
        pos_r = torch.arange(max_h, dtype=torch.float32)
        pos_c = torch.arange(max_w, dtype=torch.float32)
        self.register_buffer('cos_row', torch.outer(pos_r, freq).cos(), persistent=False)
        self.register_buffer('sin_row', torch.outer(pos_r, freq).sin(), persistent=False)
        self.register_buffer('cos_col', torch.outer(pos_c, freq).cos(), persistent=False)
        self.register_buffer('sin_col', torch.outer(pos_c, freq).sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        """(B, h, L, d) → rotate pairs: [x0, x1, x2, x3, ...] → [-x1, x0, -x3, x2, ...]"""
        x = x.view(*x.shape[:-1], x.shape[-1] // 2, 2)
        x0, x1 = x[..., 0], x[..., 1]
        return torch.stack([-x1, x0], dim=-1).flatten(-2)

    def _apply_1d(
        self,
        x: torch.Tensor,         # (B, h, L, half)
        cos: torch.Tensor,       # (B, L, n_pairs)
        sin: torch.Tensor,
    ) -> torch.Tensor:
        cos = cos.unsqueeze(1)   # (B, 1, L, n_pairs)
        sin = sin.unsqueeze(1)
        # duplicate each (cos/sin) value to match interleaved layout
        cos = cos.repeat_interleave(2, dim=-1)   # (B, 1, L, half)
        sin = sin.repeat_interleave(2, dim=-1)
        return x * cos + self._rotate_half(x) * sin

    def forward(
        self,
        q: torch.Tensor,         # (B, h, L, head_dim)
        k: torch.Tensor,
        pos_row: torch.Tensor,   # (B, L) long, -1 for separators
        pos_col: torch.Tensor,   # (B, L) long, -1 for separators
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # clamp -1 → 0 (identity rotation for separators/pad)
        r = pos_row.clamp(min=0)   # (B, L)
        c = pos_col.clamp(min=0)

        cos_r = self.cos_row[r]    # (B, L, n_pairs)
        sin_r = self.sin_row[r]
        cos_c = self.cos_col[c]
        sin_c = self.sin_col[c]

        half = q.shape[-1] // 2
        q_row, q_col = q[..., :half], q[..., half:]
        k_row, k_col = k[..., :half], k[..., half:]

        q = torch.cat([self._apply_1d(q_row, cos_r, sin_r),
                        self._apply_1d(q_col, cos_c, sin_c)], dim=-1)
        k = torch.cat([self._apply_1d(k_row, cos_r, sin_r),
                        self._apply_1d(k_col, cos_c, sin_c)], dim=-1)
        return q, k


# ---------------------------------------------------------------------------
# GeGLU FFN
# ---------------------------------------------------------------------------

class GeGLU_FFN(nn.Module):
    """
    FFN with GeGLU activation.
    Linear(d, 2*ffn_hidden) → [gate, value] split → gelu(gate) * value → Linear(ffn_hidden, d)
    """
    def __init__(self, d: int, ffn_hidden: int, dropout: float = 0.0):
        super().__init__()
        self.up   = nn.Linear(d, 2 * ffn_hidden, bias=False)
        self.down = nn.Linear(ffn_hidden, d, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.up(x).chunk(2, dim=-1)
        return self.down(self.drop(F.gelu(gate) * val))


# ---------------------------------------------------------------------------
# AdaLN  (DiT-style, one projection per block for both attn and ffn norms)
# ---------------------------------------------------------------------------

class AdaLN(nn.Module):
    """
    Adaptive LayerNorm conditioning on time embedding.
    Projects t_emb → (shift_attn, scale_attn, shift_ffn, scale_ffn).
    Initialized near-zero so residual stream is unchanged at the start of training.
    """
    def __init__(self, d: int):
        super().__init__()
        self.norm_attn = RMSNorm(d)
        self.norm_ffn  = RMSNorm(d)
        # zero-init: model starts as identity; time signal is gradually learned
        self.proj = nn.Linear(d, 4 * d, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def modulate(self, x_norm: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x_norm * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward_attn(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        out = self.proj(t_emb)                    # (B, 4*d)
        shift_a, scale_a, _, _ = out.chunk(4, dim=-1)
        return self.modulate(self.norm_attn(x), shift_a, scale_a)

    def forward_ffn(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        out = self.proj(t_emb)
        _, _, shift_f, scale_f = out.chunk(4, dim=-1)
        return self.modulate(self.norm_ffn(x), shift_f, scale_f)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class CDFMAttention(nn.Module):
    def __init__(self, cfg: CDFMConfig):
        super().__init__()
        self.n_heads  = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.q   = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k   = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v   = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else None

    def forward(
        self,
        x: torch.Tensor,           # (B, L, d)
        rope: RoPE2D,
        pos_row: torch.Tensor,     # (B, L)
        pos_col: torch.Tensor,
        attn_mask: torch.Tensor,   # (B, L) bool, True = real token
    ) -> torch.Tensor:
        B, L, d = x.shape
        h, hd = self.n_heads, self.head_dim

        q = self.q(x).view(B, L, h, hd).transpose(1, 2)   # (B, h, L, hd)
        k = self.k(x).view(B, L, h, hd).transpose(1, 2)
        v = self.v(x).view(B, L, h, hd).transpose(1, 2)

        q, k = rope(q, k, pos_row, pos_col)

        # additive mask: 0 for real tokens, -inf for padding
        # broadcast over heads and query positions → (B, 1, 1, L)
        float_mask = torch.zeros(B, 1, 1, L, device=x.device, dtype=q.dtype)
        float_mask = float_mask.masked_fill(~attn_mask.view(B, 1, 1, L), float('-inf'))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=float_mask,
                                              dropout_p=self.drop.p if (self.drop and self.training) else 0.0)
        out = out.transpose(1, 2).reshape(B, L, d)
        return self.out(out)


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

class CDFMBlock(nn.Module):
    def __init__(self, cfg: CDFMConfig):
        super().__init__()
        self.adaln = AdaLN(cfg.d_model)
        self.attn  = CDFMAttention(cfg)
        self.ffn   = GeGLU_FFN(cfg.d_model, cfg.ffn_hidden, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        rope: RoPE2D,
        pos_row: torch.Tensor,
        pos_col: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.adaln.forward_attn(x, t_emb), rope, pos_row, pos_col, attn_mask)
        x = x + self.ffn(self.adaln.forward_ffn(x, t_emb))
        return x


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class CDFMModel(nn.Module):
    def __init__(self, cfg: CDFMConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb    = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.region_emb = nn.Embedding(cfg.n_regions,  cfg.d_model)
        self.time_emb   = TimeEmbedding(cfg.time_emb_dim, cfg.d_model)
        self.rope       = RoPE2D(cfg.head_dim, cfg.max_h, cfg.max_w, cfg.rope_base)

        self.blocks   = nn.ModuleList([CDFMBlock(cfg) for _ in range(cfg.n_layers)])
        self.out_norm = RMSNorm(cfg.d_model)
        self.out_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # weight tying: output head shares weights with token embedding
        self.out_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, batch: CDFMBatch) -> torch.Tensor:
        """
        Returns logits of shape (B, L, vocab_size).
        Loss is computed externally: F.cross_entropy(logits, target_ids, ignore_index=-100)
        """
        tok  = self.tok_emb(batch.token_ids)           # (B, L, d)
        reg  = self.region_emb(batch.region_ids)        # (B, L, d)
        t_e  = self.time_emb(batch.t)                   # (B, d)

        x = tok + reg

        for block in self.blocks:
            x = block(x, t_e, self.rope, batch.pos_row, batch.pos_col, batch.attn_mask)

        x = self.out_norm(x)
        return self.out_head(x)                          # (B, L, vocab_size)

    def loss(self, batch: CDFMBatch) -> torch.Tensor:
        """Cross-entropy loss on bridge positions only."""
        logits = self.forward(batch)                     # (B, L, V)
        B, L, V = logits.shape
        return F.cross_entropy(
            logits.view(B * L, V),
            batch.target_ids.view(B * L),
            ignore_index=-100,
        )

    @torch.no_grad()
    def predict_clean(self, batch: CDFMBatch) -> torch.Tensor:
        """
        Greedy prediction of clean output at bridge positions.
        Returns argmax token ids, shape (B, L).
        Non-bridge positions return -1.
        """
        logits = self.forward(batch)
        preds  = logits.argmax(dim=-1)                  # (B, L)
        preds  = preds.masked_fill(~batch.bridge_mask, -1)
        return preds

    def n_params(self, exclude_embeddings: bool = False) -> int:
        if exclude_embeddings:
            return sum(p.numel() for n, p in self.named_parameters()
                       if 'emb' not in n and p.requires_grad)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from cdfm.data import build_dataloader

    root = os.path.dirname(os.path.dirname(__file__))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    cfg   = CDFMConfig()
    model = CDFMModel(cfg).to(device)

    total   = model.n_params()
    no_emb  = model.n_params(exclude_embeddings=True)
    print(f"Total params:           {total:,}  ({total/1e6:.1f}M)")
    print(f"Params excl. embedding: {no_emb:,}  ({no_emb/1e6:.1f}M)")

    # test with a tiny batch
    print("\nBuilding dataloader (arc1_train, k=1)...")
    loader = build_dataloader('arc1_train', root, n_demos=1, batch_size=2, num_workers=0, repeat=1)
    batch  = next(iter(loader))

    # move batch to device
    batch = CDFMBatch(
        token_ids   = batch.token_ids.to(device),
        region_ids  = batch.region_ids.to(device),
        pos_row     = batch.pos_row.to(device),
        pos_col     = batch.pos_col.to(device),
        bridge_mask = batch.bridge_mask.to(device),
        target_ids  = batch.target_ids.to(device),
        attn_mask   = batch.attn_mask.to(device),
        t           = batch.t.to(device),
    )

    print(f"Sequence length: {batch.token_ids.shape[1]}")
    print(f"Bridge cells:    {batch.bridge_mask.sum(dim=1).tolist()}")

    model.train()
    loss = model.loss(batch)
    print(f"\nForward pass OK. Loss = {loss.item():.4f}  (random init, expect ≈ ln(16) = {math.log(16):.3f})")

    loss.backward()
    grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
    print(f"Backward pass OK. Gradient norm = {grad_norm:.4f}")

    model.eval()
    preds = model.predict_clean(batch)
    real_preds = preds[preds != -1]
    print(f"\npredict_clean: {real_preds.shape[0]} bridge predictions, values: {real_preds.unique().tolist()}")
    print("\nAll model smoke tests passed.")
