# Rename this file to sure.py
from typing import Tuple, List, Dict
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from torch import nn
from pydantic import BaseModel
from models.common import trunc_normal_init_
from models.layers import (
    rms_norm,
    SwiGLU,
    Attention,
    RotaryEmbedding,
    CosSin,
    CastedEmbedding,
    CastedLinear,
)
from models.sparse_embedding import CastedSparseEmbedding

IGNORE_LABEL_ID = -100


# --- SuRe Change: Rename Carry States ---
@dataclass
class SuReNetworkInnerCarry:
    # y: The dense "answer" state, (B, N+P, D)
    y: torch.Tensor
    # z: The dense "thought" state, (B, N+P, D)
    z: torch.Tensor
    # v: The dense "velocity" state, (B, N+P, D)
    v: torch.Tensor


@dataclass
class SuReNetworkCarry:
    inner_carry: SuReNetworkInnerCarry
    # --- End SuRe Change ---

    steps: torch.Tensor
    halted: torch.Tensor

    current_data: Dict[str, torch.Tensor]


# --- SuRe Change: Rename Config and add num_state_classes ---
class SuReNetworkConfig(BaseModel):
    batch_size: int
    seq_len: int
    puzzle_emb_ndim: int = 0
    num_puzzle_identifiers: int
    vocab_size: int

    # SuRe Specific
    num_state_classes: int  # C

    # SuRe v9.1 Momentum Configs
    momentum_beta: float = 0.9
    step_size: float = 1.0

    # Loop Configs (from TRM)
    H_cycles: int  # T
    L_cycles: int  # n

    # Core Network Config (from TRM L_layers)
    L_layers: int

    # Transformer config
    hidden_size: int  # d_model
    expansion: float
    num_heads: int
    pos_encodings: str

    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    # Halting Q-learning config
    halt_max_steps: int
    halt_exploration_prob: float

    forward_dtype: str = "bfloat16"

    # Ablation configs (from TRM)
    mlp_t: bool = False  # use mlp on L instead of transformer
    puzzle_emb_len: int = 16  # if non-zero, its specified to this value
    no_ACT_continue: bool = True  # No continue ACT loss

    # Training Horizon Config
    random_horizon: bool = False  # If True, use random horizon (4-12) during training


# --- End SuRe Change ---


# --- SuRe Change: Rename Block and ReasoningModule ---
class SuReNetworkBlock(nn.Module):  # Was: TinyRecursiveReasoningModel_ACTV1Block
    def __init__(self, config: SuReNetworkConfig) -> None:  # Use SuReNetworkConfig
        super().__init__()
        # --- Contents identical to TRM version, just uses SuReNetworkConfig ---
        self.config = config
        if self.config.mlp_t:
            self.puzzle_emb_len = (
                -(self.config.puzzle_emb_ndim // -self.config.hidden_size)
                if self.config.puzzle_emb_len == 0
                else self.config.puzzle_emb_len
            )
            self.mlp_t = SwiGLU(
                hidden_size=self.config.seq_len + self.puzzle_emb_len,  # L
                expansion=config.expansion,
            )
        else:
            self.self_attn = Attention(
                hidden_size=config.hidden_size,
                head_dim=config.hidden_size // config.num_heads,
                num_heads=config.num_heads,
                num_key_value_heads=config.num_heads,
                causal=False,
            )
        self.mlp = SwiGLU(
            hidden_size=config.hidden_size,
            expansion=config.expansion,
        )
        self.norm_eps = config.rms_norm_eps

    def forward(self, cos_sin: CosSin, hidden_states: torch.Tensor) -> torch.Tensor:
        # --- Contents identical to TRM version ---
        if self.config.mlp_t:
            hidden_states = hidden_states.transpose(1, 2)
            out = self.mlp_t(hidden_states)
            hidden_states = rms_norm(
                hidden_states + out, variance_epsilon=self.norm_eps
            )
            hidden_states = hidden_states.transpose(1, 2)
        else:
            hidden_states = rms_norm(
                hidden_states
                + self.self_attn(cos_sin=cos_sin, hidden_states=hidden_states),
                variance_epsilon=self.norm_eps,
            )
        out = self.mlp(hidden_states)
        hidden_states = rms_norm(hidden_states + out, variance_epsilon=self.norm_eps)
        return hidden_states


class SuReNetworkReasoningModule(
    nn.Module
):  # Was: TinyRecursiveReasoningModel_ACTV1ReasoningModule
    # Represents F_core in SuRe
    def __init__(self, layers: List[SuReNetworkBlock]):  # Takes SuReNetworkBlock
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)

    def forward(
        self, hidden_states: torch.Tensor, input_injection: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        # --- Contents identical to TRM version ---
        hidden_states = hidden_states + input_injection
        for layer in self.layers:
            hidden_states = layer(hidden_states=hidden_states, **kwargs)
        return hidden_states


# --- End SuRe Change ---


# --- SuRe Change: Rename Inner Model ---
class SuReNetwork_Inner(nn.Module):  # Was: TinyRecursiveReasoningModel_ACTV1_Inner
    def __init__(self, config: SuReNetworkConfig) -> None:  # Use SuReNetworkConfig
        super().__init__()
        self.config = config
        self.forward_dtype = getattr(torch, self.config.forward_dtype)
        # --- SuRe Change: Use d_model consistently ---
        self.d_model = self.config.hidden_size
        self.num_state_classes = self.config.num_state_classes
        # --- End SuRe Change ---

        # I/O (Mostly same as TRM)
        ## I CHANGED THIS BUT THIS IS NOT WORKINTG????? THE BLEOW SELF.EMBEDSCALE HAS NOTHING

        embed_scale_float = math.sqrt(self.d_model)  # Use d_model
        embed_init_std = 1.0 / embed_scale_float

        self.register_buffer(
            "embed_scale",
            torch.tensor(embed_scale_float, dtype=self.forward_dtype),
        )

        self.embed_tokens = CastedEmbedding(
            self.config.vocab_size,
            self.d_model,
            init_std=embed_init_std,
            cast_to=self.forward_dtype,
        )
        # --- SuRe Change: Add output_norm ---
        self.output_norm = nn.LayerNorm(self.d_model, eps=config.rms_norm_eps).to(
            self.forward_dtype
        )
        # --- End SuRe Change ---
        self.lm_head = CastedLinear(self.d_model, self.config.vocab_size, bias=False)
        self.q_head = CastedLinear(self.d_model, 2, bias=True)

        # Puzzle Embedding (Identical logic to TRM)
        self.puzzle_emb_len = (
            -(self.config.puzzle_emb_ndim // -self.d_model)
            if self.config.puzzle_emb_len == 0
            else self.config.puzzle_emb_len
        )
        if self.config.puzzle_emb_ndim > 0:
            self.puzzle_emb = CastedSparseEmbedding(
                self.config.num_puzzle_identifiers,
                self.config.puzzle_emb_ndim,
                batch_size=self.config.batch_size,
                init_std=0,
                cast_to=self.forward_dtype,
            )

        # Positional Encodings (Identical logic to TRM)
        if self.config.pos_encodings == "rope":
            self.rotary_emb = RotaryEmbedding(
                dim=self.d_model // self.config.num_heads,
                max_position_embeddings=self.config.seq_len + self.puzzle_emb_len,
                base=self.config.rope_theta,
            )
        elif self.config.pos_encodings == "learned":
            self.embed_pos = CastedEmbedding(
                self.config.seq_len + self.puzzle_emb_len,
                self.d_model,
                init_std=embed_init_std,
                cast_to=self.forward_dtype,
            )
        else:
            pass

        # --- SuRe Change: Rename L_level to core_network ---
        self.core_network = SuReNetworkReasoningModule(
            layers=[SuReNetworkBlock(self.config) for _i in range(self.config.L_layers)]
        )  # Use SuReNetworkBlock
        # --- End SuRe Change ---

        # --- SuRe Change: Add state embedding and z_head ---
        self.state_embedding = CastedEmbedding(
            self.num_state_classes,
            self.d_model,
            init_std=embed_init_std,
            cast_to=self.forward_dtype,
        )
        self.z_head = CastedLinear(self.d_model, self.num_state_classes, bias=False)
        # --- End SuRe Change ---

        # --- SuRe v4 Features (Differential Accumulator) ---
        # 1. Task Embeddings
        self.task_emb_think = nn.Parameter(
            torch.randn(1, 1, self.d_model, dtype=self.forward_dtype) * 0.02
        )
        self.task_emb_act = nn.Parameter(
            torch.randn(1, 1, self.d_model, dtype=self.forward_dtype) * 0.02
        )

        # 2. State Initialization
        # y_init: Learnable initial state for Y
        self.y_init = nn.Parameter(
            trunc_normal_init_(
                torch.empty(self.d_model, dtype=self.forward_dtype), std=1.0
            )
        )
        # z_init: Zero initialization for Z (Buffer)
        self.register_buffer(
            "z_init", torch.zeros(self.d_model, dtype=self.forward_dtype)
        )

        # 3. Normalization for Z
        self.z_norm = rms_norm

        # 4. Momentum & Damping (v9.1)
        # Force (Gradient)
        self.force_proj = CastedLinear(self.d_model, self.d_model, bias=True)
        # Damping (Friction/Brakes)
        self.damping_proj = CastedLinear(self.d_model, self.d_model, bias=True)

        # v_init: Zero initialization for Velocity (Buffer)
        self.register_buffer(
            "v_init", torch.zeros(self.d_model, dtype=self.forward_dtype)
        )

        # Initialization for Stability
        nn.init.normal_(self.force_proj.weight, std=0.001)
        nn.init.constant_(
            self.damping_proj.bias, -2.0
        )  # Sigmoid(-2) ~= 0.1 (Low initial friction)
        # ------------------------

        # --- End SuRe Change ---

        # Q head special init (Identical to TRM)
        with torch.no_grad():
            self.q_head.weight.zero_()
            self.q_head.bias.fill_(-5)  # type: ignore

    def _input_embeddings(self, input: torch.Tensor, puzzle_identifiers: torch.Tensor):
        # --- Logic identical to TRM, returns single embedding tensor ---
        # Token embedding
        embedding = self.embed_tokens(input.to(torch.int32))

        # Puzzle embeddings
        if self.config.puzzle_emb_ndim > 0:
            puzzle_embedding = self.puzzle_emb(puzzle_identifiers)

            pad_count = self.puzzle_emb_len * self.d_model - puzzle_embedding.shape[-1]
            if pad_count > 0:
                puzzle_embedding = F.pad(puzzle_embedding, (0, pad_count))

            embedding = torch.cat(
                (
                    puzzle_embedding.view(-1, self.puzzle_emb_len, self.d_model),
                    embedding,
                ),
                dim=-2,
            )

        # Position embeddings
        pos_emb = torch.tensor(
            0.0, dtype=self.forward_dtype, device=embedding.device
        )  # Default if no learned embeddings
        if self.config.pos_encodings == "learned":
            pos_emb = self.embed_pos.embedding_weight.to(self.forward_dtype)
            # scale by 1/sqrt(2) to maintain forward variance (Original TRM comment, seems wrong here, should be added?)
            # Let's keep it same as TRM for now:
            embedding = torch.tensor(
                0.707106781, dtype=self.forward_dtype, device=embedding.device
            ) * (embedding + pos_emb)
            # SuRe logic requires pos_emb separately, let's return it unscaled and handle addition later
            pos_emb = self.embed_pos.embedding_weight.to(self.forward_dtype)

        # Scale and return embeddings and pos_emb separately
        return (
            self.embed_scale * embedding,
            pos_emb,
        )  # Return pos_emb separately for SuRe logic

    def empty_carry(self, batch_size: int):
        # --- SuRe Change: Adapt for y and z_logits ---
        seq_len_with_puzzle = self.config.seq_len + self.puzzle_emb_len
        return SuReNetworkInnerCarry(
            y=torch.empty(
                batch_size, seq_len_with_puzzle, self.d_model, dtype=self.forward_dtype
            ),
            z=torch.empty(
                batch_size,
                seq_len_with_puzzle,
                self.d_model,
                dtype=self.forward_dtype,
            ),
            v=torch.empty(
                batch_size,
                seq_len_with_puzzle,
                self.d_model,
                dtype=self.forward_dtype,
            ),
        )
        # --- End SuRe Change ---

    def reset_carry(self, reset_flag: torch.Tensor, carry: SuReNetworkInnerCarry):
        # --- SuRe Change: Adapt for y and z ---
        # Initialize z from z_init (zeros)
        initial_z = self.z_init.to(self.forward_dtype).expand_as(carry.z)

        # Initialize y from y_init (parameter)
        initial_y = self.y_init.to(self.forward_dtype).expand_as(carry.y)

        # Initialize v from v_init (zeros)
        initial_v = self.v_init.to(self.forward_dtype).expand_as(carry.v)

        return SuReNetworkInnerCarry(
            y=torch.where(reset_flag.view(-1, 1, 1), initial_y, carry.y),
            z=torch.where(reset_flag.view(-1, 1, 1), initial_z, carry.z),
            v=torch.where(
                reset_flag.view(-1, 1, 1), initial_v, carry.v
            ),  # CRITICAL: Reset momentum
        )
        # --- End SuRe Change ---

    # --- SuRe Change: Add _run_core_block helper ---
    def _run_core_block(
        self,
        y: torch.Tensor,
        z: torch.Tensor,
        v: torch.Tensor,
        x: torch.Tensor,  # Input embeddings
        pos_emb: torch.Tensor,  # Positional embeddings
        seq_info: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Runs one F_core_block (n "think" steps + 1 "act" step)
        """
        # "Think" Loop (n steps)
        # Z updates itself, treating Y as a constant constraint
        for _L_step in range(self.config.L_cycles):
            # 1. Combine inputs: core_input_z = x + Y.detach() + Z + task_emb_think
            core_input_z = x + y.detach() + z + pos_emb + self.task_emb_think

            # 2. Pass core_input_z through F_core
            delta_z = self.core_network(
                core_input_z,
                torch.tensor(0.0, dtype=x.dtype, device=x.device),
                **seq_info,
            )

            # 3. Residual Update: Z = RMSNorm(Z + delta_z)
            z = self.z_norm(z + delta_z, variance_epsilon=self.config.rms_norm_eps)

        # "Act" Step (1 step)
        # Y accumulates updates from Z
        # 1. Combine inputs: core_input_y = x + Y + Z + task_emb_act
        core_input_y = x + y + z + pos_emb + self.task_emb_act

        # 2. Pass core_input_y through F_core to get raw update
        raw_update = self.core_network(
            core_input_y,
            torch.tensor(0.0, dtype=x.dtype, device=x.device),
            **seq_info,
        )

        # 3. Momentum Dynamics (v9.2 Physics-Informed Gating)
        force = self.force_proj(raw_update)

        # Calculate Alignment (Cosine Similarity)
        # Normalize v and force to unit vectors
        v_norm = F.normalize(v, dim=-1, eps=1e-6)
        f_norm = F.normalize(force, dim=-1, eps=1e-6)
        # Dot product: (B, N, 1)
        alignment = (v_norm * f_norm).sum(dim=-1, keepdim=True)

        # Physics Injection
        raw_damping = self.damping_proj(raw_update)
        # Bias: -5.0 * alignment.
        # If align=1 (Constructive), bias=-5.0 -> Sigmoid(x-5) -> 0 (Open Gate).
        # If align=-1 (Destructive), bias=+5.0 -> Sigmoid(x+5) -> 1 (Close Gate).
        # We add +2.0 to shift default (align=0) to High Damping (Sigmoid(2) ~ 0.88).
        physics_bias = -5.0 * alignment + 2.0
        damping = torch.sigmoid(raw_damping + physics_bias)

        # Apply Brake: v_damped = (1 - damping) * v
        v_damped = (1.0 - damping) * v

        # Accumulate: v_new = beta * v_damped + (1 - beta) * force
        v_new = (
            self.config.momentum_beta * v_damped
            + (1.0 - self.config.momentum_beta) * force
        )

        # Move: y_new = y + step_size * v_new
        # No LayerNorm on Y to allow magnitude to represent confidence
        y_new = y + self.config.step_size * v_new

        # --- SuRe v9.2 Metrics ---
        # Calculate stats (detached)
        metrics = {
            "damping_mean": damping.mean().detach(),
            "velocity_norm": v_new.norm(dim=-1).mean().detach(),
            "force_norm": force.norm(dim=-1).mean().detach(),
            "alignment": alignment.mean().detach(),
        }
        # -----------------------

        return y_new, z, v_new, metrics

    # --- End SuRe Change ---

    def forward(
        self, carry: SuReNetworkInnerCarry, batch: Dict[str, torch.Tensor]
    ) -> Tuple[SuReNetworkInnerCarry, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        seq_info = dict(
            cos_sin=self.rotary_emb() if hasattr(self, "rotary_emb") else None,
        )

        # --- SuRe Change: Get input_embeddings (x) and pos_embeddings (P) ---
        input_embeddings, pos_embeddings = self._input_embeddings(
            batch["inputs"], batch["puzzle_identifiers"]
        )
        # --- End SuRe Change ---

        # --- SuRe Change: Implement SuRe outer loop using _run_core_block ---
        y, z, v = carry.y, carry.z, carry.v

        # Store logits for Refinement Curve
        step_1_logits = None
        # H_cycles-1 without grad (T-1 outer loops)
        # H_cycles-1 without grad (T-1 outer loops)
        # We want to collect stats from ALL steps for aggregation
        aggregated_stats = {}

        # 1. Determine Horizon
        # Determine H (Horizon)
        if self.training:
            if self.config.random_horizon:
                # Random Horizon Training (4-12)
                current_H = torch.randint(low=4, high=13, size=(1,)).item()
            else:
                # Fixed Horizon Training (H=16)
                current_H = self.config.H_cycles
        else:
            # Evaluation Horizon (Burst Mode)
            current_H = 3

        # SuRe v9.1 Trace Lists
        trace_damp = []
        trace_vnorm = []
        trace_align = []
        trace_loss = []

        # Helper to compute step loss
        def compute_step_loss(y_state):
            logits = self.lm_head(self.output_norm(y_state).to(self.forward_dtype))
            # Slice puzzle embeddings (same as forward output)
            logits = logits[:, self.puzzle_emb_len :, :]

            # Assuming batch has "labels"
            if "labels" in batch:
                labels = batch["labels"]
                return F.cross_entropy(
                    logits.reshape(-1, self.config.vocab_size),
                    labels.view(-1).to(torch.long),
                    ignore_index=IGNORE_LABEL_ID,
                )
            return torch.tensor(0.0, device=y_state.device)

        with torch.no_grad():
            # Run loop for current_H steps
            # We treat the last step as the "grad" step if training, but here we just run the loop.
            # Since we are inside torch.no_grad(), we need to enable grad for the last step if training?
            # Actually, the original code separated the loop.
            # To support variable H, we can just run a single loop and handle grad manually?
            # Or simpler: Run H-1 steps no_grad, then 1 step grad.

            # If current_H is small (e.g. 4), we run 3 steps no_grad, 1 step grad.

            for _H_step in range(current_H - 1):
                y, z, v, stats = self._run_core_block(
                    y, z, v, input_embeddings, pos_embeddings, seq_info
                )

                # Collect Traces
                trace_damp.append(stats["damping_mean"].item())
                trace_vnorm.append(stats["velocity_norm"].item())
                trace_align.append(stats["alignment"].item())
                trace_loss.append(compute_step_loss(y).item())

                # Accumulate stats
                for k, stat_val in stats.items():
                    aggregated_stats[k] = aggregated_stats.get(k, 0.0) + stat_val

                # Capture Step 1 Logits (if H_cycles > 1)
                if _H_step == 0:
                    # Project to logits for metric
                    y_normed = self.output_norm(y).to(self.forward_dtype)
                    step_1_logits = self.lm_head(y_normed)

        # 1 with grad (Final T loop)
        y, z, v, stats = self._run_core_block(
            y, z, v, input_embeddings, pos_embeddings, seq_info
        )

        # Collect Final Trace
        trace_damp.append(stats["damping_mean"].item())
        trace_vnorm.append(stats["velocity_norm"].item())
        trace_align.append(stats["alignment"].item())
        trace_loss.append(compute_step_loss(y).item())

        # Pad Traces if needed (though we run fixed steps here, good for robustness)
        # If we had early breaking, we would pad here.
        remaining = current_H - len(trace_damp)
        if remaining > 0:
            trace_damp.extend([trace_damp[-1]] * remaining)
            trace_vnorm.extend([trace_vnorm[-1]] * remaining)
            trace_align.extend([trace_align[-1]] * remaining)
            trace_loss.extend([trace_loss[-1]] * remaining)

        # Accumulate final stats
        for k, stat_val in stats.items():
            aggregated_stats[k] = aggregated_stats.get(k, 0.0) + stat_val

        # Average stats over H_cycles (Use current_H)
        final_stats = {k: v / current_H for k, v in aggregated_stats.items()}

        # Format Trace Strings
        trace_stats = {}

        def fmt_trace(lst):
            return " -> ".join([f"{x:.2f}" for x in lst])

        trace_stats["trace/damp"] = fmt_trace(trace_damp)
        trace_stats["trace/vnorm"] = fmt_trace(trace_vnorm)
        trace_stats["trace/align"] = fmt_trace(trace_align)
        trace_stats["trace/loss"] = fmt_trace(trace_loss)

        # Handle case where H_cycles=1 (Step 1 is Final)
        if step_1_logits is None:
            y_normed = self.output_norm(y).to(self.forward_dtype)
            step_1_logits = self.lm_head(y_normed)

        # LM Outputs
        new_carry = SuReNetworkInnerCarry(y=y.detach(), z=z.detach(), v=v.detach())

        # Apply final norm before output heads
        y_normed = self.output_norm(y).to(self.forward_dtype)

        # Output head reads from the final answer state 'y'
        output = self.lm_head(y_normed)[
            :, self.puzzle_emb_len :
        ]  # Slice puzzle emb part

        # Q-head also reads from the final answer state 'y', using mean pooling
        q_logits = self.q_head(y_normed.mean(dim=1)).to(torch.float32)
        # --- End SuRe Change ---

        # Return z and metrics as extra return values
        # Return z and metrics as extra return values
        return (
            new_carry,
            output,
            (q_logits[..., 0], q_logits[..., 1]),
            z,
            final_stats,
            step_1_logits,
            trace_stats,  # Return traces separately
        )


# --- SuRe Change: Rename Outer Model ---
class SuReNetwork(nn.Module):  # Was: TinyRecursiveReasoningModel_ACTV1
    """ACT wrapper."""

    def __init__(self, config_dict: dict):
        super().__init__()
        self.config = SuReNetworkConfig(**config_dict)  # Use SuReNetworkConfig
        self.inner = SuReNetwork_Inner(self.config)  # Use SuReNetwork_Inner

    @property
    def puzzle_emb(self):
        # --- Identical to TRM ---
        return self.inner.puzzle_emb

    def initial_carry(self, batch: Dict[str, torch.Tensor]):
        # --- Use SuReNetworkCarry ---
        batch_size = batch["inputs"].shape[0]
        return SuReNetworkCarry(
            inner_carry=self.inner.empty_carry(batch_size),
            steps=torch.zeros((batch_size,), dtype=torch.int32),
            halted=torch.ones((batch_size,), dtype=torch.bool),
            current_data={k: torch.empty_like(v) for k, v in batch.items()},
        )
        # --- End SuRe Change ---

    def forward(
        self, carry: SuReNetworkCarry, batch: Dict[str, torch.Tensor]
    ) -> Tuple[SuReNetworkCarry, Dict[str, torch.Tensor]]:
        # --- Logic mostly identical to TRM, just uses SuReNetworkCarry/InnerCarry ---

        new_inner_carry = self.inner.reset_carry(carry.halted, carry.inner_carry)
        new_steps = torch.where(carry.halted, 0, carry.steps)
        new_current_data = {
            k: torch.where(
                carry.halted.view((-1,) + (1,) * (batch[k].ndim - 1)), batch[k], v
            )
            for k, v in carry.current_data.items()
        }

        (
            new_inner_carry,
            logits,
            (q_halt_logits, q_continue_logits),
            z,
            internal_stats,
            step_1_logits,
            trace_stats,
        ) = self.inner(new_inner_carry, new_current_data)

        outputs = {
            "logits": logits,
            "q_halt_logits": q_halt_logits,
            "q_continue_logits": q_continue_logits,
            "step_1_logits": step_1_logits,  # For Refinement Curve
            "internal_stats": internal_stats,  # Aggregated stats
            "trace_strings": trace_stats,
        }

        with torch.no_grad():
            new_steps = new_steps + 1
            is_last_step = new_steps >= self.config.halt_max_steps

            halted = is_last_step

            if self.training and (self.config.halt_max_steps > 1):
                # Halt signal logic (identical to TRM)
                if self.config.no_ACT_continue:
                    halted = halted | (q_halt_logits > 0)
                else:
                    halted = halted | (q_halt_logits > q_continue_logits)

                # Exploration logic (identical to TRM)
                min_halt_steps = (
                    torch.rand_like(q_halt_logits) < self.config.halt_exploration_prob
                ) * torch.randint_like(
                    new_steps, low=2, high=self.config.halt_max_steps + 1
                )
                halted = halted & (new_steps >= min_halt_steps)

                # Target Q logic (identical to TRM, but note potential bug if no_ACT_continue=False)
                # The original TRM code unpacks 5 values from self.inner here, but it only returns 3.
                # Since no_ACT_continue is True, this path is inactive.
                if not self.config.no_ACT_continue:
                    # _, _, (next_q_halt_logits, next_q_continue_logits), _, _ = self.inner(new_inner_carry, new_current_data) # Original TRM Buggy Line
                    # Corrected call if needed:
                    _, _, (next_q_halt_logits, next_q_continue_logits), _ = self.inner(
                        new_inner_carry, new_current_data
                    )
                    outputs["target_q_continue"] = torch.sigmoid(
                        torch.where(
                            is_last_step,
                            next_q_halt_logits,
                            torch.maximum(next_q_halt_logits, next_q_continue_logits),
                        )
                    )

        return SuReNetworkCarry(
            new_inner_carry, new_steps, halted, new_current_data
        ), outputs


# --- End SuRe Change ---
