# Rename this file to pretrain_sure.py
from typing import Optional, Any, Sequence, List
from dataclasses import dataclass
import os
import math
import yaml
import shutil
import copy

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

import tqdm
import wandb
import coolname
import hydra
import pydantic
from omegaconf import DictConfig, OmegaConf

from adam_atan2_pytorch import (
    AdamAtan2,
)

from training.puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig, PuzzleDatasetMetadata
from utils.functions import load_model_class, get_model_source_path
from models.sparse_embedding import CastedSparseEmbeddingSignSGD_Distributed
from models.ema import EMAHelper

from models.recursive_reasoning.sure import SuReNetwork, SuReNetworkConfig


class LossConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="allow")
    name: str


class ArchConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="allow")
    name: str
    loss: LossConfig
    puzzle_emb_ndim: int = 0


class EvaluatorConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="allow")
    name: str


class PretrainConfig(pydantic.BaseModel):
    # Config
    arch: ArchConfig
    # Data
    data_paths: List[str]
    data_paths_test: List[str] = []
    # Evaluators
    evaluators: List[EvaluatorConfig] = []

    # Hyperparams
    global_batch_size: int
    epochs: int

    lr: float
    lr_min_ratio: float
    lr_warmup_steps: int

    weight_decay: float
    beta1: float
    beta2: float

    # Puzzle embedding
    puzzle_emb_lr: float
    puzzle_emb_weight_decay: float

    # Names
    project_name: Optional[str] = None
    run_name: Optional[str] = None
    load_checkpoint: Optional[str] = None
    checkpoint_path: Optional[str] = None

    # Extras
    seed: int = 0
    checkpoint_every_eval: bool = False
    eval_interval: Optional[int] = None
    min_eval_interval: Optional[int] = 0  # when to start eval
    eval_save_outputs: List[str] = []
    train_data_fraction: Optional[float] = None

    ema: bool = False  # use Exponential-Moving-Average
    ema_rate: float = 0.999  # EMA-rate
    freeze_weights: bool = (
        False  # If True, freeze weights and only learn the embeddings
    )


@dataclass
class TrainState:
    model: nn.Module
    optimizers: Sequence[torch.optim.Optimizer]
    optimizer_lrs: Sequence[float]
    carry: Any

    step: int
    total_steps: int


def create_dataloader(
    config: PretrainConfig, split: str, rank: int, world_size: int, **kwargs
):
    train_data_fraction = (
        kwargs.pop("train_data_fraction", None) if split == "train" else None
    )
    dataset = PuzzleDataset(
        PuzzleDatasetConfig(
            seed=config.seed,
            dataset_paths=config.data_paths_test
            if len(config.data_paths_test) > 0 and split == "test"
            else config.data_paths,
            rank=rank,
            num_replicas=world_size,
            # Pass the fraction to the dataset config
            train_data_fraction=train_data_fraction,
            **kwargs,  # type: ignore
        ),
        split=split,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=1,
        prefetch_factor=8,
        pin_memory=True,
        persistent_workers=True,
    )
    return dataloader, dataset.metadata


def create_model(
    config: PretrainConfig,
    train_metadata: PuzzleDatasetMetadata,
    rank: int,
    world_size: int,
):
    shared_arch_fields = {
        "puzzle_emb_ndim": config.arch.puzzle_emb_ndim,
    }

    model_cfg = dict(
        **config.arch.__pydantic_extra__,
        **shared_arch_fields,
        batch_size=config.global_batch_size // world_size,
        vocab_size=train_metadata.vocab_size,
        seq_len=train_metadata.seq_len,
        num_puzzle_identifiers=train_metadata.num_puzzle_identifiers,
        # causal=False, # TRM had this, SuRe doesn't need it explicitly? Check SuRe config if needed.
    )

    model_cls = load_model_class(config.arch.name)
    loss_head_cls = load_model_class(config.arch.loss.name)

    with torch.device("cuda"):
        if config.arch.name.endswith("@SuReNetwork"):
            try:
                sure_config_obj = SuReNetworkConfig(**model_cfg)
                inner_model: nn.Module = SuReNetwork(sure_config_obj.model_dump())
            except pydantic.ValidationError as e:
                print("Pydantic validation error for SuReNetworkConfig:")
                print(e)
                print("Model CFG Dict:", model_cfg)
                raise e  # Re-raise after printing details
        else:
            inner_model: nn.Module = model_cls(model_cfg)  # type: ignore[operator]

        model = loss_head_cls(inner_model, **config.arch.loss.__pydantic_extra__)  # type: ignore[operator]

        load_checkpoint(model, config)

    if world_size > 1:
        with torch.no_grad():
            for param in list(model.parameters()) + list(model.buffers()):
                # Ensure param is on CUDA before broadcasting (should be)
                if param.device != torch.device("cuda"):
                    if rank == 0:
                        print(
                            f"Warning: Param {param.shape} was not on CUDA before broadcast! Forcing."
                        )
                    param.data = param.data.cuda()  # Force just in case
                dist.broadcast(param, src=0)

    optimizers = []
    optimizer_lrs = []
    puzzle_emb_buffers = []
    inner_model_for_emb = None  # Variable to hold the reference

    # Find the correct module containing puzzle_emb
    # Model structure: ACTLossHead -> SuReNetwork -> SuReNetwork_Inner -> CastedSparseEmbedding
    # Or:             ACTLossHead -> TRM         -> CastedSparseEmbedding
    base_model = model.model  # Get inner model (SuReNetwork or TRM)
    if hasattr(base_model, "inner") and hasattr(
        base_model.inner, "puzzle_emb"
    ):  # SuRe structure
        inner_model_for_emb = base_model.inner
    elif hasattr(base_model, "puzzle_emb"):  # TRM structure
        inner_model_for_emb = base_model
    elif (
        hasattr(base_model, "inner")
        and hasattr(base_model.inner, "inner")
        and hasattr(base_model.inner.inner, "puzzle_emb")
    ):
        # Deeper nesting? Adjust if needed based on print(model) output
        inner_model_for_emb = base_model.inner.inner

    inner_model_has_puzzle_emb = inner_model_for_emb is not None
    if inner_model_has_puzzle_emb and config.arch.puzzle_emb_ndim > 0:
        if hasattr(inner_model_for_emb, "puzzle_emb"):
            # Make sure puzzle_emb itself exists before getting buffers
            if inner_model_for_emb.puzzle_emb is not None:
                puzzle_emb_buffers = list(inner_model_for_emb.puzzle_emb.buffers())  # type: ignore
            else:
                if rank == 0:
                    print("Warning: puzzle_emb attribute exists but is None.")
                inner_model_has_puzzle_emb = False
        else:
            if rank == 0:
                print(
                    f"Warning: Module {type(inner_model_for_emb)} lacks puzzle_emb attribute."
                )
            inner_model_has_puzzle_emb = False  # Correct the flag

    # Create optimizers based on the correctly identified buffers
    if inner_model_has_puzzle_emb and config.arch.puzzle_emb_ndim > 0:
        if config.freeze_weights:
            # Only optimize puzzle embedding buffers
            if puzzle_emb_buffers:
                optimizers.append(
                    CastedSparseEmbeddingSignSGD_Distributed(
                        puzzle_emb_buffers,
                        lr=0.0001,  # Set by scheduler later
                        weight_decay=config.puzzle_emb_weight_decay,
                        world_size=world_size,
                    )
                )
                optimizer_lrs.append(config.puzzle_emb_lr)
            else:
                if rank == 0:
                    print(
                        "Warning: freeze_weights=True but no puzzle_emb buffers found."
                    )
        else:
            # Optimize puzzle buffers separately
            if puzzle_emb_buffers:
                optimizers.append(
                    CastedSparseEmbeddingSignSGD_Distributed(
                        puzzle_emb_buffers,
                        lr=0.0001,  # Set by scheduler later
                        weight_decay=config.puzzle_emb_weight_decay,
                        world_size=world_size,
                    )
                )
                optimizer_lrs.append(config.puzzle_emb_lr)

            # Optimize the rest of the model parameters (excluding puzzle buffers)
            main_params = [p for p in model.parameters() if p.requires_grad]
            if main_params:
                optimizers.append(
                    AdamAtan2(  # Use correct import
                        main_params,
                        lr=0.0001,  # Set by scheduler later
                        weight_decay=config.weight_decay,
                        betas=(config.beta1, config.beta2),
                    )
                )
                optimizer_lrs.append(config.lr)
            # Check if only puzzle buffer optimization was intended but failed
            elif not puzzle_emb_buffers:
                if rank == 0:
                    print("Warning: No non-puzzle parameters found for optimization.")

    elif (
        not config.freeze_weights
    ):  # No puzzle_emb or puzzle_emb_ndim=0, optimize everything
        main_params = [p for p in model.parameters() if p.requires_grad]

        # --- START NEW DEBUG 2 (Copied) ---
        if rank == 0:
            print("\n--- DEBUG: CHECKING main_params (no puzzle_emb path) ---")
            non_leaf_params = []
            for i, p in enumerate(main_params):
                if not p.is_leaf:
                    non_leaf_params.append(
                        f"param index {i} in main_params, shape {p.shape}"
                    )

            if non_leaf_params:
                print(
                    f"FATAL: Found {len(non_leaf_params)} non-leaf tensors in main_params:"
                )
                for n in non_leaf_params:
                    print(f"  - {n}")
            else:
                print("SUCCESS: All tensors in main_params are leaf tensors.")
            print("--- END DEBUG ---\n")
        # --- END NEW DEBUG 2 (Copied) ---
        if main_params:
            optimizers.append(
                AdamAtan2(  # Use correct import
                    main_params,
                    lr=0.0001,  # Set by scheduler later
                    weight_decay=config.weight_decay,
                    betas=(config.beta1, config.beta2),
                )
            )
            optimizer_lrs.append(config.lr)
        else:
            if rank == 0:
                print(
                    "Warning: freeze_weights=False but no trainable parameters found."
                )
    else:  # freeze_weights=True and no puzzle_emb
        if rank == 0:
            print(
                "Warning: freeze_weights=True and no puzzle embedding found. No optimizer created."
            )

    return model, optimizers, optimizer_lrs


def mix_weights_direct(device, alpha, net, nets):
    sd = []
    for i in range(len(nets)):
        sd += [nets[i].state_dict()]
    sd_alpha = {}
    for k in sd[0].keys():
        comb_net = alpha[0] * sd[0][k].to(device)
        for i in range(1, len(nets)):
            comb_net += alpha[i] * sd[i][k].to(device)
        sd_alpha[k] = comb_net
    net.load_state_dict(sd_alpha)
    return net


# --- cosine_schedule_with_warmup_lr_lambda (Unchanged from original TRM) ---
def cosine_schedule_with_warmup_lr_lambda(
    current_step: int,
    *,
    base_lr: float,
    num_warmup_steps: int,
    num_training_steps: int,
    min_ratio: float = 0.0,
    num_cycles: float = 0.5,
):
    if current_step < num_warmup_steps:
        return base_lr * float(current_step) / float(max(1, num_warmup_steps))

    progress = float(current_step - num_warmup_steps) / float(
        max(1, num_training_steps - num_warmup_steps)
    )
    return base_lr * (
        min_ratio
        + max(
            0.0,
            (1 - min_ratio)
            * 0.5
            * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)),
        )
    )


def init_train_state(
    config: PretrainConfig,
    train_metadata: PuzzleDatasetMetadata,
    rank: int,
    world_size: int,
):
    total_groups_to_use = train_metadata.total_groups
    if (
        config.train_data_fraction is not None
        and 0.0 < config.train_data_fraction <= 1.0
    ):
        total_groups_to_use = max(
            1, int(train_metadata.total_groups * config.train_data_fraction)
        )
        if rank == 0:
            print(
                f"Calculating total_steps based on {total_groups_to_use} groups (fraction: {config.train_data_fraction:.2f})"
            )

    total_steps = int(
        config.epochs
        * total_groups_to_use  # Use the adjusted group count
        * train_metadata.mean_puzzle_examples
        / config.global_batch_size
    )
    model, optimizers, optimizer_lrs = create_model(
        config, train_metadata, rank=rank, world_size=world_size
    )

    return TrainState(
        step=0,
        total_steps=total_steps,
        model=model,
        optimizers=optimizers,
        optimizer_lrs=optimizer_lrs,
        carry=None,
    )


# --- SuRe Change: Improve Checkpoint Saving ---
def save_train_state(config: PretrainConfig, train_state: TrainState):
    """Saves the state dict of the inner model, handling wrappers."""
    if config.checkpoint_path is None:
        return
    if (
        dist.is_initialized() and dist.get_rank() != 0
    ):  # Only save on rank 0 if distributed
        return

    os.makedirs(config.checkpoint_path, exist_ok=True)
    model_to_save = train_state.model  # Potentially wrapped model

    # Get the actual inner model state dict
    inner_model_state_dict = None
    # Check for torch.compile wrapper first (if we re-enable it later)
    if hasattr(model_to_save, "_orig_mod"):
        model_to_save = model_to_save._orig_mod
    # Check for LossHead wrapper
    if hasattr(model_to_save, "model"):
        inner_model_state_dict = model_to_save.model.state_dict()
    else:
        # Should not happen if LossHead is always used, but fallback just in case
        print(
            "Warning: Could not find inner model attribute '.model' to save state_dict. Saving outer model state."
        )
        inner_model_state_dict = model_to_save.state_dict()

    save_path = os.path.join(
        config.checkpoint_path, f"step_{train_state.step}.pt"
    )  # Use .pt extension
    try:
        torch.save(inner_model_state_dict, save_path)
        print(f"Saved inner model checkpoint to {save_path}")
    except Exception as e:
        print(f"Error saving checkpoint: {e}")


# --- SuRe Change: Improve Checkpoint Loading ---
def load_checkpoint(model: nn.Module, config: PretrainConfig):
    """Loads checkpoint into the inner model, handling wrappers and puzzle emb resize."""
    if config.load_checkpoint is None:
        return
    if not os.path.exists(config.load_checkpoint):
        print(f"Checkpoint file not found: {config.load_checkpoint}. Skipping load.")
        return

    print(f"Loading checkpoint {config.load_checkpoint}")

    # Determine the module to load into (the inner model: SuReNetwork or TRM)
    model_to_load_into = model
    # Handle compile wrapper if it exists
    if hasattr(model_to_load_into, "_orig_mod"):
        model_to_load_into = model_to_load_into._orig_mod
    # Handle LossHead wrapper
    if hasattr(model_to_load_into, "model"):
        model_to_load_into = model_to_load_into.model
    else:
        print(
            "Warning: Loading checkpoint directly into outer model (LossHead or compiled)."
        )

    try:
        state_dict = torch.load(config.load_checkpoint, map_location="cuda")

        # --- Handle puzzle embedding shape mismatch (More Robust) ---
        # Find the puzzle embedding module in the current model
        puzzle_emb_module = None
        current_puzzle_emb_key_prefix = None
        if hasattr(model_to_load_into, "inner") and hasattr(
            model_to_load_into.inner, "puzzle_emb"
        ):  # SuRe structure
            puzzle_emb_module = model_to_load_into.inner.puzzle_emb
            current_puzzle_emb_key_prefix = "inner.puzzle_emb."
        elif hasattr(model_to_load_into, "puzzle_emb"):  # TRM structure
            puzzle_emb_module = model_to_load_into.puzzle_emb
            current_puzzle_emb_key_prefix = "puzzle_emb."
        # Add other potential paths if model structure changes

        puzzle_emb_weights_key = None  # Find the key in the loaded state_dict
        if current_puzzle_emb_key_prefix:
            # Look for the 'weights' buffer within the prefix
            potential_key = current_puzzle_emb_key_prefix + "weights"
            if potential_key in state_dict:
                puzzle_emb_weights_key = potential_key
            # Fallback for older TRM checkpoints? Check original save format if needed.
            # elif "_orig_mod.model.puzzle_emb.weights" in state_dict:
            #      puzzle_emb_weights_key = "_orig_mod.model.puzzle_emb.weights"

        if (
            puzzle_emb_module is not None
            and puzzle_emb_weights_key is not None
            and hasattr(puzzle_emb_module, "weights")
        ):
            expected_shape: torch.Size = puzzle_emb_module.weights.shape
            loaded_emb = state_dict[puzzle_emb_weights_key]

            if loaded_emb.shape != expected_shape:
                print(
                    f"Resizing puzzle embedding '{puzzle_emb_weights_key}'. Checkpoint: {loaded_emb.shape}, Model: {expected_shape}"
                )
                # Simple resize using mean - adjust if more sophisticated needed
                # Ensure dtype matches
                resized_emb = (
                    torch.mean(loaded_emb, dim=0, keepdim=True)
                    .expand(expected_shape)
                    .contiguous()
                    .to(puzzle_emb_module.weights.dtype)
                )  # Match target dtype
                state_dict[puzzle_emb_weights_key] = resized_emb

        elif config.arch.puzzle_emb_ndim > 0:  # Only warn if puzzle emb was expected
            print(
                "Warning: Could not find puzzle embedding weights in checkpoint or model structure mismatch."
            )
        # Load the state dict (potentially modified) using strict=False
        missing_keys, unexpected_keys = model_to_load_into.load_state_dict(
            state_dict, strict=False
        )

        # Report missing/unexpected keys, filtering known wrapper keys if loading inner state
        if missing_keys:
            # Filter keys belonging to the outer wrapper if loading only inner state
            filtered_missing = [k for k in missing_keys if not k.startswith("model.")]
            if filtered_missing:
                print(
                    f"Warning: Missing keys in inner model during checkpoint load: {filtered_missing}"
                )
        if unexpected_keys:
            print(f"Warning: Unexpected keys during checkpoint load: {unexpected_keys}")

    except FileNotFoundError:
        print(f"Checkpoint file not found: {config.load_checkpoint}")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")


def compute_lr(base_lr: float, config: PretrainConfig, train_state: TrainState):
    # Unchanged from original TRM
    return cosine_schedule_with_warmup_lr_lambda(
        current_step=train_state.step,
        base_lr=base_lr,
        num_warmup_steps=round(config.lr_warmup_steps),
        num_training_steps=train_state.total_steps,
        min_ratio=config.lr_min_ratio,
    )


def create_evaluators(
    config: PretrainConfig,
    eval_metadata: Optional[PuzzleDatasetMetadata],  # Allow None
) -> List[Any]:
    if eval_metadata is None:
        print("No evaluation metadata provided, skipping evaluator creation.")
        return []

    # Rest is unchanged from original TRM
    data_paths = (
        config.data_paths_test if len(config.data_paths_test) > 0 else config.data_paths
    )
    evaluators = []
    for cfg in config.evaluators:
        for data_path in data_paths:
            try:
                cls = load_model_class(cfg.name, "evaluators.")(
                    data_path=data_path,
                    eval_metadata=eval_metadata,
                    **cfg.__pydantic_extra__,
                )  # type: ignore
                evaluators.append(cls)
            except Exception as e:
                print(
                    f"Warning: Failed to create evaluator {cfg.name} for {data_path}: {e}"
                )
    return evaluators


# --- train_batch (Mostly unchanged, added NaN check & explicit LR update timing) ---
def train_batch(
    config: PretrainConfig,
    train_state: TrainState,
    batch: Any,
    global_batch_size: int,
    rank: int,
    world_size: int,
):
    train_state.step += 1
    if train_state.step > train_state.total_steps:  # At most train_total_steps
        return None  # Indicate training finished

    # To device
    batch = {k: v.cuda() for k, v in batch.items()}

    # Init carry if it is None
    if train_state.carry is None:
        with torch.device("cuda"):
            train_state.carry = train_state.model.initial_carry(batch)  # type: ignore

    # Forward
    loss_is_invalid = False
    lr_this_step = None  # Initialize
    try:
        train_state.carry, loss, metrics, _, _ = train_state.model(
            carry=train_state.carry, batch=batch, return_keys=[]
        )
        loss_is_invalid = torch.isnan(loss) or torch.isinf(loss)
    except Exception as e:
        print(f"Rank {rank}: Error during forward pass at step {train_state.step}: {e}")
        loss = torch.tensor(float("nan"), device="cuda")  # Set loss to NaN on error
        loss_is_invalid = True
        metrics = {
            "forward_error": torch.tensor(1.0, device="cuda")
        }  # Add error metric

    # Backward and Step only if loss is valid
    if not loss_is_invalid:
        scaled_loss = (1 / global_batch_size) * loss
        try:
            scaled_loss.backward()

            # Allreduce grads if needed
            if world_size > 1:
                for param in train_state.model.parameters():
                    if param.grad is not None:
                        dist.all_reduce(param.grad)

            # Apply optimizer step
            for optim, base_lr in zip(
                train_state.optimizers, train_state.optimizer_lrs
            ):
                # Calculate LR *before* stepping
                lr_this_step = compute_lr(base_lr, config, train_state)
                for param_group in optim.param_groups:
                    param_group["lr"] = lr_this_step
                optim.step()
                # Zero grad moved after loop

        except Exception as e:
            print(
                f"Rank {rank}: Error during backward/step at step {train_state.step}: {e}"
            )
            metrics.setdefault("step_error", torch.tensor(0.0, device="cuda"))
            metrics["step_error"] += 1.0  # Add step error metric
            loss_is_invalid = True  # Mark as invalid if step failed

    elif rank == 0:  # Only print NaN warning on rank 0
        print(
            f"NaN or Inf loss detected at step {train_state.step}. Skipping backward and optimizer step."
        )
        metrics.setdefault("loss_nan_inf", torch.tensor(0.0, device="cuda"))
        metrics["loss_nan_inf"] += 1.0  # Flag it

    # Zero gradients *always* (after potential step)
    for optim in train_state.optimizers:
        optim.zero_grad(
            set_to_none=True
        )  # Use set_to_none=True for potential efficiency

    # Reduce metrics (ensure happens even if loss was invalid)
    reduced_metrics = None
    if metrics:  # Check if metrics dict exists and is not empty
        try:
            metric_keys = list(sorted(metrics.keys()))
            metric_values_list = []
            for k in metric_keys:
                m = metrics[k]
                if not isinstance(m, torch.Tensor):
                    m = torch.tensor(
                        float(m), device="cuda"
                    )  # Ensure float for reduction
                elif m.device.type != "cuda":
                    m = m.cuda()
                # Detach if necessary before stacking
                metric_values_list.append(m.detach().float())
            metric_values = torch.stack(metric_values_list)

            if world_size > 1:
                dist.reduce(metric_values, dst=0)

            if rank == 0:
                metric_values_cpu = metric_values.cpu().numpy()
                reduced_metrics_dict = {
                    k: metric_values_cpu[i] for i, k in enumerate(metric_keys)
                }

                # Postprocess metrics
                count = max(
                    reduced_metrics_dict.get("count", 1.0), 1.0
                )  # Avoid division by zero
                # Use global_batch_size for loss scaling as per original TRM logic
                loss_divisor = global_batch_size
                processed_metrics = {}
                for k, v in reduced_metrics_dict.items():
                    if k.endswith("loss"):  # Handle different loss types
                        processed_metrics[f"train/{k}"] = v / loss_divisor
                    elif k == "count":
                        continue  # Don't log raw count
                    else:  # Other metrics are averaged by count
                        processed_metrics[f"train/{k}"] = v / count

                # Ensure LR is logged even if step was skipped
                if lr_this_step is None:
                    lr_this_step = compute_lr(
                        config.lr, config, train_state
                    )  # Use primary LR if step skipped
                processed_metrics["train/lr"] = lr_this_step
                # Add effective batch size (useful for debugging)
                processed_metrics["train/effective_batch_size"] = count * world_size

                reduced_metrics = processed_metrics
        except Exception as e:
            if rank == 0:
                print(f"Error reducing metrics at step {train_state.step}: {e}")

    return reduced_metrics


# --- evaluate (Mostly unchanged, added robustness for None loaders/metadata) ---
def evaluate(
    config: PretrainConfig,
    train_state: TrainState,
    eval_loader: Optional[torch.utils.data.DataLoader],  # Allow None
    eval_metadata: Optional[PuzzleDatasetMetadata],  # Allow None
    evaluators: List[Any],
    rank: int,
    world_size: int,
    cpu_group: Optional[dist.ProcessGroup],
):
    # --- SuRe Change: Handle potential None loader/metadata ---
    if eval_loader is None or eval_metadata is None:
        if rank == 0:
            print("Evaluation loader or metadata not available, skipping evaluation.")
        return None
    # --- End SuRe Change ---

    reduced_metrics = None
    with torch.inference_mode():
        return_keys = set(config.eval_save_outputs)
        for evaluator in evaluators:
            evaluator.begin_eval()
            return_keys.update(evaluator.required_outputs)

        # Run evaluation
        set_ids = {k: idx for idx, k in enumerate(eval_metadata.sets)}
        save_preds = {}
        metric_keys: List[str] = []  # Initialize here
        metric_values = None
        carry = None
        processed_batches = 0
        eval_progress_bar = None  # Init progress bar var

        # Add progress bar similar to training
        if rank == 0:
            try:
                total_eval_batches = sum(
                    1 for _ in eval_loader
                )  # Calculate length if possible
                eval_progress_bar = tqdm.tqdm(
                    total=total_eval_batches, desc="Evaluating", leave=False
                )
            except TypeError:  # If loader has no len
                eval_progress_bar = tqdm.tqdm(
                    desc="Evaluating", leave=False
                )  # Simple progress bar

        for (
            set_name,
            batch,
            current_global_batch_size,
        ) in eval_loader:  # Use current_global_batch_size if needed
            processed_batches += 1
            # Original TRM evaluation progress print removed in favor of tqdm
            # if rank == 0: print(f"Processing batch {processed_batches}: {set_name}")

            # To device
            batch = {k: v.cuda() for k, v in batch.items()}
            # Init carry once per eval run (TRM re-initialized every batch, seems inefficient?)
            if carry is None:
                carry = train_state.model.initial_carry(batch)  # type: ignore

            # Forward loop (identical to original TRM)
            inference_steps = 0
            while True:
                # Need to handle potential errors during eval forward
                try:
                    carry, loss, metrics, preds, all_finish = train_state.model(
                        carry=carry,
                        batch=batch,
                        return_keys=list(return_keys),  # Pass list explicitly
                    )
                except Exception as e:
                    if rank == 0:
                        print(f"Error during eval forward pass: {e}")
                    # Decide how to handle: break? continue? set dummy metrics?
                    loss, metrics, preds, all_finish = (
                        None,
                        None,
                        None,
                        True,
                    )  # Example: break loop
                inference_steps += 1
                if all_finish:  # or inference_steps > some_max_eval_steps?
                    break

            # Original TRM log removed
            # if rank == 0: print(f"  Completed inference in {inference_steps} steps")

            # Collect predictions (same as TRM, ensures preds exists)
            current_batch_preds = {}
            for collection in (batch, preds if preds is not None else {}):
                for k, v in collection.items():
                    if k in return_keys:  # Use updated return_keys set
                        current_batch_preds[k] = v.cpu()  # TRM moved to CPU here

            # Update evaluators (same as TRM)
            for evaluator in evaluators:
                try:  # Add error handling
                    evaluator.update_batch(batch, current_batch_preds)  # Pass CPU preds
                except Exception as e:
                    if rank == 0:
                        print(
                            f"Error updating evaluator {type(evaluator).__name__}: {e}"
                        )

            # Collect preds for saving (use current_batch_preds already on CPU)
            if config.eval_save_outputs:
                for k in config.eval_save_outputs:
                    if k in current_batch_preds:
                        save_preds.setdefault(k, []).append(current_batch_preds[k])

            # Aggregate metrics (robust check for metrics existence)
            if metrics:  # Only process if forward pass succeeded and returned metrics
                set_id = set_ids.get(
                    set_name, 0
                )  # Handle potential new sets gracefully
                if not metric_keys:  # Initialize on first valid metrics dict
                    metric_keys = list(sorted(metrics.keys()))
                    metric_values = torch.zeros(
                        (len(set_ids), len(metric_keys)),
                        dtype=torch.float32,
                        device="cuda",
                    )

                # Check for key consistency before adding
                if (
                    list(sorted(metrics.keys())) == metric_keys
                    and metric_values is not None
                ):
                    try:
                        metric_tensors = []
                        for key in metric_keys:
                            m = metrics[key]
                            if not isinstance(m, torch.Tensor):
                                m = torch.tensor(float(m), device="cuda")
                            elif m.device.type != "cuda":
                                m = m.cuda()
                            metric_tensors.append(m.detach().float())
                        current_metrics_stacked = torch.stack(metric_tensors)
                        metric_values[set_id] += current_metrics_stacked
                    except Exception as e:
                        if rank == 0:
                            print(f"Error stacking/adding eval metrics: {e}")
                elif metric_values is not None:
                    if rank == 0:
                        print(
                            f"Metric key mismatch during eval: Got {list(sorted(metrics.keys()))}, Expected {metric_keys}"
                        )

            # Clean up tensors for the batch
            del (
                carry,
                loss,
                preds,
                batch,
                metrics,
                current_batch_preds,
            )  # TRM didn't delete carry
            carry = None  # Re-init carry for next batch if needed (or keep stateful?) - TRM was stateless per batch.
            if rank == 0 and eval_progress_bar:
                eval_progress_bar.update(1)

        # Close progress bar
        if rank == 0 and eval_progress_bar:
            eval_progress_bar.close()

        # Concatenate saved preds (same as TRM)
        save_preds_cat = {k: torch.cat(v, dim=0) for k, v in save_preds.items()}
        del save_preds

        # Save preds (slightly more robust path handling)
        if config.checkpoint_path is not None and len(save_preds_cat):
            save_dir = os.path.join(
                config.checkpoint_path, "predictions"
            )  # Specific subdir
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(
                save_dir, f"step_{train_state.step}_preds_rank{rank}.pt"
            )
            try:
                torch.save(save_preds_cat, save_path)
            except Exception as e:
                print(f"Rank {rank}: Error saving eval preds to {save_path}: {e}")
        del save_preds_cat

        # Reduce metrics (same logic as TRM)
        if metric_values is not None:
            if world_size > 1:
                dist.reduce(metric_values, dst=0)

            if rank == 0:
                reduced_metrics_numpy = metric_values.cpu().numpy()
                reduced_metrics = {}
                for set_id, set_name in enumerate(set_ids):  # Use set_ids keys directly
                    set_metrics = {
                        k: reduced_metrics_numpy[set_id, mid]
                        for mid, k in enumerate(metric_keys)
                    }
                    count = set_metrics.pop("count", 0.0)  # Pop count, default to 0.0
                    if count > 0:
                        reduced_metrics[f"eval/{set_name}"] = {
                            k: v / count for k, v in set_metrics.items()
                        }
                    else:
                        print(
                            f"Warning: Eval count for set '{set_name}' was zero. Metrics for this set might be invalid."
                        )
                        reduced_metrics[f"eval/{set_name}"] = {
                            k: 0.0 for k in set_metrics.keys()
                        }  # Report zeros

        # Run evaluators (same logic as TRM, added print statements)
        evaluator_metrics = {}
        if rank == 0 and evaluators:
            print(f"\nRunning {len(evaluators)} evaluator(s)...")
        for i, evaluator in enumerate(evaluators):
            if rank == 0:
                print(
                    f"Running evaluator {i + 1}/{len(evaluators)}: {type(evaluator).__name__}"
                )
            evaluator_save_path = None
            if config.checkpoint_path is not None:
                save_dir = os.path.join(
                    config.checkpoint_path, "evaluators"
                )  # Specific subdir
                evaluator_save_path = os.path.join(
                    save_dir, f"{type(evaluator).__name__}_step_{train_state.step}"
                )
                if rank == 0:
                    os.makedirs(evaluator_save_path, exist_ok=True)
                if world_size > 1:
                    dist.barrier()  # Ensure directory exists before workers proceed

            try:  # Add error handling for evaluator result
                metrics = evaluator.result(
                    evaluator_save_path,
                    rank=rank,
                    world_size=world_size,
                    group=cpu_group,
                )
                if rank == 0 and metrics is not None:
                    evaluator_metrics.update(metrics)
                    print(f"  Completed {type(evaluator).__name__}")
            except Exception as e:
                if rank == 0:
                    print(f"Error running evaluator {type(evaluator).__name__}: {e}")

        if rank == 0:
            if evaluators:
                print("All evaluators completed!")
            # Combine metrics
            if reduced_metrics is None:
                reduced_metrics = {}
            reduced_metrics.update(evaluator_metrics)

    # Barrier before returning (ensure all ranks finish eval before next train step)
    if world_size > 1:
        dist.barrier()
    return reduced_metrics


# --- save_code_and_config (Adapt for SuRe file, robustness) ---
def save_code_and_config(config: PretrainConfig):
    if config.checkpoint_path is None or (
        dist.is_initialized() and dist.get_rank() != 0
    ):
        return  # Only rank 0 if distributed

    code_save_path = os.path.join(config.checkpoint_path, "code")  # Specific subdir
    os.makedirs(code_save_path, exist_ok=True)

    # List of relevant files to copy
    code_list = [
        __file__,  # The pretrain script itself
        get_model_source_path(config.arch.name) if config.arch.name else None,
        get_model_source_path(config.arch.loss.name) if config.arch.loss.name else None,
        "puzzle_dataset.py",
        "utils/functions.py",
        "models/common.py",
        "models/layers.py",
        "models/losses.py",
        "models/sparse_embedding.py",
        "models/ema.py",
        # Add any other core model files or utils used
    ]
    # Dynamically add the specific model file (trm.py or sure.py etc.) based on config
    model_file_path = get_model_source_path(config.arch.name)
    if model_file_path and model_file_path not in code_list:
        code_list.append(model_file_path)

    for code_file in filter(None, code_list):  # Filter out None entries
        if os.path.exists(code_file):
            try:
                shutil.copy(
                    code_file, os.path.join(code_save_path, os.path.basename(code_file))
                )
            except Exception as e:
                print(f"Warning: Could not copy code file {code_file}: {e}")
        else:
            print(f"Warning: Code file not found for saving: {code_file}")

    # Dump the effective config (potentially modified) as yaml
    config_file = os.path.join(
        config.checkpoint_path, "run_config.yaml"
    )  # Use a more descriptive name
    try:
        # Use Pydantic's dump method for clean output
        with open(config_file, "wt") as f:
            yaml.dump(config.model_dump(), f)
    except Exception as e:
        print(f"Warning: Could not save config: {e}")

    # Log code to wandb if available
    if wandb.run is not None:
        try:
            # Log the entire code directory
            wandb.log_code(root=code_save_path)
            # Log the config file separately
            wandb.save(config_file, base_path=config.checkpoint_path)
        except Exception as e:
            print(f"Warning: Could not log code/config to wandb: {e}")


# --- End SuRe Change ---


# --- load_synced_config (Unchanged from original TRM, using OmegaConf now) ---
def load_synced_config(
    hydra_config: DictConfig, rank: int, world_size: int
) -> PretrainConfig:
    objects = [None]
    if rank == 0:
        try:
            # Use OmegaConf to resolve interpolations before Pydantic validation
            config_dict = OmegaConf.to_container(
                hydra_config, resolve=True, throw_on_missing=True
            )
            config = PretrainConfig(**config_dict)  # type: ignore

            # Naming logic (same as TRM)
            if config.project_name is None:
                data_dir = (
                    os.path.basename(config.data_paths[0])
                    if config.data_paths
                    else "project"
                )
                config.project_name = f"{data_dir.capitalize()}-ACT-torch"
            if config.run_name is None:
                model_short = config.arch.name.split("@")[-1]
                # Use underscore instead of space for compatibility
                config.run_name = f"{model_short}_{coolname.generate_slug(2)}"
            if config.checkpoint_path is None:
                config.checkpoint_path = os.path.join(
                    "checkpoints", config.project_name, config.run_name
                )

            objects = [config]
        except pydantic.ValidationError as e:
            print(f"Rank 0 Config Validation Error:\n{e}")
            objects = [None]  # Ensure None is broadcast on error
        except Exception as e:
            print(f"Rank 0 Config Processing Error: {e}")
            objects = [None]  # Ensure None is broadcast on error

    if world_size > 1:
        dist.broadcast_object_list(objects, src=0)

    final_config = objects[0]
    if final_config is None:
        # All ranks should raise error if rank 0 failed
        raise ValueError("Configuration loading/validation failed on Rank 0.")

    return final_config


# --- launch function (Adapted for SuRe, robustness, EMA timing) ---
@hydra.main(config_path="../config", config_name="cfg_pretrain", version_base=None)
def launch(hydra_config: DictConfig):
    RANK = 0
    WORLD_SIZE = 1
    CPU_PROCESS_GROUP = None

    # Distributed setup (same as TRM)
    if "LOCAL_RANK" in os.environ:
        try:
            dist.init_process_group(backend="nccl")
            RANK = dist.get_rank()
            WORLD_SIZE = dist.get_world_size()
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            print(f"Rank {RANK}/{WORLD_SIZE} initialized on GPU {local_rank}.")
            CPU_PROCESS_GROUP = dist.new_group(
                backend="gloo"
            )  # For CPU-based reductions if needed
        except Exception as e:
            print(f"Distributed setup failed: {e}. Running in single-process mode.")
            # Fallback to single process if init fails? Or just exit? Let's exit.
            return  # Exit if distributed setup fails

    try:
        # Load sync'ed config (potentially updated naming)
        config = load_synced_config(hydra_config, rank=RANK, world_size=WORLD_SIZE)
    except ValueError as e:
        print(f"Rank {RANK}: Exiting due to config error: {e}")
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    # Seed RNGs (same as TRM)
    torch.manual_seed(config.seed + RANK)
    # Consider adding numpy/random seeding if used elsewhere
    # import numpy as np; np.random.seed(config.seed + RANK)
    # import random; random.seed(config.seed + RANK)

    # Dataset setup (handle potential errors)
    train_loader = train_metadata = eval_loader = eval_metadata = None
    try:
        train_epochs_per_iter = (
            config.eval_interval if config.eval_interval else config.epochs
        )
        if train_epochs_per_iter <= 0:
            train_epochs_per_iter = config.epochs  # Handle non-positive interval

        # Ensure total_iters calculation is safe
        total_iters = (
            math.ceil(config.epochs / train_epochs_per_iter)
            if train_epochs_per_iter > 0
            else 1
        )
        if RANK == 0 and config.epochs % train_epochs_per_iter != 0:
            print(
                f"Warning: Eval interval {train_epochs_per_iter} is not a divisor of total epochs {config.epochs}. Last interval might be shorter."
            )

        train_loader, train_metadata = create_dataloader(
            config,
            "train",
            test_set_mode=False,
            epochs_per_iter=train_epochs_per_iter,
            global_batch_size=config.global_batch_size,
            rank=RANK,
            world_size=WORLD_SIZE,
            train_data_fraction=config.train_data_fraction,  # Pass fraction here
        )

        # Check for eval paths before creating loader
        eval_data_paths = (
            config.data_paths_test if config.data_paths_test else config.data_paths
        )
        if eval_data_paths:  # Only create if paths exist
            # Use a temporary config to avoid modifying original data_paths for eval loader creation
            temp_eval_config = copy.deepcopy(config)
            temp_eval_config.data_paths = eval_data_paths
            eval_loader, eval_metadata = create_dataloader(
                temp_eval_config,
                "test",
                test_set_mode=True,
                epochs_per_iter=1,
                global_batch_size=config.global_batch_size,
                rank=RANK,
                world_size=WORLD_SIZE,
            )
        else:
            if RANK == 0:
                print(
                    "No evaluation data paths specified (data_paths_test is empty and data_paths used for train). Skipping eval loader creation."
                )

    except FileNotFoundError as e:
        print(f"Rank {RANK}: Dataset file not found error: {e}")
        if dist.is_initialized():
            dist.destroy_process_group()
        return
    except Exception as e:
        print(f"Rank {RANK}: Error creating dataloaders: {e}")
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    # Evaluators (handle None metadata)
    evaluators = create_evaluators(config, eval_metadata)

    # Train state initialization (handle potential errors)
    train_state = None
    try:
        if train_metadata:  # Ensure metadata loaded correctly
            train_state = init_train_state(
                config, train_metadata, rank=RANK, world_size=WORLD_SIZE
            )
        else:
            raise ValueError(
                "Training metadata failed to load. Cannot initialize training state."
            )
    except Exception as e:
        print(f"Rank {RANK}: Error initializing training state: {e}")
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    # Progress bar and logger setup (Rank 0 only)
    progress_bar = None
    if RANK == 0:
        progress_bar = tqdm.tqdm(total=train_state.total_steps, desc="Training")
        try:
            wandb.init(
                project=config.project_name,
                name=config.run_name,
                config=config.model_dump(),  # Log pydantic model dump
                settings=wandb.Settings(
                    _disable_stats=True, start_method="fork"
                ),  # Use fork if possible
            )
            # Log num params after potential compile/load
            num_params = sum(
                p.numel() for p in train_state.model.parameters() if p.requires_grad
            )
            wandb.log({"num_params": num_params}, step=0)
            print(f"Model Trainable Parameters: {num_params}")
            save_code_and_config(config)  # Save code/config after successful init
        except Exception as e:
            print(f"WandB initialization/logging failed: {e}")
            # Decide whether to continue without wandb or exit
            # wandb.run = None # Disable wandb if init fails? Or maybe just print warning.

    # EMA Setup (after model is on CUDA)
    ema_helper = None
    if config.ema:
        ema_helper = EMAHelper(mu=config.ema_rate)
        # Register AFTER the model is fully initialized and on CUDA
        ema_helper.register(train_state.model)
        if RANK == 0:
            print("EMA Setup Complete")

    # --- Training Loop (Adapted from TRM, added error tolerance) ---
    try:  # Wrap main loop in try-except for cleanup
        for _iter_id in range(total_iters):
            if RANK == 0:
                print(f"\n--- Iteration {_iter_id + 1}/{total_iters} ---")

            ############ Train Iter
            if RANK == 0:
                print("TRAIN")
            train_state.model.train()  # Set to train mode
            # Use train_loader directly, progress updated inside loop
            for set_name, batch, current_global_batch_size in train_loader:
                if train_state.step >= train_state.total_steps:
                    if RANK == 0:
                        print("Reached total steps limit. Finishing training.")
                    break  # Exit inner loop

                metrics = train_batch(
                    config,
                    train_state,
                    batch,
                    current_global_batch_size,
                    rank=RANK,
                    world_size=WORLD_SIZE,
                )

                # Log metrics and update progress bar on Rank 0
                if RANK == 0 and metrics is not None and wandb.run:
                    try:
                        wandb.log(metrics, step=train_state.step)
                    except Exception as e:
                        print(f"WandB logging error: {e}")
                if RANK == 0 and progress_bar:
                    progress_bar.update(1)  # Increment progress bar by 1 step
                    if metrics:  # Add metrics display if available
                        postfix_metrics = {
                            k.split("/")[-1]: f"{v:.4f}"
                            for k, v in metrics.items()
                            if "/" in k
                            and ("loss" in k or "acc" in k or "lr" in k or "error" in k)
                        }
                        progress_bar.set_postfix(postfix_metrics)

                # Update EMA weights if enabled
                if config.ema and ema_helper:
                    try:
                        ema_helper.update(train_state.model)
                    except Exception as e:
                        print(
                            f"Rank {RANK}: EMA update error at step {train_state.step}: {e}"
                        )
                        # Continue training even if EMA fails? Or break?

            # Break outer loop if total steps reached
            if train_state.step >= train_state.total_steps:
                break

            # --- Evaluation Section (Adapted from TRM, check min_eval_interval) ---
            # Check if evaluation should be performed
            perform_eval = (
                eval_loader is not None  # Check if eval loader exists
                and config.eval_interval is not None  # Check if interval is set
                and config.eval_interval > 0  # Check if interval is positive
                and train_state.step
                >= config.min_eval_interval  # Check if min interval reached
                # Check if current step is a multiple of interval OR it's the last iteration
                and (
                    train_state.step % config.eval_interval == 0
                    or (_iter_id == total_iters - 1)
                )
            )

            if perform_eval:
                if RANK == 0:
                    print("\nEVALUATE")
                eval_state = train_state  # Use current state by default
                model_for_eval = train_state.model  # Use current model by default

                # Prepare EMA model if enabled
                eval_model_ema = None  # Initialize
                if config.ema and ema_helper:
                    if RANK == 0:
                        print("Switching to EMA weights for evaluation.")
                    try:
                        # Create a copy and apply EMA weights to the copy
                        eval_model_ema = ema_helper.ema_copy(train_state.model)
                        eval_model_ema.eval()  # Set EMA copy to eval mode
                        model_for_eval = eval_model_ema  # Use EMA model for eval
                        # Create a temporary eval_state pointing to the EMA model
                        eval_state = TrainState(
                            model=model_for_eval,
                            optimizers=[],
                            optimizer_lrs=[],
                            carry=None,
                            step=train_state.step,
                            total_steps=train_state.total_steps,
                        )
                    except Exception as e:
                        print(
                            f"Rank {RANK}: Error creating/preparing EMA model for eval: {e}"
                        )
                        # Fallback to using the original model if EMA copy fails?
                        model_for_eval = train_state.model
                        eval_state = train_state
                        if RANK == 0:
                            print("Falling back to non-EMA weights for evaluation.")
                else:
                    # If not using EMA, just set the main model to eval mode
                    model_for_eval.eval()

                # Run evaluation
                metrics = evaluate(
                    config,
                    eval_state,
                    eval_loader,
                    eval_metadata,
                    evaluators,
                    rank=RANK,
                    world_size=WORLD_SIZE,
                    cpu_group=CPU_PROCESS_GROUP,
                )

                # Log evaluation metrics on Rank 0
                if RANK == 0 and metrics is not None and wandb.run:
                    # Flatten metrics dict if nested (eval adds eval/{set_name}/metric)
                    flat_metrics = {}
                    for set_key, met_dict in metrics.items():
                        if isinstance(met_dict, dict):
                            for met_key, val in met_dict.items():
                                flat_metrics[f"{set_key}/{met_key}"] = val
                        else:  # Handle top-level eval metrics (e.g., from evaluators)
                            flat_metrics[set_key] = met_dict
                    try:
                        wandb.log(flat_metrics, step=train_state.step)
                        print(f"Eval metrics @ step {train_state.step}: {flat_metrics}")
                    except Exception as e:
                        print(f"WandB eval logging error: {e}")

                # Save checkpoint after evaluation on Rank 0
                if (
                    RANK == 0
                    and config.checkpoint_path
                    and (config.checkpoint_every_eval or (_iter_id == total_iters - 1))
                ):
                    print("Saving checkpoint...")
                    # Pass the state used for evaluation (might be EMA state)
                    save_train_state(config, eval_state)

                # Clean up EMA copy if it was created
                if eval_model_ema is not None:
                    del (
                        eval_model_ema,
                        eval_state,
                    )  # Delete the temporary EMA state and model
                    if RANK == 0:
                        print("Restored training model state.")
            # --- End Evaluation Section ---

    except KeyboardInterrupt:
        print(f"Rank {RANK}: Training interrupted by user.")
    except Exception as e:
        print(f"Rank {RANK}: Unexpected error during training loop: {e}")
        # Optionally re-raise or log traceback
        # import traceback; traceback.print_exc()
    finally:
        # --- Finalize ---
        if RANK == 0 and progress_bar:
            progress_bar.close()
        if dist.is_initialized():
            dist.destroy_process_group()
            print(f"Rank {RANK} destroyed process group.")
        if RANK == 0 and wandb.run:
            try:
                wandb.finish()
            except Exception as e:
                print(f"WandB finish error: {e}")


if __name__ == "__main__":
    launch()
