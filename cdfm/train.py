"""
CDFM Training Loop
==================
Trains the CDFM denoiser model with:
  - AdamW + cosine LR schedule with linear warmup
  - Gradient accumulation for large effective batch sizes
  - bfloat16 autocast
  - Per-checkpoint evaluation: pass@1 and per-cell accuracy via iterative inference
  - Per-t loss diagnostics (§6.6)
  - Structured JSON logging

Usage:
    python -m cdfm.train                          # defaults
    python -m cdfm.train --source rearc --n_demos 1 --total_steps 100000
    python -m cdfm.train --debug                  # tiny run for sanity check
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from cdfm.data import (
    CDFMBatch, build_dataloader, embed_into_output_shape, sample_bridge,
    make_inference_batch, decode_predictions_to_grid, grid_to_numpy,
    Vocab, ARCKaggleDataset, CDFMCollator,
)
from cdfm.model import CDFMConfig, CDFMModel


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    # Data
    source: str      = 'rearc'       # 'rearc' | 'arc1_train' | 'arc2_train'
    n_demos: int     = 1             # start with 1 demo (spec §6.0)
    batch_size: int  = 16
    grad_accum: int  = 2             # effective batch = batch_size × grad_accum
    num_workers: int = 4
    n_rearc_samples: int = 500_000

    # Optimizer
    lr: float          = 3e-4
    lr_min_frac: float = 0.1         # cosine decays to lr × lr_min_frac
    warmup_steps: int  = 1_000
    total_steps: int   = 100_000
    weight_decay: float = 0.1
    grad_clip: float   = 1.0

    # Logging / checkpointing
    log_every:  int = 50
    eval_every: int = 5_000
    save_every: int = 5_000

    # Output
    out_dir:  str = 'checkpoints/cdfm_v0'
    run_name: str = 'run'

    # Eval (iterative inference)
    eval_source:    str = 'arc1_train'  # which split to eval on
    n_eval_puzzles: int = 40            # how many puzzles (0 = skip inference eval)
    k_max_eval:     int = 25            # inference iterations during eval
    tau:           float = 0.05         # acceleration halting threshold

    # Model
    d_model:  int   = 512
    n_heads:  int   = 8
    n_layers: int   = 12
    dropout:  float = 0.0

    def model_config(self) -> CDFMConfig:
        return CDFMConfig(
            d_model=self.d_model, n_heads=self.n_heads,
            n_layers=self.n_layers, dropout=self.dropout,
        )


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def get_lr(step: int, cfg: TrainConfig) -> float:
    lr_max = cfg.lr
    lr_min = cfg.lr * cfg.lr_min_frac
    if step < cfg.warmup_steps:
        return lr_max * step / max(cfg.warmup_steps, 1)
    progress = (step - cfg.warmup_steps) / max(cfg.total_steps - cfg.warmup_steps, 1)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * min(progress, 1.0)))


# ---------------------------------------------------------------------------
# Iterative inference (§7.1)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve(
    model: CDFMModel,
    demos: list,
    test_input: np.ndarray,
    device: torch.device,
    k_max: int = 25,
    tau: float = 0.05,
    out_shape: Optional[tuple] = None,   # (h, w); None = assume same as input
) -> np.ndarray:
    """
    Run iterative denoising inference for one puzzle.
    Returns predicted output grid as numpy uint8 array.
    """
    model.eval()
    h_out, w_out = out_shape if out_shape is not None else test_input.shape
    x_hat_0 = embed_into_output_shape(test_input, h_out, w_out)
    x = x_hat_0.copy()

    prev_delta = None
    halt_count = 0
    MASK_VAL = 255

    for k in range(k_max):
        t      = k / k_max
        t_next = (k + 1) / k_max

        batch = make_inference_batch(demos, test_input, x_hat_0, x, t, device)
        # bfloat16 forward
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            preds = model.predict_clean(batch)   # (1, L), -1 at non-bridge

        x1_pred = decode_predictions_to_grid(
            preds[0], batch.bridge_mask[0],
            batch.pos_row[0], batch.pos_col[0],
            h_out, w_out,
        )

        # advance bridge: flip cells still at source (including MASK_VAL extension cells)
        flip_prob = (t_next - t) / max(1.0 - t, 1e-8)
        still_src = (x == x_hat_0)   # MASK_VAL cells are included — they must flip too
        flip      = still_src & (np.random.random(x.shape) < flip_prob)
        x_new      = np.where(flip, x1_pred, x)

        # halting criterion: acceleration
        delta_curr = (x_new != x).astype(np.int32)
        if prev_delta is not None:
            num   = np.abs(delta_curr - prev_delta).sum()
            denom = np.abs(delta_curr).sum() + np.abs(prev_delta).sum() + 1e-8
            accel = float(num / denom)
            if accel < tau:
                halt_count += 1
                if halt_count >= 2:
                    x = x_new; break
            else:
                halt_count = 0

        prev_delta = delta_curr
        x = x_new

    return x


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model: CDFMModel,
    eval_puzzles: list,   # list of dicts: {task_id, demos, test_input, test_output}
    device: torch.device,
    cfg: TrainConfig,
    cheat_with_gt_shape: bool = True,  # pass ground-truth output shape to solve()
) -> dict:
    """
    Run iterative inference on eval_puzzles.
    Returns dict with pass@1, cell_acc, and per-puzzle results.

    cheat_with_gt_shape=True: passes (h, w) from ground truth to solve(), so the
    model never has to predict output shape. Makes V0 numbers look better than they
    really are — always logged explicitly so results are not misread as honest pass@1.
    Set to False to use input shape as the output shape guess (honest but harder).
    """
    n_exact  = 0
    n_cells_correct = 0
    n_cells_total   = 0
    per_puzzle = []

    for p in eval_puzzles:
        gt   = p['test_output']
        h, w = gt.shape
        out_shape = (h, w) if cheat_with_gt_shape else p['test_input'].shape
        pred = solve(
            model, p['demos'], p['test_input'], device,
            k_max=cfg.k_max_eval, tau=cfg.tau,
            out_shape=out_shape,
        )
        pred_clipped = pred[:h, :w]

        exact  = int(np.array_equal(pred_clipped, gt))
        n_right = int((pred_clipped == gt).sum())
        n_tot   = h * w

        n_exact += exact
        n_cells_correct += n_right
        n_cells_total   += n_tot
        per_puzzle.append({
            'task_id': p['task_id'], 'exact': exact,
            'cell_acc': n_right / n_tot,
        })

    return {
        'pass1':     n_exact / len(eval_puzzles),
        'cell_acc':  n_cells_correct / max(n_cells_total, 1),
        'n_solved':  n_exact,
        'n_puzzles': len(eval_puzzles),
        'per_puzzle': per_puzzle,
    }


def eval_per_t_loss(
    model: CDFMModel,
    loader: DataLoader,
    device: torch.device,
    n_batches: int = 20,
    n_bins: int = 10,
) -> dict:
    """
    Bucket training loss by t-value into n_bins bins.
    Loss should be highest near t=0.5, lowest near t=1.
    """
    model.eval()
    bin_loss  = [0.0] * n_bins
    bin_count = [0]   * n_bins
    it = iter(loader)

    with torch.no_grad():
        for _ in range(n_batches):
            try:
                batch = next(it)
            except StopIteration:
                break
            batch = _to_device(batch, device, torch.bfloat16)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits = model(batch)
            B, L, V = logits.shape
            loss_per = F.cross_entropy(
                logits.view(B*L, V).float(),
                batch.target_ids.view(B*L),
                ignore_index=-100, reduction='none',
            ).view(B, L)
            # average per sample (bridge cells only)
            mask   = batch.bridge_mask  # (B, L) bool
            t_vals = batch.t.float().cpu().numpy()
            for b in range(B):
                m = mask[b]
                if m.sum() == 0: continue
                sample_loss = loss_per[b][m].mean().item()
                bin_idx     = min(int(t_vals[b] * n_bins), n_bins - 1)
                bin_loss[bin_idx]  += sample_loss
                bin_count[bin_idx] += 1

    model.train()
    result = {}
    for i in range(n_bins):
        t_lo = i / n_bins; t_hi = (i+1) / n_bins
        key  = f't_{t_lo:.1f}_{t_hi:.1f}'
        result[key] = bin_loss[i] / max(bin_count[i], 1)
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_device(batch: CDFMBatch, device: torch.device, dtype: torch.dtype) -> CDFMBatch:
    """Move batch to device; cast t to dtype for autocast compatibility."""
    return CDFMBatch(
        token_ids   = batch.token_ids.to(device),
        region_ids  = batch.region_ids.to(device),
        pos_row     = batch.pos_row.to(device),
        pos_col     = batch.pos_col.to(device),
        bridge_mask = batch.bridge_mask.to(device),
        target_ids  = batch.target_ids.to(device),
        attn_mask   = batch.attn_mask.to(device),
        t           = batch.t.to(device).to(dtype),
    )


def load_eval_puzzles(cfg: TrainConfig, project_root: str) -> list:
    """Load a fixed set of eval puzzles from the kaggle dataset."""
    import json as _json
    kaggle = os.path.join(project_root, 'kaggle', 'combined')
    if cfg.eval_source == 'arc1_train':
        chall_file = 'arc-agi_training_challenges.json'
        sol_file   = 'arc-agi_training_solutions.json'
    elif cfg.eval_source == 'arc1_eval':
        chall_file = 'arc-agi_evaluation_challenges.json'
        sol_file   = 'arc-agi_evaluation_solutions.json'
    elif cfg.eval_source == 'arc2_train':
        chall_file = 'arc-agi_training2_challenges.json'
        sol_file   = 'arc-agi_training2_solutions.json'
    else:
        raise ValueError(f"Unknown eval_source: {cfg.eval_source}")

    with open(os.path.join(kaggle, chall_file)) as f: challenges = _json.load(f)
    with open(os.path.join(kaggle, sol_file))   as f: solutions  = _json.load(f)

    puzzles = []
    for tid, task in challenges.items():
        train_pairs = task.get('train', [])
        test_pairs  = task.get('test', [])
        if not test_pairs or tid not in solutions: continue
        demo_pool = train_pairs
        if len(demo_pool) < cfg.n_demos: continue
        demos   = [(grid_to_numpy(p['input']), grid_to_numpy(p['output']))
                   for p in demo_pool[:cfg.n_demos]]
        test_in  = grid_to_numpy(test_pairs[0]['input'])
        test_out = grid_to_numpy(solutions[tid][0])
        puzzles.append({'task_id': tid, 'demos': demos,
                        'test_input': test_in, 'test_output': test_out})
        if len(puzzles) >= cfg.n_eval_puzzles:
            break
    return puzzles


# ---------------------------------------------------------------------------
# Main trainer
# ---------------------------------------------------------------------------

def train(cfg: TrainConfig, project_root: str = '.'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- output dir ---
    run_dir = os.path.join(project_root, cfg.out_dir, cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)

    # save config
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(asdict(cfg), f, indent=2)

    log_path = os.path.join(run_dir, 'log.jsonl')
    log_f    = open(log_path, 'a')

    def log(d: dict, also_print: bool = False):
        """Write structured JSON to log file. Use also_print=True for human-readable events."""
        log_f.write(json.dumps(d) + '\n')
        log_f.flush()
        if also_print:
            print(json.dumps(d))

    def print_header(title: str):
        tqdm.write(f"\n{'='*60}\n  {title}\n{'='*60}")

    # --- model ---
    model_cfg = cfg.model_config()
    model     = CDFMModel(model_cfg).to(device)
    n_params  = model.n_params()
    log({'event': 'init', 'n_params': n_params, 'config': asdict(cfg)}, also_print=True)

    # --- optimizer ---
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr,
        betas=(0.9, 0.95), weight_decay=cfg.weight_decay,
    )

    # --- data ---
    train_loader = build_dataloader(
        cfg.source, project_root,
        n_demos=cfg.n_demos,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        augment=True,
        n_rearc_samples=cfg.n_rearc_samples,
    )
    # separate loader for per-t diagnostics (no shuffle needed)
    diag_loader = build_dataloader(
        cfg.source, project_root,
        n_demos=cfg.n_demos,
        batch_size=cfg.batch_size,
        num_workers=0,
        augment=False,
        n_rearc_samples=10_000,
    )

    eval_puzzles = []
    if cfg.n_eval_puzzles > 0:
        tqdm.write(f"Loading {cfg.n_eval_puzzles} eval puzzles from {cfg.eval_source}...")
        eval_puzzles = load_eval_puzzles(cfg, project_root)
        tqdm.write(f"Loaded {len(eval_puzzles)} eval puzzles.")
        log({'event': 'eval_puzzles_loaded', 'n': len(eval_puzzles)})

    train_iter = iter(train_loader)

    # --- training ---
    model.train()
    optimizer.zero_grad()

    step       = 0
    accum_loss = 0.0
    loss_window = []    # rolling window for tqdm display
    t0          = time.time()

    eff_batch = cfg.batch_size * cfg.grad_accum
    log({'event': 'training_start', 'total_steps': cfg.total_steps, 'effective_batch': eff_batch})
    tqdm.write(f"\nStarting training: {cfg.total_steps:,} steps  |  "
               f"eff. batch={eff_batch}  |  source={cfg.source}  |  k={cfg.n_demos} demo(s)")
    tqdm.write(f"Checkpoints → {run_dir}\n")

    pbar = tqdm(total=cfg.total_steps, unit='step', dynamic_ncols=True,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}')

    while step < cfg.total_steps:
        # --- gradient accumulation ---
        for micro in range(cfg.grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            batch = _to_device(batch, device, torch.bfloat16)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss = model.loss(batch) / cfg.grad_accum

            loss.backward()
            accum_loss += loss.item()   # already divided by grad_accum → mean loss per step

        # --- optimizer step ---
        lr_now = get_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg['lr'] = lr_now

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad()

        step += 1
        loss_window.append(accum_loss)
        if len(loss_window) > 50:
            loss_window.pop(0)

        # update tqdm postfix every step
        pbar.set_postfix(
            loss=f'{accum_loss:.3f}',
            avg=f'{sum(loss_window)/len(loss_window):.3f}',
            lr=f'{lr_now:.2e}',
            gnorm=f'{float(grad_norm):.2f}',
            refresh=False,
        )
        pbar.update(1)

        # --- logging ---
        if step % cfg.log_every == 0:
            log({
                'event': 'train', 'step': step,
                'loss': round(accum_loss, 4),
                'loss_avg50': round(sum(loss_window)/len(loss_window), 4),
                'lr': round(lr_now, 6),
                'grad_norm': round(float(grad_norm), 4),
                'elapsed_s': round(time.time() - t0, 1),
            })
            accum_loss = 0.0

        # --- eval ---
        if step % cfg.eval_every == 0:
            pbar.write(f"\n{'─'*60}")
            pbar.write(f"  EVAL @ step {step:,}")
            pbar.write(f"{'─'*60}")

            # per-t diagnostic
            per_t = eval_per_t_loss(model, diag_loader, device)
            log({'event': 'per_t_loss', 'step': step, **per_t})
            t_vals = [f"{v:.3f}" for v in per_t.values()]
            pbar.write(f"  per-t loss (t=0→1):  {' | '.join(t_vals)}")

            # inference eval
            if eval_puzzles:
                pbar.write(f"  Running inference on {len(eval_puzzles)} puzzles (K={cfg.k_max_eval})...")
                t_eval  = time.time()
                results = evaluate(model, eval_puzzles, device, cfg, cheat_with_gt_shape=True)
                eval_s  = round(time.time() - t_eval, 1)

                log({
                    'event': 'eval', 'step': step,
                    'pass1': results['pass1'],
                    'pass1_note': 'gt_shape_given',
                    'cell_acc': round(results['cell_acc'], 4),
                    'n_solved': results['n_solved'],
                    'n_puzzles': results['n_puzzles'],
                    'eval_time_s': eval_s,
                })

                pbar.write(f"  pass@1 (gt_shape):   {results['pass1']:.1%}  "
                           f"({results['n_solved']}/{results['n_puzzles']} solved)")
                pbar.write(f"  cell accuracy:       {results['cell_acc']:.1%}")
                pbar.write(f"  eval time:           {eval_s}s")

                solved_ids = [pp['task_id'] for pp in results['per_puzzle'] if pp['exact']]
                if solved_ids:
                    pbar.write(f"  ✓ solved: {', '.join(solved_ids)}")
                    for pp in results['per_puzzle']:
                        if pp['exact']:
                            log({'event': 'solved', 'step': step, **pp})

                # per-puzzle cell acc sorted worst→best for diagnosis
                worst = sorted(results['per_puzzle'], key=lambda x: x['cell_acc'])[:5]
                worst_str = ', '.join(f"{p['task_id']}={p['cell_acc']:.2f}" for p in worst)
                pbar.write(f"  worst 5 cell acc:    {worst_str}")

            pbar.write(f"{'─'*60}\n")
            model.train()

        # --- checkpoint ---
        if step % cfg.save_every == 0:
            ckpt_path = os.path.join(run_dir, f'step_{step:07d}.pt')
            torch.save({
                'step':       step,
                'model':      model.state_dict(),
                'optimizer':  optimizer.state_dict(),
                'train_cfg':  asdict(cfg),
                'model_cfg':  asdict(model_cfg),
            }, ckpt_path)
            log({'event': 'checkpoint_saved', 'step': step, 'path': ckpt_path})
            pbar.write(f"  checkpoint saved → {os.path.basename(ckpt_path)}")

    pbar.close()
    log({'event': 'training_done', 'step': step})
    tqdm.write(f"\nTraining done. {step:,} steps completed.")
    log_f.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--source',       default='rearc')
    p.add_argument('--n_demos',      type=int,   default=1)
    p.add_argument('--batch_size',   type=int,   default=16)
    p.add_argument('--grad_accum',   type=int,   default=2)
    p.add_argument('--total_steps',  type=int,   default=100_000)
    p.add_argument('--warmup_steps', type=int,   default=1_000)
    p.add_argument('--lr',           type=float, default=3e-4)
    p.add_argument('--n_layers',     type=int,   default=12)
    p.add_argument('--d_model',      type=int,   default=512)
    p.add_argument('--out_dir',      default='checkpoints/cdfm_v0')
    p.add_argument('--run_name',     default='run')
    p.add_argument('--eval_source',  default='arc1_train')
    p.add_argument('--n_eval_puzzles', type=int, default=40)
    p.add_argument('--k_max_eval',   type=int,   default=25)
    p.add_argument('--num_workers',  type=int,   default=4)
    p.add_argument('--n_demos_eval', type=int,   default=None,
                   help='n_demos for eval puzzles (default: same as training)')
    p.add_argument('--debug', action='store_true',
                   help='Tiny run: 200 steps, bs=2, eval every 50 steps')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    cfg = TrainConfig(
        source       = args.source,
        n_demos      = args.n_demos,
        batch_size   = args.batch_size,
        grad_accum   = args.grad_accum,
        total_steps  = args.total_steps,
        warmup_steps = args.warmup_steps,
        lr           = args.lr,
        n_layers     = args.n_layers,
        d_model      = args.d_model,
        out_dir      = args.out_dir,
        run_name     = args.run_name,
        eval_source  = args.eval_source,
        n_eval_puzzles = args.n_eval_puzzles,
        k_max_eval   = args.k_max_eval,
        num_workers  = args.num_workers,
    )

    if args.debug:
        cfg.total_steps  = 200
        cfg.batch_size   = 2
        cfg.grad_accum   = 1
        cfg.log_every    = 10
        cfg.eval_every   = 50
        cfg.save_every   = 100
        cfg.warmup_steps = 10
        cfg.num_workers  = 0
        cfg.n_eval_puzzles = 5
        cfg.k_max_eval   = 5
        cfg.run_name     = 'debug'
        print("DEBUG MODE: 200 steps, bs=2, eval every 50 steps")

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train(cfg, project_root)
