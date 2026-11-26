# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Single-GPU (A40 48 GB) and DDP trainer for RNADynNet on the 5-frame RNA task.

Features:
- Initializes diffusion backbone from `protenix_base_default_v1.0.0.pt` (or `v0.5.0.pt`)
  with exact weight verification.
- Uses precomputed frozen static trunk cache (`static_trunk/<rna_id>.pt`), keeping the
  48-layer Pairformer completely off GPU during training.
- BF16 mixed precision (FP16/FP32 supported), gradient checkpointing (`blocks_per_ckpt=1`),
  gradient accumulation (`iters_to_accumulate=4`), fused AdamW, warmup + cosine LR decay,
  gradient clipping (`1.0`), and EMA (`ema_decay=0.999`).
- Periodic fixed-window validation (tracking EMA validation loss -> saves `best_ema.pt`),
  resumable checkpoints, JSONL metric curves, optional W&B logging, and `--smoke` mode.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rnadynnet.config import RNADynNetConfig
from rnadynnet.data.dataset import RNADynNetDataset, collate_single_rna
from rnadynnet.model.rnadynnet import RNADynNet
from rnadynnet.utils.checkpoint import ModelEMA, atomic_torch_save

logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: move_batch_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_batch_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_batch_to_device(v, device) for v in obj)
    return obj


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(0, int(warmup_steps))
    total = max(1, int(max_steps))
    min_ratio = float(min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_validation_windows(
    val_dataset: RNADynNetDataset,
    max_windows: int = 100,
) -> list[tuple[str, tuple[int, ...]]]:
    """Select deterministic, evenly-spaced non-overlapping validation windows across val RNAs."""
    L = val_dataset.cfg.window_lengths[0]
    stride = val_dataset.cfg.window_strides[0]
    span = (L - 1) * stride

    per_rna_candidates: dict[str, list[tuple[int, ...]]] = {}
    for rec in val_dataset.records:
        max_start = rec.n_frames - span - 1
        if max_start < 0:
            continue
        # Sample up to 5 evenly-spaced starts per RNA
        n_pick = min(5, max(1, (max_start + 1) // max(span + 1, 1)))
        starts = np.unique(np.linspace(0, max_start, n_pick, dtype=int)).tolist()
        per_rna_candidates[rec.rna_id] = [
            tuple(s + k * stride for k in range(L)) for s in starts
        ]

    # Round-robin across RNAs so every val RNA is represented evenly
    windows: list[tuple[str, tuple[int, ...]]] = []
    rna_order = sorted(per_rna_candidates.keys())
    max_round = max((len(v) for v in per_rna_candidates.values()), default=0)
    for r_idx in range(max_round):
        for rid in rna_order:
            cands = per_rna_candidates[rid]
            if r_idx < len(cands):
                windows.append((rid, cands[r_idx]))
                if max_windows > 0 and len(windows) >= max_windows:
                    return windows
    return windows


def setup_distributed() -> tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if is_ddp and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)

    return is_ddp, rank, local_rank, world_size, device


def cleanup_distributed(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


def _create_optimizer(model: torch.nn.Module, cfg: RNADynNetConfig, device: torch.device) -> torch.optim.Optimizer:
    tcfg = cfg.train
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "layernorm" in name.lower() or "norm" in name.lower() or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": float(tcfg.weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    adamw_kwargs: dict[str, Any] = {
        "lr": float(tcfg.lr),
        "betas": (float(tcfg.adam_beta1), float(tcfg.adam_beta2)),
        "eps": float(tcfg.adam_eps),
    }
    if device.type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        adamw_kwargs["fused"] = True
    return torch.optim.AdamW(param_groups, **adamw_kwargs)


@torch.no_grad()
def run_validation(
    raw_model: RNADynNet,
    val_loader: DataLoader,
    device: torch.device,
    *,
    dtype: str,
    align_weight: float,
    seed: int = 2026,
) -> dict[str, float]:
    raw_model.eval()
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    sums: dict[str, float] = {}
    count = 0
    for batch in val_loader:
        batch = move_batch_to_device(batch, device)
        ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
            if use_amp
            else nullcontext()
        )
        with ctx:
            _, metrics = raw_model.forward_train(
                batch, align_weight=align_weight, generator=gen
            )
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + float(v)
        count += 1

    raw_model.train()
    if count == 0:
        return {}
    return {k: v / float(count) for k, v in sums.items()}


def save_checkpoint(
    path: Path,
    raw_model: RNADynNet,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    best_val_loss: float,
    cfg: RNADynNetConfig,
) -> Path:
    payload = {
        "step": int(step),
        "best_val_loss": float(best_val_loss),
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": cfg.to_dict(),
    }
    return atomic_torch_save(payload, path)


def _prune_old_checkpoints(ckpt_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    step_files = sorted(
        ckpt_dir.glob("step_*.pt"),
        key=lambda p: int(p.stem.split("_")[1]) if p.stem.split("_")[1].isdigit() else -1,
    )
    for old_path in step_files[:-keep_last]:
        try:
            old_path.unlink()
        except FileNotFoundError:
            pass


def train(cfg: RNADynNetConfig) -> dict[str, Any]:
    os.environ.setdefault("LAYERNORM_TYPE", "torch")
    is_ddp, rank, local_rank, world_size, device = setup_distributed()
    is_master = rank == 0

    try:
        if cfg.train.enable_tf32 and device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        seed_everything(cfg.train.seed + rank)

        output_dir = Path(cfg.train.output_dir)
        ckpt_dir = output_dir / "checkpoints"
        if is_master:
            output_dir.mkdir(parents=True, exist_ok=True)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            cfg.save_json(output_dir / "config.json")

        # Datasets
        train_ds = RNADynNetDataset(
            cfg.data,
            split="train",
            is_train=True,
            cov_scale_s0=cfg.model.cov_scale_s0,
            cov_eig_floor=cfg.model.cov_eig_floor,
        )
        val_ds_base = RNADynNetDataset(
            cfg.data,
            split="val",
            is_train=False,
            cov_scale_s0=cfg.model.cov_scale_s0,
            cov_eig_floor=cfg.model.cov_eig_floor,
        )
        val_windows = build_validation_windows(
            val_ds_base, max_windows=cfg.train.val_windows
        )
        val_ds = RNADynNetDataset(
            cfg.data,
            split="val",
            is_train=False,
            fixed_windows=val_windows,
            cov_scale_s0=cfg.model.cov_scale_s0,
            cov_eig_floor=cfg.model.cov_eig_floor,
        )

        train_sampler = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
            if is_ddp
            else None
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=1,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=cfg.train.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_single_rna,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=min(2, cfg.train.num_workers),
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_single_rna,
        )

        # Model
        raw_model = RNADynNet(cfg)
        raw_model.set_time_stats(
            mu_H=train_ds.time_stats["mu_H"],
            s_H=train_ds.time_stats["s_H"],
            mu_dt=train_ds.time_stats["mu_dt"],
            s_dt=train_ds.time_stats["s_dt"],
        )

        if cfg.train.init_checkpoint and not cfg.train.resume_checkpoint:
            report = raw_model.load_protenix_pretrained(
                cfg.train.init_checkpoint, map_location="cpu"
            )
            if is_master:
                logger.info("Pretrained load report: %s", json.dumps(report))

        raw_model = raw_model.to(device)

        n_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        if is_master:
            logger.info(
                "Initialized RNADynNet: trainable_params=%.2fM, train_rnas=%d, val_windows=%d, "
                "cond_probs=(first_only=%.2f, endpoints=%.2f, uncond=%.2f), device=%s",
                n_params / 1e6,
                len(train_ds.records),
                len(val_ds),
                cfg.data.prob_first_only,
                cfg.data.prob_endpoints,
                cfg.data.prob_unconditional,
                device,
            )

        ema = ModelEMA(raw_model, decay=cfg.train.ema_decay)
        optimizer = _create_optimizer(raw_model, cfg, device)
        scheduler = build_cosine_warmup_scheduler(
            optimizer,
            warmup_steps=cfg.train.warmup_steps,
            max_steps=cfg.train.max_steps,
            min_lr_ratio=cfg.train.min_lr_ratio,
        )

        start_step = 0
        best_val_loss = float("inf")
        if cfg.train.resume_checkpoint:
            ckpt = torch.load(
                cfg.train.resume_checkpoint, map_location="cpu", weights_only=False
            )
            raw_model.load_state_dict(ckpt["model"], strict=True)
            if "ema" in ckpt:
                ema.load_state_dict(ckpt["ema"], device=device)
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
            start_step = int(ckpt.get("step", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            if is_master:
                logger.info(
                    "Resumed RNADynNet from %s at step=%d (best_val_loss=%.4f)",
                    cfg.train.resume_checkpoint,
                    start_step,
                    best_val_loss,
                )

        model: torch.nn.Module = raw_model
        if is_ddp:
            model = DDP(
                raw_model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                find_unused_parameters=False,
            )

        # Optional W&B
        wandb_run = None
        if is_master and cfg.train.use_wandb:
            try:
                import wandb

                wandb_run = wandb.init(
                    project=cfg.train.wandb_project,
                    name=cfg.train.wandb_run_name or output_dir.name,
                    config=cfg.to_dict(),
                    dir=str(output_dir),
                )
            except Exception as exc:
                logger.warning("W&B init failed (%s); continuing without W&B.", exc)

        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
            cfg.train.dtype
        ]
        use_amp = device.type == "cuda" and amp_dtype != torch.float32
        use_scaler = device.type == "cuda" and amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        accum = max(1, int(cfg.train.iters_to_accumulate))
        max_steps = int(cfg.train.max_steps)

        train_log_path = output_dir / "train_metrics.jsonl"
        val_log_path = output_dir / "val_metrics.jsonl"

        model.train()
        optimizer.zero_grad(set_to_none=True)

        epoch = 0
        data_iter = iter(train_loader)
        last_metrics: dict[str, float] = {}
        t_step_start = time.time()

        for step in range(start_step + 1, max_steps + 1):
            align_w = raw_model.compute_align_weight(step - 1)
            accum_metrics: dict[str, float] = {}

            for micro in range(accum):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    epoch += 1
                    if train_sampler is not None:
                        train_sampler.set_epoch(epoch)
                    data_iter = iter(train_loader)
                    batch = next(data_iter)

                batch = move_batch_to_device(batch, device)

                sync_ctx = (
                    model.no_sync()
                    if (is_ddp and micro < accum - 1)
                    else nullcontext()
                )
                amp_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
                    if use_amp
                    else nullcontext()
                )

                with sync_ctx:
                    with amp_ctx:
                        if is_ddp:
                            loss, metrics = model.module.forward_train(
                                batch, align_weight=align_w
                            )
                        else:
                            loss, metrics = raw_model.forward_train(
                                batch, align_weight=align_w
                            )
                    scaled_loss = loss / float(accum)
                    if not torch.isfinite(scaled_loss):
                        raise FloatingPointError(
                            f"Non-finite training loss at step={step}, micro={micro}, "
                            f"rna={batch.get('rna_id')}: {metrics}"
                        )
                    if use_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                for k, v in metrics.items():
                    accum_metrics[k] = accum_metrics.get(k, 0.0) + float(v) / float(accum)

            if use_scaler:
                scaler.unscale_(optimizer)

            grad_norm_val = float(
                torch.nn.utils.clip_grad_norm_(
                    raw_model.parameters(), max_norm=float(cfg.train.grad_clip_norm)
                ).item()
            )

            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            ema.update(raw_model, step=step)

            lr_now = float(optimizer.param_groups[0]["lr"])
            step_sec = time.time() - t_step_start
            t_step_start = time.time()

            last_metrics = {
                "step": step,
                "lr": lr_now,
                "grad_norm": grad_norm_val,
                "step_sec": step_sec,
                **accum_metrics,
            }
            if device.type == "cuda":
                last_metrics["peak_vram_gb"] = float(
                    torch.cuda.max_memory_allocated(device) / (1024**3)
                )

            if is_master and (step == 1 or step % cfg.train.log_interval == 0 or step == max_steps):
                logger.info(
                    "step=%d/%d lr=%.2e total=%.4f gen=%.4f den=%.4f sld=%.4f "
                    "rmsf=%.4f rel=%.4f loc=%.4f acf=%.4f align=%.4f(w=%.2f) "
                    "cov=%.4f coup=%.4f gnorm=%.3f dt=%.2fs",
                    step,
                    max_steps,
                    lr_now,
                    last_metrics["loss_total"],
                    last_metrics["loss_gen"],
                    last_metrics["loss_denoise"],
                    last_metrics["loss_smooth_lddt"],
                    last_metrics["loss_rmsf"],
                    last_metrics["loss_rel_rmsf"],
                    last_metrics["loss_local_rmsf"],
                    last_metrics["loss_acf"],
                    last_metrics["loss_align"],
                    last_metrics["align_weight"],
                    last_metrics["loss_cov"],
                    last_metrics["loss_coupling"],
                    grad_norm_val,
                    step_sec,
                )
                with train_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(last_metrics) + "\n")
                if wandb_run is not None:
                    wandb_run.log({f"train/{k}": v for k, v in last_metrics.items()}, step=step)

            # Periodic validation with EMA weights
            should_val = (
                cfg.train.val_interval > 0
                and (step % cfg.train.val_interval == 0 or step == max_steps)
            )
            if should_val and is_master:
                ema.apply_to(raw_model)
                val_metrics = run_validation(
                    raw_model=raw_model,
                    val_loader=val_loader,
                    device=device,
                    dtype=cfg.train.dtype,
                    align_weight=raw_model.compute_align_weight(step),
                )
                ema.restore(raw_model)

                val_row = {"step": step, **val_metrics}
                logger.info(
                    "VAL step=%d total=%.4f gen=%.4f den=%.4f sld=%.4f align=%.4f cov=%.4f coup=%.4f",
                    step,
                    val_row.get("loss_total", float("nan")),
                    val_row.get("loss_gen", float("nan")),
                    val_row.get("loss_denoise", float("nan")),
                    val_row.get("loss_smooth_lddt", float("nan")),
                    val_row.get("loss_align", float("nan")),
                    val_row.get("loss_cov", float("nan")),
                    val_row.get("loss_coupling", float("nan")),
                )
                with val_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(val_row) + "\n")
                if wandb_run is not None:
                    wandb_run.log({f"val/{k}": v for k, v in val_row.items()}, step=step)

                val_loss = float(val_row.get("loss_total", float("inf")))
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        ckpt_dir / "best_ema.pt",
                        raw_model,
                        ema,
                        optimizer,
                        scheduler,
                        step,
                        best_val_loss,
                        cfg,
                    )
                    logger.info("Saved new best_ema.pt at step=%d (val_loss=%.4f)", step, best_val_loss)

            # Periodic checkpointing
            should_save = (
                cfg.train.save_interval > 0
                and (step % cfg.train.save_interval == 0 or step == max_steps)
            )
            if should_save and is_master:
                step_path = ckpt_dir / f"step_{step:06d}.pt"
                save_checkpoint(
                    step_path, raw_model, ema, optimizer, scheduler, step, best_val_loss, cfg
                )
                save_checkpoint(
                    ckpt_dir / "latest.pt",
                    raw_model,
                    ema,
                    optimizer,
                    scheduler,
                    step,
                    best_val_loss,
                    cfg,
                )
                _prune_old_checkpoints(ckpt_dir, cfg.train.keep_last_checkpoints)
                logger.info("Saved checkpoint %s", step_path)

            if is_ddp and (should_val or should_save):
                dist.barrier()

        if wandb_run is not None:
            wandb_run.finish()

        return {
            "final_step": max_steps,
            "best_val_loss": best_val_loss,
            "last_train_metrics": last_metrics,
            "output_dir": str(output_dir),
        }
    finally:
        cleanup_distributed(is_ddp)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RNADynNet on RNA MD trajectories.")
    parser.add_argument("--config", type=str, default="", help="Optional JSON config file.")
    parser.add_argument("--prepared_dir", type=str, default="")
    parser.add_argument("--static_trunk_dir", type=str, default="")
    parser.add_argument("--split_json", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--init_checkpoint", type=str, default="")
    parser.add_argument("--resume_checkpoint", type=str, default="")
    parser.add_argument("--dtype", type=str, default="")
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--warmup_steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=-1.0)
    parser.add_argument("--iters_to_accumulate", type=int, default=-1)
    parser.add_argument("--train_crop_size", type=int, default=-2)
    parser.add_argument("--blocks_per_ckpt", type=int, default=-2)
    parser.add_argument("--window_lengths", type=str, default="")
    parser.add_argument("--window_strides", type=str, default="")
    parser.add_argument("--prob_first_only", type=float, default=-1.0)
    parser.add_argument("--prob_endpoints", type=float, default=-1.0)
    parser.add_argument("--prob_unconditional", type=float, default=-1.0)
    parser.add_argument("--log_interval", type=int, default=-1)
    parser.add_argument("--val_interval", type=int, default=-1)
    parser.add_argument("--val_windows", type=int, default=-1)
    parser.add_argument("--save_interval", type=int, default=-1)
    parser.add_argument("--num_workers", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--lambda_align", type=float, default=-1.0)
    parser.add_argument("--lambda_cov", type=float, default=-1.0)
    parser.add_argument("--lambda_coupling", type=float, default=-1.0)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="")
    parser.add_argument("--wandb_run_name", type=str, default="")
    parser.add_argument("--smoke", action="store_true", help="Fast 4-step smoke run.")
    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> RNADynNetConfig:
    cfg = RNADynNetConfig.load_json(args.config) if args.config else RNADynNetConfig()

    if args.prepared_dir:
        cfg.data.prepared_dir = args.prepared_dir
    if args.static_trunk_dir:
        cfg.data.static_trunk_dir = args.static_trunk_dir
    if args.split_json:
        cfg.data.split_json = args.split_json
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    if args.init_checkpoint:
        cfg.train.init_checkpoint = args.init_checkpoint
    if args.resume_checkpoint:
        cfg.train.resume_checkpoint = args.resume_checkpoint
    if args.dtype:
        cfg.train.dtype = args.dtype
    if args.max_steps > 0:
        cfg.train.max_steps = args.max_steps
    if args.warmup_steps >= 0:
        cfg.train.warmup_steps = args.warmup_steps
    if args.lr > 0:
        cfg.train.lr = args.lr
    if args.iters_to_accumulate > 0:
        cfg.train.iters_to_accumulate = args.iters_to_accumulate
    if args.train_crop_size != -2:
        cfg.data.train_crop_size = args.train_crop_size
    if args.blocks_per_ckpt != -2:
        cfg.model.blocks_per_ckpt = None if args.blocks_per_ckpt <= 0 else args.blocks_per_ckpt
    if args.window_lengths:
        cfg.data.window_lengths = tuple(int(x) for x in args.window_lengths.split(",") if x.strip())
    if args.window_strides:
        cfg.data.window_strides = tuple(int(x) for x in args.window_strides.split(",") if x.strip())
    if args.prob_first_only >= 0:
        cfg.data.prob_first_only = args.prob_first_only
    if args.prob_endpoints >= 0:
        cfg.data.prob_endpoints = args.prob_endpoints
    if args.prob_unconditional >= 0:
        cfg.data.prob_unconditional = args.prob_unconditional
    if args.log_interval > 0:
        cfg.train.log_interval = args.log_interval
    if args.val_interval >= 0:
        cfg.train.val_interval = args.val_interval
    if args.val_windows > 0:
        cfg.train.val_windows = args.val_windows
    if args.save_interval >= 0:
        cfg.train.save_interval = args.save_interval
    if args.num_workers >= 0:
        cfg.train.num_workers = args.num_workers
    if args.seed >= 0:
        cfg.train.seed = args.seed
    if args.lambda_align >= 0:
        cfg.loss.lambda_align = args.lambda_align
    if args.lambda_cov >= 0:
        cfg.loss.lambda_cov = args.lambda_cov
    if args.lambda_coupling >= 0:
        cfg.loss.lambda_coupling = args.lambda_coupling
    if args.use_wandb:
        cfg.train.use_wandb = True
    if args.wandb_project:
        cfg.train.wandb_project = args.wandb_project
    if args.wandb_run_name:
        cfg.train.wandb_run_name = args.wandb_run_name

    if args.smoke:
        cfg.train.smoke = True
        cfg.train.max_steps = 4
        cfg.train.warmup_steps = 1
        cfg.train.iters_to_accumulate = 1
        cfg.train.log_interval = 1
        cfg.train.val_interval = 2
        cfg.train.val_windows = 2
        cfg.train.save_interval = 4
        cfg.train.num_workers = 0
        cfg.loss.align_warmup_steps = 1
        cfg.loss.align_ramp_steps = 2

    return cfg


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    cfg = build_config_from_args(args)
    summary = train(cfg)
    logger.info("Training finished: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
