# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Checkpoint utilities for Protenix v1.0.0/v0.5.0 weight loading and RNADynNet EMA."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def extract_state_dict(checkpoint: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Normalize Protenix or RNADynNet checkpoint dicts (stripping DDP module. prefix)."""
    if "model" in checkpoint and isinstance(checkpoint["model"], Mapping):
        raw = checkpoint["model"]
    elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], Mapping):
        raw = checkpoint["state_dict"]
    else:
        raw = checkpoint

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if not isinstance(v, torch.Tensor):
            continue
        if k.startswith("module."):
            k = k[len("module.") :]
        cleaned[k] = v
    return cleaned


def detect_template_blocks_from_state_dict(state_dict: Mapping[str, torch.Tensor]) -> int:
    """Auto-detect TemplateEmbedder block count (2 for v1.0.0, 0 for v0.5.0)."""
    block_indices = set()
    prefix = "template_embedder.pairformer_stack.blocks."
    for k in state_dict.keys():
        if k.startswith(prefix):
            rest = k[len(prefix) :]
            idx_str = rest.split(".", 1)[0]
            if idx_str.isdigit():
                block_indices.add(int(idx_str))
    return len(block_indices)


def load_protenix_diffusion_weights(
    diffusion_module: nn.Module,
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load pretrained Protenix `diffusion_module.*` weights into SpatioTemporalDiffusionModule.

    Verifies that every pretrained Protenix diffusion parameter loads with exact shape match,
    while newly added RNADynNet parameters (temporal attention, time conditioning) keep their
    zero-initialized values.
    """
    ckpt = torch.load(str(checkpoint_path), map_location=map_location, weights_only=False)
    full_sd = extract_state_dict(ckpt)

    diff_prefix = "diffusion_module."
    diff_sd = {
        k[len(diff_prefix) :]: v
        for k, v in full_sd.items()
        if k.startswith(diff_prefix)
    }
    if not diff_sd:
        # Fallback if checkpoint is already a diffusion_module state_dict
        if any(k.startswith("diffusion_transformer.") for k in full_sd):
            diff_sd = full_sd
        else:
            raise ValueError(
                f"No 'diffusion_module.*' weights found in checkpoint {checkpoint_path}."
            )

    model_sd = diffusion_module.state_dict()
    matched_keys = []
    shape_mismatch = []
    unexpected_keys = []

    to_load: dict[str, torch.Tensor] = {}
    for k, v in diff_sd.items():
        if k not in model_sd:
            unexpected_keys.append(k)
        elif tuple(model_sd[k].shape) != tuple(v.shape):
            shape_mismatch.append((k, tuple(v.shape), tuple(model_sd[k].shape)))
        else:
            to_load[k] = v
            matched_keys.append(k)

    if shape_mismatch:
        raise ValueError(
            f"Shape mismatch loading Protenix diffusion weights: {shape_mismatch[:5]}"
        )
    if unexpected_keys:
        raise ValueError(
            "Unexpected Protenix diffusion keys did not map into SpatioTemporalDiffusionModule "
            f"(count={len(unexpected_keys)}): {unexpected_keys[:10]}"
        )

    incompatible = diffusion_module.load_state_dict(to_load, strict=False)
    newly_initialized = list(incompatible.missing_keys)

    # Sanity check: all missing keys must belong to newly added temporal/time modules
    allowed_new_markers = ("temporal_attention", "time_cond_")
    suspicious_missing = [
        k for k in newly_initialized if not any(m in k for m in allowed_new_markers)
    ]
    if suspicious_missing:
        raise ValueError(
            "Pretrained Protenix diffusion weights failed to populate core keys: "
            f"{suspicious_missing[:10]}"
        )

    report = {
        "checkpoint_path": str(checkpoint_path),
        "matched_count": len(matched_keys),
        "newly_initialized_count": len(newly_initialized),
        "newly_initialized_sample": newly_initialized[:10],
        "unexpected_count": len(unexpected_keys),
    }
    logger.info(
        "Loaded Protenix diffusion weights: matched=%d, newly_initialized=%d (from %s)",
        len(matched_keys),
        len(newly_initialized),
        checkpoint_path,
    )
    return report


class ModelEMA:
    """Exponential moving average of trainable model parameters (stored in FP32 on device/CPU)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] = {}
        self.register(model)

    @torch.no_grad()
    def register(self, model: nn.Module) -> None:
        self.shadow = {
            name: param.detach().clone().float()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: Optional[int] = None) -> None:
        decay = self.decay
        if step is not None and step >= 0:
            # Optional gentle early warmup capped by self.decay
            decay = min(decay, (1.0 + step) / (10.0 + step))
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.shadow:
                self.shadow[name] = param.detach().clone().float()
            else:
                self.shadow[name].mul_(decay).add_(
                    param.detach().float(), alpha=1.0 - decay
                )

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        self._backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self._backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self._backup:
                param.data.copy_(self._backup[name])
        self._backup = {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(
        self, state: Mapping[str, Any], device: Optional[torch.device] = None
    ) -> None:
        self.decay = float(state.get("decay", self.decay))
        shadow_in = state.get("shadow", state)
        self.shadow = {
            k: (v.to(device=device, dtype=torch.float32) if device is not None else v.float().clone())
            for k, v in shadow_in.items()
            if isinstance(v, torch.Tensor)
        }


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    """Atomically write a PyTorch checkpoint/tensor file via temp file + rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return path
