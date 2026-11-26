# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Spatiotemporal Diffusion Transformer with Langevin stretched-exponential temporal attention.

Preserves exact Protenix `DiffusionTransformerBlock` parameter names (`attention_pair_bias`,
`conditioned_transition_block`) so 100% of pretrained Protenix diffusion transformer weights
load directly, while adding zero-initialized `temporal_attention` in every block and an
affine-free LayerNorm readout at Block 17 (`readout_block=17`) with optional early exit
(`stop_at_readout=True`) for single-frame fingerprint extraction E_theta.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from protenix.model.modules.primitives import (
    AdaptiveLayerNorm,
    Attention,
    BiasInitLinear,
    DropPath,
)
from protenix.model.modules.transformer import (
    AttentionPairBias,
    ConditionedTransitionBlock,
)
from protenix.model.utils import checkpoint_blocks


def _inverse_softplus(y: float) -> float:
    y = max(float(y), 1e-6)
    if y > 20.0:
        return y
    return math.log(math.expm1(y))


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-5), 1.0 - 1e-5)
    return math.log(p / (1.0 - p))


class LangevinTemporalAttention(nn.Module):
    """Multi-head temporal self-attention across frames L per residue i.

    Adds a learnable Langevin stretched-exponential temporal decay bias (Sec. 3.1):
        B_{h, f, f'} = -lambda_h * |t_f - t_{f'}|^{beta_h}
    where lambda_h = softplus(raw_lambda_h) > 0, beta_h in [beta_min, beta_max],
    and |t_f - t_{f'}| is physical time lag in nanoseconds.

    Output projection is strictly zero-initialized so at initialization the entire
    temporal residual branch contributes identically 0.0, preserving pretrained Protenix.
    """

    def __init__(
        self,
        c_a: int = 768,
        c_s: int = 384,
        n_heads: int = 16,
        biasinit: float = -2.0,
        beta_min: float = 0.1,
        beta_max: float = 2.0,
        init_lambda: float = 0.5,
        init_beta: float = 1.0,
    ) -> None:
        super().__init__()
        if c_a % n_heads != 0:
            raise ValueError(f"c_a ({c_a}) must be divisible by n_heads ({n_heads}).")
        self.c_a = c_a
        self.c_s = c_s
        self.n_heads = n_heads
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)

        self.layernorm_a = AdaptiveLayerNorm(c_a=c_a, c_s=c_s)
        self.attention = Attention(
            c_q=c_a,
            c_k=c_a,
            c_v=c_a,
            c_hidden=c_a // n_heads,
            num_heads=n_heads,
            gating=True,
            q_linear_bias=True,
            zero_init=True,  # Zero-initialized output projection linear_o -> exact 0 residual at init
        )
        self.linear_a_last = BiasInitLinear(
            in_features=c_s, out_features=c_a, bias=True, biasinit=biasinit
        )

        # Multi-scale initialization across heads for decay rate lambda_h > 0
        if n_heads > 1:
            lambdas = torch.logspace(
                math.log10(max(init_lambda * 0.25, 1e-3)),
                math.log10(max(init_lambda * 4.0, 2e-3)),
                steps=n_heads,
            )
        else:
            lambdas = torch.tensor([init_lambda], dtype=torch.float32)
        raw_lambda = torch.tensor(
            [_inverse_softplus(float(v)) for v in lambdas], dtype=torch.float32
        )
        self.raw_lambda = nn.Parameter(raw_lambda)  # [n_heads]

        beta_frac = (init_beta - self.beta_min) / max(
            self.beta_max - self.beta_min, 1e-6
        )
        raw_beta = torch.full((n_heads,), _logit(beta_frac), dtype=torch.float32)
        self.raw_beta = nn.Parameter(raw_beta)  # [n_heads]

    def compute_langevin_bias(
        self,
        frame_times_ns: torch.Tensor,
        frame_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute NaN-free Langevin decay bias [..., n_heads, L, L] in FP32.

        Avoids 0**beta gradient NaN by evaluating exp(beta * log(dt)) strictly on
        nonzero lags and masking dt == 0 to exact zero.
        """
        t = frame_times_ns.float()  # [..., L]
        dt_abs = torch.abs(t[..., :, None] - t[..., None, :])  # [..., L, L]

        lam = F.softplus(self.raw_lambda.float()).view(
            *((1,) * (dt_abs.ndim - 2)), self.n_heads, 1, 1
        )
        beta = (
            self.beta_min
            + (self.beta_max - self.beta_min) * torch.sigmoid(self.raw_beta.float())
        ).view(*((1,) * (dt_abs.ndim - 2)), self.n_heads, 1, 1)

        nonzero = dt_abs > 0.0
        safe_dt = torch.where(nonzero, dt_abs, torch.ones_like(dt_abs))
        # [..., 1, L, L] -> broadcasts with [..., n_heads, 1, 1]
        log_dt = torch.log(safe_dt).unsqueeze(-3)
        lag_pow = torch.where(
            nonzero.unsqueeze(-3),
            torch.exp(beta * log_dt),
            torch.zeros(
                (*dt_abs.shape[:-2], self.n_heads, dt_abs.shape[-2], dt_abs.shape[-1]),
                device=dt_abs.device,
                dtype=torch.float32,
            ),
        )
        bias = -lam * lag_pow  # [..., n_heads, L, L]

        if frame_mask is not None:
            # Mask out invalid key frames (keeping diagonal unmasked so softmax never NaNs)
            key_valid = frame_mask.bool().unsqueeze(-2).unsqueeze(-3)  # [..., 1, 1, L]
            L = dt_abs.shape[-1]
            eye = torch.eye(L, device=dt_abs.device, dtype=torch.bool)
            allow = key_valid | eye
            bias = bias.masked_fill(~allow, -1e9)
        return bias

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        frame_times_ns: torch.Tensor,
        frame_mask: Optional[torch.Tensor] = None,
        inplace_safe: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            a: [S, L, N, c_a]
            s: [S, L, N, c_s]
            frame_times_ns: [S, L] or [L] physical timestamps in nanoseconds.
            frame_mask: Optional [S, L] or [L] boolean mask of valid frames.

        Returns:
            delta_a: [S, L, N, c_a] temporal residual update.
        """
        if a.ndim != 4:
            raise ValueError(f"Expected 4D tensor [S, L, N, c_a], got shape {tuple(a.shape)}")
        S, L, N, _ = a.shape

        # Reshape to [S, N, L, c] so attention runs over frames L per residue N
        a_t = a.transpose(1, 2)  # [S, N, L, c_a]
        s_t = s.transpose(1, 2)  # [S, N, L, c_s]

        a_norm = self.layernorm_a(a=a_t, s=s_t)

        # Normalize frame_times_ns to [S_or_1, 1, L] so bias is [S_or_1, 1, H, L, L]
        if frame_times_ns.ndim == 1:
            t_in = frame_times_ns.view(1, 1, L)
        elif frame_times_ns.ndim == 2:
            t_in = frame_times_ns.unsqueeze(1)  # [S, 1, L]
        else:
            raise ValueError(
                f"frame_times_ns must be 1D [L] or 2D [S, L], got {tuple(frame_times_ns.shape)}"
            )

        m_in = None
        if frame_mask is not None:
            m_in = frame_mask.view(1, 1, L) if frame_mask.ndim == 1 else frame_mask.unsqueeze(1)

        bias = self.compute_langevin_bias(t_in, frame_mask=m_in)  # [S_or_1, 1, H, L, L]

        out_t = self.attention(
            q_x=a_norm,
            kv_x=a_norm,
            attn_bias=bias,
            inplace_safe=inplace_safe,
        )  # [S, N, L, c_a]
        gate = torch.sigmoid(self.linear_a_last(s_t))
        out_t = gate * out_t
        return out_t.transpose(1, 2).contiguous()  # [S, L, N, c_a]


class SpatioTemporalDiffusionTransformerBlock(nn.Module):
    """One RNADynNet spatiotemporal block: Spatial AttentionPairBias -> Langevin Temporal Attention -> ConditionedTransition."""

    def __init__(
        self,
        c_a: int = 768,
        c_s: int = 384,
        c_z: int = 128,
        n_heads: int = 16,
        temporal_heads: int = 16,
        biasinit: float = -2.0,
        drop_path_rate: float = 0.0,
        langevin_beta_min: float = 0.1,
        langevin_beta_max: float = 2.0,
        langevin_init_lambda: float = 0.5,
        langevin_init_beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.c_a = c_a
        self.c_s = c_s
        self.c_z = c_z
        self.n_heads = n_heads

        # Exact Protenix submodule names for 100% pretrained weight transfer
        self.attention_pair_bias = AttentionPairBias(
            has_s=True,
            create_offset_ln_z=False,
            n_heads=n_heads,
            c_a=c_a,
            c_s=c_s,
            c_z=c_z,
            biasinit=biasinit,
            cross_attention_mode=False,
        )
        self.temporal_attention = LangevinTemporalAttention(
            c_a=c_a,
            c_s=c_s,
            n_heads=temporal_heads,
            biasinit=biasinit,
            beta_min=langevin_beta_min,
            beta_max=langevin_beta_max,
            init_lambda=langevin_init_lambda,
            init_beta=langevin_init_beta,
        )
        self.conditioned_transition_block = ConditionedTransitionBlock(
            n=2, c_a=c_a, c_s=c_s, biasinit=biasinit
        )
        self.drop_path = (
            DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        )

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        frame_times_ns: torch.Tensor,
        frame_mask: Optional[torch.Tensor] = None,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            a: [S, L, N, c_a]
            s: [S, L, N, c_s]
            z: [1, 1, N, N, c_z] (broadcasts across S, L)
            frame_times_ns: [L] or [S, L]
            frame_mask: Optional [L] or [S, L]
        """
        # 1. Spatial attention across residues N (within each frame f)
        spatial_out = self.drop_path(
            self.attention_pair_bias(
                a=a,
                s=s,
                z=z,
                n_queries=None,
                n_keys=None,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                enable_efficient_fusion=False,
            )
        )
        a = (a + spatial_out) if not inplace_safe else (spatial_out + a)

        # 2. Temporal self-attention across frames L (within each residue i)
        temporal_out = self.drop_path(
            self.temporal_attention(
                a=a,
                s=s,
                frame_times_ns=frame_times_ns,
                frame_mask=frame_mask,
                inplace_safe=inplace_safe,
            )
        )
        a = a + temporal_out

        # 3. Conditioned SwiGLU transition block
        ff_out = self.drop_path(self.conditioned_transition_block(a=a, s=s))
        out_a = ff_out + a

        return out_a, s, z, frame_times_ns


class SpatioTemporalDiffusionTransformer(nn.Module):
    """24-layer Spatiotemporal Diffusion Transformer with Block-17 affine-free readout."""

    def __init__(
        self,
        c_a: int = 768,
        c_s: int = 384,
        c_z: int = 128,
        n_blocks: int = 24,
        n_heads: int = 16,
        temporal_heads: int = 16,
        drop_path_rate: float = 0.0,
        blocks_per_ckpt: Optional[int] = 1,
        readout_block: int = 17,
        langevin_beta_min: float = 0.1,
        langevin_beta_max: float = 2.0,
        langevin_init_lambda: float = 0.5,
        langevin_init_beta: float = 1.0,
    ) -> None:
        super().__init__()
        if not (1 <= readout_block <= n_blocks):
            raise ValueError(
                f"readout_block ({readout_block}) must be in [1, {n_blocks}] (1-indexed)."
            )
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.c_a = c_a
        self.c_s = c_s
        self.c_z = c_z
        self.blocks_per_ckpt = blocks_per_ckpt
        self.readout_block = readout_block

        drop_path_rates = [
            v.item() for v in torch.linspace(0.0, drop_path_rate, n_blocks)
        ]
        self.blocks = nn.ModuleList(
            [
                SpatioTemporalDiffusionTransformerBlock(
                    c_a=c_a,
                    c_s=c_s,
                    c_z=c_z,
                    n_heads=n_heads,
                    temporal_heads=temporal_heads,
                    drop_path_rate=drop_path_rates[i],
                    langevin_beta_min=langevin_beta_min,
                    langevin_beta_max=langevin_beta_max,
                    langevin_init_lambda=langevin_init_lambda,
                    langevin_init_beta=langevin_init_beta,
                )
                for i in range(n_blocks)
            ]
        )

        # Affine-free LayerNorm applied to intermediate readout H^{l_fp} (Eq. 10 & B.2)
        self.readout_norm = nn.LayerNorm(c_a, elementwise_affine=False)

    def _run_block_slice(
        self,
        block_slice: list[nn.Module],
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        frame_times_ns: torch.Tensor,
        frame_mask: Optional[torch.Tensor],
        inplace_safe: bool,
        chunk_size: Optional[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not block_slice:
            return a, s, z, frame_times_ns
        callables: list[Callable] = [
            partial(
                b,
                frame_mask=frame_mask,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
            for b in block_slice
        ]
        blocks_per_ckpt = self.blocks_per_ckpt if torch.is_grad_enabled() else None
        if blocks_per_ckpt is not None:
            blocks_per_ckpt = min(blocks_per_ckpt, len(callables))
        out = checkpoint_blocks(
            callables,
            args=(a, s, z, frame_times_ns),
            blocks_per_ckpt=blocks_per_ckpt,
        )
        return out

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        frame_times_ns: torch.Tensor,
        frame_mask: Optional[torch.Tensor] = None,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        stop_at_readout: bool = False,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        """Run SpatioTemporalDiffusionTransformer up to readout_block or all n_blocks.

        Returns:
            a_final: [S, L, N, c_a] final token states, or None if `stop_at_readout=True`.
            h_readout: [S, L, N, c_a] affine-free LayerNormed states at `readout_block`.
        """
        split_idx = self.readout_block  # 1-indexed count -> blocks[:split_idx]

        # Blocks 1 .. readout_block (inclusive)
        a, s, z, frame_times_ns = self._run_block_slice(
            list(self.blocks[:split_idx]),
            a=a,
            s=s,
            z=z,
            frame_times_ns=frame_times_ns,
            frame_mask=frame_mask,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )

        h_readout = self.readout_norm(a.float())
        if stop_at_readout:
            return None, h_readout

        # Blocks readout_block+1 .. n_blocks
        a, s, z, frame_times_ns = self._run_block_slice(
            list(self.blocks[split_idx:]),
            a=a,
            s=s,
            z=z,
            frame_times_ns=frame_times_ns,
            frame_mask=frame_mask,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        return a, h_readout
