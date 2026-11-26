# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Configuration dataclasses and serialization utilities for RNADynNet."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Tuple


@dataclass
class ModelConfig:
    """Architecture hyperparameters for RNADynNet (initialized from Protenix v1.0.0)."""

    sigma_data: float = 16.0
    c_atom: int = 128
    c_atompair: int = 16
    c_token: int = 768
    c_s: int = 384
    c_z: int = 128
    c_s_inputs: int = 449
    c_noise_embedding: int = 256
    atom_encoder_blocks: int = 3
    atom_encoder_heads: int = 4
    transformer_blocks: int = 24
    transformer_heads: int = 16
    atom_decoder_blocks: int = 3
    atom_decoder_heads: int = 4
    drop_path_rate: float = 0.0
    blocks_per_ckpt: Optional[int] = 1
    use_fine_grained_checkpoint: bool = True

    # RNADynNet temporal attention (Langevin stretched-exponential bias)
    temporal_heads: int = 16
    langevin_beta_min: float = 0.1
    langevin_beta_max: float = 2.0
    langevin_init_lambda: float = 0.5
    langevin_init_beta: float = 1.0
    use_time_conditioning_in_backbone: bool = True
    time_cond_hidden_dim: int = 128

    # Intermediate fingerprint readout block (1-indexed; Block 17 in paper)
    readout_block: int = 17

    # Single-frame-to-trajectory alignment predictor q_psi (Eq. 8-9)
    align_time_hidden_dim: int = 128
    align_time_embed_dim: int = 128
    align_pred_hidden_dim: int = 768

    # Physical grounding heads (Sec. 3.2 & B.4)
    cov_head_hidden_dim: int = 384
    cov_scale_s0: float = 1.0
    cov_eig_floor: float = 1e-4

    coupling_residue_dim: int = 128
    coupling_residue_hidden_dim: int = 384
    coupling_pair_hidden_dim: int = 128
    coupling_diag_eps: float = 1e-4


@dataclass
class DataConfig:
    """Data, window sampling, cropping, and heterogeneous noise settings."""

    prepared_dir: str = ""
    static_trunk_dir: str = ""
    split_json: str = str(
        Path(__file__).resolve().parent / "data" / "splits" / "main_rna_split.json"
    )
    max_tokens: int = 900
    min_tokens: int = 1

    # Default 5-frame temporal prediction task (0 -> +100, +200, +300, +400 ps)
    window_lengths: Tuple[int, ...] = (5,)
    window_strides: Tuple[int, ...] = (1,)
    train_crop_size: int = 256
    val_crop_size: int = -1

    # Conditioning mixture probabilities (default: 100% first_only for forward prediction)
    prob_first_only: float = 1.0
    prob_endpoints: float = 0.0
    prob_unconditional: float = 0.0

    # Noise distribution (EDM log-normal, Sec. 3.1)
    p_mean: float = -1.2
    p_std: float = 1.5
    sigma_data: float = 16.0
    # Near-clean noise scale for observed/conditioning frames (in Angstroms).
    # 0.05 A (~3.1e-3 * sigma_data) preserves clean geometry while avoiding
    # EDM inverse-variance numerical blow-up in finite precision.
    cond_noise_sigma: float = 0.05
    # Clean single-frame pass sigma fed to FourierEmbedding (no coordinate jitter)
    single_frame_sigma: float = 0.0064
    # Heterogeneity granularity: "frame_residue" (Sec. 3.1) or "frame"
    noise_granularity: str = "frame_residue"
    # Optional additive noise jitter on conditioning frames during training
    add_cond_noise_in_train: bool = True

    # Log-time standardization stats (mu_H, s_H, mu_dt, s_dt) computed from training windows
    # Default corresponds to H=0.4 ns, dt=0.1 ns with safe floor s=1.0 when fixed.
    log_H_mean: Optional[float] = None
    log_H_std: Optional[float] = None
    log_dt_mean: Optional[float] = None
    log_dt_std: Optional[float] = None


@dataclass
class LossConfig:
    """Loss multipliers and numerical constants (Sec. 3, B.3, B.4)."""

    # Generation objective (Eq. 11 & Sec. B.3)
    alpha_denoise: float = 4.0
    weight_rna: float = 5.0
    max_edm_weight: float = 1e4
    cond_frame_loss_weight: float = 1.0
    lambda_smooth_lddt: float = 4.0
    lddt_nucleotide_radius: float = 30.0
    lddt_pair_chunk_size: int = 524288
    lambda_rmsf: float = 0.4
    lambda_rel_rmsf: float = 3.2
    lambda_local_rmsf: float = 3.2
    lambda_acf: float = 3.2
    acf_max_lag: int = 2
    fluctuation_loss_type: str = "smooth_l1"  # "smooth_l1", "l1", or "mse"
    fluctuation_huber_beta: float = 0.1

    # Single-frame-to-trajectory alignment (Eq. 4 & Sec. C.1)
    lambda_align: float = 0.5
    align_warmup_steps: int = 1000
    align_ramp_steps: int = 2000

    # Physical grounding (Eq. 6-7 & Sec. B.4; active from step 1)
    lambda_cov: float = 1.0
    lambda_coupling: float = 1.0
    coupling_alpha: float = 0.1
    coupling_beta: float = 1.0
    eps: float = 1e-6


@dataclass
class SamplerConfig:
    """Multi-frame Diffusion Forcing EDM sampler settings."""

    n_steps: int = 50
    s_max: float = 160.0
    s_min: float = 4e-4
    rho: float = 7.0
    gamma0: float = 0.8
    gamma_min: float = 1.0
    noise_scale_lambda: float = 1.003
    step_scale_eta: float = 1.5
    cond_noise_sigma: float = 0.05
    random_step_rotation: bool = True


@dataclass
class TrainConfig:
    """Single-A40 (48 GB) & DDP training configuration."""

    output_dir: str = "./outputs/rnadynnet_t5"
    init_checkpoint: str = ""
    resume_checkpoint: str = ""
    seed: int = 42
    dtype: str = "bf16"  # "bf16", "fp16", or "fp32"
    enable_tf32: bool = True

    max_steps: int = 30000
    warmup_steps: int = 1000
    lr: float = 1e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 1e-4
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip_norm: float = 1.0
    iters_to_accumulate: int = 4
    ema_decay: float = 0.999

    num_workers: int = 4
    log_interval: int = 50
    val_interval: int = 1000
    val_windows: int = 100
    save_interval: int = 2000
    keep_last_checkpoints: int = 5

    use_wandb: bool = False
    wandb_project: str = "rnadynnet"
    wandb_run_name: str = ""
    smoke: bool = False


@dataclass
class RNADynNetConfig:
    """Top-level configuration container for RNADynNet."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RNADynNetConfig":
        def _build(dc_cls, sub: dict[str, Any]):
            if not sub:
                return dc_cls()
            valid_fields = {f.name: f for f in dataclasses.fields(dc_cls)}
            filtered = {}
            for k, v in sub.items():
                if k not in valid_fields:
                    continue
                # Normalize JSON lists back into tuples for tuple-typed fields
                if k in ("window_lengths", "window_strides") and isinstance(v, list):
                    v = tuple(int(x) for x in v)
                filtered[k] = v
            return dc_cls(**filtered)

        return cls(
            model=_build(ModelConfig, payload.get("model", {})),
            data=_build(DataConfig, payload.get("data", {})),
            loss=_build(LossConfig, payload.get("loss", {})),
            sampler=_build(SamplerConfig, payload.get("sampler", {})),
            train=_build(TrainConfig, payload.get("train", {})),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "RNADynNetConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
