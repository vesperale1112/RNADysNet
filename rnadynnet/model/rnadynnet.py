# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Unified RNADynNet model tying together spatiotemporal diffusion, alignment, PG, and sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from protenix.model.generator import InferenceNoiseScheduler

from rnadynnet.config import RNADynNetConfig, SamplerConfig
from rnadynnet.model.heads import (
    CovarianceHead,
    MotionCouplingHead,
    TimeConditionedAlignmentPredictor,
)
from rnadynnet.model.losses import RNADynNetLoss
from rnadynnet.model.st_diffusion import SpatioTemporalDiffusionModule
from rnadynnet.utils.checkpoint import load_protenix_diffusion_weights
from rnadynnet.utils.geometry import (
    apply_rotation,
    build_rna_local_frames_torch,
    sample_uniform_so3,
)


class RNADynNet(nn.Module):
    """Unified RNADynNet model for RNA trajectory generation and single-conformer dynamics learning."""

    def __init__(self, cfg: RNADynNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        mcfg = cfg.model

        self.diffusion_module = SpatioTemporalDiffusionModule(
            sigma_data=mcfg.sigma_data,
            c_atom=mcfg.c_atom,
            c_atompair=mcfg.c_atompair,
            c_token=mcfg.c_token,
            c_s=mcfg.c_s,
            c_z=mcfg.c_z,
            c_s_inputs=mcfg.c_s_inputs,
            c_noise_embedding=mcfg.c_noise_embedding,
            atom_encoder={
                "n_blocks": mcfg.atom_encoder_blocks,
                "n_heads": mcfg.atom_encoder_heads,
            },
            transformer={
                "n_blocks": mcfg.transformer_blocks,
                "n_heads": mcfg.transformer_heads,
                "drop_path_rate": mcfg.drop_path_rate,
            },
            atom_decoder={
                "n_blocks": mcfg.atom_decoder_blocks,
                "n_heads": mcfg.atom_decoder_heads,
            },
            drop_path_rate=mcfg.drop_path_rate,
            blocks_per_ckpt=mcfg.blocks_per_ckpt,
            use_fine_grained_checkpoint=mcfg.use_fine_grained_checkpoint,
            readout_block=mcfg.readout_block,
            temporal_heads=mcfg.temporal_heads,
            langevin_beta_min=mcfg.langevin_beta_min,
            langevin_beta_max=mcfg.langevin_beta_max,
            langevin_init_lambda=mcfg.langevin_init_lambda,
            langevin_init_beta=mcfg.langevin_init_beta,
            use_time_conditioning=mcfg.use_time_conditioning_in_backbone,
            time_cond_hidden_dim=mcfg.time_cond_hidden_dim,
        )

        self.alignment_predictor = TimeConditionedAlignmentPredictor(
            d_in=mcfg.c_token,
            d_hidden=mcfg.align_pred_hidden_dim,
            d_time_hidden=mcfg.align_time_hidden_dim,
            d_time_embed=mcfg.align_time_embed_dim,
        )
        self.cov_head = CovarianceHead(
            d_in=mcfg.c_token,
            d_hidden=mcfg.cov_head_hidden_dim,
            scale_s0=mcfg.cov_scale_s0,
        )
        self.coupling_head = MotionCouplingHead(
            d_in=mcfg.c_token,
            d_res_hidden=mcfg.coupling_residue_hidden_dim,
            d_u=mcfg.coupling_residue_dim,
            d_pair_hidden=mcfg.coupling_pair_hidden_dim,
            diag_eps=mcfg.coupling_diag_eps,
        )
        self.loss_fn = RNADynNetLoss(cfg.loss, sigma_data=mcfg.sigma_data)

    def set_time_stats(
        self, mu_H: float, s_H: float, mu_dt: float, s_dt: float
    ) -> None:
        """Synchronize fixed training-window log-time statistics into predictor and backbone."""
        self.alignment_predictor.set_time_stats(mu_H, s_H, mu_dt, s_dt)
        self.diffusion_module.diffusion_conditioning.set_time_stats(
            mu_H, s_H, mu_dt, s_dt
        )

    def load_protenix_pretrained(
        self,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Initialize the spatiotemporal diffusion backbone from Protenix v1.0.0 / v0.5.0."""
        return load_protenix_diffusion_weights(
            diffusion_module=self.diffusion_module,
            checkpoint_path=checkpoint_path,
            map_location=map_location,
        )

    def compute_align_weight(self, step: int) -> float:
        """Warmup + linear ramp schedule for single-frame-to-trajectory alignment (Sec. C.1)."""
        lcfg = self.cfg.loss
        if lcfg.lambda_align <= 0.0:
            return 0.0
        if step < lcfg.align_warmup_steps:
            return 0.0
        if lcfg.align_ramp_steps <= 0:
            return float(lcfg.lambda_align)
        frac = min(1.0, float(step - lcfg.align_warmup_steps) / float(lcfg.align_ramp_steps))
        return float(lcfg.lambda_align) * frac

    def forward_train(
        self,
        batch: dict[str, Any],
        *,
        align_weight: Optional[float] = None,
        step: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Joint trajectory-view + single-frame-view training step (Sec. 3.1 & 3.2).

        View 1 (Trajectory view):
          - Global rotation R_traj ~ Uniform(SO(3)) applied jointly to coordinates X and noise eps.
          - Per-(frame, residue) heterogeneous noise sigma_{f, i}.
          - Runs full 24-block denoiser -> x_denoised [L, A, 3] and Block 17 readout h_traj [L, N, d].

        View 2 (Single-frame student view):
          - Independent global rotation R_sf ~ Uniform(SO(3)) applied to clean anchor x_J (no noise).
          - Runs shared encoder E_theta (Blocks 1..17) -> h_fp [N, d].

        Supervision:
          - Generation objective (denoise + smooth-lDDT + RMSF + rel/local-RMSF + ACF).
          - Single-frame-to-trajectory alignment q_psi(h_fp, H, dt) -> sg(norm(h_traj[J])).
          - Physical grounding (f_Sigma, f_C) on BOTH views against MD reference statistics.
        """
        feature_dict = batch["feature_dict"]
        param_dtype = next(self.diffusion_module.parameters()).dtype
        s_inputs = batch["s_inputs"].to(dtype=param_dtype)
        s_trunk = batch["s_trunk"].to(dtype=param_dtype)
        z_trunk = batch["z_trunk"].to(dtype=param_dtype)
        coords = batch["coords"].float()  # [L, A, 3]
        coord_mask = batch["coord_mask"].bool()  # [L, A]
        frame_times_ns = batch["frame_times_ns"].float()  # [L]
        horizon_ns = batch["horizon_ns"].float()
        dt_ns = batch["dt_ns"].float()
        cond_frame_mask = batch["cond_frame_mask"].bool()  # [L]
        sigma_res = batch["sigma_res"].float()  # [L, N]
        anchor_j = int(batch["anchor_index"].item())

        device = coords.device
        L, A, _ = coords.shape
        atom_to_token_idx = feature_dict["atom_to_token_idx"]

        # Map per-(L, N) residue noise to per-(L, A) atom noise
        sigma_atom = sigma_res[:, atom_to_token_idx]  # [L, A]

        # ---- View 1: Trajectory view with global rotation R_traj in SO(3) ----
        R_traj = sample_uniform_so3(
            batch_shape=(), device=device, dtype=torch.float32, generator=generator
        )  # [3, 3]
        eps = torch.randn(coords.shape, device=device, dtype=torch.float32, generator=generator)
        if not self.cfg.data.add_cond_noise_in_train:
            eps = torch.where(cond_frame_mask[:, None, None], torch.zeros_like(eps), eps)

        x_true_rot = apply_rotation(coords, R_traj[None, None, :, :])  # [L, A, 3]
        noise_rot = apply_rotation(
            sigma_atom.unsqueeze(-1) * eps, R_traj[None, None, :, :]
        )
        x_noisy_rot = x_true_rot + noise_rot
        # Keep unresolved atom positions strictly zeroed
        x_true_rot = x_true_rot * coord_mask.unsqueeze(-1).float()
        x_noisy_rot = x_noisy_rot * coord_mask.unsqueeze(-1).float()

        x_denoised, h_traj_all = self.diffusion_module(
            x_noisy=x_noisy_rot,
            sigma_res=sigma_res,
            frame_times_ns=frame_times_ns,
            input_feature_dict=feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            horizon_ns=horizon_ns,
            dt_ns=dt_ns,
            inplace_safe=False,
            return_readout=True,
        )  # x_denoised: [L, A, 3], h_traj_all: [L, N, c_token]

        h_traj_anchor = h_traj_all[anchor_j]  # [N, c_token]

        # ---- View 2: Single-frame student view with independent R_sf in SO(3) ----
        R_sf = sample_uniform_so3(
            batch_shape=(), device=device, dtype=torch.float32, generator=generator
        )
        x_anchor_clean = coords[anchor_j]  # [A, 3]
        anchor_mask = coord_mask[anchor_j]
        # Center clean anchor before independent rotation (Sec. B.2)
        if anchor_mask.any():
            anchor_center = x_anchor_clean[anchor_mask].mean(dim=0, keepdim=True)
            x_anchor_centered = (x_anchor_clean - anchor_center) * anchor_mask.unsqueeze(-1).float()
        else:
            x_anchor_centered = x_anchor_clean
        x_anchor_rot = apply_rotation(x_anchor_centered, R_sf[None, :, :])  # [A, 3]

        h_fp = self.diffusion_module.encode_single_frame(
            x_clean=x_anchor_rot,
            input_feature_dict=feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            single_frame_sigma=self.cfg.data.single_frame_sigma,
            inplace_safe=False,
        )  # [N, c_token]

        # ---- Alignment predictor & Physical Grounding heads ----
        pred_align = self.alignment_predictor(h_fp, horizon_ns=horizon_ns, dt_ns=dt_ns)
        S_fp = self.cov_head(h_fp)
        S_traj = self.cov_head(h_traj_anchor)
        C_hat_fp = self.coupling_head(h_fp)
        C_hat_traj = self.coupling_head(h_traj_anchor)

        if align_weight is None and step is not None:
            align_weight = self.compute_align_weight(step)

        total_loss, metrics = self.loss_fn(
            x_pred=x_denoised,
            x_true=x_true_rot,
            coord_mask=coord_mask,
            sigma_atom=sigma_atom,
            is_rna=feature_dict.get("is_rna"),
            cond_frame_mask=cond_frame_mask,
            c1_indices=batch["c1_indices"],
            c4_indices=batch.get("c4_indices"),
            within_token_pairs=batch["within_token_pairs"],
            pred_align=pred_align,
            h_traj_anchor=h_traj_anchor,
            token_valid_mask=batch["token_valid_mask"],
            S_fp=S_fp,
            S_traj=S_traj,
            log_cov_local_target=batch["log_cov_local_target"],
            cov_valid_mask=batch["cov_valid_mask"],
            C_hat_fp=C_hat_fp,
            C_hat_traj=C_hat_traj,
            coupling_target=batch["coupling_target"],
            nmc_target=batch["nmc_target"],
            pg_valid_mask=batch["pg_valid_mask"],
            align_weight=align_weight,
        )
        return total_loss, metrics

    @torch.no_grad()
    def sample_trajectory(
        self,
        x_cond: torch.Tensor,
        cond_frame_mask: torch.Tensor,
        frame_times_ns: torch.Tensor,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        *,
        n_samples: int = 1,
        sampler_cfg: Optional[SamplerConfig] = None,
        sample_chunk_size: Optional[int] = None,
        seed: Optional[int] = None,
        coord_mask: Optional[torch.Tensor] = None,
        static_cache: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Multi-frame Diffusion Forcing EDM sampler pinning observed frames to clean `x_cond`.

        Args:
            x_cond: [L, A, 3] coordinates (centered; values on conditioning frames are observed).
            cond_frame_mask: [L] boolean mask (`True` = observed/pinned, `False` = generated).
            frame_times_ns: [L] physical timestamps in nanoseconds (e.g. [0.0, 0.1, 0.2, 0.3, 0.4]).
            n_samples: Number of independent trajectory samples S to generate.

        Returns:
            x_traj: [S, L, A, 3] generated trajectories in the same coordinate frame as `x_cond`.
        """
        scfg = sampler_cfg or self.cfg.sampler
        device = s_inputs.device
        param_dtype = next(self.diffusion_module.parameters()).dtype
        s_inputs = s_inputs.to(dtype=param_dtype)
        s_trunk = s_trunk.to(dtype=param_dtype)
        z_trunk = z_trunk.to(dtype=param_dtype)
        L, A, _ = x_cond.shape
        N = s_inputs.shape[-2]

        x_cond_f = x_cond.to(device=device, dtype=torch.float32)
        cond_mask = cond_frame_mask.to(device=device, dtype=torch.bool)
        target_mask = ~cond_mask
        times_f = frame_times_ns.to(device=device, dtype=torch.float32)

        # Center conditioning coordinates around first observed frame's centroid
        center = torch.zeros((1, 3), device=device, dtype=torch.float32)
        obs_indices = torch.nonzero(cond_mask, as_tuple=False).flatten()
        if obs_indices.numel() > 0:
            ref_idx = int(obs_indices[0].item())
            if coord_mask is not None:
                m0 = coord_mask[ref_idx].to(device=device, dtype=torch.bool)
                if m0.any():
                    center = x_cond_f[ref_idx, m0].mean(dim=0, keepdim=True)
            else:
                center = x_cond_f[ref_idx].mean(dim=0, keepdim=True)
        x_cond_centered = x_cond_f - center.unsqueeze(0)  # [L, A, 3]

        horizon_ns = torch.tensor(
            max(float((times_f[-1] - times_f[0]).item()), 1e-4) if L > 1 else 0.1,
            device=device,
            dtype=torch.float32,
        )
        dt_ns = torch.tensor(
            max(float(torch.median(torch.diff(times_f)).item()), 1e-4) if L > 1 else 0.1,
            device=device,
            dtype=torch.float32,
        )

        scheduler = InferenceNoiseScheduler(
            s_max=scfg.s_max,
            s_min=scfg.s_min,
            rho=scfg.rho,
            sigma_data=self.cfg.model.sigma_data,
        )
        noise_schedule = scheduler(N_step=scfg.n_steps, device=device, dtype=torch.float32)

        if static_cache is None:
            static_cache = self.diffusion_module.prepare_static_cache(
                input_feature_dict=input_feature_dict,
                z_trunk=z_trunk,
                inplace_safe=True,
            )

        gen = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed))

        chunk = n_samples if (sample_chunk_size is None or sample_chunk_size <= 0) else sample_chunk_size
        chunks_out: list[torch.Tensor] = []

        remaining = n_samples
        while remaining > 0:
            S = min(chunk, remaining)
            remaining -= S

            # Initialize target frames from Gaussian prior N(0, sigma_0^2 I), pin observed frames
            x_l = noise_schedule[0] * torch.randn(
                (S, L, A, 3), device=device, dtype=torch.float32, generator=gen
            )
            x_cond_exp = x_cond_centered.unsqueeze(0).expand(S, L, A, 3)
            x_l = torch.where(cond_mask[None, :, None, None], x_cond_exp, x_l)

            for c_tau_last, c_tau in zip(noise_schedule[:-1], noise_schedule[1:]):
                gamma = float(scfg.gamma0) if float(c_tau.item()) > float(scfg.gamma_min) else 0.0
                t_hat_val = c_tau_last * (1.0 + gamma)
                delta_sigma = torch.sqrt((t_hat_val**2 - c_tau_last**2).clamp(min=0.0))

                # Add stochastic churn ONLY to target frames
                eps = torch.randn(
                    (S, L, A, 3), device=device, dtype=torch.float32, generator=gen
                )
                x_noisy_target = x_l + float(scfg.noise_scale_lambda) * delta_sigma * eps
                x_noisy = torch.where(
                    cond_mask[None, :, None, None], x_cond_exp, x_noisy_target
                )

                # Per-(S, L, N) heterogeneous noise tensor: near-clean on observed, t_hat on targets
                sigma_res = torch.where(
                    cond_mask[None, :, None].expand(S, L, N),
                    torch.full(
                        (S, L, N),
                        float(scfg.cond_noise_sigma),
                        device=device,
                        dtype=torch.float32,
                    ),
                    torch.full(
                        (S, L, N),
                        float(t_hat_val.item()),
                        device=device,
                        dtype=torch.float32,
                    ),
                )

                # Optional global SO(3) rotation per step (shared across all L frames, inverted after!)
                if scfg.random_step_rotation:
                    R_step = sample_uniform_so3(
                        batch_shape=(S,), device=device, dtype=torch.float32, generator=gen
                    )  # [S, 3, 3]
                    x_in = apply_rotation(x_noisy, R_step[:, None, None, :, :])
                else:
                    R_step = None
                    x_in = x_noisy

                x_den_rot = self.diffusion_module(
                    x_noisy=x_in,
                    sigma_res=sigma_res,
                    frame_times_ns=times_f,
                    input_feature_dict=input_feature_dict,
                    s_inputs=s_inputs,
                    s_trunk=s_trunk,
                    z_trunk=None,
                    pair_z=static_cache["pair_z"],
                    p_lm=static_cache["p_lm"],
                    c_l=static_cache["c_l"],
                    horizon_ns=horizon_ns,
                    dt_ns=dt_ns,
                    inplace_safe=True,
                    return_readout=False,
                )

                if R_step is not None:
                    x_denoised = apply_rotation(
                        x_den_rot, R_step.transpose(-1, -2)[:, None, None, :, :]
                    )
                else:
                    x_denoised = x_den_rot

                # EDM Euler update on target frames; strictly pin observed frames
                t_hat_safe = t_hat_val.clamp(min=1e-6)
                delta = (x_noisy - x_denoised) / t_hat_safe
                dt_step = c_tau - t_hat_val
                x_next_target = x_noisy + float(scfg.step_scale_eta) * dt_step * delta
                x_l = torch.where(
                    target_mask[None, :, None, None], x_next_target, x_cond_exp
                )

            # Restore original frame-0 global translation
            chunks_out.append(x_l + center[None, None, :, :])

        return torch.cat(chunks_out, dim=0)  # [S, L, A, 3]

    @torch.no_grad()
    def sample_trajectory_hierarchical(
        self,
        x0: torch.Tensor,
        total_frames: int,
        dt_ns: float,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        *,
        coarse_stride: int = 25,
        n_samples: int = 1,
        sampler_cfg: Optional[SamplerConfig] = None,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Two-stage hierarchical forecasting-and-interpolation sampler (Appendix C.2).

        Stage 1 (coarse): Given x0, generates coarse anchors spaced by `coarse_stride` frames.
        Stage 2 (fine): For each adjacent coarse anchor pair (a, b), generates intermediate frames
        via endpoint-conditioned denoising.
        """
        device = s_inputs.device
        A = x0.shape[-2]
        x0_f = x0.to(device=device, dtype=torch.float32)

        static_cache = self.diffusion_module.prepare_static_cache(
            input_feature_dict=input_feature_dict, z_trunk=z_trunk, inplace_safe=True
        )

        # Build coarse anchor indices spanning [0, total_frames - 1]
        anchors = list(range(0, total_frames, coarse_stride))
        if anchors[-1] != total_frames - 1:
            anchors.append(total_frames - 1)
        L_coarse = len(anchors)

        x_cond_c = torch.zeros((L_coarse, A, 3), device=device, dtype=torch.float32)
        x_cond_c[0] = x0_f
        cond_mask_c = torch.zeros((L_coarse,), device=device, dtype=torch.bool)
        cond_mask_c[0] = True
        times_c = torch.tensor(
            [idx * dt_ns for idx in anchors], device=device, dtype=torch.float32
        )

        coarse_traj = self.sample_trajectory(
            x_cond=x_cond_c,
            cond_frame_mask=cond_mask_c,
            frame_times_ns=times_c,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            n_samples=n_samples,
            sampler_cfg=sampler_cfg,
            seed=seed,
            static_cache=static_cache,
        )  # [S, L_coarse, A, 3]

        full_traj = torch.zeros(
            (n_samples, total_frames, A, 3), device=device, dtype=torch.float32
        )
        for s_idx in range(n_samples):
            for c_pos, frame_idx in enumerate(anchors):
                full_traj[s_idx, frame_idx] = coarse_traj[s_idx, c_pos]

            # Stage 2: endpoint-conditioned interpolation between adjacent coarse anchors
            for seg_idx in range(L_coarse - 1):
                start_f = anchors[seg_idx]
                end_f = anchors[seg_idx + 1]
                L_seg = end_f - start_f + 1
                if L_seg <= 2:
                    continue
                x_cond_seg = torch.zeros((L_seg, A, 3), device=device, dtype=torch.float32)
                x_cond_seg[0] = full_traj[s_idx, start_f]
                x_cond_seg[-1] = full_traj[s_idx, end_f]
                cond_mask_seg = torch.zeros((L_seg,), device=device, dtype=torch.bool)
                cond_mask_seg[0] = True
                cond_mask_seg[-1] = True
                times_seg = torch.arange(L_seg, device=device, dtype=torch.float32) * dt_ns

                seg_seed = None if seed is None else int(seed) + 1000 * (s_idx + 1) + seg_idx
                seg_out = self.sample_trajectory(
                    x_cond=x_cond_seg,
                    cond_frame_mask=cond_mask_seg,
                    frame_times_ns=times_seg,
                    input_feature_dict=input_feature_dict,
                    s_inputs=s_inputs,
                    s_trunk=s_trunk,
                    z_trunk=z_trunk,
                    n_samples=1,
                    sampler_cfg=sampler_cfg,
                    seed=seg_seed,
                    static_cache=static_cache,
                )[0]  # [L_seg, A, 3]
                full_traj[s_idx, start_f : end_f + 1] = seg_out

        return full_traj

    @torch.no_grad()
    def extract_fingerprint_and_descriptors(
        self,
        x_single: torch.Tensor,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        c1_indices: torch.Tensor,
        c3_indices: torch.Tensor,
        c4_indices: torch.Tensor,
        coord_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Single-conformer inference: dynamics fingerprint H_FP + MD descriptors (Sec. 3 & B.2).

        Uses centered clean conformer without random rotation or coordinate noise.
        """
        device = s_inputs.device
        param_dtype = next(self.diffusion_module.parameters()).dtype
        s_inputs = s_inputs.to(dtype=param_dtype)
        s_trunk = s_trunk.to(dtype=param_dtype)
        z_trunk = z_trunk.to(dtype=param_dtype)
        x = x_single.to(device=device, dtype=torch.float32)  # [A, 3]
        if coord_mask is not None:
            m = coord_mask.to(device=device, dtype=torch.bool)
            center = x[m].mean(dim=0, keepdim=True) if m.any() else torch.zeros((1, 3), device=device)
            x_centered = (x - center) * m.unsqueeze(-1).float()
        else:
            x_centered = x - x.mean(dim=0, keepdim=True)

        h_fp = self.diffusion_module.encode_single_frame(
            x_clean=x_centered,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            single_frame_sigma=self.cfg.data.single_frame_sigma,
            inplace_safe=True,
        )  # [N, c_token]

        # Local orthonormal residue frames R_i from clean conformer
        sc1 = torch.where(c1_indices >= 0, c1_indices, torch.zeros_like(c1_indices)).to(device)
        sc3 = torch.where(c3_indices >= 0, c3_indices, torch.zeros_like(c3_indices)).to(device)
        sc4 = torch.where(c4_indices >= 0, c4_indices, torch.zeros_like(c4_indices)).to(device)
        R_local, R_valid = build_rna_local_frames_torch(
            x_centered[sc1], x_centered[sc3], x_centered[sc4]
        )

        S_local = self.cov_head(h_fp)  # [N, 3, 3]
        Sigma_hat = self.cov_head.recover_global_covariance(S_local, R_local)  # [N, 3, 3]
        rmsf_hat = self.cov_head.rmsf_from_covariance(Sigma_hat)  # [N]
        C_hat = self.coupling_head(h_fp)  # [N, N]
        nmc_hat = self.coupling_head.nmc_from_coupling(C_hat)  # [N, N]

        return {
            "fingerprint": h_fp,
            "log_cov_local": S_local,
            "cov_global": Sigma_hat,
            "rmsf": rmsf_hat,
            "coupling": C_hat,
            "nmc": nmc_hat,
            "local_frame_valid": R_valid,
        }
