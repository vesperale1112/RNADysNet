# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Spatiotemporal Diffusion Module and Heterogeneous Noise Conditioning for RNADynNet.

Preserves 100% of Protenix `DiffusionModule` and `DiffusionConditioning` submodule names
so pretrained weights from `protenix_base_default_v1.0.0.pt` (and `v0.5.0.pt`) load cleanly.
Extends conditioning to per-(frame, residue) heterogeneous noise sigma_{f, i} and optional
zero-initialized continuous time-horizon/interval (H, dt) conditioning, and exposes both
the full spatiotemporal trajectory denoiser D_theta and the truncated single-frame encoder E_theta.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import torch
import torch.nn as nn

from protenix.model.modules.embedders import FourierEmbedding, RelativePositionEncoding
from protenix.model.modules.primitives import LinearNoBias, Transition
from protenix.model.modules.transformer import AtomAttentionDecoder, AtomAttentionEncoder
from protenix.model.triangular.layers import LayerNorm
from protenix.model.utils import expand_at_dim, get_checkpoint_fn

from rnadynnet.model.temporal_attention import SpatioTemporalDiffusionTransformer


class HeterogeneousDiffusionConditioning(nn.Module):
    """Protenix DiffusionConditioning extended to per-(frame, residue) noise & (H, dt) time cond."""

    def __init__(
        self,
        sigma_data: float = 16.0,
        c_z: int = 128,
        c_s: int = 384,
        c_s_inputs: int = 449,
        c_noise_embedding: int = 256,
        use_time_conditioning: bool = True,
        time_cond_hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.sigma_data = float(sigma_data)
        self.c_z = c_z
        self.c_s = c_s
        self.c_s_inputs = c_s_inputs
        self.use_time_conditioning = bool(use_time_conditioning)

        # Exact Protenix DiffusionConditioning submodules (Lines 1-12 of AF3 Alg 21)
        self.relpe = RelativePositionEncoding(c_z=c_z)
        self.layernorm_z = LayerNorm(2 * self.c_z, create_offset=False)
        self.linear_no_bias_z = LinearNoBias(
            in_features=2 * self.c_z, out_features=self.c_z, precision=torch.float32
        )
        self.transition_z1 = Transition(c_in=self.c_z, n=2)
        self.transition_z2 = Transition(c_in=self.c_z, n=2)

        self.layernorm_s = LayerNorm(self.c_s + self.c_s_inputs, create_offset=False)
        self.linear_no_bias_s = LinearNoBias(
            in_features=self.c_s + self.c_s_inputs,
            out_features=self.c_s,
            precision=torch.float32,
        )
        self.fourier_embedding = FourierEmbedding(c=c_noise_embedding)
        self.layernorm_n = LayerNorm(c_noise_embedding, create_offset=False)
        self.linear_no_bias_n = LinearNoBias(
            in_features=c_noise_embedding,
            out_features=self.c_s,
            precision=torch.float32,
        )
        self.transition_s1 = Transition(c_in=self.c_s, n=2)
        self.transition_s2 = Transition(c_in=self.c_s, n=2)

        # Zero-initialized continuous (H, dt) embedding added to single_s during trajectory pass
        if self.use_time_conditioning:
            self.time_cond_mlp = nn.Sequential(
                nn.Linear(2, time_cond_hidden_dim),
                nn.SiLU(),
                nn.Linear(time_cond_hidden_dim, self.c_s),
            )
            nn.init.zeros_(self.time_cond_mlp[-1].weight)
            nn.init.zeros_(self.time_cond_mlp[-1].bias)
        else:
            self.time_cond_mlp = None

        # Fixed log-time standardization buffers (updated from training window distribution)
        self.register_buffer("time_cond_mu_H", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("time_cond_s_H", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("time_cond_mu_dt", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("time_cond_s_dt", torch.tensor(1.0, dtype=torch.float32))

    def set_time_stats(
        self, mu_H: float, s_H: float, mu_dt: float, s_dt: float
    ) -> None:
        self.time_cond_mu_H.fill_(float(mu_H))
        self.time_cond_s_H.fill_(max(float(s_H), 1e-6))
        self.time_cond_mu_dt.fill_(float(mu_dt))
        self.time_cond_s_dt.fill_(max(float(s_dt), 1e-6))

    def prepare_cache(
        self,
        relp_feature: torch.Tensor,
        z_trunk: torch.Tensor,
        inplace_safe: bool = False,
    ) -> torch.Tensor:
        pair_z = torch.cat(tensors=[z_trunk, self.relpe(relp_feature)], dim=-1)
        pair_z = self.linear_no_bias_z(self.layernorm_z(pair_z))
        if inplace_safe:
            pair_z += self.transition_z1(pair_z)
            pair_z += self.transition_z2(pair_z)
        else:
            pair_z = pair_z + self.transition_z1(pair_z)
            pair_z = pair_z + self.transition_z2(pair_z)
        return pair_z

    def forward(
        self,
        t_hat_noise_level: torch.Tensor,
        relp_feature: torch.Tensor,
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: Optional[torch.Tensor],
        pair_z: Optional[torch.Tensor] = None,
        horizon_ns: Optional[torch.Tensor] = None,
        dt_ns: Optional[torch.Tensor] = None,
        inplace_safe: bool = False,
        use_conditioning: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            t_hat_noise_level:
                - [S, L, N] heterogeneous per-(frame, residue) noise scales (RNADynNet), OR
                - [S, L] per-frame noise scales (broadcast across N residues).
            relp_feature: [N, N, c_relp]
            s_inputs: [N, c_s_inputs]
            s_trunk: [N, c_s]
            z_trunk: [N, N, c_z] (can be None if `pair_z` is cached)
            pair_z: Optional precomputed pair_z [N, N, c_z]
            horizon_ns: Optional scalar or [S] physical window horizon H in ns.
            dt_ns: Optional scalar or [S] physical frame spacing dt in ns.

        Returns:
            single_s: [S, L, N, c_s]
            pair_z: [N, N, c_z]
        """
        if not use_conditioning:
            s_trunk = 0.0 * s_trunk
            if z_trunk is not None:
                z_trunk = 0.0 * z_trunk

        if pair_z is None:
            if z_trunk is None:
                raise ValueError("Either z_trunk or cached pair_z must be provided.")
            pair_z = self.prepare_cache(relp_feature, z_trunk, inplace_safe=inplace_safe)
        elif inplace_safe:
            pair_z = pair_z.clone()

        # Base residue single conditioning: [N, c_s]
        base_s = torch.cat(tensors=[s_trunk, s_inputs], dim=-1)
        base_s = self.linear_no_bias_s(self.layernorm_s(base_s))  # [N, c_s]

        # Embed noise scale (supports both [S, L, N] and [S, L])
        sigma_safe = t_hat_noise_level.float().clamp(min=1e-6)
        log_sigma = torch.log(sigma_safe / self.sigma_data) / 4.0
        noise_n = self.fourier_embedding(t_hat_noise_level=log_sigma).to(base_s.dtype)
        noise_emb = self.linear_no_bias_n(self.layernorm_n(noise_n))

        if t_hat_noise_level.ndim == 3:
            # [S, L, N, c_s]
            single_s = base_s.unsqueeze(0).unsqueeze(0) + noise_emb
        elif t_hat_noise_level.ndim == 2:
            # [S, L, 1, c_s]
            single_s = base_s.unsqueeze(0).unsqueeze(0) + noise_emb.unsqueeze(-2)
        else:
            raise ValueError(
                "t_hat_noise_level must have shape [S, L, N] or [S, L], "
                f"got {tuple(t_hat_noise_level.shape)}"
            )

        # Optional zero-initialized continuous (H, dt) time conditioning
        if (
            self.time_cond_mlp is not None
            and horizon_ns is not None
            and dt_ns is not None
        ):
            S = single_s.shape[0]
            h_t = horizon_ns.to(device=single_s.device, dtype=torch.float32).reshape(-1)
            dt_t = dt_ns.to(device=single_s.device, dtype=torch.float32).reshape(-1)
            if h_t.numel() == 1 and S > 1:
                h_t = h_t.expand(S)
            if dt_t.numel() == 1 and S > 1:
                dt_t = dt_t.expand(S)
            h_std = (torch.log(h_t.clamp(min=1e-6)) - self.time_cond_mu_H) / self.time_cond_s_H
            dt_std = (
                torch.log(dt_t.clamp(min=1e-6)) - self.time_cond_mu_dt
            ) / self.time_cond_s_dt
            time_in = torch.stack([h_std, dt_std], dim=-1)  # [S, 2]
            time_emb = self.time_cond_mlp(time_in).to(single_s.dtype)  # [S, c_s]
            single_s = single_s + time_emb[:, None, None, :]

        if inplace_safe:
            single_s += self.transition_s1(single_s)
            single_s += self.transition_s2(single_s)
        else:
            single_s = single_s + self.transition_s1(single_s)
            single_s = single_s + self.transition_s2(single_s)

        return single_s, pair_z


class SpatioTemporalDiffusionModule(nn.Module):
    """RNADynNet shared spatiotemporal diffusion backbone (Protenix-compatible weights)."""

    def __init__(
        self,
        sigma_data: float = 16.0,
        c_atom: int = 128,
        c_atompair: int = 16,
        c_token: int = 768,
        c_s: int = 384,
        c_z: int = 128,
        c_s_inputs: int = 449,
        c_noise_embedding: int = 256,
        atom_encoder: Optional[dict[str, int]] = None,
        transformer: Optional[dict[str, Any]] = None,
        atom_decoder: Optional[dict[str, int]] = None,
        drop_path_rate: float = 0.0,
        blocks_per_ckpt: Optional[int] = 1,
        use_fine_grained_checkpoint: bool = True,
        readout_block: int = 17,
        temporal_heads: int = 16,
        langevin_beta_min: float = 0.1,
        langevin_beta_max: float = 2.0,
        langevin_init_lambda: float = 0.5,
        langevin_init_beta: float = 1.0,
        use_time_conditioning: bool = True,
        time_cond_hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        atom_encoder = atom_encoder or {"n_blocks": 3, "n_heads": 4}
        transformer = transformer or {"n_blocks": 24, "n_heads": 16}
        atom_decoder = atom_decoder or {"n_blocks": 3, "n_heads": 4}

        self.sigma_data = float(sigma_data)
        self.c_atom = c_atom
        self.c_atompair = c_atompair
        self.c_token = c_token
        self.c_s_inputs = c_s_inputs
        self.c_s = c_s
        self.c_z = c_z
        self.blocks_per_ckpt = blocks_per_ckpt
        self.use_fine_grained_checkpoint = use_fine_grained_checkpoint
        self.readout_block = readout_block

        # Exact Protenix DiffusionModule submodule names!
        self.diffusion_conditioning = HeterogeneousDiffusionConditioning(
            sigma_data=self.sigma_data,
            c_z=c_z,
            c_s=c_s,
            c_s_inputs=c_s_inputs,
            c_noise_embedding=c_noise_embedding,
            use_time_conditioning=use_time_conditioning,
            time_cond_hidden_dim=time_cond_hidden_dim,
        )
        self.atom_attention_encoder = AtomAttentionEncoder(
            **atom_encoder,
            c_atom=c_atom,
            c_atompair=c_atompair,
            c_token=c_token,
            has_coords=True,
            c_s=c_s,
            c_z=c_z,
            blocks_per_ckpt=blocks_per_ckpt,
        )
        self.layernorm_s = LayerNorm(c_s, create_offset=False)
        self.linear_no_bias_s = LinearNoBias(
            in_features=c_s,
            out_features=c_token,
            precision=torch.float32,
            initializer="zeros",
        )
        self.diffusion_transformer = SpatioTemporalDiffusionTransformer(
            n_blocks=int(transformer.get("n_blocks", 24)),
            n_heads=int(transformer.get("n_heads", 16)),
            temporal_heads=temporal_heads,
            c_a=c_token,
            c_s=c_s,
            c_z=c_z,
            drop_path_rate=float(transformer.get("drop_path_rate", drop_path_rate)),
            blocks_per_ckpt=blocks_per_ckpt,
            readout_block=readout_block,
            langevin_beta_min=langevin_beta_min,
            langevin_beta_max=langevin_beta_max,
            langevin_init_lambda=langevin_init_lambda,
            langevin_init_beta=langevin_init_beta,
        )
        self.layernorm_a = LayerNorm(c_token, create_offset=False)
        self.atom_attention_decoder = AtomAttentionDecoder(
            **atom_decoder,
            c_token=c_token,
            c_atom=c_atom,
            c_atompair=c_atompair,
            blocks_per_ckpt=blocks_per_ckpt,
        )
        self.normalize = LayerNorm(c_z, create_offset=False, create_scale=False)

    def prepare_static_cache(
        self,
        input_feature_dict: dict[str, Any],
        z_trunk: torch.Tensor,
        inplace_safe: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Precompute pair_z, p_lm, and c_l shared across all denoising steps of one RNA."""
        pair_z = self.diffusion_conditioning.prepare_cache(
            relp_feature=input_feature_dict["relp"],
            z_trunk=z_trunk,
            inplace_safe=inplace_safe,
        )
        z_exp = expand_at_dim(pair_z, dim=-4, n=1)  # [1, N, N, c_z]
        p_lm, c_l = self.atom_attention_encoder.prepare_cache(
            ref_pos=input_feature_dict["ref_pos"],
            ref_charge=input_feature_dict["ref_charge"],
            ref_mask=input_feature_dict["ref_mask"],
            ref_element=input_feature_dict["ref_element"],
            ref_atom_name_chars=input_feature_dict["ref_atom_name_chars"],
            atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
            d_lm=input_feature_dict["d_lm"],
            v_lm=input_feature_dict["v_lm"],
            pad_info=input_feature_dict["pad_info"],
            r_l=True,
            z=z_exp,
            inplace_safe=inplace_safe,
        )
        return {"pair_z": pair_z, "p_lm": p_lm, "c_l": c_l}

    def _expand_sigma_to_atoms(
        self,
        sigma_res: torch.Tensor,
        atom_to_token_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Map per-(S, L, N) or per-(S, L) noise scales to per-(S, L, A) atom noise."""
        if sigma_res.ndim == 3:
            return sigma_res[..., atom_to_token_idx]  # [S, L, A]
        if sigma_res.ndim == 2:
            A = int(atom_to_token_idx.shape[-1])
            return sigma_res.unsqueeze(-1).expand(*sigma_res.shape, A)
        raise ValueError(
            f"sigma_res must have shape [S, L, N] or [S, L], got {tuple(sigma_res.shape)}"
        )

    def f_forward(
        self,
        r_noisy: torch.Tensor,
        sigma_res: torch.Tensor,
        frame_times_ns: torch.Tensor,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: Optional[torch.Tensor],
        pair_z: Optional[torch.Tensor] = None,
        p_lm: Optional[torch.Tensor] = None,
        c_l: Optional[torch.Tensor] = None,
        horizon_ns: Optional[torch.Tensor] = None,
        dt_ns: Optional[torch.Tensor] = None,
        frame_mask: Optional[torch.Tensor] = None,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        use_conditioning: bool = True,
        stop_at_readout: bool = False,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        """Raw spatiotemporal denoiser network F_theta(c_in * x, c_noise(sigma), H, dt).

        Args:
            r_noisy: [S, L, A, 3] EDM-scaled coordinates.
            sigma_res: [S, L, N] or [S, L] noise levels.
            frame_times_ns: [L] or [S, L] physical timestamps in nanoseconds.

        Returns:
            r_update: [S, L, A, 3] (or None when `stop_at_readout=True`)
            h_readout: [S, L, N, c_token] affine-free LayerNormed states at Block `readout_block`.
        """
        S, L, A, _ = r_noisy.shape
        N = s_inputs.shape[-2]
        SL = S * L

        blocks_per_ckpt = self.blocks_per_ckpt if torch.is_grad_enabled() else None

        # 1. Diffusion conditioning -> s_single [S, L, N, c_s], z_pair [N, N, c_z]
        if blocks_per_ckpt:
            checkpoint_fn = get_checkpoint_fn()
            s_single, z_pair = checkpoint_fn(
                self.diffusion_conditioning,
                sigma_res,
                input_feature_dict["relp"],
                s_inputs,
                s_trunk,
                z_trunk,
                pair_z,
                horizon_ns,
                dt_ns,
                inplace_safe,
                use_conditioning,
            )
        else:
            s_single, z_pair = self.diffusion_conditioning(
                t_hat_noise_level=sigma_res,
                relp_feature=input_feature_dict["relp"],
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                pair_z=pair_z,
                horizon_ns=horizon_ns,
                dt_ns=dt_ns,
                inplace_safe=inplace_safe,
                use_conditioning=use_conditioning,
            )

        # 2. Sequence-local AtomAttentionEncoder across flattened (S*L) frames
        r_flat = r_noisy.reshape(SL, A, 3)
        s_trunk_exp = expand_at_dim(s_trunk, dim=-3, n=1)  # [1, N, c_s]
        z_pair_exp = expand_at_dim(z_pair, dim=-4, n=1)  # [1, N, N, c_z]

        if blocks_per_ckpt and self.use_fine_grained_checkpoint:
            checkpoint_fn = get_checkpoint_fn()
            a_token_flat, q_skip, c_skip, p_skip = checkpoint_fn(
                self.atom_attention_encoder,
                input_feature_dict["atom_to_token_idx"],
                input_feature_dict["ref_pos"],
                input_feature_dict["ref_charge"],
                input_feature_dict["ref_mask"],
                input_feature_dict["ref_atom_name_chars"],
                input_feature_dict["ref_element"],
                input_feature_dict["d_lm"],
                input_feature_dict["v_lm"],
                input_feature_dict["pad_info"],
                r_flat,
                s_trunk_exp,
                z_pair_exp,
                p_lm,
                c_l,
                inplace_safe,
                chunk_size,
            )
        else:
            a_token_flat, q_skip, c_skip, p_skip = self.atom_attention_encoder(
                input_feature_dict["atom_to_token_idx"],
                input_feature_dict["ref_pos"],
                input_feature_dict["ref_charge"],
                input_feature_dict["ref_mask"],
                input_feature_dict["ref_atom_name_chars"],
                input_feature_dict["ref_element"],
                input_feature_dict["d_lm"],
                input_feature_dict["v_lm"],
                input_feature_dict["pad_info"],
                r_l=r_flat,
                s=s_trunk_exp,
                z=z_pair_exp,
                p_lm=p_lm,
                c_l=c_l,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )

        # Reshape to [S, L, N, c_token] and add single conditioning (AF3 Alg 20 Line 4)
        a_token = a_token_flat.reshape(S, L, N, self.c_token).to(dtype=torch.float32)
        s_cond_proj = self.linear_no_bias_s(self.layernorm_s(s_single))
        a_token = a_token + s_cond_proj

        # Pair bias tensor broadcasts cleanly across [S, L]
        z_4d = z_pair.to(dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, N, N, c_z]

        # 3. 24-layer SpatioTemporalDiffusionTransformer (or truncated at Block 17)
        a_out, h_readout = self.diffusion_transformer(
            a=a_token,
            s=s_single.to(dtype=torch.float32),
            z=z_4d,
            frame_times_ns=frame_times_ns,
            frame_mask=frame_mask,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            stop_at_readout=stop_at_readout,
        )

        if stop_at_readout:
            return None, h_readout

        assert a_out is not None
        a_out = self.layernorm_a(a_out)
        a_out_flat = a_out.reshape(SL, N, self.c_token)

        # 4. Sequence-local AtomAttentionDecoder across flattened (S*L) frames
        if blocks_per_ckpt and self.use_fine_grained_checkpoint:
            checkpoint_fn = get_checkpoint_fn()
            r_update_flat = checkpoint_fn(
                self.atom_attention_decoder,
                input_feature_dict["atom_to_token_idx"],
                a_out_flat,
                q_skip,
                c_skip,
                p_skip,
                inplace_safe,
                chunk_size,
            )
        else:
            r_update_flat = self.atom_attention_decoder(
                atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
                a=a_out_flat,
                q_skip=q_skip,
                c_skip=c_skip,
                p_skip=p_skip,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )

        r_update = r_update_flat.reshape(S, L, A, 3)
        return r_update, h_readout

    def forward(
        self,
        x_noisy: torch.Tensor,
        sigma_res: torch.Tensor,
        frame_times_ns: torch.Tensor,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: Optional[torch.Tensor],
        pair_z: Optional[torch.Tensor] = None,
        p_lm: Optional[torch.Tensor] = None,
        c_l: Optional[torch.Tensor] = None,
        horizon_ns: Optional[torch.Tensor] = None,
        dt_ns: Optional[torch.Tensor] = None,
        frame_mask: Optional[torch.Tensor] = None,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        use_conditioning: bool = True,
        return_readout: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """One EDM denoising step on a multi-frame trajectory [S, L, A, 3] (or [L, A, 3]).

        Computes EDM preconditioning (c_in, c_skip, c_out) strictly in FP32 to prevent
        BF16 quantization amplification on near-clean conditioning frames.
        """
        squeeze_s = False
        if x_noisy.ndim == 3:
            x_noisy = x_noisy.unsqueeze(0)  # [1, L, A, 3]
            sigma_res = sigma_res.unsqueeze(0)  # [1, L, N] or [1, L]
            squeeze_s = True

        # Per-atom noise scale [S, L, A] in FP32
        sigma_atom = self._expand_sigma_to_atoms(
            sigma_res.float(), input_feature_dict["atom_to_token_idx"]
        )
        x_noisy_fp32 = x_noisy.float()

        # EDM c_in = 1 / sqrt(sigma_data^2 + sigma^2)
        c_in = torch.rsqrt(self.sigma_data**2 + sigma_atom**2).unsqueeze(-1)
        r_noisy = (c_in * x_noisy_fp32).to(dtype=s_inputs.dtype)

        r_update, h_readout = self.f_forward(
            r_noisy=r_noisy,
            sigma_res=sigma_res,
            frame_times_ns=frame_times_ns,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_z=pair_z,
            p_lm=p_lm,
            c_l=c_l,
            horizon_ns=horizon_ns,
            dt_ns=dt_ns,
            frame_mask=frame_mask,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            use_conditioning=use_conditioning,
            stop_at_readout=False,
        )
        assert r_update is not None

        # EDM output skip connection strictly in FP32:
        #   D = c_skip * x_noisy + c_out * r_update
        s_ratio = (sigma_atom / self.sigma_data).unsqueeze(-1)  # [S, L, A, 1]
        c_skip = 1.0 / (1.0 + s_ratio**2)
        c_out = sigma_atom.unsqueeze(-1) * torch.rsqrt(1.0 + s_ratio**2)
        x_denoised = c_skip * x_noisy_fp32 + c_out * r_update.float()

        if squeeze_s:
            x_denoised = x_denoised.squeeze(0)
            h_readout = h_readout.squeeze(0)

        if return_readout:
            return x_denoised, h_readout
        return x_denoised

    def encode_single_frame(
        self,
        x_clean: torch.Tensor,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: Optional[torch.Tensor],
        pair_z: Optional[torch.Tensor] = None,
        p_lm: Optional[torch.Tensor] = None,
        c_l: Optional[torch.Tensor] = None,
        single_frame_sigma: float = 0.0064,
        inplace_safe: bool = False,
        chunk_size: Optional[int] = None,
        use_conditioning: bool = True,
    ) -> torch.Tensor:
        """Shared single-conformer encoder E_theta(x) truncated at Block `readout_block`.

        Requires neither H nor dt (Sec. 3.1 & B.2). Receives clean centered coordinates
        with zero coordinate jitter and minimal EDM clean scale `single_frame_sigma`.

        Args:
            x_clean: [A, 3] or [S, A, 3] clean conformer coordinates.

        Returns:
            h_fp: [N, c_token] or [S, N, c_token] affine-free LayerNormed dynamics fingerprints.
        """
        squeeze_s = False
        if x_clean.ndim == 2:
            x_clean = x_clean.unsqueeze(0)  # [1, A, 3]
            squeeze_s = True

        S, A, _ = x_clean.shape
        N = s_inputs.shape[-2]
        device = x_clean.device

        x_in = x_clean.unsqueeze(1)  # [S, 1, A, 3]
        sigma_res = torch.full(
            (S, 1, N), float(single_frame_sigma), device=device, dtype=torch.float32
        )
        c_in = (self.sigma_data**2 + float(single_frame_sigma) ** 2) ** -0.5
        r_in = (x_in.float() * c_in).to(dtype=s_inputs.dtype)
        frame_times_ns = torch.zeros((1,), device=device, dtype=torch.float32)

        _, h_readout = self.f_forward(
            r_noisy=r_in,
            sigma_res=sigma_res,
            frame_times_ns=frame_times_ns,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_z=pair_z,
            p_lm=p_lm,
            c_l=c_l,
            horizon_ns=None,
            dt_ns=None,
            frame_mask=None,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
            use_conditioning=use_conditioning,
            stop_at_readout=True,
        )
        # h_readout: [S, 1, N, c_token] -> [S, N, c_token]
        h_fp = h_readout.squeeze(1)
        if squeeze_s:
            h_fp = h_fp.squeeze(0)
        return h_fp
