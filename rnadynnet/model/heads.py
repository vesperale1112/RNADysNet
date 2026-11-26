# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""RNADynNet representation alignment predictor and physical grounding heads.

Implements exact equations from RNADynNet (arXiv:2610.03712):
- TimeConditionedAlignmentPredictor q_psi (Eq. 8-9, Appendix B.1):
  Standardized log(H), log(dt) -> MLP_time -> zero-initialized FiLM modulation -> residual predictor.
- CovarianceHead f_Sigma (Eq. 6, Sec. 3.2 & B.4):
  Normalized MLP -> 6 independent entries of symmetric 3x3 log-covariance matrix S,
  plus global SPD recovery Sigma_hat = s0 * R @ exp(S) @ R^T and RMSF = sqrt(tr(Sigma_hat)).
- MotionCouplingHead f_C (Eq. 7 & 12, Sec. 3.2 & B.4):
  Normalized residue MLP -> u_i -> symmetric pair features [u_i + u_j; |u_i - u_j|] -> A_C
  -> lower-triangular Cholesky factor L_C = tril(A_C, -1) + diag(softplus(diag(A_C)) + eps_C)
  -> strictly SPD C_hat = L_C @ L_C^T and NMC rho_hat.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rnadynnet.utils.geometry import sym3x3_matrix_exp, unpack_sym3x3


class TimeConditionedAlignmentPredictor(nn.Module):
    """Single-frame-to-trajectory alignment predictor q_psi(h, H, dt) (Eq. 8-9)."""

    def __init__(
        self,
        d_in: int = 768,
        d_hidden: int = 768,
        d_time_hidden: int = 128,
        d_time_embed: int = 128,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden

        # MLP_time: standardized [log H, log dt] -> e_time (Eq. 8)
        self.mlp_time = nn.Sequential(
            nn.Linear(2, d_time_hidden),
            nn.GELU(),
            nn.Linear(d_time_hidden, d_time_embed),
            nn.GELU(),
        )
        # Zero-initialized FiLM projection W_FiLM -> [gamma_time, beta_time] (Eq. 9)
        self.film_proj = nn.Linear(d_time_embed, 2 * d_hidden, bias=False)
        nn.init.zeros_(self.film_proj.weight)

        self.w1 = nn.Linear(d_in, d_hidden, bias=True)
        self.w2 = nn.Linear(d_hidden, d_in, bias=True)

        # Fixed training-window log-time standardization stats (mu_H, s_H, mu_dt, s_dt)
        self.register_buffer("mu_H", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("s_H", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("mu_dt", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("s_dt", torch.tensor(1.0, dtype=torch.float32))

    def set_time_stats(
        self, mu_H: float, s_H: float, mu_dt: float, s_dt: float
    ) -> None:
        self.mu_H.fill_(float(mu_H))
        self.s_H.fill_(max(float(s_H), 1e-6))
        self.mu_dt.fill_(float(mu_dt))
        self.s_dt.fill_(max(float(s_dt), 1e-6))

    def forward(
        self,
        h: torch.Tensor,
        horizon_ns: torch.Tensor,
        dt_ns: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h: [..., N, d_in] single-frame affine-free LayerNormed states h_theta^FP.
            horizon_ns: scalar or [...] window horizon H in ns.
            dt_ns: scalar or [...] frame interval dt in ns.

        Returns:
            pred: [..., N, d_in] predicted trajectory-anchor states.
        """
        h_fp32 = h.float()
        H_val = horizon_ns.to(device=h.device, dtype=torch.float32)
        dt_val = dt_ns.to(device=h.device, dtype=torch.float32)

        h_std = (torch.log(H_val.clamp(min=1e-6)) - self.mu_H) / self.s_H
        dt_std = (torch.log(dt_val.clamp(min=1e-6)) - self.mu_dt) / self.s_dt
        time_vec = torch.stack([h_std, dt_std], dim=-1)  # [..., 2]

        e_time = self.mlp_time(time_vec)  # [..., d_time_embed]
        film = self.film_proj(e_time)  # [..., 2 * d_hidden]
        gamma_time, beta_time = film.chunk(2, dim=-1)

        # Broadcast [..., d_hidden] against h [..., N, d_hidden]
        while gamma_time.ndim < h_fp32.ndim:
            gamma_time = gamma_time.unsqueeze(-2)
            beta_time = beta_time.unsqueeze(-2)

        hidden = self.w1(h_fp32)
        hidden = F.gelu((1.0 + gamma_time) * hidden + beta_time)
        return self.w2(hidden)


class CovarianceHead(nn.Module):
    """Shared physical grounding head f_Sigma predicting 3x3 symmetric log-covariance S (Sec. 3.2 & B.4)."""

    def __init__(
        self,
        d_in: int = 768,
        d_hidden: int = 384,
        scale_s0: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.scale_s0 = float(scale_s0)

        self.norm = nn.LayerNorm(d_in)
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 6),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Predict symmetric 3x3 local log-covariance matrix S [..., N, 3, 3] in FP32."""
        vec6 = self.net(self.norm(h.float()))  # [..., N, 6]
        return unpack_sym3x3(vec6)

    def recover_global_covariance(
        self,
        S_local: torch.Tensor,
        R_local: torch.Tensor,
        scale_s0: float | None = None,
    ) -> torch.Tensor:
        """Recover SPD global covariance Sigma_hat = s0 * R @ exp(S) @ R^T (Sec. 3.2 & B.4)."""
        s0 = self.scale_s0 if scale_s0 is None else float(scale_s0)
        Sigma_loc = s0 * sym3x3_matrix_exp(S_local.float())
        R = R_local.float()
        Sigma_glob = torch.einsum("...ij,...jk,...lk->...il", R, Sigma_loc, R)
        return 0.5 * (Sigma_glob + Sigma_glob.transpose(-1, -2))

    @staticmethod
    def rmsf_from_covariance(Sigma: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Compute per-residue RMSF = sqrt(tr(Sigma_i)) in Angstroms."""
        tr = torch.diagonal(Sigma.float(), dim1=-2, dim2=-1).sum(dim=-1)
        return torch.sqrt(tr.clamp(min=eps))


class MotionCouplingHead(nn.Module):
    """Shared physical grounding head f_C predicting strictly SPD motion coupling C_hat (Eq. 12)."""

    def __init__(
        self,
        d_in: int = 768,
        d_res_hidden: int = 384,
        d_u: int = 128,
        d_pair_hidden: int = 128,
        diag_eps: float = 1e-4,
        pair_row_chunk: int = 256,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_u = d_u
        self.diag_eps = float(diag_eps)
        self.pair_row_chunk = int(pair_row_chunk)

        self.res_norm = nn.LayerNorm(d_in)
        self.res_mlp = nn.Sequential(
            nn.Linear(d_in, d_res_hidden),
            nn.GELU(),
            nn.Linear(d_res_hidden, d_u),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * d_u, d_pair_hidden),
            nn.GELU(),
            nn.Linear(d_pair_hidden, 1),
        )

    def _compute_A_matrix(self, u: torch.Tensor) -> torch.Tensor:
        """Compute scalar pair matrix A_C [..., N, N] from residue embeddings u [..., N, d_u]."""
        N = u.shape[-2]
        if N <= self.pair_row_chunk:
            ui = u.unsqueeze(-2)  # [..., N, 1, d_u]
            uj = u.unsqueeze(-3)  # [..., 1, N, d_u]
            pair_feat = torch.cat([ui + uj, torch.abs(ui - uj)], dim=-1)
            return self.pair_mlp(pair_feat).squeeze(-1)  # [..., N, N]

        # Memory-safe row chunking for long RNAs (N > 256, up to 900 nt)
        rows = []
        uj = u.unsqueeze(-3)  # [..., 1, N, d_u]
        for start in range(0, N, self.pair_row_chunk):
            end = min(start + self.pair_row_chunk, N)
            ui = u[..., start:end, :].unsqueeze(-2)  # [..., chunk, 1, d_u]
            pair_feat = torch.cat([ui + uj, torch.abs(ui - uj)], dim=-1)
            rows.append(self.pair_mlp(pair_feat).squeeze(-1))
        return torch.cat(rows, dim=-2)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Predict strictly SPD motion-coupling matrix C_hat = L_C @ L_C^T [..., N, N] in FP32."""
        u = self.res_mlp(self.res_norm(h.float()))  # [..., N, d_u]
        A_C = self._compute_A_matrix(u).float()  # [..., N, N]

        # Lower-triangular Cholesky factor L_C (Eq. 12):
        #   L_C = tril(A_C, -1) + diag(softplus(diag(A_C)) + eps_C)
        diag_pos = F.softplus(torch.diagonal(A_C, dim1=-2, dim2=-1)) + self.diag_eps
        L_C = torch.tril(A_C, diagonal=-1) + torch.diag_embed(diag_pos)

        C_hat = torch.matmul(L_C, L_C.transpose(-1, -2))
        C_hat = 0.5 * (C_hat + C_hat.transpose(-1, -2))
        return C_hat

    @staticmethod
    def nmc_from_coupling(C: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Derive normalized motion coupling rho_ij = C_ij / sqrt(C_ii C_jj) from C."""
        C_f = C.float()
        diag = torch.diagonal(C_f, dim1=-2, dim2=-1).clamp(min=eps)  # [..., N]
        denom = torch.sqrt(diag.unsqueeze(-1) * diag.unsqueeze(-2) + eps)
        return (C_f / denom).clamp(min=-1.0, max=1.0)
