# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Complete multi-objective loss suite for RNADynNet (Eq. 2, 3, 4, 6, 7, 11 & B.3-B.4).

Implements all 9 terms strictly in FP32:
  1. denoise_loss        (global-frame EDM-weighted coordinate MSE over ALL frames)
  2. smooth_lddt_loss    (AF3 smooth-lDDT with 30 A RNA radius on target frames, sparse/chunked)
  3. rmsf_loss           (per-atom positional RMSF over L-frame window, L >= 3)
  4. rel_rmsf_loss       (inter-token C1' pairwise distance temporal std, L >= 3)
  5. local_rmsf_loss     (within-token atom-pair distance temporal std, L >= 3)
  6. acf_loss            (normalized time-centered positional autocorrelation, lags 1..2, L >= 3)
  7. alignment_loss      (cosine alignment q_psi(h_fp, H, dt) -> sg(norm(h_traj_anchor)))
  8. covariance_loss     (all-9-entry MSE on symmetric 3x3 log-covariance, both FP & traj views)
  9. coupling_loss       (Frobenius pattern + alpha*L1 + beta*off-diag NMC MSE, both FP & traj views)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from rnadynnet.config import LossConfig
from rnadynnet.model.heads import MotionCouplingHead


def _fluctuation_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_type: str,
    huber_beta: float,
) -> torch.Tensor:
    if loss_type == "l1":
        return torch.abs(pred - target)
    if loss_type == "mse":
        return (pred - target) ** 2
    # Default: smooth_l1 (linear for large errors, smooth near zero)
    return F.smooth_l1_loss(pred, target, reduction="none", beta=huber_beta)


class RNADynNetLoss(nn.Module):
    """Multi-objective RNADynNet loss module returning (total_loss, detailed_metrics_dict)."""

    def __init__(self, cfg: LossConfig, sigma_data: float = 16.0) -> None:
        super().__init__()
        self.cfg = cfg
        self.sigma_data = float(sigma_data)

    def denoise_loss(
        self,
        x_pred: torch.Tensor,
        x_true: torch.Tensor,
        coord_mask: torch.Tensor,
        sigma_atom: torch.Tensor,
        is_rna: Optional[torch.Tensor] = None,
        cond_frame_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Global-frame EDM-weighted coordinate MSE (Eq. 3 & Appendix B.3).

        No per-frame Kabsch alignment is fitted; coordinates stay in the rotated window frame.
        Covers all sampled frames (including near-clean conditioning frames), with a safety
        cap `max_edm_weight` to prevent extreme log-normal tail / finite-precision spikes.
        """
        x_p = x_pred.float()
        x_t = x_true.float()
        mask = coord_mask.float()  # [L, A] or [S, L, A]
        sig = sigma_atom.float().clamp(min=1e-4)  # [L, A] or [S, L, A]

        sd2 = self.sigma_data**2
        edm_w = ((sig**2 + sd2) / ((sig**2) * sd2 + self.cfg.eps)).clamp(
            max=self.cfg.max_edm_weight
        )

        if is_rna is not None:
            mol_w = 1.0 + float(self.cfg.weight_rna) * is_rna.float()
            while mol_w.ndim < mask.ndim:
                mol_w = mol_w.unsqueeze(0)
        else:
            mol_w = 1.0 + float(self.cfg.weight_rna)

        sq_err = ((x_p - x_t) ** 2).sum(dim=-1)  # [..., L, A]
        per_frame_num = (sq_err * mask * mol_w * edm_w).sum(dim=-1)  # [..., L]
        per_frame_den = (3.0 * mask.sum(dim=-1)).clamp(min=1.0)
        per_frame_loss = per_frame_num / per_frame_den

        if cond_frame_mask is not None and self.cfg.cond_frame_loss_weight != 1.0:
            fw = torch.where(
                cond_frame_mask.bool(),
                torch.full_like(per_frame_loss, float(self.cfg.cond_frame_loss_weight)),
                torch.ones_like(per_frame_loss),
            )
            loss = (per_frame_loss * fw).sum() / fw.sum().clamp(min=1.0)
        else:
            loss = per_frame_loss.mean()

        return float(self.cfg.alpha_denoise) * loss

    def smooth_lddt_loss(
        self,
        x_pred: torch.Tensor,
        x_true: torch.Tensor,
        coord_mask: torch.Tensor,
        target_frame_mask: torch.Tensor,
    ) -> torch.Tensor:
        """AF3-style smooth-lDDT loss on target frames with 30 A nucleotide inclusion radius.

        Uses exact sparse pair extraction + pair chunking per frame to keep VRAM tiny even
        at crop_size=256 (~5,500 heavy atoms).
        """
        # Normalize to [F, A, 3] over target frames only
        if x_pred.ndim == 3:
            xp = x_pred.unsqueeze(0)
            xt = x_true.unsqueeze(0)
            cm = coord_mask.unsqueeze(0)
            tm = target_frame_mask.unsqueeze(0)
        else:
            xp, xt, cm, tm = x_pred, x_true, coord_mask, target_frame_mask

        xp = xp.float()
        xt = xt.float()
        cm = cm.bool()
        tm = tm.bool()

        S, L, A, _ = xp.shape
        radius = float(self.cfg.lddt_nucleotide_radius)
        chunk_sz = max(1, int(self.cfg.lddt_pair_chunk_size))

        frame_losses: list[torch.Tensor] = []
        for s_idx in range(S):
            for f_idx in range(L):
                if not bool(tm[s_idx, f_idx]):
                    continue
                valid_a = cm[s_idx, f_idx]
                if int(valid_a.sum().item()) < 2:
                    continue

                p_f = xp[s_idx, f_idx]  # [A, 3]
                t_f = xt[s_idx, f_idx]  # [A, 3]

                with torch.no_grad():
                    true_dist = torch.cdist(t_f, t_f)  # [A, A]
                    pair_valid = valid_a[:, None] & valid_a[None, :]
                    eye = torch.eye(A, device=t_f.device, dtype=torch.bool)
                    lddt_mask = pair_valid & (~eye) & (true_dist < radius)
                    idx_i, idx_j = torch.nonzero(lddt_mask, as_tuple=True)
                    if idx_i.numel() == 0:
                        continue
                    d_true_sparse = true_dist[idx_i, idx_j]

                n_pairs = idx_i.numel()
                if n_pairs <= chunk_sz:
                    diff_vec = p_f[idx_i] - p_f[idx_j]
                    d_pred = torch.sqrt((diff_vec * diff_vec).sum(dim=-1) + 1e-12)
                    dd = torch.abs(d_pred - d_true_sparse)
                    score = 0.25 * (
                        torch.sigmoid(0.5 - dd)
                        + torch.sigmoid(1.0 - dd)
                        + torch.sigmoid(2.0 - dd)
                        + torch.sigmoid(4.0 - dd)
                    )
                    lddt_val = score.mean()
                else:
                    total_score = p_f.new_zeros(())
                    for start in range(0, n_pairs, chunk_sz):
                        end = min(start + chunk_sz, n_pairs)
                        ci = idx_i[start:end]
                        cj = idx_j[start:end]
                        diff_vec = p_f[ci] - p_f[cj]
                        d_pred = torch.sqrt((diff_vec * diff_vec).sum(dim=-1) + 1e-12)
                        dd = torch.abs(d_pred - d_true_sparse[start:end])
                        score = 0.25 * (
                            torch.sigmoid(0.5 - dd)
                            + torch.sigmoid(1.0 - dd)
                            + torch.sigmoid(2.0 - dd)
                            + torch.sigmoid(4.0 - dd)
                        )
                        total_score = total_score + score.sum()
                    lddt_val = total_score / float(n_pairs)

                frame_losses.append(1.0 - lddt_val)

        if not frame_losses:
            return x_pred.new_zeros((), dtype=torch.float32)
        return torch.stack(frame_losses).mean()

    def rmsf_loss(
        self,
        x_pred: torch.Tensor,
        x_true: torch.Tensor,
        coord_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Per-atom positional RMSF matching across the L-frame window (L >= 3)."""
        L = x_pred.shape[-3]
        if L < 3:
            return x_pred.new_zeros((), dtype=torch.float32)

        xp = x_pred.float()
        xt = x_true.float()
        valid = coord_mask.bool().all(dim=-2)  # [..., A]
        if not valid.any():
            return x_pred.new_zeros((), dtype=torch.float32)

        dp = xp - xp.mean(dim=-3, keepdim=True)
        dt = xt - xt.mean(dim=-3, keepdim=True)
        rmsf_p = torch.sqrt((dp * dp).sum(dim=-1).mean(dim=-2) + self.cfg.eps)
        rmsf_t = torch.sqrt((dt * dt).sum(dim=-1).mean(dim=-2) + self.cfg.eps)

        err = _fluctuation_error(
            rmsf_p, rmsf_t, self.cfg.fluctuation_loss_type, self.cfg.fluctuation_huber_beta
        )
        m = valid.float()
        return (err * m).sum() / m.sum().clamp(min=1.0)

    def rel_rmsf_loss(
        self,
        x_pred: torch.Tensor,
        x_true: torch.Tensor,
        coord_mask: torch.Tensor,
        c1_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Relative RMSF: temporal std of inter-token C1' pairwise distances (L >= 3)."""
        L = x_pred.shape[-3]
        if L < 3:
            return x_pred.new_zeros((), dtype=torch.float32)

        has_c1 = c1_indices >= 0
        if int(has_c1.sum().item()) < 2:
            return x_pred.new_zeros((), dtype=torch.float32)

        safe_c1 = torch.where(has_c1, c1_indices, torch.zeros_like(c1_indices))
        c1_p = x_pred.float()[..., safe_c1, :]  # [..., L, N, 3]
        c1_t = x_true.float()[..., safe_c1, :]  # [..., L, N, 3]
        valid_tok = has_c1 & coord_mask.bool()[..., safe_c1].all(dim=-2)  # [..., N]

        d_p = torch.cdist(c1_p, c1_p)  # [..., L, N, N]
        d_t = torch.cdist(c1_t, c1_t)  # [..., L, N, N]

        std_p = torch.sqrt(
            ((d_p - d_p.mean(dim=-3, keepdim=True)) ** 2).mean(dim=-3) + self.cfg.eps
        )
        std_t = torch.sqrt(
            ((d_t - d_t.mean(dim=-3, keepdim=True)) ** 2).mean(dim=-3) + self.cfg.eps
        )

        N = safe_c1.shape[0]
        eye = torch.eye(N, device=x_pred.device, dtype=torch.bool)
        pair_mask = (valid_tok.unsqueeze(-1) & valid_tok.unsqueeze(-2)) & (~eye)
        if not pair_mask.any():
            return x_pred.new_zeros((), dtype=torch.float32)

        err = _fluctuation_error(
            std_p, std_t, self.cfg.fluctuation_loss_type, self.cfg.fluctuation_huber_beta
        )
        m = pair_mask.float()
        return (err * m).sum() / m.sum().clamp(min=1.0)

    def local_rmsf_loss(
        self,
        x_pred: torch.Tensor,
        x_true: torch.Tensor,
        coord_mask: torch.Tensor,
        within_token_pairs: torch.Tensor,
    ) -> torch.Tensor:
        """Local RMSF: temporal std of within-token atom-pair distances (L >= 3)."""
        L = x_pred.shape[-3]
        if L < 3 or within_token_pairs.shape[0] == 0:
            return x_pred.new_zeros((), dtype=torch.float32)

        idx_i = within_token_pairs[:, 0]
        idx_j = within_token_pairs[:, 1]

        xp = x_pred.float()
        xt = x_true.float()
        valid_all = coord_mask.bool().all(dim=-2)  # [..., A]
        pair_valid = valid_all[..., idx_i] & valid_all[..., idx_j]  # [..., P]
        if not pair_valid.any():
            return x_pred.new_zeros((), dtype=torch.float32)

        dp_vec = xp[..., idx_i, :] - xp[..., idx_j, :]  # [..., L, P, 3]
        dt_vec = xt[..., idx_i, :] - xt[..., idx_j, :]
        dist_p = torch.sqrt((dp_vec * dp_vec).sum(dim=-1) + 1e-12)  # [..., L, P]
        dist_t = torch.sqrt((dt_vec * dt_vec).sum(dim=-1) + 1e-12)

        std_p = torch.sqrt(
            ((dist_p - dist_p.mean(dim=-2, keepdim=True)) ** 2).mean(dim=-2) + self.cfg.eps
        )
        std_t = torch.sqrt(
            ((dist_t - dist_t.mean(dim=-2, keepdim=True)) ** 2).mean(dim=-2) + self.cfg.eps
        )

        err = _fluctuation_error(
            std_p, std_t, self.cfg.fluctuation_loss_type, self.cfg.fluctuation_huber_beta
        )
        m = pair_valid.float()
        return (err * m).sum() / m.sum().clamp(min=1.0)

    def acf_loss(
        self,
        x_pred: torch.Tensor,
        x_true: torch.Tensor,
        coord_mask: torch.Tensor,
        c1_indices: torch.Tensor,
        c4_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Short-lag normalized time-centered positional autocorrelation loss (L >= 3)."""
        L = x_pred.shape[-3]
        max_lag = min(int(self.cfg.acf_max_lag), L - 2)
        if L < 3 or max_lag < 1:
            return x_pred.new_zeros((), dtype=torch.float32)

        if c4_indices is not None:
            sel = torch.cat([c1_indices, c4_indices], dim=0)
        else:
            sel = c1_indices
        has_sel = sel >= 0
        if not has_sel.any():
            return x_pred.new_zeros((), dtype=torch.float32)

        safe_sel = torch.where(has_sel, sel, torch.zeros_like(sel))
        p_m = x_pred.float()[..., safe_sel, :]  # [..., L, M, 3]
        t_m = x_true.float()[..., safe_sel, :]
        valid_m = has_sel & coord_mask.bool()[..., safe_sel].all(dim=-2)  # [..., M]
        if not valid_m.any():
            return x_pred.new_zeros((), dtype=torch.float32)

        up = p_m - p_m.mean(dim=-3, keepdim=True)
        ut = t_m - t_m.mean(dim=-3, keepdim=True)
        var_p = (up * up).sum(dim=-1).mean(dim=-2) + self.cfg.eps  # [..., M]
        var_t = (ut * ut).sum(dim=-1).mean(dim=-2) + self.cfg.eps

        lag_losses: list[torch.Tensor] = []
        m = valid_m.float()
        m_sum = m.sum().clamp(min=1.0)
        for lag in range(1, max_lag + 1):
            cov_p = (up[..., :-lag, :, :] * up[..., lag:, :, :]).sum(dim=-1).mean(dim=-2)
            cov_t = (ut[..., :-lag, :, :] * ut[..., lag:, :, :]).sum(dim=-1).mean(dim=-2)
            acf_p = (cov_p / var_p).clamp(min=-1.0, max=1.0)
            acf_t = (cov_t / var_t).clamp(min=-1.0, max=1.0)
            lag_err = ((acf_p - acf_t) ** 2 * m).sum() / m_sum
            lag_losses.append(lag_err)

        return torch.stack(lag_losses).mean()

    def alignment_loss(
        self,
        pred_align: torch.Tensor,
        h_traj_anchor: torch.Tensor,
        token_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Single-frame-to-trajectory cosine alignment loss (Eq. 4 & 10)."""
        z_traj = F.normalize(h_traj_anchor.float().detach(), p=2, dim=-1, eps=self.cfg.eps)
        pred_n = F.normalize(pred_align.float(), p=2, dim=-1, eps=self.cfg.eps)
        cos_sim = (pred_n * z_traj).sum(dim=-1)  # [..., N]
        m = token_valid_mask.float()
        return ((1.0 - cos_sim) * m).sum() / m.sum().clamp(min=1.0)

    def covariance_loss(
        self,
        S_fp: torch.Tensor,
        S_traj: torch.Tensor,
        log_cov_local_target: torch.Tensor,
        cov_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """All-9-entry MSE on symmetric 3x3 log-covariance across both FP & traj views (Eq. 6)."""
        target = log_cov_local_target.float().detach()
        m = cov_valid_mask.float()
        denom = m.sum().clamp(min=1.0)

        # Averaging over all 9 entries counts each symmetric off-diagonal entry twice (Sec. B.4)
        err_fp = ((S_fp.float() - target) ** 2).mean(dim=(-1, -2))
        err_traj = ((S_traj.float() - target) ** 2).mean(dim=(-1, -2))
        loss_fp = (err_fp * m).sum() / denom
        loss_traj = (err_traj * m).sum() / denom
        return 0.5 * (loss_fp + loss_traj)

    def _single_view_coupling_loss(
        self,
        C_hat: torch.Tensor,
        C_true: torch.Tensor,
        rho_true: torch.Tensor,
        pg_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Single-view motion coupling loss (Eq. 7 & Appendix B.4)."""
        C_p = C_hat.float()
        C_t = C_true.float().detach()
        rho_t = rho_true.float().detach()

        valid = pg_valid_mask.bool()
        pair_valid = valid.unsqueeze(-1) & valid.unsqueeze(-2)  # [..., N, N]
        pv = pair_valid.float()
        n_pairs = pv.sum(dim=(-1, -2)).clamp(min=1.0)

        # 1. Frobenius cosine pattern term (includes diagonal entries)
        C_p_m = C_p * pv
        C_t_m = C_t * pv
        inner = (C_p_m * C_t_m).sum(dim=(-1, -2))
        norm_p = torch.sqrt((C_p_m * C_p_m).sum(dim=(-1, -2)) + self.cfg.eps)
        norm_t = torch.sqrt((C_t_m * C_t_m).sum(dim=(-1, -2)) + self.cfg.eps)
        pattern_loss = 1.0 - inner / (norm_p * norm_t + self.cfg.eps)

        # 2. Magnitude L1 term (includes diagonal entries)
        mag_loss = torch.abs(C_p_m - C_t_m).sum(dim=(-1, -2)) / n_pairs

        # 3. Off-diagonal NMC MSE term (i != j only)
        N = C_p.shape[-1]
        eye = torch.eye(N, device=C_p.device, dtype=torch.bool)
        off_mask = (pair_valid & (~eye)).float()
        n_off = off_mask.sum(dim=(-1, -2)).clamp(min=1.0)
        rho_p = MotionCouplingHead.nmc_from_coupling(C_p, eps=self.cfg.eps)
        nmc_loss = (((rho_p - rho_t) ** 2) * off_mask).sum(dim=(-1, -2)) / n_off

        total = (
            pattern_loss
            + float(self.cfg.coupling_alpha) * mag_loss
            + float(self.cfg.coupling_beta) * nmc_loss
        )
        return total.mean()

    def coupling_loss(
        self,
        C_hat_fp: torch.Tensor,
        C_hat_traj: torch.Tensor,
        C_true: torch.Tensor,
        rho_true: torch.Tensor,
        pg_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Motion-coupling physical grounding loss averaged over FP and traj views (Eq. 7)."""
        l_fp = self._single_view_coupling_loss(C_hat_fp, C_true, rho_true, pg_valid_mask)
        l_traj = self._single_view_coupling_loss(C_hat_traj, C_true, rho_true, pg_valid_mask)
        return 0.5 * (l_fp + l_traj)

    def forward(
        self,
        *,
        x_pred: torch.Tensor,
        x_true: torch.Tensor,
        coord_mask: torch.Tensor,
        sigma_atom: torch.Tensor,
        is_rna: Optional[torch.Tensor],
        cond_frame_mask: torch.Tensor,
        c1_indices: torch.Tensor,
        c4_indices: Optional[torch.Tensor],
        within_token_pairs: torch.Tensor,
        pred_align: torch.Tensor,
        h_traj_anchor: torch.Tensor,
        token_valid_mask: torch.Tensor,
        S_fp: torch.Tensor,
        S_traj: torch.Tensor,
        log_cov_local_target: torch.Tensor,
        cov_valid_mask: torch.Tensor,
        C_hat_fp: torch.Tensor,
        C_hat_traj: torch.Tensor,
        coupling_target: torch.Tensor,
        nmc_target: torch.Tensor,
        pg_valid_mask: torch.Tensor,
        align_weight: Optional[float] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total RNADynNet objective (Eq. 2 & Eq. 11) and per-term metrics."""
        l_denoise = self.denoise_loss(
            x_pred=x_pred,
            x_true=x_true,
            coord_mask=coord_mask,
            sigma_atom=sigma_atom,
            is_rna=is_rna,
            cond_frame_mask=cond_frame_mask,
        )

        target_frame_mask = ~cond_frame_mask.bool()
        l_slddt = self.smooth_lddt_loss(
            x_pred=x_pred,
            x_true=x_true,
            coord_mask=coord_mask,
            target_frame_mask=target_frame_mask,
        )
        l_rmsf = self.rmsf_loss(x_pred=x_pred, x_true=x_true, coord_mask=coord_mask)
        l_rel_rmsf = self.rel_rmsf_loss(
            x_pred=x_pred,
            x_true=x_true,
            coord_mask=coord_mask,
            c1_indices=c1_indices,
        )
        l_local_rmsf = self.local_rmsf_loss(
            x_pred=x_pred,
            x_true=x_true,
            coord_mask=coord_mask,
            within_token_pairs=within_token_pairs,
        )
        l_acf = self.acf_loss(
            x_pred=x_pred,
            x_true=x_true,
            coord_mask=coord_mask,
            c1_indices=c1_indices,
            c4_indices=c4_indices,
        )

        l_gen = (
            l_denoise
            + float(self.cfg.lambda_smooth_lddt) * l_slddt
            + float(self.cfg.lambda_rmsf) * l_rmsf
            + float(self.cfg.lambda_rel_rmsf) * l_rel_rmsf
            + float(self.cfg.lambda_local_rmsf) * l_local_rmsf
            + float(self.cfg.lambda_acf) * l_acf
        )

        eff_align_w = (
            float(self.cfg.lambda_align) if align_weight is None else float(align_weight)
        )
        l_align = self.alignment_loss(
            pred_align=pred_align,
            h_traj_anchor=h_traj_anchor,
            token_valid_mask=token_valid_mask,
        )

        l_cov = self.covariance_loss(
            S_fp=S_fp,
            S_traj=S_traj,
            log_cov_local_target=log_cov_local_target,
            cov_valid_mask=cov_valid_mask,
        )
        l_coupling = self.coupling_loss(
            C_hat_fp=C_hat_fp,
            C_hat_traj=C_hat_traj,
            C_true=coupling_target,
            rho_true=nmc_target,
            pg_valid_mask=pg_valid_mask,
        )
        l_pg = float(self.cfg.lambda_cov) * l_cov + float(self.cfg.lambda_coupling) * l_coupling

        total_loss = l_gen + eff_align_w * l_align + l_pg

        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_gen": float(l_gen.detach().item()),
            "loss_denoise": float(l_denoise.detach().item()),
            "loss_smooth_lddt": float(l_slddt.detach().item()),
            "loss_rmsf": float(l_rmsf.detach().item()),
            "loss_rel_rmsf": float(l_rel_rmsf.detach().item()),
            "loss_local_rmsf": float(l_local_rmsf.detach().item()),
            "loss_acf": float(l_acf.detach().item()),
            "loss_align": float(l_align.detach().item()),
            "align_weight": eff_align_w,
            "loss_cov": float(l_cov.detach().item()),
            "loss_coupling": float(l_coupling.detach().item()),
            "loss_pg": float(l_pg.detach().item()),
        }
        return total_loss, metrics
