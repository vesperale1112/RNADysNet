# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""SE(3) alignment, local RNA residue frames, SPD matrix ops, and geometry checks.

Implements exact conventions from RNADynNet (arXiv:2610.03712):
- Proper-rotation (det=+1, no reflection) Kabsch rigid alignment on C1' atoms.
- Uniform SO(3) rotation sampling via QR / Haar measure (PyTorch-native, no scipy).
- Clean-anchor local orthonormal frames R_i^(J) from (C1'->C3', orth(C1'->C4'), cross).
- Eigenvalue-floored symmetric matrix logarithm & exponential for 3x3 covariances.
- Signed volume calculation for ribose sugar-chirality checks.
- Bond-length deviations, O3'-P linkage deviations, and 1-4+ heavy-atom clashes.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# NumPy geometry helpers (used in offline preprocessing & evaluation)
# ---------------------------------------------------------------------------


def kabsch_rotation_np(
    mobile: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute proper rotation R (det=+1) and centroids aligning mobile onto target.

    Finds R in SO(3) minimizing sum_i ||(mobile_i - mu_m) @ R.T - (target_i - mu_t)||^2.

    Args:
        mobile: [M, 3] source coordinates.
        target: [M, 3] reference coordinates.
        mask: Optional [M] boolean/float validity mask.

    Returns:
        R: [3, 3] proper rotation matrix (det(R) = +1).
        mu_m: [3] centroid of valid mobile points.
        mu_t: [3] centroid of valid target points.
    """
    mobile = np.asarray(mobile, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        mobile_v = mobile[m]
        target_v = target[m]
    else:
        mobile_v = mobile
        target_v = target

    if mobile_v.shape[0] < 3:
        mu_m = mobile_v.mean(axis=0) if mobile_v.shape[0] > 0 else np.zeros(3, dtype=np.float64)
        mu_t = target_v.mean(axis=0) if target_v.shape[0] > 0 else np.zeros(3, dtype=np.float64)
        return np.eye(3, dtype=np.float64), mu_m, mu_t

    mu_m = mobile_v.mean(axis=0)
    mu_t = target_v.mean(axis=0)
    P = mobile_v - mu_m
    Q = target_v - mu_t
    H = P.T @ Q  # [3, 3]
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    R = Vt.T @ D @ U.T
    return R, mu_m, mu_t


def align_coords_by_markers_np(
    coords: np.ndarray,
    ref_markers: np.ndarray,
    mobile_markers: np.ndarray,
    marker_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align all-atom coordinates [A, 3] using Kabsch fit on marker atoms (e.g., C1').

    Returns:
        aligned_coords: [A, 3] float32.
        R: [3, 3] float64 proper rotation applied (p -> (p - mu_m) @ R.T + mu_t).
    """
    R, mu_m, mu_t = kabsch_rotation_np(mobile_markers, ref_markers, mask=marker_mask)
    aligned = (np.asarray(coords, dtype=np.float64) - mu_m) @ R.T + mu_t
    return aligned.astype(np.float32), R


def align_trajectory_to_frame0_np(
    coords: np.ndarray,
    coord_mask: np.ndarray,
    marker_indices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rigidly align every frame in a [T, A, 3] trajectory to frame 0 using C1' markers.

    Args:
        coords: [T, A, 3] coordinates.
        coord_mask: [T, A] boolean mask of resolved atoms.
        marker_indices: [N] atom indices of C1' markers (-1 for missing).

    Returns:
        aligned_coords: [T, A, 3] float32 aligned to frame 0.
        rotations: [T, 3, 3] float64 proper rotations applied per frame.
    """
    T = coords.shape[0]
    aligned = np.empty_like(coords, dtype=np.float32)
    rotations = np.zeros((T, 3, 3), dtype=np.float64)

    valid_marker = marker_indices >= 0
    safe_idx = np.where(valid_marker, marker_indices, 0)
    ref_markers = coords[0, safe_idx]
    ref_mask = valid_marker & coord_mask[0, safe_idx].astype(bool)

    aligned[0] = coords[0].astype(np.float32)
    rotations[0] = np.eye(3, dtype=np.float64)

    for f in range(1, T):
        mob_markers = coords[f, safe_idx]
        m = ref_mask & coord_mask[f, safe_idx].astype(bool)
        aligned[f], rotations[f] = align_coords_by_markers_np(
            coords[f], ref_markers, mob_markers, marker_mask=m
        )
    return aligned, rotations


def build_rna_local_frames_np(
    pos_c1: np.ndarray,
    pos_c3: np.ndarray,
    pos_c4: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build clean-anchor orthonormal residue frames R_i^(J) (Appendix B.4).

    First axis: unit(C3' - C1')
    Second axis: unit(orth_{e1}(C4' - C1'))
    Third axis: e1 x e2
    Columns of R_i are [e1, e2, e3], so v_local = R_i.T @ v_global.

    Args:
        pos_c1, pos_c3, pos_c4: [N, 3] coordinates.
        valid_mask: Optional [N] boolean mask.

    Returns:
        R: [N, 3, 3] float64 orthonormal frames (identity where invalid).
        frame_valid: [N] bool indicating non-degenerate orthonormal frames.
    """
    pos_c1 = np.asarray(pos_c1, dtype=np.float64)
    pos_c3 = np.asarray(pos_c3, dtype=np.float64)
    pos_c4 = np.asarray(pos_c4, dtype=np.float64)
    N = pos_c1.shape[0]

    v1 = pos_c3 - pos_c1
    n1 = np.linalg.norm(v1, axis=-1, keepdims=True)
    ok1 = (n1[..., 0] > eps) & np.isfinite(v1).all(axis=-1)
    e1 = np.where(ok1[..., None], v1 / np.maximum(n1, eps), np.array([1.0, 0.0, 0.0]))

    v2 = pos_c4 - pos_c1
    proj = np.sum(v2 * e1, axis=-1, keepdims=True) * e1
    v2_orth = v2 - proj
    n2 = np.linalg.norm(v2_orth, axis=-1, keepdims=True)
    ok2 = (n2[..., 0] > eps) & np.isfinite(v2_orth).all(axis=-1)
    e2 = np.where(ok2[..., None], v2_orth / np.maximum(n2, eps), np.array([0.0, 1.0, 0.0]))

    e3 = np.cross(e1, e2)
    n3 = np.linalg.norm(e3, axis=-1, keepdims=True)
    ok3 = (n3[..., 0] > eps) & np.isfinite(e3).all(axis=-1)
    e3 = np.where(ok3[..., None], e3 / np.maximum(n3, eps), np.array([0.0, 0.0, 1.0]))

    frame_valid = ok1 & ok2 & ok3
    if valid_mask is not None:
        frame_valid = frame_valid & np.asarray(valid_mask, dtype=bool)

    R = np.stack([e1, e2, e3], axis=-1)  # [N, 3, 3]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (N, 3, 3))
    R = np.where(frame_valid[:, None, None], R, eye)
    return R, frame_valid


def compute_pg_targets_np(
    coords: np.ndarray,
    coord_mask: np.ndarray,
    c1_indices: np.ndarray,
    n_ref_frames: int = 101,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Compute exact MD-derived Physical Grounding targets (Sec. 3.2 & Appendix B.4).

    Selects up to `n_ref_frames` (101) evenly-spaced frames spanning the trajectory,
    aligns all reference frames to frame 0 by C1' proper-rotation Kabsch fit,
    computes population residue covariance Sigma_i [N, 3, 3] (in A^2),
    RMSF_i [N], motion coupling C_ij [N, N], and normalized motion coupling rho_ij [N, N].
    """
    T = coords.shape[0]
    N = len(c1_indices)
    ref_indices = np.linspace(0, T - 1, min(n_ref_frames, T), dtype=np.int64)
    # Remove any duplicate indices if T < n_ref_frames
    ref_indices = np.unique(ref_indices)

    valid_c1 = c1_indices >= 0
    safe_c1 = np.where(valid_c1, c1_indices, 0)

    # Extract C1' positions on reference frames: [K, N, 3]
    c1_ref_raw = coords[ref_indices][:, safe_c1, :].astype(np.float64)
    c1_mask_ref = valid_c1[None, :] & coord_mask[ref_indices][:, safe_c1].astype(bool)

    # Residue is valid for PG if its C1' is resolved across all reference frames
    res_valid = c1_mask_ref.all(axis=0)  # [N]

    K = len(ref_indices)
    c1_aligned = np.zeros((K, N, 3), dtype=np.float64)
    c1_aligned[0] = c1_ref_raw[0]
    target_f0 = c1_ref_raw[0]
    for k in range(1, K):
        R, mu_m, mu_t = kabsch_rotation_np(c1_ref_raw[k], target_f0, mask=res_valid)
        c1_aligned[k] = (c1_ref_raw[k] - mu_m) @ R.T + mu_t

    # Mean-centered displacements delta r_i(k) = r_i(k) - <r_i>
    mean_r = c1_aligned.mean(axis=0, keepdims=True)  # [1, N, 3]
    dr = c1_aligned - mean_r  # [K, N, 3]
    dr[:, ~res_valid, :] = 0.0

    # Population covariance Sigma_i = <dr_i dr_i^T> in A^2: [N, 3, 3]
    cov_global = np.einsum("kni,knj->nij", dr, dr) / float(K)
    # Symmetrize explicitly
    cov_global = 0.5 * (cov_global + np.swapaxes(cov_global, -1, -2))

    # RMSF_i = sqrt(tr(Sigma_i))
    trace_cov = np.einsum("nii->n", cov_global)
    rmsf = np.sqrt(np.maximum(trace_cov, 0.0))

    # Motion coupling C_ij = <dr_i^T dr_j>: [N, N]
    coupling = np.einsum("kni,kmi->nm", dr, dr) / float(K)
    coupling = 0.5 * (coupling + coupling.T)

    # Normalized motion coupling rho_ij = C_ij / sqrt(C_ii C_jj)
    diag = np.maximum(np.diag(coupling), eps)
    denom = np.sqrt(diag[:, None] * diag[None, :])
    nmc = np.clip(coupling / np.maximum(denom, eps), -1.0, 1.0)
    nmc[~res_valid, :] = 0.0
    nmc[:, ~res_valid] = 0.0
    np.fill_diagonal(nmc, np.where(res_valid, 1.0, 0.0))

    return {
        "cov_global": cov_global.astype(np.float32),
        "rmsf": rmsf.astype(np.float32),
        "coupling": coupling.astype(np.float32),
        "nmc": nmc.astype(np.float32),
        "pg_valid_mask": res_valid.astype(np.bool_),
        "pg_ref_frame_indices": ref_indices.astype(np.int64),
    }


def sym3x3_log_np(
    cov_local: np.ndarray,
    scale_s0: float = 1.0,
    eig_floor: float = 1e-4,
) -> np.ndarray:
    """Compute matrix logarithm log(Sigma_loc / s0) after eigenvalue flooring (Sec. B.4).

    Args:
        cov_local: [..., 3, 3] symmetric covariance matrices in A^2.
        scale_s0: Reference variance scale s0 (default 1.0 A^2).
        eig_floor: Minimum eigenvalue floor before taking log.

    Returns:
        log_cov: [..., 3, 3] float32 symmetric matrix logarithm.
    """
    mat = np.asarray(cov_local, dtype=np.float64) / float(scale_s0)
    mat = 0.5 * (mat + np.swapaxes(mat, -1, -2))
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals_clamped = np.maximum(eigvals, eig_floor)
    log_eigs = np.log(eigvals_clamped)
    log_mat = np.einsum("...ij,...j,...kj->...ik", eigvecs, log_eigs, eigvecs)
    log_mat = 0.5 * (log_mat + np.swapaxes(log_mat, -1, -2))
    return log_mat.astype(np.float32)


def project_spd_3x3_np(mat: np.ndarray, eig_floor: float = 1e-6) -> np.ndarray:
    """Symmetrize and project 3x3 matrices to symmetric positive definite."""
    mat = np.asarray(mat, dtype=np.float64)
    mat = 0.5 * (mat + np.swapaxes(mat, -1, -2))
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.maximum(eigvals, eig_floor)
    out = np.einsum("...ij,...j,...kj->...ik", eigvecs, eigvals, eigvecs)
    return 0.5 * (out + np.swapaxes(out, -1, -2))


def chiral_signed_volumes_np(
    coords: np.ndarray,
    chiral_quads: np.ndarray,
) -> np.ndarray:
    """Compute signed volumes ((x1-x0) x (x2-x0)) . (x3-x0) for stereocenter quads.

    Args:
        coords: [..., A, 3] atomic coordinates.
        chiral_quads: [K, 4] atom indices (center, n1, n2, n3).

    Returns:
        signed_volumes: [..., K] float64.
    """
    if chiral_quads.shape[0] == 0:
        return np.zeros(coords.shape[:-2] + (0,), dtype=np.float64)
    c = coords[..., chiral_quads[:, 0], :].astype(np.float64)
    v1 = coords[..., chiral_quads[:, 1], :].astype(np.float64) - c
    v2 = coords[..., chiral_quads[:, 2], :].astype(np.float64) - c
    v3 = coords[..., chiral_quads[:, 3], :].astype(np.float64) - c
    return np.einsum("...i,...i->...", np.cross(v1, v2), v3)


# ---------------------------------------------------------------------------
# PyTorch geometry helpers (used in training & differentiable inference)
# ---------------------------------------------------------------------------


def sample_uniform_so3(
    batch_shape: Tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample uniformly distributed proper rotation matrices from SO(3) (Haar measure).

    Uses unit quaternion sampling: q ~ N(0, I_4), u = q / ||q|| -> R(u) in SO(3).
    Strictly proper (det = +1) and PyTorch-native without CPU-GPU sync.
    """
    q = torch.randn(
        (*batch_shape, 4), device=device, dtype=torch.float32, generator=generator
    )
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    w, x, y, z = q.unbind(dim=-1)

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    R = torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )
    return R.to(dtype=dtype)


def apply_rotation(coords: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Apply rotation matrix R [..., 3, 3] to coordinates [..., 3] as x @ R^T (FP32 safe)."""
    orig_dtype = coords.dtype
    out = torch.einsum("...j,...ij->...i", coords.float(), R.float())
    return out.to(orig_dtype)


def build_rna_local_frames_torch(
    pos_c1: torch.Tensor,
    pos_c3: torch.Tensor,
    pos_c4: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Torch version of clean-anchor orthonormal residue frames R_i (Appendix B.4).

    Args:
        pos_c1, pos_c3, pos_c4: [..., N, 3] coordinates.

    Returns:
        R: [..., N, 3, 3] float32 orthonormal frames (columns are e1, e2, e3).
        valid: [..., N] bool mask of non-degenerate frames.
    """
    c1 = pos_c1.float()
    c3 = pos_c3.float()
    c4 = pos_c4.float()

    v1 = c3 - c1
    n1 = torch.linalg.vector_norm(v1, dim=-1, keepdim=True)
    ok1 = (n1.squeeze(-1) > eps) & torch.isfinite(v1).all(dim=-1)
    e1_default = torch.tensor([1.0, 0.0, 0.0], device=c1.device, dtype=torch.float32)
    e1 = torch.where(ok1.unsqueeze(-1), v1 / n1.clamp(min=eps), e1_default)

    v2 = c4 - c1
    v2_orth = v2 - (v2 * e1).sum(dim=-1, keepdim=True) * e1
    n2 = torch.linalg.vector_norm(v2_orth, dim=-1, keepdim=True)
    ok2 = (n2.squeeze(-1) > eps) & torch.isfinite(v2_orth).all(dim=-1)
    e2_default = torch.tensor([0.0, 1.0, 0.0], device=c1.device, dtype=torch.float32)
    e2 = torch.where(ok2.unsqueeze(-1), v2_orth / n2.clamp(min=eps), e2_default)

    e3 = torch.linalg.cross(e1, e2, dim=-1)
    n3 = torch.linalg.vector_norm(e3, dim=-1, keepdim=True)
    ok3 = (n3.squeeze(-1) > eps) & torch.isfinite(e3).all(dim=-1)
    e3_default = torch.tensor([0.0, 0.0, 1.0], device=c1.device, dtype=torch.float32)
    e3 = torch.where(ok3.unsqueeze(-1), e3 / n3.clamp(min=eps), e3_default)

    valid = ok1 & ok2 & ok3
    R = torch.stack([e1, e2, e3], dim=-1)  # [..., N, 3, 3]
    eye = torch.eye(3, device=c1.device, dtype=torch.float32).expand_as(R)
    R = torch.where(valid[..., None, None], R, eye)
    return R, valid


def unpack_sym3x3(vec6: torch.Tensor) -> torch.Tensor:
    """Unpack 6 independent entries [..., 6] into a symmetric 3x3 matrix [..., 3, 3].

    Ordering: (s00, s11, s22, s01, s02, s12).
    """
    s00, s11, s22, s01, s02, s12 = vec6.unbind(dim=-1)
    row0 = torch.stack([s00, s01, s02], dim=-1)
    row1 = torch.stack([s01, s11, s12], dim=-1)
    row2 = torch.stack([s02, s12, s22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def sym3x3_matrix_exp(S: torch.Tensor, max_clamp: float = 12.0) -> torch.Tensor:
    """Recover symmetric positive-definite 3x3 matrix exp(S) safely in float32."""
    S_sym = 0.5 * (S.float() + S.float().transpose(-1, -2))
    # Clamp eigenvalues via symmetric eigendecomposition for overflow-proof exp
    eigvals, eigvecs = torch.linalg.eigh(S_sym)
    exp_eigs = torch.exp(eigvals.clamp(min=-max_clamp, max=max_clamp))
    out = torch.einsum("...ij,...j,...kj->...ik", eigvecs, exp_eigs, eigvecs)
    return 0.5 * (out + out.transpose(-1, -2))
