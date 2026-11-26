# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Structure, geometry, and dynamics evaluation metrics for RNADynNet.

Implements:
- Exact USalign invocation (`USalign <pred> <ref> -mol RNA -outfmt 2`) matching RNAConformer.
- CIF prediction export (`protenix.data.utils.save_structure_cif`) and reference PDB export.
- RNADynNet Table 2 geometry metrics (Appendix C.4):
  * Bond MAE (heavy-atom covalent bond-length deviation vs frame 0)
  * O3'-P max deviation (maximum consecutive within-chain linkage deviation vs frame 0)
  * Sugar chirality flip % (C1', C2', C3', C4' signed-volume sign vs frame 0, incl. 0)
  * Non-bonded steric clashes per 1,000 heavy atoms (< 1.5 A, excluding 1-2 and 1-3 pairs)
- RNADynNet Table 3 single-conformer dynamics descriptor metrics (Eq. 13-15 & Appendix C.4):
  * RMSF Pearson r & MAE
  * Covariance RMWD (Eq. 13), Symmetric KL (Eq. 14), and Ellipsoid IoU via Fibonacci
    spherical quadrature (Eq. 15)
  * Normalized Motion Coupling (NMC) upper-triangular Pearson r & MAE
"""

from __future__ import annotations

import copy
import math
import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from rnadynnet.utils.geometry import chiral_signed_volumes_np, project_spd_3x3_np


# ---------------------------------------------------------------------------
# Structure I/O and USalign wrapper (matches RNAConformer contract verbatim)
# ---------------------------------------------------------------------------


def entity_poly_type_rna(atom_array: Any) -> dict[str, str]:
    entity_ids = np.unique(np.asarray(atom_array.label_entity_id).astype(str))
    return {str(eid): "polyribonucleotide" for eid in entity_ids}


def save_prediction_cif(
    path: str | Path,
    coordinate: torch.Tensor | np.ndarray,
    atom_array: Any,
    sample_name: str,
) -> Path:
    """Save predicted coordinates to mmCIF via Protenix `save_structure_cif`."""
    from rnadynnet.data.prepare_rna_data import ensure_protenix_ccd_paths

    ensure_protenix_ccd_paths()
    from protenix.data.utils import save_structure_cif

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    coord_t = (
        coordinate.detach().cpu()
        if isinstance(coordinate, torch.Tensor)
        else torch.as_tensor(coordinate, dtype=torch.float32)
    )
    save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=coord_t,
        output_fpath=str(out_path),
        entity_poly_type=entity_poly_type_rna(atom_array),
        pdb_id=sample_name,
    )
    filtered_path = out_path.with_name(out_path.stem + "_wounresol.cif")
    return filtered_path if filtered_path.is_file() else out_path


def save_structure_pdb(
    path: str | Path,
    coordinate: np.ndarray,
    atom_array: Any,
    coord_mask: Optional[np.ndarray] = None,
) -> Path:
    """Write a clean heavy-atom RNA PDB file for USalign reference / baseline scoring."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    coords = np.asarray(coordinate, dtype=np.float64)
    mask = (
        np.ones(len(atom_array), dtype=bool)
        if coord_mask is None
        else np.asarray(coord_mask, dtype=bool)
    )

    lines: list[str] = []
    serial = 0
    for idx in range(len(atom_array)):
        if not mask[idx]:
            continue
        serial += 1
        atom_name = str(atom_array.atom_name[idx]).strip()
        # Standard PDB 4-char atom name alignment
        aname_fmt = f"{atom_name:<4s}" if len(atom_name) >= 4 else f" {atom_name:<3s}"
        res_name = str(atom_array.res_name[idx]).strip()[:3]
        chain_id = (str(atom_array.chain_id[idx]).strip() or "A")[0]
        res_id = int(atom_array.res_id[idx])
        elem = str(atom_array.element[idx]).strip().upper()[:2]
        x, y, z = coords[idx]
        lines.append(
            f"ATOM  {serial % 100000:5d} {aname_fmt} {res_name:>3s} {chain_id:1s}"
            f"{res_id:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}\n"
        )
    lines.append("END\n")
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path


def run_usalign(
    binary: str | Path,
    prediction: str | Path,
    reference: str | Path,
    timeout: int = 300,
) -> dict[str, float]:
    """Run `USalign <pred> <ref> -mol RNA -outfmt 2` and parse TM-scores and RMSD."""
    result = subprocess.run(
        [
            str(binary),
            str(prediction),
            str(reference),
            "-mol",
            "RNA",
            "-outfmt",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"USalign failed with status {result.returncode}: {detail}")
    for line in result.stdout.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 5:
            fields = line.split()
        if len(fields) >= 5:
            return {
                "tm_prediction_normalized": float(fields[2]),
                "tm_reference_normalized": float(fields[3]),
                "rmsd": float(fields[4]),
            }
    raise RuntimeError(f"USalign produced no parseable metric row for {prediction} vs {reference}.")


# ---------------------------------------------------------------------------
# Trajectory Geometry Diagnostics (RNADynNet Table 2 & Appendix C.4)
# ---------------------------------------------------------------------------


def build_excluded_12_13_pairs(
    bond_pairs: np.ndarray,
    n_atoms: int,
) -> set[tuple[int, int]]:
    """Build set of (i, j) with i < j for directly bonded (1-2) and shared-neighbor (1-3) pairs."""
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    excluded: set[tuple[int, int]] = set()
    for row in bond_pairs:
        i, j = int(row[0]), int(row[1])
        if 0 <= i < n_atoms and 0 <= j < n_atoms and i != j:
            adj[i].append(j)
            adj[j].append(i)
            excluded.add((min(i, j), max(i, j)))
    # Add 1-3 pairs sharing a bonded neighbor
    for center in range(n_atoms):
        nbrs = adj[center]
        k = len(nbrs)
        for p in range(k):
            a = nbrs[p]
            for q in range(p + 1, k):
                b = nbrs[q]
                if a != b:
                    excluded.add((min(a, b), max(a, b)))
    return excluded


def compute_geometry_metrics(
    pred_future_coords: np.ndarray,
    ref_frame0_coords: np.ndarray,
    coord_mask_frame0: np.ndarray,
    bond_pairs: np.ndarray,
    o3p_bond_pairs: np.ndarray,
    chiral_quads: np.ndarray,
    clash_cutoff: float = 1.5,
    excluded_12_13: Optional[set[tuple[int, int]]] = None,
) -> dict[str, float]:
    """Compute RNADynNet Table 2 geometry metrics over future frames `[F_fut, A, 3]`.

    Args:
        pred_future_coords: [F_fut, A, 3] predicted future coordinates.
        ref_frame0_coords: [A, 3] supplied initial conformer (frame 0).
        coord_mask_frame0: [A] boolean mask of resolved atoms in frame 0.
        bond_pairs: [B, 2] heavy-atom covalent bond pairs.
        o3p_bond_pairs: [B_o3p, 2] consecutive within-chain O3'-P pairs.
        chiral_quads: [K, 4] ribose stereocenter quads (center, n1, n2, n3).
    """
    fut = np.asarray(pred_future_coords, dtype=np.float64)
    if fut.ndim == 2:
        fut = fut[None, :, :]
    ref0 = np.asarray(ref_frame0_coords, dtype=np.float64)
    mask0 = np.asarray(coord_mask_frame0, dtype=bool)
    F_fut, A, _ = fut.shape

    # 1. Bond MAE vs frame 0
    bond_mae = 0.0
    if bond_pairs.shape[0] > 0:
        valid_b = mask0[bond_pairs[:, 0]] & mask0[bond_pairs[:, 1]]
        bp = bond_pairs[valid_b]
        if bp.shape[0] > 0:
            ref_len = np.linalg.norm(ref0[bp[:, 0]] - ref0[bp[:, 1]], axis=-1)  # [B]
            pred_len = np.linalg.norm(
                fut[:, bp[:, 0], :] - fut[:, bp[:, 1], :], axis=-1
            )  # [F, B]
            bond_mae = float(np.mean(np.abs(pred_len - ref_len[None, :])))

    # 2. O3'-P max deviation over future frames and consecutive within-chain linkages
    o3p_max = 0.0
    if o3p_bond_pairs.shape[0] > 0:
        valid_o3p = mask0[o3p_bond_pairs[:, 0]] & mask0[o3p_bond_pairs[:, 1]]
        op = o3p_bond_pairs[valid_o3p]
        if op.shape[0] > 0:
            ref_o3p = np.linalg.norm(ref0[op[:, 0]] - ref0[op[:, 1]], axis=-1)
            pred_o3p = np.linalg.norm(
                fut[:, op[:, 0], :] - fut[:, op[:, 1], :], axis=-1
            )
            o3p_max = float(np.max(np.abs(pred_o3p - ref_o3p[None, :])))

    # 3. Sugar chirality flip percentage (including zero volume)
    chiral_flip_pct = 0.0
    if chiral_quads.shape[0] > 0:
        valid_q = (
            mask0[chiral_quads[:, 0]]
            & mask0[chiral_quads[:, 1]]
            & mask0[chiral_quads[:, 2]]
            & mask0[chiral_quads[:, 3]]
        )
        cq = chiral_quads[valid_q]
        if cq.shape[0] > 0:
            v_ref = chiral_signed_volumes_np(ref0, cq)  # [K]
            nz_ref = np.abs(v_ref) > 1e-10
            if nz_ref.any():
                cq_nz = cq[nz_ref]
                sign_ref = np.sign(v_ref[nz_ref])  # [K']
                v_pred = chiral_signed_volumes_np(fut, cq_nz)  # [F, K']
                flipped = (v_pred * sign_ref[None, :]) <= 0.0
                chiral_flip_pct = float(100.0 * np.mean(flipped))

    # 4. Non-bonded clashes (< clash_cutoff A, excluding 1-2 and 1-3 pairs) per 1,000 heavy atoms
    if excluded_12_13 is None:
        excluded_12_13 = build_excluded_12_13_pairs(bond_pairs, A)

    valid_idx = np.flatnonzero(mask0)
    n_valid = int(valid_idx.shape[0])
    clash_per_1k = 0.0
    if n_valid >= 2:
        from scipy.spatial import cKDTree

        frame_clashes: list[float] = []
        for f_idx in range(F_fut):
            pts = fut[f_idx, valid_idx]
            tree = cKDTree(pts)
            pairs = tree.query_pairs(r=float(clash_cutoff))
            n_clash = 0
            for local_i, local_j in pairs:
                gi = int(valid_idx[local_i])
                gj = int(valid_idx[local_j])
                if (min(gi, gj), max(gi, gj)) not in excluded_12_13:
                    n_clash += 1
            frame_clashes.append(1000.0 * float(n_clash) / float(n_valid))
        clash_per_1k = float(np.mean(frame_clashes))

    return {
        "bond_mae": bond_mae,
        "o3p_max": o3p_max,
        "chiral_flip_pct": chiral_flip_pct,
        "clash_per_1k": clash_per_1k,
    }


# ---------------------------------------------------------------------------
# Single-Conformer Physical Grounding Descriptor Metrics (RNADynNet Table 3)
# ---------------------------------------------------------------------------


def _fibonacci_sphere_points(n_points: int = 1024) -> np.ndarray:
    """Generate uniform unit vectors on S^2 for deterministic spherical quadrature."""
    indices = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / float(n_points))
    golden_angle = math.pi * (1.0 + math.sqrt(5.0))
    theta = golden_angle * indices
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=-1)  # [Q, 3]


_SPHERE_GRID_1024 = _fibonacci_sphere_points(1024)


def pearson_r_np(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 2:
        return float("nan")
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(xc, yc) / denom)


def _sym_sqrt_3x3(mat: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.maximum(eigvals, 1e-12)
    return np.einsum("...ij,...j,...kj->...ik", eigvecs, np.sqrt(eigvals), eigvecs)


def compute_pg_descriptor_metrics(
    pred_cov: np.ndarray,
    true_cov: np.ndarray,
    pred_nmc: np.ndarray,
    true_nmc: np.ndarray,
    valid_mask: np.ndarray,
    eig_floor: float = 1e-6,
) -> dict[str, float]:
    """Compute RNADynNet Table 3 single-conformer descriptor metrics (Eq. 13-15, Sec. C.4).

    Args:
        pred_cov, true_cov: [N, 3, 3] global covariance matrices in A^2.
        pred_nmc, true_nmc: [N, N] normalized motion coupling matrices.
        valid_mask: [N] bool mask of evaluated residues.
    """
    m = np.asarray(valid_mask, dtype=bool)
    n_valid = int(m.sum())
    if n_valid == 0:
        return {
            "rmsf_r": float("nan"),
            "rmsf_mae": float("nan"),
            "cov_rmwd": float("nan"),
            "cov_sym_kl": float("nan"),
            "cov_ellipsoid_iou": float("nan"),
            "nmc_r": float("nan"),
            "nmc_mae": float("nan"),
        }

    # RMSF uses raw covariance trace (Appendix C.4)
    raw_pred = np.asarray(pred_cov, dtype=np.float64)[m]
    raw_true = np.asarray(true_cov, dtype=np.float64)[m]
    rmsf_pred = np.sqrt(np.maximum(np.einsum("nii->n", raw_pred), 0.0))
    rmsf_true = np.sqrt(np.maximum(np.einsum("nii->n", raw_true), 0.0))
    rmsf_r = pearson_r_np(rmsf_pred, rmsf_true)
    rmsf_mae = float(np.mean(np.abs(rmsf_pred - rmsf_true)))

    # Project both covariances to SPD for RMWD, Sym KL, and Ellipsoid IoU
    S_p = project_spd_3x3_np(raw_pred, eig_floor=eig_floor)  # [M, 3, 3]
    S_t = project_spd_3x3_np(raw_true, eig_floor=eig_floor)  # [M, 3, 3]

    # Eq. 13: RMWD = sqrt(mean_i tr(S_p + S_t - 2 (S_t^{1/2} S_p S_t^{1/2})^{1/2}))
    S_t_sqrt = _sym_sqrt_3x3(S_t)
    inner = np.einsum("nij,njk,nkl->nil", S_t_sqrt, S_p, S_t_sqrt)
    inner = 0.5 * (inner + np.swapaxes(inner, -1, -2))
    inner_sqrt = _sym_sqrt_3x3(inner)
    w2_sq = np.einsum("nii->n", S_p + S_t - 2.0 * inner_sqrt)
    cov_rmwd = float(np.sqrt(max(float(np.mean(np.maximum(w2_sq, 0.0))), 0.0)))

    # Eq. 14: KL_sym = (1 / 4N) * sum_i [tr(S_t^{-1} S_p) + tr(S_p^{-1} S_t) - 6]
    S_p_inv = np.linalg.inv(S_p)
    S_t_inv = np.linalg.inv(S_t)
    tr1 = np.einsum("nij,nji->n", S_t_inv, S_p)
    tr2 = np.einsum("nij,nji->n", S_p_inv, S_t)
    cov_sym_kl = float(np.mean(0.25 * np.maximum(tr1 + tr2 - 6.0, 0.0)))

    # Eq. 15: Ellipsoid IoU via Fibonacci spherical quadrature on S^2
    # Ray length r(u) = (u^T Sigma^{-1} u)^{-1/2}; volume element ~ (1/3) r(u)^3 dOmega
    u = _SPHERE_GRID_1024  # [Q, 3]
    quad_p = np.einsum("qi,nij,qj->nq", u, S_p_inv, u)  # [M, Q]
    quad_t = np.einsum("qi,nij,qj->nq", u, S_t_inv, u)  # [M, Q]
    r_p = 1.0 / np.sqrt(np.maximum(quad_p, 1e-12))
    r_t = 1.0 / np.sqrt(np.maximum(quad_t, 1e-12))
    vol_inter = np.sum(np.minimum(r_p, r_t) ** 3, axis=-1)
    vol_union = np.sum(np.maximum(r_p, r_t) ** 3, axis=-1)
    cov_ellipsoid_iou = float(np.mean(vol_inter / np.maximum(vol_union, 1e-12)))

    # NMC evaluated over strictly upper-triangular valid residue pairs (i < j)
    nmc_p = np.asarray(pred_nmc, dtype=np.float64)[np.ix_(m, m)]
    nmc_t = np.asarray(true_nmc, dtype=np.float64)[np.ix_(m, m)]
    if n_valid >= 2:
        tri_i, tri_j = np.triu_indices(n_valid, k=1)
        vp = nmc_p[tri_i, tri_j]
        vt = nmc_t[tri_i, tri_j]
        nmc_r = pearson_r_np(vp, vt)
        nmc_mae = float(np.mean(np.abs(vp - vt)))
    else:
        nmc_r = float("nan")
        nmc_mae = float("nan")

    return {
        "rmsf_r": rmsf_r,
        "rmsf_mae": rmsf_mae,
        "cov_rmwd": cov_rmwd,
        "cov_sym_kl": cov_sym_kl,
        "cov_ellipsoid_iou": cov_ellipsoid_iou,
        "nmc_r": nmc_r,
        "nmc_mae": nmc_mae,
    }
