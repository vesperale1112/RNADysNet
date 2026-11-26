# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""RNADynNet trajectory dataset, contiguous cropping, and training view construction.

Implements:
- Window sampling (default L=5, stride=1 => 0 -> +100, +200, +300, +400 ps;
  configurable multi-stride / variable horizon sampling).
- Exact contiguous residue cropping (`train_crop_size=256`, `-1` for full length)
  with consistent remapping of atom features, static trunk tensors, PG targets,
  and recomputed Protenix `relp`, `d_lm`, `v_lm`, and `pad_info`.
- View construction (Sec. 3.1 & Appendix B.2 & B.4):
  * Rigid alignment of all L window frames to frame 0 via proper-rotation C1' Kabsch + centering.
  * Heterogeneous conditioning mode mixture (default: 100% `first_only`; configurable `endpoints`, `unconditional`).
  * Per-(frame, residue) EDM log-normal noise scales.
  * Clean-anchor J local orthonormal frames R_i^(J) computed in trajectory frame-0 coordinates
    so local covariance Sigma_{i,loc}^(J) = R_i^(J)^T Sigma_i R_i^(J) matches precomputed
    MD statistics exactly even under cropping and nonzero window starts.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from protenix.model.modules.embedders import RelativePositionEncoding
from protenix.model.protenix import update_input_feature_dict

from rnadynnet.config import DataConfig
from rnadynnet.utils.geometry import (
    align_coords_by_markers_np,
    align_trajectory_to_frame0_np,
    build_rna_local_frames_np,
    kabsch_rotation_np,
    sym3x3_log_np,
)


def load_split_rna_ids(split_json: str | Path, split: str) -> list[str]:
    """Load train or validation RNA IDs from a vendored RNAConformer split JSON."""
    payload = json.loads(Path(split_json).read_text(encoding="utf-8"))
    if split in ("train", "train_rna_ids"):
        return list(payload["train_rna_ids"])
    if split in ("val", "validation", "validation_rna_ids"):
        return list(payload["validation_rna_ids"])
    raise ValueError(f"Unknown split {split!r}; expected 'train' or 'val'.")


def compute_window_time_stats(
    window_lengths: Sequence[int],
    window_strides: Sequence[int],
    base_dt_ns: float = 0.1,
) -> dict[str, float]:
    """Compute (mu_H, s_H, mu_dt, s_dt) for standardized log-time conditioning (Eq. 8).

    Uses a safe floor `s >= 1.0` when all windows share a single fixed horizon/interval
    (e.g., L=5, stride=1 => H=0.4 ns, dt=0.1 ns) so `(log x - mu) / s == 0.0` cleanly.
    """
    log_Hs: list[float] = []
    log_dts: list[float] = []
    for L in window_lengths:
        for stride in window_strides:
            dt = float(stride) * float(base_dt_ns)
            H = float(max(L - 1, 1)) * dt
            log_dts.append(math.log(max(dt, 1e-6)))
            log_Hs.append(math.log(max(H, 1e-6)))

    arr_H = np.asarray(log_Hs, dtype=np.float64)
    arr_dt = np.asarray(log_dts, dtype=np.float64)
    mu_H = float(arr_H.mean())
    s_H = float(arr_H.std())
    mu_dt = float(arr_dt.mean())
    s_dt = float(arr_dt.std())
    return {
        "mu_H": mu_H,
        "s_H": s_H if s_H > 1e-6 else 1.0,
        "mu_dt": mu_dt,
        "s_dt": s_dt if s_dt > 1e-6 else 1.0,
    }


@dataclass
class PreparedRNARecord:
    rna_id: str
    rna_dir: Path
    trunk_path: Path
    n_tokens: int
    n_atoms: int
    n_frames: int


_RELPE_HELPER = RelativePositionEncoding(r_max=32, s_max=2, c_z=128)


def crop_feature_dict_contiguous(
    feature_dict: dict[str, torch.Tensor],
    token_start: int,
    token_end: int,
) -> tuple[dict[str, torch.Tensor], np.ndarray]:
    """Contiguously crop Protenix canonical feature_dict to tokens `[token_start, token_end)`.

    Re-indexes `atom_to_token_idx` to `0..(N_crop-1)` and recomputes `relp`, `d_lm`, `v_lm`,
    and `pad_info` for exact compatibility with Protenix AtomAttentionEncoder and
    DiffusionConditioning.

    Returns:
        cropped_features: cropped feature dict.
        selected_atom_indices: 1D int64 numpy array of kept atom indices in original order.
    """
    atom_to_token = feature_dict["atom_to_token_idx"].cpu().numpy()
    atom_mask = (atom_to_token >= token_start) & (atom_to_token < token_end)
    selected_atom_indices = np.flatnonzero(atom_mask).astype(np.int64)
    atom_idx_t = torch.from_numpy(selected_atom_indices)

    n_tokens_orig = int(feature_dict["token_index"].shape[0])
    n_atoms_orig = int(atom_to_token.shape[0])
    tok_slice = slice(token_start, token_end)

    token_1d_keys = {
        "residue_index",
        "token_index",
        "asym_id",
        "entity_id",
        "sym_id",
        "restype",
        "profile",
        "deletion_mean",
        "has_frame",
    }
    token_2d_keys = {"token_bonds"}
    atom_1d_keys = {
        "ref_pos",
        "ref_mask",
        "ref_element",
        "ref_charge",
        "ref_atom_name_chars",
        "ref_space_uid",
        "atom_to_tokatom_idx",
        "is_protein",
        "is_rna",
        "is_dna",
        "is_ligand",
        "distogram_rep_atom_mask",
        "plddt_m_rep_atom_mask",
        "modified_res_mask",
        "entity_mol_id",
        "mol_id",
        "mol_atom_index",
    }

    cropped: dict[str, Any] = {}
    for k, v in feature_dict.items():
        if k in ("relp", "d_lm", "v_lm", "pad_info", "constraint_feature"):
            continue
        if not isinstance(v, torch.Tensor):
            continue
        if k == "atom_to_token_idx":
            cropped[k] = (v[atom_idx_t] - token_start).long()
        elif k in token_1d_keys and v.shape[0] == n_tokens_orig:
            cropped[k] = v[tok_slice].clone()
        elif k in token_2d_keys and v.ndim >= 2 and v.shape[0] == n_tokens_orig:
            cropped[k] = v[tok_slice, tok_slice].clone()
        elif k in atom_1d_keys and v.shape[0] == n_atoms_orig:
            cropped[k] = v[atom_idx_t].clone()
        elif k == "frame_atom_index" and v.shape[0] == n_tokens_orig:
            # Remap atom indices into cropped space (-1 if out of crop)
            old_to_new = np.full(n_atoms_orig, -1, dtype=np.int64)
            old_to_new[selected_atom_indices] = np.arange(
                len(selected_atom_indices), dtype=np.int64
            )
            f_old = v[tok_slice].cpu().numpy().astype(np.int64)
            f_new = np.where(f_old >= 0, old_to_new[np.clip(f_old, 0, n_atoms_orig - 1)], -1)
            cropped[k] = torch.from_numpy(f_new).long()

    # Recompute exact Protenix relative position encoding & dense local atom trunks
    cropped = _RELPE_HELPER.generate_relp(cropped)
    cropped = update_input_feature_dict(cropped)
    return cropped, selected_atom_indices


def _remap_index_array(
    indices: np.ndarray,
    old_to_new: np.ndarray,
) -> np.ndarray:
    """Remap 1D atom index array (with -1 sentinel) through `old_to_new`."""
    valid = (indices >= 0) & (indices < len(old_to_new))
    safe = np.where(valid, indices, 0)
    mapped = np.where(valid, old_to_new[safe], -1)
    return mapped.astype(np.int64)


def _remap_pair_array(
    pairs: np.ndarray,
    old_to_new: np.ndarray,
) -> np.ndarray:
    """Remap [P, 2] atom-pair indices keeping only pairs where both atoms stay inside crop."""
    if pairs.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int64)
    new_i = old_to_new[pairs[:, 0]]
    new_j = old_to_new[pairs[:, 1]]
    keep = (new_i >= 0) & (new_j >= 0)
    if not keep.any():
        return np.zeros((0, 2), dtype=np.int64)
    return np.stack([new_i[keep], new_j[keep]], axis=-1).astype(np.int64)


class RNADynNetDataset(Dataset):
    """Dataset serving aligned multi-frame RNA trajectory windows + PG supervision targets."""

    def __init__(
        self,
        data_cfg: DataConfig,
        split: str = "train",
        *,
        rna_ids: Optional[Sequence[str]] = None,
        is_train: bool = True,
        fixed_windows: Optional[Sequence[tuple[str, tuple[int, ...]]]] = None,
        online_trunk_fn: Optional[
            Callable[[dict[str, torch.Tensor]], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
        ] = None,
        cov_scale_s0: float = 1.0,
        cov_eig_floor: float = 1e-4,
        epoch_samples_per_rna: int = 1,
    ) -> None:
        super().__init__()
        self.cfg = data_cfg
        self.split = split
        self.is_train = bool(is_train)
        self.online_trunk_fn = online_trunk_fn
        self.cov_scale_s0 = float(cov_scale_s0)
        self.cov_eig_floor = float(cov_eig_floor)
        self.epoch_samples_per_rna = max(1, int(epoch_samples_per_rna))

        self.prepared_dir = Path(data_cfg.prepared_dir)
        self.static_trunk_dir = (
            Path(data_cfg.static_trunk_dir)
            if data_cfg.static_trunk_dir
            else (self.prepared_dir / "static_trunk")
        )

        manifest_path = self.prepared_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Prepared dataset manifest not found at {manifest_path}."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_by_id = {rec["rna_id"]: rec for rec in manifest.get("rnas", [])}

        if rna_ids is not None:
            requested_ids = list(rna_ids)
        elif data_cfg.split_json and Path(data_cfg.split_json).is_file():
            requested_ids = load_split_rna_ids(data_cfg.split_json, split)
        else:
            requested_ids = sorted(manifest_by_id.keys())

        min_required_frames = min(
            (L - 1) * s + 1
            for L in data_cfg.window_lengths
            for s in data_cfg.window_strides
        )

        self.records: list[PreparedRNARecord] = []
        self.record_by_id: dict[str, PreparedRNARecord] = {}
        for rid in requested_ids:
            rec = manifest_by_id.get(rid)
            if rec is None:
                continue
            n_tok = int(rec["n_tokens"])
            n_frames = int(rec["n_frames"])
            if data_cfg.max_tokens > 0 and n_tok > data_cfg.max_tokens:
                continue
            if n_tok < data_cfg.min_tokens:
                continue
            if n_frames < min_required_frames:
                continue
            item = PreparedRNARecord(
                rna_id=rid,
                rna_dir=self.prepared_dir / "rnas" / rid,
                trunk_path=self.static_trunk_dir / f"{rid}.pt",
                n_tokens=n_tok,
                n_atoms=int(rec["n_atoms"]),
                n_frames=n_frames,
            )
            self.records.append(item)
            self.record_by_id[rid] = item

        if not self.records:
            raise ValueError(
                f"No valid prepared RNAs found for split={split!r} in {self.prepared_dir}."
            )

        self.fixed_windows: Optional[list[tuple[str, tuple[int, ...]]]] = None
        if fixed_windows is not None:
            self.fixed_windows = [
                (rid, tuple(int(i) for i in f_idx))
                for rid, f_idx in fixed_windows
                if rid in self.record_by_id
            ]
            if not self.fixed_windows:
                raise ValueError("None of the requested fixed_windows match prepared RNAs.")

        # Compute or reuse fixed log-time standardization statistics (Eq. 8)
        default_stats = compute_window_time_stats(
            data_cfg.window_lengths, data_cfg.window_strides, base_dt_ns=0.1
        )
        self.time_stats = {
            "mu_H": default_stats["mu_H"]
            if data_cfg.log_H_mean is None
            else float(data_cfg.log_H_mean),
            "s_H": max(
                1e-6,
                default_stats["s_H"]
                if data_cfg.log_H_std is None
                else float(data_cfg.log_H_std),
            ),
            "mu_dt": default_stats["mu_dt"]
            if data_cfg.log_dt_mean is None
            else float(data_cfg.log_dt_mean),
            "s_dt": max(
                1e-6,
                default_stats["s_dt"]
                if data_cfg.log_dt_std is None
                else float(data_cfg.log_dt_std),
            ),
        }

        # Lightweight in-process LRU cache for features/trunk of small datasets
        self._feat_cache: dict[str, dict[str, torch.Tensor]] = {}
        self._max_cache_items = 64

    def __len__(self) -> int:
        if self.fixed_windows is not None:
            return len(self.fixed_windows)
        return len(self.records) * self.epoch_samples_per_rna

    def _load_features(self, rec: PreparedRNARecord) -> dict[str, torch.Tensor]:
        cached = self._feat_cache.get(rec.rna_id)
        if cached is not None:
            return cached
        feats = torch.load(
            str(rec.rna_dir / "features.pt"), map_location="cpu", weights_only=False
        )
        if len(self._feat_cache) < self._max_cache_items:
            self._feat_cache[rec.rna_id] = feats
        return feats

    def _load_static_trunk(
        self, rec: PreparedRNARecord, full_features: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if rec.trunk_path.is_file():
            data = torch.load(str(rec.trunk_path), map_location="cpu", weights_only=False)
            return data["s_inputs"], data["s_trunk"], data["z_trunk"]
        if self.online_trunk_fn is not None:
            return self.online_trunk_fn(full_features)
        raise FileNotFoundError(
            f"Static trunk cache missing for {rec.rna_id}: {rec.trunk_path}. "
            "Run precompute_static_trunk.py or pass online_trunk_fn."
        )

    def _sample_window_indices(self, n_frames: int, rng: random.Random) -> list[int]:
        valid_pairs = [
            (L, s)
            for L in self.cfg.window_lengths
            for s in self.cfg.window_strides
            if (L - 1) * s + 1 <= n_frames
        ]
        L, stride = rng.choice(valid_pairs)
        max_start = n_frames - (L - 1) * stride - 1
        start = rng.randint(0, max_start) if max_start > 0 else 0
        return [start + k * stride for k in range(L)]

    def _sample_conditioning_mask(self, L: int, rng: random.Random) -> np.ndarray:
        """Sample conditioning mask (`True` = observed near-clean frame, `False` = target)."""
        mask = np.zeros((L,), dtype=np.bool_)
        if not self.is_train:
            # Validation / evaluation always uses `first_only` (frame 0 observed)
            mask[0] = True
            return mask

        p_first = max(0.0, float(self.cfg.prob_first_only))
        p_end = max(0.0, float(self.cfg.prob_endpoints))
        p_uncond = max(0.0, float(self.cfg.prob_unconditional))
        if p_first > 0.0 and p_end == 0.0 and p_uncond == 0.0:
            mask[0] = True
            return mask

        total = max(p_first + p_end + p_uncond, 1e-8)
        u = rng.random() * total

        if u < p_first:
            mask[0] = True
        elif u < p_first + p_end and L >= 3:
            mask[0] = True
            mask[-1] = True
        else:
            # Unconditional: all frames noisy
            pass
        return mask

    def _sample_noise_scales(
        self,
        L: int,
        N: int,
        cond_frame_mask: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample per-(frame, residue) EDM noise sigma_{f, i} (Sec. 3.1)."""
        if self.cfg.noise_granularity == "frame":
            z = rng.standard_normal((L, 1))
            sigma = self.cfg.sigma_data * np.exp(self.cfg.p_mean + self.cfg.p_std * z)
            sigma = np.broadcast_to(sigma, (L, N)).copy()
        else:
            z = rng.standard_normal((L, N))
            sigma = self.cfg.sigma_data * np.exp(self.cfg.p_mean + self.cfg.p_std * z)

        # Observed / conditioning frames receive near-clean noise scale
        sigma[cond_frame_mask, :] = float(self.cfg.cond_noise_sigma)
        return sigma.astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.fixed_windows is not None:
            rna_id, frame_tuple = self.fixed_windows[index]
            rec = self.record_by_id[rna_id]
            frame_indices = list(frame_tuple)
            py_rng = random.Random(100003 + index)
            np_rng = np.random.default_rng(100003 + index)
        else:
            rec = self.records[index % len(self.records)]
            if self.is_train:
                py_rng = random.Random(torch.randint(0, 2**31 - 1, (1,)).item())
                np_rng = np.random.default_rng(torch.randint(0, 2**31 - 1, (1,)).item())
            else:
                py_rng = random.Random(202600 + index)
                np_rng = np.random.default_rng(202600 + index)
            frame_indices = self._sample_window_indices(rec.n_frames, py_rng)

        # Load trajectory & topology arrays
        with np.load(rec.rna_dir / "trajectory.npz") as npz:
            coords_all = npz["coords"]  # [T, A, 3]
            coord_mask_all = npz["coord_mask"]  # [T, A]
            times_ps_all = npz["times_ps"]  # [T]
            c1_idx_full = npz["c1_indices"]  # [N]
            c3_idx_full = npz["c3_indices"]  # [N]
            c4_idx_full = npz["c4_indices"]  # [N]
            within_pairs_full = npz["within_token_pairs"]  # [P, 2]
            cov_global_full = npz["cov_global"]  # [N, 3, 3]
            coupling_full = npz["coupling"]  # [N, N]
            nmc_full = npz["nmc"]  # [N, N]
            pg_valid_full = npz["pg_valid_mask"]  # [N]

            # Trajectory frame 0 reference C1' (exact global frame of precomputed cov_global)
            traj_f0_coords = coords_all[0].copy()
            traj_f0_mask = coord_mask_all[0].copy()

            win_coords_full = coords_all[frame_indices].copy()  # [L, A, 3]
            win_mask_full = coord_mask_all[frame_indices].copy()  # [L, A]
            win_times_ps = times_ps_all[frame_indices].copy()  # [L]

        L = len(frame_indices)
        N_full = rec.n_tokens
        A_full = rec.n_atoms

        # Load canonical features & static trunk
        full_features = self._load_features(rec)
        s_inputs_full, s_trunk_full, z_trunk_full = self._load_static_trunk(
            rec, full_features
        )

        # Contiguous residue cropping
        crop_size = self.cfg.train_crop_size if self.is_train else self.cfg.val_crop_size
        if crop_size > 0 and N_full > crop_size:
            token_start = py_rng.randint(0, N_full - crop_size) if self.is_train else 0
            token_end = token_start + crop_size
            feat_dict, sel_atoms = crop_feature_dict_contiguous(
                full_features, token_start, token_end
            )
            s_inputs = s_inputs_full[token_start:token_end].clone()
            s_trunk = s_trunk_full[token_start:token_end].clone()
            z_trunk = z_trunk_full[token_start:token_end, token_start:token_end].clone()
        else:
            token_start = 0
            token_end = N_full
            feat_dict, sel_atoms = crop_feature_dict_contiguous(
                full_features, 0, N_full
            )
            s_inputs = s_inputs_full.clone()
            s_trunk = s_trunk_full.clone()
            z_trunk = z_trunk_full.clone()

        N_crop = token_end - token_start
        old_to_new_atom = np.full(A_full, -1, dtype=np.int64)
        old_to_new_atom[sel_atoms] = np.arange(len(sel_atoms), dtype=np.int64)

        # Remap atom indices into cropped atom array
        c1_idx = _remap_index_array(c1_idx_full[token_start:token_end], old_to_new_atom)
        c3_idx = _remap_index_array(c3_idx_full[token_start:token_end], old_to_new_atom)
        c4_idx = _remap_index_array(c4_idx_full[token_start:token_end], old_to_new_atom)
        within_pairs = _remap_pair_array(within_pairs_full, old_to_new_atom)

        # Slice PG targets to cropped residues
        cov_global = cov_global_full[token_start:token_end].copy()  # [N_crop, 3, 3]
        coupling = coupling_full[token_start:token_end, token_start:token_end].copy()
        nmc = nmc_full[token_start:token_end, token_start:token_end].copy()
        pg_valid = pg_valid_full[token_start:token_end].copy()  # [N_crop]

        # Sample anchor frame J in {0, ..., L-1} (Sec. 3.1 & B.2)
        anchor_j = py_rng.randint(0, L - 1) if self.is_train else 0

        # Compute clean-anchor local orthonormal frames R_i^(J) in the EXACT global frame
        # where precomputed `cov_global` lives (full-RNA C1'-aligned to trajectory frame 0)!
        valid_c1_full = c1_idx_full >= 0
        safe_c1_full = np.where(valid_c1_full, c1_idx_full, 0)
        ref0_c1 = traj_f0_coords[safe_c1_full]
        mobJ_c1 = win_coords_full[anchor_j, safe_c1_full]
        align_mask_full = (
            valid_c1_full
            & traj_f0_mask[safe_c1_full].astype(bool)
            & win_mask_full[anchor_j, safe_c1_full].astype(bool)
        )
        anchor_in_traj0, _ = align_coords_by_markers_np(
            win_coords_full[anchor_j], ref0_c1, mobJ_c1, marker_mask=align_mask_full
        )
        anchor_crop_in_traj0 = anchor_in_traj0[sel_atoms]
        anchor_crop_mask = win_mask_full[anchor_j, sel_atoms].astype(bool)

        has_c1 = c1_idx >= 0
        has_c3 = c3_idx >= 0
        has_c4 = c4_idx >= 0
        sc1 = np.where(has_c1, c1_idx, 0)
        sc3 = np.where(has_c3, c3_idx, 0)
        sc4 = np.where(has_c4, c4_idx, 0)
        frame_atoms_resolved = (
            has_c1
            & has_c3
            & has_c4
            & anchor_crop_mask[sc1]
            & anchor_crop_mask[sc3]
            & anchor_crop_mask[sc4]
        )
        R_anchor, R_valid = build_rna_local_frames_np(
            pos_c1=anchor_crop_in_traj0[sc1],
            pos_c3=anchor_crop_in_traj0[sc3],
            pos_c4=anchor_crop_in_traj0[sc4],
            valid_mask=frame_atoms_resolved,
        )
        cov_valid = pg_valid & R_valid

        # Express Sigma_i in clean-anchor local frame: Sigma_loc = R^T Sigma R
        cov_local = np.einsum(
            "nji,njk,nkl->nil", R_anchor, cov_global.astype(np.float64), R_anchor
        )
        log_cov_local_target = sym3x3_log_np(
            cov_local, scale_s0=self.cov_scale_s0, eig_floor=self.cov_eig_floor
        )  # [N_crop, 3, 3]
        log_cov_local_target[~cov_valid] = 0.0

        # Align the L-frame cropped window to its own frame 0 via C1' Kabsch & center
        win_coords_crop = win_coords_full[:, sel_atoms, :]  # [L, A_crop, 3]
        win_mask_crop = win_mask_full[:, sel_atoms].astype(np.bool_)  # [L, A_crop]

        win_aligned, _ = align_trajectory_to_frame0_np(
            win_coords_crop, win_mask_crop, c1_idx
        )
        # Center on frame 0 resolved atoms (matches inference centering of x_0)
        f0_valid = win_mask_crop[0]
        if f0_valid.any():
            center = win_aligned[0, f0_valid].mean(axis=0, keepdims=True)
        else:
            center = np.zeros((1, 3), dtype=np.float32)
        win_aligned = (win_aligned - center[None, :, :]).astype(np.float32)
        win_aligned[~win_mask_crop] = 0.0

        # Physical frame times in nanoseconds relative to window frame 0
        frame_times_ns = ((win_times_ps - win_times_ps[0]) / 1000.0).astype(np.float32)
        if L > 1:
            dt_ns = float(np.median(np.diff(frame_times_ns)))
            H_ns = float(frame_times_ns[-1] - frame_times_ns[0])
        else:
            dt_ns = 0.1
            H_ns = 0.1
        dt_ns = max(dt_ns, 1e-4)
        H_ns = max(H_ns, 1e-4)

        # Conditioning mask and heterogeneous per-(frame, residue) noise scales
        cond_frame_mask = self._sample_conditioning_mask(L, py_rng)
        sigma_res = self._sample_noise_scales(L, N_crop, cond_frame_mask, np_rng)

        # Token validity mask (at least one resolved atom in anchor frame)
        atom_to_token_crop = feat_dict["atom_to_token_idx"].cpu().numpy()
        token_valid = np.zeros((N_crop,), dtype=np.bool_)
        for a_i in np.flatnonzero(win_mask_crop[anchor_j]):
            token_valid[atom_to_token_crop[a_i]] = True

        return {
            "rna_id": rec.rna_id,
            "frame_indices": torch.tensor(frame_indices, dtype=torch.long),
            "token_range": torch.tensor([token_start, token_end], dtype=torch.long),
            "feature_dict": feat_dict,
            "s_inputs": s_inputs,
            "s_trunk": s_trunk,
            "z_trunk": z_trunk,
            "coords": torch.from_numpy(win_aligned),  # [L, A, 3]
            "coord_mask": torch.from_numpy(win_mask_crop),  # [L, A]
            "frame_times_ns": torch.from_numpy(frame_times_ns),  # [L]
            "horizon_ns": torch.tensor(H_ns, dtype=torch.float32),
            "dt_ns": torch.tensor(dt_ns, dtype=torch.float32),
            "cond_frame_mask": torch.from_numpy(cond_frame_mask),  # [L]
            "sigma_res": torch.from_numpy(sigma_res),  # [L, N]
            "anchor_index": torch.tensor(anchor_j, dtype=torch.long),
            "token_valid_mask": torch.from_numpy(token_valid),  # [N]
            "c1_indices": torch.from_numpy(c1_idx),  # [N]
            "c3_indices": torch.from_numpy(c3_idx),  # [N]
            "c4_indices": torch.from_numpy(c4_idx),  # [N]
            "within_token_pairs": torch.from_numpy(within_pairs),  # [P, 2]
            "log_cov_local_target": torch.from_numpy(log_cov_local_target),  # [N, 3, 3]
            "cov_valid_mask": torch.from_numpy(cov_valid),  # [N]
            "coupling_target": torch.from_numpy(coupling),  # [N, N]
            "nmc_target": torch.from_numpy(nmc),  # [N, N]
            "pg_valid_mask": torch.from_numpy(pg_valid),  # [N]
            "time_stats": self.time_stats,
        }


def collate_single_rna(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Identity collate for variable-length single-RNA batches (batch_size=1)."""
    if len(batch) != 1:
        raise ValueError(
            f"RNADynNet uses batch_size=1 with gradient accumulation for variable-length RNAs; got {len(batch)}."
        )
    return batch[0]
