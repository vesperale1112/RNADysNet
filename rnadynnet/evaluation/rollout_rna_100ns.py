# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Iterative 100 ns long-trajectory rollout for RNADynNet (4-frame autoregressive blocks).

Starts from true MD frame 0 (`t = 0 ps`) and iteratively rolls out 5-frame windows
(`frame_times_ns = [0.0, 0.1, 0.2, 0.3, 0.4]`, conditioning on frame 0 to predict
frames 1..4, then feeding predicted frame 4 as the next chunk's frame 0) for
`n_chunks = 250` chunks -> 1001 frames (`0 .. 100000 ps` = 100 ns at 100 ps spacing).

Outputs follow the standardized unified long-trajectory CPU evaluation contract:
- `<output_dir>/trajectories/<rna_id>/topology.pdb`
- `<output_dir>/trajectories/<rna_id>/traj_<rep>.npz`
- `<output_dir>/rollout_manifest.json`
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import pickle
import re
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rnadynnet.config import SamplerConfig
from rnadynnet.data.dataset import crop_feature_dict_contiguous
from rnadynnet.data.prepare_rna_data import (
    CANONICAL_RNA,
    canonicalize_atom_name,
    canonicalize_res_name,
    is_hydrogen_atom,
)
from rnadynnet.evaluation.evaluate_rna_windows import (
    _load_model_for_eval,
    _move_features,
)

logger = logging.getLogger(__name__)

DEFAULT_RNA_IDS: tuple[str, ...] = (
    "4ZNP_1_A_decoys",
    "6UFM_1_B_decoys",
    "8UO6_1_B_decoys",
    "8QO2_1_A_decoys",
    "9CBX_1_N_decoys",
)
STEP_PS: float = 100.0
CHUNK_NEW_FRAMES: int = 4


def derive_chunk_seed(base_seed: int, rna_id: str, rep: int, chunk_idx: int) -> int:
    """Derive a deterministic 63-bit seed via SHA-256 of (base_seed, rna_id, rep, chunk_idx)."""
    payload = f"{int(base_seed)}|{rna_id}|{int(rep)}|{int(chunk_idx)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.npz")
    try:
        with tmp_path.open("wb") as handle:
            np.savez(handle, **arrays)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def extract_canonical_topology_arrays(
    query_atom_array: Any,
    rna_id: str,
) -> dict[str, np.ndarray]:
    """Extract canonical heavy-atom metadata arrays in exact query_atom_array order."""
    n_atoms = len(query_atom_array)
    atom_names = np.empty(n_atoms, dtype="U8")
    res_ids = np.empty(n_atoms, dtype=np.int32)
    res_names = np.empty(n_atoms, dtype="U4")
    chain_ids = np.empty(n_atoms, dtype="U4")
    elements = np.empty(n_atoms, dtype="U4")

    for idx in range(n_atoms):
        raw_atom = str(query_atom_array.atom_name[idx]).strip()
        raw_elem = str(query_atom_array.element[idx]).strip().upper()
        if is_hydrogen_atom(raw_atom, raw_elem):
            raise ValueError(
                f"Hydrogen atom found in query_atom_array for {rna_id}: "
                f"idx={idx}, atom={raw_atom!r}, elem={raw_elem!r}"
            )
        canon_atom = canonicalize_atom_name(raw_atom)
        raw_res = str(query_atom_array.res_name[idx]).strip().upper()
        canon_res = canonicalize_res_name(raw_res)
        if canon_res not in CANONICAL_RNA:
            raise ValueError(
                f"Non-canonical RNA residue in query_atom_array for {rna_id}: "
                f"idx={idx}, res_name={raw_res!r}"
            )
        chain_id = (str(query_atom_array.chain_id[idx]).strip() or "A")[0]
        res_id = int(query_atom_array.res_id[idx])
        if res_id < 1:
            raise ValueError(
                f"Expected 1-based res_id in query_atom_array for {rna_id}, got {res_id}"
            )
        elem = raw_elem or canon_atom[0].upper()

        atom_names[idx] = canon_atom
        res_ids[idx] = res_id
        res_names[idx] = canon_res
        chain_ids[idx] = chain_id
        elements[idx] = elem

    return {
        "atom_names": atom_names,
        "res_ids": res_ids,
        "res_names": res_names,
        "chain_ids": chain_ids,
        "elements": elements,
    }


def save_canonical_topology_pdb(
    path: Path,
    coords_frame0: np.ndarray,
    topo_meta: dict[str, np.ndarray],
) -> Path:
    """Atomically write clean heavy-atom RNA topology.pdb matching coords axis 1 exactly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    coords = np.asarray(coords_frame0, dtype=np.float64)
    atom_names = topo_meta["atom_names"]
    res_ids = topo_meta["res_ids"]
    res_names = topo_meta["res_names"]
    chain_ids = topo_meta["chain_ids"]
    elements = topo_meta["elements"]
    n_atoms = int(coords.shape[0])
    if len(atom_names) != n_atoms:
        raise ValueError(
            f"Topology atom count mismatch: coords={n_atoms}, metadata={len(atom_names)}"
        )

    lines: list[str] = []
    for idx in range(n_atoms):
        serial = idx + 1
        atom_name = str(atom_names[idx]).strip()
        aname_fmt = f"{atom_name:<4s}" if len(atom_name) >= 4 else f" {atom_name:<3s}"
        res_name = str(res_names[idx]).strip()[:3]
        chain_id = (str(chain_ids[idx]).strip() or "A")[0]
        res_id = int(res_ids[idx])
        elem = str(elements[idx]).strip().upper()[:2]
        x, y, z = coords[idx]
        lines.append(
            f"ATOM  {serial % 100000:5d} {aname_fmt} {res_name:>3s} {chain_id:1s}"
            f"{res_id:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}\n"
        )
    lines.append("END\n")

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("".join(lines))
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


def _parse_rna_ids(raw_items: Optional[Sequence[str]], smoke: bool) -> list[str]:
    parsed: list[str] = []
    if raw_items:
        for item in raw_items:
            for part in re.split(r"[,\s]+", str(item)):
                cleaned = part.strip()
                if cleaned:
                    parsed.append(cleaned)
    if parsed:
        # Preserve order while deduplicating
        return list(dict.fromkeys(parsed))
    if smoke:
        return [DEFAULT_RNA_IDS[0]]
    return list(DEFAULT_RNA_IDS)


def rollout_100ns(
    *,
    checkpoint_path: str | Path,
    prepared_dir: str | Path,
    output_dir: str | Path,
    static_trunk_dir: Optional[str | Path] = None,
    rna_ids: Optional[Sequence[str]] = None,
    n_trajectories: int = 3,
    target_ns: float = 100.0,
    n_chunks_override: int = -1,
    n_steps: int = 50,
    dtype: str = "bf16",
    seed: int = 2026,
    use_ema: bool = True,
    overwrite: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run iterative 4-frame block autoregressive RNADynNet rollouts."""
    os.environ.setdefault("LAYERNORM_TYPE", "torch")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if smoke:
        n_trajectories = 1
        n_chunks = 2
        target_total_frames = 1 + CHUNK_NEW_FRAMES * n_chunks  # 9 frames (0..800 ps)
        eff_target_ns = float((target_total_frames - 1) * STEP_PS / 1000.0)
        n_steps = 10
    elif n_chunks_override > 0:
        n_chunks = int(n_chunks_override)
        target_total_frames = 1 + CHUNK_NEW_FRAMES * n_chunks
        eff_target_ns = float((target_total_frames - 1) * STEP_PS / 1000.0)
    else:
        total_future_frames = int(round(float(target_ns) * 1000.0 / STEP_PS))
        if total_future_frames < 1:
            raise ValueError(f"target_ns={target_ns} must produce at least 1 future frame.")
        n_chunks = int(math.ceil(total_future_frames / float(CHUNK_NEW_FRAMES)))
        target_total_frames = 1 + total_future_frames
        eff_target_ns = float(total_future_frames * STEP_PS / 1000.0)

    selected_rna_ids = _parse_rna_ids(rna_ids, smoke=smoke)
    prep_path = Path(prepared_dir)
    trunk_path_root = (
        Path(static_trunk_dir) if static_trunk_dir else (prep_path / "static_trunk")
    )
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "rollout_manifest.json"

    logger.info(
        "Starting RNADynNet long-trajectory rollout: device=%s rnas=%d reps=%d "
        "chunks=%d target_frames=%d (%.1f ns) n_steps=%d dtype=%s seed=%d smoke=%s",
        device,
        len(selected_rna_ids),
        n_trajectories,
        n_chunks,
        target_total_frames,
        eff_target_ns,
        n_steps,
        dtype,
        seed,
        smoke,
    )

    model, cfg, ckpt_step = _load_model_for_eval(
        checkpoint_path=checkpoint_path,
        device=device,
        use_ema=use_ema,
    )
    sampler_cfg = SamplerConfig(
        n_steps=int(n_steps),
        s_max=cfg.sampler.s_max,
        s_min=cfg.sampler.s_min,
        rho=cfg.sampler.rho,
        gamma0=cfg.sampler.gamma0,
        gamma_min=cfg.sampler.gamma_min,
        noise_scale_lambda=cfg.sampler.noise_scale_lambda,
        step_scale_eta=cfg.sampler.step_scale_eta,
        cond_noise_sigma=cfg.sampler.cond_noise_sigma,
        random_step_rotation=cfg.sampler.random_step_rotation,
    )

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        dtype
    ]
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    frame_times_ns = torch.tensor(
        [0.0, 0.1, 0.2, 0.3, 0.4], device=device, dtype=torch.float32
    )
    cond_mask = torch.tensor(
        [True, False, False, False, False], device=device, dtype=torch.bool
    )

    trajectories_records: list[dict[str, Any]] = []
    failures: dict[str, str] = {}

    def _build_manifest() -> dict[str, Any]:
        return {
            "schema_version": 1,
            "model": "rnadynnet",
            "checkpoint": str(checkpoint_path),
            "checkpoint_step": int(ckpt_step),
            "use_ema": bool(use_ema),
            "n_trajectories": int(n_trajectories),
            "target_ns": float(eff_target_ns),
            "step_ps": float(STEP_PS),
            "n_steps_diffusion": int(n_steps),
            "dtype": str(dtype),
            "seed": int(seed),
            "smoke": bool(smoke),
            "rna_ids": list(selected_rna_ids),
            "trajectories": list(trajectories_records),
            "failures": dict(failures),
        }

    # Write initial manifest immediately
    _atomic_write_json(manifest_path, _build_manifest())

    t_global_start = time.time()
    for rna_idx, rna_id in enumerate(selected_rna_ids, start=1):
        rna_dir = prep_path / "rnas" / rna_id
        trunk_file = trunk_path_root / f"{rna_id}.pt"
        rna_out_dir = out_path / "trajectories" / rna_id
        rna_out_dir.mkdir(parents=True, exist_ok=True)
        topology_path = rna_out_dir / "topology.pdb"

        if not rna_dir.is_dir():
            msg = f"Prepared RNA directory missing: {rna_dir}"
            logger.error(msg)
            failures[rna_id] = msg
            _atomic_write_json(manifest_path, _build_manifest())
            continue
        if not trunk_file.is_file():
            msg = f"Static trunk cache missing: {trunk_file}"
            logger.error(msg)
            failures[rna_id] = msg
            _atomic_write_json(manifest_path, _build_manifest())
            continue

        # Load prepared features, atom array, trajectory frame 0, and static trunk
        full_features = torch.load(
            str(rna_dir / "features.pt"), map_location="cpu", weights_only=False
        )
        n_tokens = int(full_features["token_index"].shape[0])
        feat_dict, _ = crop_feature_dict_contiguous(full_features, 0, n_tokens)
        del full_features

        with (rna_dir / "query_atom_array.pkl").open("rb") as fh:
            query_atom_array = pickle.load(fh)
        topo_meta = extract_canonical_topology_arrays(query_atom_array, rna_id)

        with np.load(rna_dir / "trajectory.npz") as npz:
            coords_frame0 = np.asarray(npz["coords"][0], dtype=np.float32).copy()
            mask_0 = np.asarray(npz["coord_mask"][0], dtype=np.bool_).copy()

        n_atoms = int(coords_frame0.shape[0])
        if n_atoms != len(query_atom_array):
            msg = (
                f"Atom count mismatch for {rna_id}: coords={n_atoms}, "
                f"query_atom_array={len(query_atom_array)}"
            )
            logger.error(msg)
            failures[rna_id] = msg
            _atomic_write_json(manifest_path, _build_manifest())
            continue

        # Write canonical heavy-atom topology.pdb (exact coords axis-1 atom order, frame 0 coords)
        if overwrite or not topology_path.is_file():
            save_canonical_topology_pdb(topology_path, coords_frame0, topo_meta)

        # Check which replicates still need sampling before touching GPU
        pending_reps: list[int] = []
        for rep in range(int(n_trajectories)):
            traj_path = rna_out_dir / f"traj_{rep}.npz"
            if not overwrite and traj_path.is_file():
                try:
                    with np.load(traj_path) as existing:
                        n_existing_frames = int(existing["coords"].shape[0])
                        existing_div = bool(existing["diverged"])
                        existing_div_frame = int(existing["diverged_frame"])
                        existing_end_ps = float(existing["times_ps"][-1])
                    trajectories_records.append(
                        {
                            "rna_id": rna_id,
                            "replicate": int(rep),
                            "n_tokens": int(n_tokens),
                            "n_atoms": int(n_atoms),
                            "n_frames": n_existing_frames,
                            "duration_ns": float(existing_end_ps / 1000.0),
                            "topology_pdb": str(topology_path.resolve()),
                            "traj_npz": str(traj_path.resolve()),
                            "diverged": existing_div,
                            "diverged_frame": existing_div_frame,
                            "elapsed_sec": 0.0,
                            "skipped_existing": True,
                        }
                    )
                    _atomic_write_json(manifest_path, _build_manifest())
                    logger.info(
                        "[RNA %d/%d %s (N=%d)] rep %d/%d already exists (%d frames), skipping.",
                        rna_idx,
                        len(selected_rna_ids),
                        rna_id,
                        n_tokens,
                        rep + 1,
                        n_trajectories,
                        n_existing_frames,
                    )
                    continue
                except Exception as exc:
                    logger.warning(
                        "[%s rep %d] Existing %s unreadable (%s); regenerating.",
                        rna_id,
                        rep,
                        traj_path,
                        exc,
                    )
            pending_reps.append(rep)

        if not pending_reps:
            continue

        # Move features & static trunk to GPU and build static_cache ONCE per RNA
        feat_dict_gpu = None
        s_inputs = None
        s_trunk = None
        z_trunk = None
        static_cache = None
        try:
            feat_dict_gpu = _move_features(feat_dict, device)
            trunk = torch.load(str(trunk_file), map_location="cpu", weights_only=False)
            s_inputs = trunk["s_inputs"].to(device)
            s_trunk = trunk["s_trunk"].to(device)
            z_trunk = trunk["z_trunk"].to(device)
            del trunk

            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
                if use_amp
                else nullcontext()
            )
            with amp_ctx:
                param_dtype = next(model.diffusion_module.parameters()).dtype
                static_cache = model.diffusion_module.prepare_static_cache(
                    input_feature_dict=feat_dict_gpu,
                    z_trunk=z_trunk.to(dtype=param_dtype),
                    inplace_safe=True,
                )

            mask_5 = torch.from_numpy(mask_0).to(device).unsqueeze(0).expand(5, -1)
            # Prepare frame-0 conditioning coords with unresolved atoms placed at resolved centroid
            # so centered input puts unresolved atoms at [0, 0, 0] (matching training convention),
            # while saved coords[0] retains exact raw frame-0 coordinates.
            x_cond_frame0_np = coords_frame0.copy()
            if mask_0.any() and not mask_0.all():
                center0 = (
                    x_cond_frame0_np[mask_0]
                    .mean(axis=0, dtype=np.float64)
                    .astype(np.float32)
                )
                x_cond_frame0_np[~mask_0] = center0

            for rep in pending_reps:
                traj_path = rna_out_dir / f"traj_{rep}.npz"
                t_rep_start = time.time()

                coords_buf = np.empty(
                    (1 + CHUNK_NEW_FRAMES * n_chunks, n_atoms, 3), dtype=np.float32
                )
                coords_buf[0] = coords_frame0
                n_valid_frames = 1
                x_curr = x_cond_frame0_np.copy()
                diverged = False
                diverged_frame = -1

                logger.info(
                    "[RNA %d/%d %s (N=%d, A=%d)] Starting rep %d/%d (%d chunks -> %d frames)",
                    rna_idx,
                    len(selected_rna_ids),
                    rna_id,
                    n_tokens,
                    n_atoms,
                    rep + 1,
                    n_trajectories,
                    n_chunks,
                    target_total_frames,
                )

                for chunk_idx in range(n_chunks):
                    x_cond = torch.zeros(
                        (5, n_atoms, 3), device=device, dtype=torch.float32
                    )
                    x_cond[0] = torch.from_numpy(x_curr).to(device)
                    chunk_seed = derive_chunk_seed(seed, rna_id, rep, chunk_idx)

                    with amp_ctx:
                        pred_traj = model.sample_trajectory(
                            x_cond=x_cond,
                            cond_frame_mask=cond_mask,
                            frame_times_ns=frame_times_ns,
                            input_feature_dict=feat_dict_gpu,
                            s_inputs=s_inputs,
                            s_trunk=s_trunk,
                            z_trunk=z_trunk,
                            n_samples=1,
                            sampler_cfg=sampler_cfg,
                            sample_chunk_size=1,
                            seed=chunk_seed,
                            coord_mask=mask_5,
                            static_cache=static_cache,
                        )  # [1, 5, A, 3]

                    pred_4 = (
                        pred_traj[0, 1:5].detach().float().cpu().numpy()
                    )  # [4, A, 3]
                    del pred_traj, x_cond

                    if not np.isfinite(pred_4).all():
                        diverged = True
                        diverged_frame = int(CHUNK_NEW_FRAMES * chunk_idx + 1)
                        logger.error(
                            "[%s rep %d] Non-finite coordinates at chunk %d "
                            "(diverged_frame=%d); stopping cleanly with %d valid frames.",
                            rna_id,
                            rep,
                            chunk_idx,
                            diverged_frame,
                            n_valid_frames,
                        )
                        break

                    coords_buf[n_valid_frames : n_valid_frames + CHUNK_NEW_FRAMES] = (
                        pred_4
                    )
                    n_valid_frames += CHUNK_NEW_FRAMES
                    x_curr = pred_4[-1]

                    if (chunk_idx + 1) % 25 == 0 or (chunk_idx + 1) == n_chunks:
                        elapsed = time.time() - t_rep_start
                        done_chunks = chunk_idx + 1
                        eta = elapsed * (n_chunks - done_chunks) / float(done_chunks)
                        logger.info(
                            "[%s rep %d/%d] chunk %d/%d (frames=%d, t=%.1fns) "
                            "elapsed=%.1fs eta=%.1fs",
                            rna_id,
                            rep + 1,
                            n_trajectories,
                            done_chunks,
                            n_chunks,
                            min(n_valid_frames, target_total_frames),
                            (min(n_valid_frames, target_total_frames) - 1)
                            * STEP_PS
                            / 1000.0,
                            elapsed,
                            eta,
                        )

                n_save_frames = (
                    n_valid_frames
                    if diverged
                    else min(n_valid_frames, target_total_frames)
                )
                coords_out = np.ascontiguousarray(
                    coords_buf[:n_save_frames], dtype=np.float32
                )
                times_ps_out = (
                    np.arange(n_save_frames, dtype=np.float32) * np.float32(STEP_PS)
                )

                _atomic_save_npz(
                    traj_path,
                    coords=coords_out,
                    times_ps=times_ps_out,
                    atom_names=topo_meta["atom_names"],
                    res_ids=topo_meta["res_ids"],
                    res_names=topo_meta["res_names"],
                    chain_ids=topo_meta["chain_ids"],
                    elements=topo_meta["elements"],
                    coord_mask=mask_0,
                    diverged=np.bool_(diverged),
                    diverged_frame=np.int32(diverged_frame),
                )

                rep_elapsed = time.time() - t_rep_start
                trajectories_records.append(
                    {
                        "rna_id": rna_id,
                        "replicate": int(rep),
                        "n_tokens": int(n_tokens),
                        "n_atoms": int(n_atoms),
                        "n_frames": int(n_save_frames),
                        "duration_ns": float(times_ps_out[-1] / 1000.0),
                        "topology_pdb": str(topology_path.resolve()),
                        "traj_npz": str(traj_path.resolve()),
                        "diverged": bool(diverged),
                        "diverged_frame": int(diverged_frame),
                        "elapsed_sec": float(rep_elapsed),
                        "skipped_existing": False,
                    }
                )
                _atomic_write_json(manifest_path, _build_manifest())
                logger.info(
                    "[%s rep %d/%d] Saved %s (%d frames, %.1f ns, diverged=%s) in %.1fs",
                    rna_id,
                    rep + 1,
                    n_trajectories,
                    traj_path.name,
                    n_save_frames,
                    float(times_ps_out[-1] / 1000.0),
                    diverged,
                    rep_elapsed,
                )

        except torch.cuda.OutOfMemoryError as exc:
            msg = f"CUDA out of memory during rollout: {exc}"
            logger.error("[%s] %s", rna_id, msg)
            failures[rna_id] = msg
            _atomic_write_json(manifest_path, _build_manifest())
        finally:
            del feat_dict_gpu, s_inputs, s_trunk, z_trunk, static_cache
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    final_manifest = _build_manifest()
    final_manifest["total_elapsed_sec"] = float(time.time() - t_global_start)
    _atomic_write_json(manifest_path, final_manifest)
    logger.info(
        "Long-trajectory rollout complete: %d trajectories saved, %d failures, elapsed=%.1fs -> %s",
        len(trajectories_records),
        len(failures),
        final_manifest["total_elapsed_sec"],
        manifest_path,
    )
    return final_manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run iterative 100 ns (4-frame block) long-trajectory rollouts for RNADynNet."
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prepared_dir", type=str, required=True)
    parser.add_argument("--static_trunk_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--rna_ids",
        nargs="*",
        default=None,
        help="Optional RNA IDs (space- or comma-separated). Defaults to the 5 representative val RNAs.",
    )
    parser.add_argument("--n_trajectories", type=int, default=3)
    parser.add_argument("--target_ns", type=float, default=100.0)
    parser.add_argument(
        "--n_chunks",
        type=int,
        default=-1,
        help="Optional explicit chunk count override (each chunk adds 4 frames = 0.4 ns).",
    )
    parser.add_argument("--n_steps", type=int, default=50)
    parser.add_argument(
        "--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"]
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke mode: 1 RNA (4ZNP_1_A_decoys), 1 trajectory, 2 chunks (9 frames), n_steps=10.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    manifest = rollout_100ns(
        checkpoint_path=args.checkpoint,
        prepared_dir=args.prepared_dir,
        static_trunk_dir=args.static_trunk_dir or None,
        output_dir=args.output_dir,
        rna_ids=args.rna_ids,
        n_trajectories=args.n_trajectories,
        target_ns=args.target_ns,
        n_chunks_override=args.n_chunks,
        n_steps=args.n_steps,
        dtype=args.dtype,
        seed=args.seed,
        use_ema=not args.no_ema,
        overwrite=args.overwrite,
        smoke=args.smoke,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
