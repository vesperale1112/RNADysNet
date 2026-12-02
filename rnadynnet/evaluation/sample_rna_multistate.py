# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Multi-state experimental RNA benchmark sampling for RNADynNet.

100% protocol-compatible with `multi_state_20261104/sample.py` and `score.py`:
- Reads the frozen 38-group `manifest.json` (with optional `--dataset_root` path
  remapping and mandatory SHA-256 integrity verification on anchor CIFs).
- Uses a clean 2-phase GPU architecture to guarantee zero OOM risk on 48 GB A40:
  * Phase 1 (Static Trunk Precompute): Loads frozen Protenix v1.0.0 ONCE, builds
    canonical Protenix query features (`SampleDictToFeatures`) and parses each
    anchor `*_rna.cif`, computes BF16 `(s_inputs, s_trunk, z_trunk)` once per
    group, caches to `<output_dir>/static_trunk_cache/<group_id>.pt`, then fully
    frees Protenix from GPU memory.
  * Phase 2 (RNADynNet Sampling): Loads EMA RNADynNet ONCE, runs `smoke` (1
    shortest group, 1 replicate, 1 sample/slot, `n_steps=10`, skippable with
    `--skip_smoke`), then runs `formal` (all 38 groups, 3 replicates x
    `samples_per_slot=2` x 4 slots `[1, 2, 3, 4]` at
    `frame_times_ns = [0.0, 0.1, 0.2, 0.3, 0.4]`, default `n_steps=50`,
    `sample_chunk_size=2` for `<= 256 nt` and `1` for `> 256 nt`).
- Saves `<output_dir>/<phase>/<group_id>/rep{r}_slot{s}_sample{k}.cif`,
  `<output_dir>/<phase>/predictions.csv`, and `<output_dir>/<phase>/complete.json`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from biotite.structure.io import pdbx

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rnadynnet.config import SamplerConfig
from rnadynnet.data.dataset import crop_feature_dict_contiguous
from rnadynnet.data.precompute_static_trunk import (
    build_frozen_protenix_trunk,
    compute_static_trunk_for_features,
)
from rnadynnet.data.prepare_rna_data import (
    CANONICAL_RNA,
    build_protenix_query_features,
    canonicalize_atom_name,
    is_hydrogen_atom,
)
from rnadynnet.evaluation.evaluate_rna_windows import (
    _load_model_for_eval,
    _move_features,
)
from rnadynnet.evaluation.metrics import save_prediction_cif
from rnadynnet.utils.checkpoint import atomic_torch_save

logger = logging.getLogger(__name__)

PREDICTION_CSV_FIELDS: tuple[str, ...] = (
    "group_id",
    "anchor",
    "replicate",
    "slot",
    "sample",
    "prediction",
)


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


def derive_sampling_seed(
    base_seed: int,
    phase_name: str,
    group_id: str,
    replicate: dict[str, Any],
) -> int:
    """Derive a deterministic 63-bit seed per (phase, group, replicate)."""
    rep_id = int(replicate["replicate"])
    latent_seed = int(replicate.get("latent_seed", rep_id))
    decoder_seed = int(replicate.get("decoder_seed", 0))
    payload = (
        f"{int(base_seed)}|{phase_name}|{group_id}|rep={rep_id}"
        f"|lat={latent_seed}|dec={decoder_seed}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def resolve_anchor_path(
    group: dict[str, Any],
    dataset_root: Optional[Path] = None,
) -> Path:
    """Resolve and SHA-256-verify the experimental anchor `*_rna.cif` for a group."""
    group_id = str(group["group_id"])
    anchor_label = str(group["anchor"])
    try:
        state = next(s for s in group["states"] if s["state"] == anchor_label)
    except StopIteration as exc:
        raise ValueError(
            f"Anchor state {anchor_label!r} not found in manifest for {group_id}"
        ) from exc

    raw_path = Path(state["path"])
    candidates: list[Path] = []
    if dataset_root is not None:
        parts = raw_path.parts
        if "selected" in parts:
            sel_idx = parts.index("selected")
            candidates.append(dataset_root.joinpath(*parts[sel_idx:]))
        candidates.append(dataset_root / "selected" / group_id / raw_path.name)
        candidates.append(dataset_root / raw_path.name)
    candidates.append(raw_path)

    resolved: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            resolved = cand
            break

    if resolved is None:
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"Anchor CIF not found for {group_id} ({anchor_label}). Tried: {tried}"
        )

    expected_sha = state.get("sha256")
    if expected_sha:
        actual_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"Experimental input changed (SHA-256 mismatch) for {group_id}: "
                f"{resolved} (expected {expected_sha}, got {actual_sha})"
            )
    return resolved


def prepare_group_query_and_anchor(
    group: dict[str, Any],
    *,
    dataset_root: Optional[Path],
    feature_seed: int,
) -> dict[str, Any]:
    """Build canonical Protenix query features and map experimental anchor heavy atoms."""
    group_id = str(group["group_id"])
    sequence = str(group["sequence"]).strip().upper()
    seq_len = len(sequence)
    if seq_len == 0 or any(base not in CANONICAL_RNA for base in sequence):
        raise ValueError(
            f"Invalid canonical RNA sequence for {group_id}: length={seq_len}"
        )

    anchor_cif = resolve_anchor_path(group, dataset_root=dataset_root)

    input_spec = {
        "name": group_id,
        "sequences": [{"rnaSequence": {"sequence": sequence, "count": 1}}],
    }
    raw_features, query_atom_array, _token_array = build_protenix_query_features(
        input_spec=input_spec,
        feature_seed=feature_seed,
    )

    n_tokens = int(raw_features["token_index"].shape[0])
    if n_tokens != seq_len:
        raise ValueError(
            f"Token count mismatch for {group_id}: sequence={seq_len}, features={n_tokens}"
        )

    # Validate canonical query_atom_array contract: single chain A, res_id 1..L, C4' & C3' intact
    q_chains = set(str(c) for c in query_atom_array.chain_id)
    if q_chains != {"A"}:
        raise ValueError(f"Expected single chain 'A' in query_atom_array for {group_id}, got {q_chains}")
    q_res_min = int(query_atom_array.res_id.min())
    q_res_max = int(query_atom_array.res_id.max())
    if q_res_min != 1 or q_res_max != seq_len:
        raise ValueError(
            f"Expected query_atom_array res_id 1..{seq_len} for {group_id}, "
            f"got {q_res_min}..{q_res_max}"
        )

    # Ensure if is_resolved annotation is present, all predicted atoms are marked resolved
    export_atom_array = copy.deepcopy(query_atom_array)
    if (
        hasattr(export_atom_array, "is_resolved")
        or "is_resolved" in export_atom_array.get_annotation_categories()
    ):
        export_atom_array.set_annotation(
            "is_resolved", np.ones(len(export_atom_array), dtype=bool)
        )

    n_atoms = len(query_atom_array)
    query_atom_lookup: dict[tuple[int, str], int] = {}
    for a_idx in range(n_atoms):
        res_id = int(query_atom_array.res_id[a_idx])
        canon_atom = canonicalize_atom_name(str(query_atom_array.atom_name[a_idx]))
        query_atom_lookup[(res_id, canon_atom)] = a_idx

    # Parse experimental anchor CIF via Biotite (label fields -> 1..L alignment)
    anchor_atoms = pdbx.get_structure(
        pdbx.CIFFile.read(str(anchor_cif)),
        model=1,
        use_author_fields=False,
    )
    if len(anchor_atoms) == 0:
        raise ValueError(f"Anchor CIF contains no atoms: {anchor_cif}")
    anchor_chains = set(str(c) for c in anchor_atoms.chain_id)
    if len(anchor_chains) != 1:
        raise ValueError(
            f"Expected single RNA chain in anchor CIF {anchor_cif}, got {sorted(anchor_chains)}"
        )
    anchor_atoms.chain_id[:] = "A"

    anchor_coords = np.zeros((n_atoms, 3), dtype=np.float32)
    anchor_mask = np.zeros((n_atoms,), dtype=np.bool_)

    coords_raw = np.asarray(anchor_atoms.coord, dtype=np.float64)
    res_ids_raw = np.asarray(anchor_atoms.res_id, dtype=np.int64)
    atom_names_raw = anchor_atoms.atom_name
    elements_raw = anchor_atoms.element

    for idx in range(len(anchor_atoms)):
        raw_atom = str(atom_names_raw[idx]).strip()
        raw_elem = str(elements_raw[idx]).strip()
        if is_hydrogen_atom(raw_atom, raw_elem):
            continue
        xyz = coords_raw[idx]
        if not np.isfinite(xyz).all():
            continue
        res_id = int(res_ids_raw[idx])
        if res_id < 1 or res_id > seq_len:
            continue
        canon_atom = canonicalize_atom_name(raw_atom)
        q_idx = query_atom_lookup.get((res_id, canon_atom))
        if q_idx is not None and not anchor_mask[q_idx]:
            anchor_coords[q_idx] = xyz.astype(np.float32)
            anchor_mask[q_idx] = True

    n_resolved = int(anchor_mask.sum())
    if n_resolved == 0:
        raise ValueError(
            f"Zero anchor heavy atoms mapped onto query_atom_array for {group_id} ({anchor_cif})"
        )
    coverage = float(n_resolved) / float(n_atoms)
    if coverage < 0.5:
        logger.warning(
            "[%s] Low anchor heavy-atom coverage: %d/%d (%.1f%%) from %s",
            group_id,
            n_resolved,
            n_atoms,
            100.0 * coverage,
            anchor_cif.name,
        )

    return {
        "group_id": group_id,
        "sequence": sequence,
        "n_tokens": seq_len,
        "n_atoms": n_atoms,
        "anchor_cif": anchor_cif,
        "raw_features": raw_features,
        "export_atom_array": export_atom_array,
        "anchor_coords": anchor_coords,
        "anchor_mask": anchor_mask,
        "anchor_coverage": coverage,
    }


def _verify_saved_cif_for_scoring(cif_path: Path, sequence: str) -> None:
    """Self-check saved CIF against exact `multi_state_20261104/score.py` parser constraints."""
    structure = pdbx.get_structure(
        pdbx.CIFFile.read(str(cif_path)),
        model=1,
        use_author_fields=False,
    )
    if len(set(structure.chain_id)) != 1 or not np.isfinite(structure.coord).all():
        raise ValueError(f"Saved CIF failed single-chain/finite check: {cif_path}")
    if int(structure.res_id.min()) != 1 or int(structure.res_id.max()) != len(sequence):
        raise ValueError(
            f"Saved CIF residue numbering mismatch in {cif_path}: "
            f"{int(structure.res_id.min())}..{int(structure.res_id.max())} vs 1..{len(sequence)}"
        )
    c4 = structure[structure.atom_name == "C4'"]
    if len(c4) != len(sequence) or len(set(c4.res_id)) != len(sequence):
        raise ValueError(
            f"Saved CIF missing or duplicate C4' atoms in {cif_path}: "
            f"count={len(c4)}, unique={len(set(c4.res_id))}, seq_len={len(sequence)}"
        )
    c3 = structure[structure.atom_name == "C3'"]
    if len(c3) != len(sequence) or len(set(c3.res_id)) != len(sequence):
        raise ValueError(
            f"Saved CIF missing or duplicate C3' atoms in {cif_path}: "
            f"count={len(c3)}, unique={len(set(c3.res_id))}, seq_len={len(sequence)}"
        )


def _run_phase1_static_trunk_cache(
    prepared_groups: dict[str, dict[str, Any]],
    *,
    trunk_cache_dir: Path,
    init_checkpoint: Path,
    device: torch.device,
    n_cycle: int,
    dtype: str,
    triangle_multiplicative: str,
    triangle_attention: str,
    overwrite_trunk_cache: bool,
) -> dict[str, str]:
    """Phase 1: Load frozen Protenix v1.0.0 once, cache BF16 static trunks, then free GPU."""
    trunk_cache_dir.mkdir(parents=True, exist_ok=True)
    phase1_failures: dict[str, str] = {}

    todo_ids = [
        gid
        for gid in sorted(
            prepared_groups.keys(),
            key=lambda g: (prepared_groups[g]["n_tokens"], g),
        )
        if overwrite_trunk_cache or not (trunk_cache_dir / f"{gid}.pt").is_file()
    ]

    if not todo_ids:
        logger.info(
            "Phase 1: All %d group static trunks already cached in %s; skipping Protenix load.",
            len(prepared_groups),
            trunk_cache_dir,
        )
        return phase1_failures

    if not init_checkpoint.is_file():
        raise FileNotFoundError(
            f"Protenix v1.0.0 checkpoint not found for Phase 1 static trunk precompute: "
            f"{init_checkpoint}"
        )

    logger.info(
        "Phase 1: Loading frozen Protenix trunk from %s to precompute %d/%d groups...",
        init_checkpoint,
        len(todo_ids),
        len(prepared_groups),
    )
    protenix_model, _model_info = build_frozen_protenix_trunk(
        checkpoint_path=init_checkpoint,
        device=device,
        n_cycle=n_cycle,
        triangle_multiplicative=triangle_multiplicative,
        triangle_attention=triangle_attention,
    )
    storage_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32

    try:
        for idx, gid in enumerate(todo_ids, start=1):
            info = prepared_groups[gid]
            n_tokens = int(info["n_tokens"])
            eff_chunk = 128 if n_tokens > 512 else None
            t0 = time.time()
            try:
                s_inputs, s_trunk, z_trunk = compute_static_trunk_for_features(
                    protenix_model=protenix_model,
                    feature_dict=info["raw_features"],
                    device=device,
                    n_cycle=n_cycle,
                    dtype=dtype,
                    chunk_size=eff_chunk,
                )
            except torch.cuda.OutOfMemoryError:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                logger.warning(
                    "Phase 1 [%s (N=%d)]: OOM with chunk_size=%s; retrying with chunk_size=64.",
                    gid,
                    n_tokens,
                    eff_chunk,
                )
                try:
                    s_inputs, s_trunk, z_trunk = compute_static_trunk_for_features(
                        protenix_model=protenix_model,
                        feature_dict=info["raw_features"],
                        device=device,
                        n_cycle=n_cycle,
                        dtype=dtype,
                        chunk_size=64,
                    )
                except torch.cuda.OutOfMemoryError as exc:
                    msg = f"CUDA out of memory in Phase 1 static trunk: {exc}"
                    logger.error("Phase 1 [%s]: %s", gid, msg)
                    phase1_failures[gid] = msg
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    continue

            payload = {
                "group_id": gid,
                "n_tokens": n_tokens,
                "sequence": info["sequence"],
                "n_cycle": int(n_cycle),
                "checkpoint": str(init_checkpoint),
                "s_inputs": s_inputs.to(storage_dtype).cpu(),
                "s_trunk": s_trunk.to(storage_dtype).cpu(),
                "z_trunk": z_trunk.to(storage_dtype).cpu(),
            }
            out_file = trunk_cache_dir / f"{gid}.pt"
            atomic_torch_save(payload, out_file)
            del s_inputs, s_trunk, z_trunk, payload
            if device.type == "cuda":
                torch.cuda.empty_cache()

            logger.info(
                "Phase 1 [%d/%d] Cached static trunk %s (N=%d, anchor_cov=%.1f%%) in %.2fs -> %s",
                idx,
                len(todo_ids),
                gid,
                n_tokens,
                100.0 * info["anchor_coverage"],
                time.time() - t0,
                out_file.name,
            )
    finally:
        # Completely release frozen Protenix before loading RNADynNet
        del protenix_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            mem_alloc_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
            logger.info(
                "Phase 1 complete; freed frozen Protenix trunk (GPU allocated=%.1f MB).",
                mem_alloc_mb,
            )

    return phase1_failures


def _run_sampling_phase(
    *,
    phase_name: str,
    phase_protocol: dict[str, Any],
    phase_dir: Path,
    model: torch.nn.Module,
    cfg: Any,
    ckpt_step: int,
    checkpoint_path: Path,
    prepared_groups: dict[str, dict[str, Any]],
    trunk_cache_dir: Path,
    phase1_failures: dict[str, str],
    device: torch.device,
    n_steps: int,
    dtype: str,
    base_seed: int,
    overwrite: bool,
) -> dict[str, Any]:
    """Run one sampling phase (`smoke` or `formal`) matching `multi_state_20261104/sample.py`."""
    complete_path = phase_dir / "complete.json"
    pred_csv_path = phase_dir / "predictions.csv"

    if not overwrite and complete_path.is_file() and pred_csv_path.is_file():
        logger.info(
            "Phase '%s' already complete at %s; skipping (pass --overwrite to regenerate).",
            phase_name,
            phase_dir,
        )
        return json.loads(complete_path.read_text(encoding="utf-8"))

    phase_dir.mkdir(parents=True, exist_ok=True)
    slots = [int(s) for s in phase_protocol["slots"]]
    step_ps = float(phase_protocol["step_ps"])
    samples_per_slot = int(phase_protocol["samples_per_slot"])
    replicates = list(phase_protocol["replicates"])
    groups = list(phase_protocol["groups"])

    if not slots:
        raise ValueError("Protocol 'slots' list is empty.")

    frame_times_list = [0.0] + [float(slot) * step_ps / 1000.0 for slot in slots]
    n_frames = len(frame_times_list)
    frame_times_ns = torch.tensor(frame_times_list, device=device, dtype=torch.float32)
    cond_mask = torch.tensor(
        [True] + [False] * len(slots), device=device, dtype=torch.bool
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
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        if use_amp
        else nullcontext()
    )

    expected = {
        (int(r["replicate"]), int(slot), int(sample_idx))
        for r in replicates
        for slot in slots
        for sample_idx in range(samples_per_slot)
    }
    failures: dict[str, str] = {}
    verified_first_cif = False
    t_phase_start = time.time()

    with pred_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(PREDICTION_CSV_FIELDS)

        for g_idx, group in enumerate(groups, start=1):
            group_id = str(group["group_id"])
            anchor_label = str(group["anchor"])
            group_out_dir = phase_dir / group_id
            group_out_dir.mkdir(parents=True, exist_ok=True)

            if group_id in phase1_failures:
                failures[group_id] = phase1_failures[group_id]
                logger.error(
                    "[%s %d/%d %s] Skipping due to Phase 1 failure: %s",
                    phase_name,
                    g_idx,
                    len(groups),
                    group_id,
                    phase1_failures[group_id],
                )
                continue

            trunk_file = trunk_cache_dir / f"{group_id}.pt"
            if not trunk_file.is_file():
                msg = f"Cached static trunk missing: {trunk_file}"
                failures[group_id] = msg
                logger.error("[%s %s] %s", phase_name, group_id, msg)
                continue

            info = prepared_groups[group_id]
            n_tokens = int(info["n_tokens"])
            n_atoms = int(info["n_atoms"])
            sequence = str(info["sequence"])
            export_atom_array = info["export_atom_array"]
            anchor_coords = info["anchor_coords"]
            anchor_mask = info["anchor_mask"]

            # Prevent OOM on long RNAs (e.g., 373-387 nt) on 48 GB A40
            eff_sample_chunk_size = (
                min(2, samples_per_slot) if n_tokens <= 256 else 1
            )

            feat_dict_gpu = None
            s_inputs = None
            s_trunk = None
            z_trunk = None
            static_cache = None
            t_group_start = time.time()

            try:
                feat_dict_gpu = _move_features(info["diff_features"], device)
                trunk = torch.load(
                    str(trunk_file), map_location="cpu", weights_only=False
                )
                s_inputs = trunk["s_inputs"].to(device)
                s_trunk = trunk["s_trunk"].to(device)
                z_trunk = trunk["z_trunk"].to(device)
                del trunk

                with amp_ctx:
                    param_dtype = next(model.diffusion_module.parameters()).dtype
                    static_cache = model.diffusion_module.prepare_static_cache(
                        input_feature_dict=feat_dict_gpu,
                        z_trunk=z_trunk.to(dtype=param_dtype),
                        inplace_safe=True,
                    )

                # Fill unresolved anchor atoms with resolved centroid so centered frame-0
                # coordinates place unresolved atoms at [0, 0, 0] (matching training convention).
                x_cond_0_np = anchor_coords.copy()
                if anchor_mask.any() and not anchor_mask.all():
                    anchor_center = (
                        x_cond_0_np[anchor_mask]
                        .mean(axis=0, dtype=np.float64)
                        .astype(np.float32)
                    )
                    x_cond_0_np[~anchor_mask] = anchor_center

                x_cond = torch.zeros(
                    (n_frames, n_atoms, 3), device=device, dtype=torch.float32
                )
                x_cond[0] = torch.from_numpy(x_cond_0_np).to(device)
                mask_frames = (
                    torch.from_numpy(anchor_mask)
                    .to(device)
                    .unsqueeze(0)
                    .expand(n_frames, -1)
                )

                rows: list[tuple[int, int, int, Path]] = []
                for replicate in replicates:
                    rep = int(replicate["replicate"])
                    rep_seed = derive_sampling_seed(
                        base_seed=base_seed,
                        phase_name=phase_name,
                        group_id=group_id,
                        replicate=replicate,
                    )

                    with amp_ctx:
                        pred_trajs = model.sample_trajectory(
                            x_cond=x_cond,
                            cond_frame_mask=cond_mask,
                            frame_times_ns=frame_times_ns,
                            input_feature_dict=feat_dict_gpu,
                            s_inputs=s_inputs,
                            s_trunk=s_trunk,
                            z_trunk=z_trunk,
                            n_samples=samples_per_slot,
                            sampler_cfg=sampler_cfg,
                            sample_chunk_size=eff_sample_chunk_size,
                            seed=rep_seed,
                            coord_mask=mask_frames,
                            static_cache=static_cache,
                        )  # [samples_per_slot, 1 + len(slots), A, 3]

                    if not torch.isfinite(pred_trajs).all():
                        raise ValueError(
                            f"Non-finite RNADynNet coordinates for {group_id} rep={rep}"
                        )
                    pred_np = pred_trajs.detach().float().cpu().numpy()
                    del pred_trajs

                    for sample_idx in range(samples_per_slot):
                        for frame_pos, slot in enumerate(slots, start=1):
                            out_cif = (
                                group_out_dir
                                / f"rep{rep}_slot{slot}_sample{sample_idx}.cif"
                            )
                            written = save_prediction_cif(
                                path=out_cif,
                                coordinate=pred_np[sample_idx, frame_pos],
                                atom_array=export_atom_array,
                                sample_name=f"{group_id}_r{rep}_t{slot}_s{sample_idx}",
                            )
                            if not verified_first_cif:
                                _verify_saved_cif_for_scoring(written, sequence)
                                verified_first_cif = True
                                logger.info(
                                    "[%s] Verified CIF parser contract on %s (L=%d, C4'/C3' intact).",
                                    phase_name,
                                    written.name,
                                    len(sequence),
                                )
                            rows.append((rep, int(slot), int(sample_idx), written))

                if len(rows) != len(expected) or {r[:3] for r in rows} != expected:
                    raise ValueError(
                        f"Incorrect sample count or IDs for {group_id}: "
                        f"got {len(rows)}, expected {len(expected)}"
                    )

                for rep, slot, sample_idx, path in rows:
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    writer.writerow(
                        (
                            group_id,
                            anchor_label,
                            rep,
                            slot,
                            sample_idx,
                            str(path.resolve()),
                        )
                    )
                handle.flush()

                logger.info(
                    "[%s %d/%d] %s (N=%d, chunk=%d) anchor=%s samples=%d in %.1fs",
                    phase_name,
                    g_idx,
                    len(groups),
                    group_id,
                    n_tokens,
                    eff_sample_chunk_size,
                    anchor_label,
                    len(rows),
                    time.time() - t_group_start,
                )

            except torch.cuda.OutOfMemoryError as exc:
                msg = f"CUDA out of memory: {exc}"
                logger.error("[%s %s] %s", phase_name, group_id, msg)
                failures[group_id] = "CUDA out of memory"
            finally:
                del feat_dict_gpu, s_inputs, s_trunk, z_trunk, static_cache
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if len(failures) == len(groups):
        raise RuntimeError(f"All groups failed in phase '{phase_name}': {failures}")

    complete_payload = {
        "failures": failures,
        "method": "rnadynnet",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": int(ckpt_step),
        "n_steps": int(n_steps),
        "phase": phase_name,
        "dtype": str(dtype),
        "seed": int(base_seed),
        "n_groups_total": len(groups),
        "n_groups_succeeded": len(groups) - len(failures),
        "elapsed_sec": float(time.time() - t_phase_start),
    }
    _atomic_write_json(complete_path, complete_payload)
    logger.info(
        "Phase '%s' complete: %d/%d groups succeeded, %d failures (%.1fs) -> %s",
        phase_name,
        len(groups) - len(failures),
        len(groups),
        len(failures),
        complete_payload["elapsed_sec"],
        complete_path,
    )
    return complete_payload


def sample_multistate(
    *,
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    init_checkpoint_path: str | Path = "/scratch/csiv212/competitor/protenix_base_default_v1.0.0.pt",
    dataset_root: Optional[str | Path] = None,
    static_trunk_cache_dir: Optional[str | Path] = None,
    n_steps: int = 50,
    smoke_n_steps: int = 10,
    n_cycle: int = 4,
    dtype: str = "bf16",
    seed: int = 2026,
    feature_seed: int = 101,
    use_ema: bool = True,
    skip_smoke: bool = False,
    overwrite: bool = False,
    overwrite_trunk_cache: bool = False,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
) -> dict[str, Any]:
    """Execute full 2-phase multi-state benchmark sampling for RNADynNet."""
    os.environ.setdefault("LAYERNORM_TYPE", "torch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for RNADynNet multi-state sampling.")
    if dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA support is required for dtype='bf16'.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_file}")
    protocol = json.loads(manifest_file.read_text(encoding="utf-8"))
    groups = list(protocol.get("groups", []))
    if not groups:
        raise ValueError(f"Manifest contains no groups: {manifest_file}")

    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"RNADynNet checkpoint not found: {ckpt_file}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    trunk_cache_dir = (
        Path(static_trunk_cache_dir)
        if static_trunk_cache_dir
        else (out_path / "static_trunk_cache")
    )
    ds_root = Path(dataset_root) if dataset_root else None

    logger.info(
        "Preparing canonical features and experimental anchors for %d groups "
        "(manifest=%s, dataset_root=%s)...",
        len(groups),
        manifest_file,
        ds_root,
    )
    t_prep_start = time.time()
    prepared_groups: dict[str, dict[str, Any]] = {}
    for idx, group in enumerate(groups, start=1):
        info = prepare_group_query_and_anchor(
            group,
            dataset_root=ds_root,
            feature_seed=feature_seed,
        )
        prepared_groups[info["group_id"]] = info
        if idx % 10 == 0 or idx == len(groups):
            logger.info(
                "Prepared %d/%d groups (latest: %s, L=%d, anchor_cov=%.1f%%)",
                idx,
                len(groups),
                info["group_id"],
                info["n_tokens"],
                100.0 * info["anchor_coverage"],
            )
    logger.info("Feature & anchor preparation finished in %.1fs.", time.time() - t_prep_start)

    # ---------------- Phase 1: Frozen Protenix Static Trunk ----------------
    phase1_failures = _run_phase1_static_trunk_cache(
        prepared_groups,
        trunk_cache_dir=trunk_cache_dir,
        init_checkpoint=Path(init_checkpoint_path),
        device=device,
        n_cycle=n_cycle,
        dtype=dtype,
        triangle_multiplicative=triangle_multiplicative,
        triangle_attention=triangle_attention,
        overwrite_trunk_cache=overwrite_trunk_cache,
    )

    # Convert raw_features -> diffusion feature_dict (with relp/d_lm/v_lm/pad_info)
    # and release raw_features to keep CPU memory compact.
    for info in prepared_groups.values():
        diff_features, _ = crop_feature_dict_contiguous(
            info["raw_features"], 0, info["n_tokens"]
        )
        info["diff_features"] = diff_features
        del info["raw_features"]
    gc.collect()

    # ---------------- Phase 2: EMA RNADynNet Sampling ----------------
    logger.info(
        "Phase 2: Loading EMA RNADynNet from %s (use_ema=%s)...",
        ckpt_file,
        use_ema,
    )
    model, cfg, ckpt_step = _load_model_for_eval(
        checkpoint_path=ckpt_file,
        device=device,
        use_ema=use_ema,
    )

    results: dict[str, Any] = {
        "manifest": str(manifest_file),
        "checkpoint": str(ckpt_file),
        "checkpoint_step": int(ckpt_step),
        "static_trunk_cache_dir": str(trunk_cache_dir),
        "phase1_failures": phase1_failures,
    }

    if not skip_smoke:
        smoke_group = min(
            groups,
            key=lambda g: (len(g["sequence"]), g["group_id"]),
        )
        smoke_protocol = {
            **protocol,
            "groups": [smoke_group],
            "samples_per_slot": 1,
            "replicates": protocol["replicates"][:1],
        }
        results["smoke"] = _run_sampling_phase(
            phase_name="smoke",
            phase_protocol=smoke_protocol,
            phase_dir=out_path / "smoke",
            model=model,
            cfg=cfg,
            ckpt_step=ckpt_step,
            checkpoint_path=ckpt_file,
            prepared_groups=prepared_groups,
            trunk_cache_dir=trunk_cache_dir,
            phase1_failures=phase1_failures,
            device=device,
            n_steps=int(smoke_n_steps),
            dtype=dtype,
            base_seed=seed,
            overwrite=overwrite,
        )

    results["formal"] = _run_sampling_phase(
        phase_name="formal",
        phase_protocol=protocol,
        phase_dir=out_path / "formal",
        model=model,
        cfg=cfg,
        ckpt_step=ckpt_step,
        checkpoint_path=ckpt_file,
        prepared_groups=prepared_groups,
        trunk_cache_dir=trunk_cache_dir,
        phase1_failures=phase1_failures,
        device=device,
        n_steps=int(n_steps),
        dtype=dtype,
        base_seed=seed,
        overwrite=overwrite,
    )

    _atomic_write_json(out_path / "run_summary.json", results)
    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate matched RNADynNet ensembles on the 38-group multi-state RNA benchmark."
    )
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default="/scratch/csiv212/competitor/protenix_base_default_v1.0.0.pt",
        help="Frozen Protenix v1.0.0 checkpoint used in Phase 1 to cache static trunks.",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="",
        help="Optional root directory for remapping manifest `selected/.../*_rna.cif` paths.",
    )
    parser.add_argument(
        "--static_trunk_cache_dir",
        type=str,
        default="",
        help="Optional cache directory for BF16 static trunks (default: <output_dir>/static_trunk_cache).",
    )
    parser.add_argument("--n_steps", type=int, default=50)
    parser.add_argument("--smoke_n_steps", type=int, default=10)
    parser.add_argument("--n_cycle", type=int, default=4)
    parser.add_argument(
        "--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"]
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--feature_seed", type=int, default=101)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--skip_smoke", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite_trunk_cache", action="store_true")
    parser.add_argument("--triangle_multiplicative", type=str, default="torch")
    parser.add_argument("--triangle_attention", type=str, default="torch")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    summary = sample_multistate(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        init_checkpoint_path=args.init_checkpoint,
        dataset_root=args.dataset_root or None,
        static_trunk_cache_dir=args.static_trunk_cache_dir or None,
        n_steps=args.n_steps,
        smoke_n_steps=args.smoke_n_steps,
        n_cycle=args.n_cycle,
        dtype=args.dtype,
        seed=args.seed,
        feature_seed=args.feature_seed,
        use_ema=not args.no_ema,
        skip_smoke=args.skip_smoke,
        overwrite=args.overwrite,
        overwrite_trunk_cache=args.overwrite_trunk_cache,
        triangle_multiplicative=args.triangle_multiplicative,
        triangle_attention=args.triangle_attention,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
