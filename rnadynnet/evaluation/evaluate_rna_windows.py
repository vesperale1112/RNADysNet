# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""RNAConformer-aligned 5-frame temporal benchmark evaluation for RNADynNet.

Evaluates RNADynNet (EMA denoiser) on the exact same windows as RNAConformer & ATMOS
(`formal_windows_31.csv`: 155 windows across 31 val RNAs; `formal_windows_20.csv`: 100 windows
across 20 val RNAs >= 50 nt; or `smoke_windows.csv`):
- Given frame 0 (0 ps), generates `--n_samples` (default 8) 5-frame trajectories
  (+100, +200, +300, +400 ps).
- Exports predicted `.cif` and ground-truth reference `.pdb`, scores with
  `USalign <pred> <ref> -mol RNA -outfmt 2` vs ground truth AND vs first-frame copy baseline.
- Computes geometry diagnostics (Bond MAE, O3'-P max, sugar chirality flip %, clash / 1k atoms)
  and optional single-conformer Physical Grounding descriptor accuracy (RMSF r/MAE,
  Covariance RMWD / Sym. KL / Ellipsoid IoU, NMC r/MAE).
- Outputs `structure_metrics.csv`, `per_rna.csv`, `summary.json`, and `evaluation_report.md`
  with All-31, `>=50 nt` (20-RNA Flow subset), and `<50 nt` (11-RNA) breakdowns.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import pickle
import random
import statistics
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rnadynnet.config import RNADynNetConfig, SamplerConfig
from rnadynnet.data.dataset import crop_feature_dict_contiguous
from rnadynnet.evaluation.metrics import (
    build_excluded_12_13_pairs,
    compute_geometry_metrics,
    compute_pg_descriptor_metrics,
    run_usalign,
    save_prediction_cif,
    save_structure_pdb,
)
from rnadynnet.model.rnadynnet import RNADynNet
from rnadynnet.utils.checkpoint import ModelEMA

logger = logging.getLogger(__name__)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_windows_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            frame_indices = tuple(
                int(x) for x in row["window_frame_indices"].split(",") if x.strip()
            )
            rows.append(
                {
                    "rna_id": str(row["rna_id"]).strip(),
                    "n_tokens": int(row["n_tokens"]),
                    "frame_indices": frame_indices,
                    "window_frame_indices": row["window_frame_indices"],
                }
            )
    if not rows:
        raise ValueError(f"Windows CSV is empty: {path}")
    return rows


def _move_features(feat_dict: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in feat_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        elif isinstance(v, dict):
            out[k] = _move_features(v, device)
        else:
            out[k] = v
    return out


def _load_model_for_eval(
    checkpoint_path: str | Path,
    device: torch.device,
    use_ema: bool = True,
) -> tuple[RNADynNet, RNADynNetConfig, int]:
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    cfg = RNADynNetConfig.from_dict(ckpt["config"]) if "config" in ckpt else RNADynNetConfig()
    # Disable activation checkpointing during inference for max throughput
    cfg.model.blocks_per_ckpt = None

    model = RNADynNet(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    if use_ema and "ema" in ckpt:
        ema = ModelEMA(model, decay=cfg.train.ema_decay)
        ema.load_state_dict(ckpt["ema"], device=torch.device("cpu"))
        ema.apply_to(model)
        logger.info("Applied EMA weights from checkpoint %s", checkpoint_path)
    model = model.to(device).eval()
    return model, cfg, int(ckpt.get("step", -1))


def _finite_mean(values: Sequence[float]) -> float:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    return float(statistics.fmean(clean)) if clean else float("nan")


def _bootstrap_ci(values: Sequence[float], n_resamples: int = 5000, seed: int = 2026) -> list[float]:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    if not clean:
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    n = len(clean)
    boot = sorted(statistics.fmean(rng.choices(clean, k=n)) for _ in range(n_resamples))
    lo = boot[int(0.025 * n_resamples)]
    hi = boot[min(n_resamples - 1, int(0.975 * n_resamples))]
    return [float(lo), float(hi)]


def evaluate_windows(
    *,
    checkpoint_path: str | Path,
    prepared_dir: str | Path,
    windows_csv: str | Path,
    output_dir: str | Path,
    usalign_binary: str | Path,
    static_trunk_dir: Optional[str | Path] = None,
    n_samples: int = 8,
    n_steps: int = 50,
    sample_chunk_size: int = 4,
    dtype: str = "bf16",
    seed: int = 101,
    use_ema: bool = True,
    max_windows: int = -1,
    eval_pg_descriptors: bool = True,
    keep_structures: bool = True,
) -> dict[str, Any]:
    os.environ.setdefault("LAYERNORM_TYPE", "torch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prep_path = Path(prepared_dir)
    trunk_path_root = Path(static_trunk_dir) if static_trunk_dir else (prep_path / "static_trunk")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    usalign_path = Path(usalign_binary)
    if not usalign_path.is_file():
        raise FileNotFoundError(
            f"USalign binary not found at {usalign_path}. Pass --usalign_binary."
        )

    windows = _read_windows_csv(Path(windows_csv))
    if max_windows > 0:
        windows = windows[:max_windows]

    model, cfg, ckpt_step = _load_model_for_eval(checkpoint_path, device, use_ema=use_ema)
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

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    # Group windows by RNA ID so static cache, features, and atom_array are loaded once per RNA
    windows_by_rna: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in windows:
        windows_by_rna[row["rna_id"]].append(row)

    structure_rows: list[dict[str, Any]] = []
    pg_rows: list[dict[str, Any]] = []

    t_eval_start = time.time()
    for rna_idx, rna_id in enumerate(sorted(windows_by_rna.keys()), start=1):
        rna_dir = prep_path / "rnas" / rna_id
        trunk_file = trunk_path_root / f"{rna_id}.pt"
        if not rna_dir.is_dir():
            raise FileNotFoundError(f"Prepared RNA directory missing: {rna_dir}")
        if not trunk_file.is_file():
            raise FileNotFoundError(f"Static trunk cache missing: {trunk_file}")

        full_features = torch.load(
            str(rna_dir / "features.pt"), map_location="cpu", weights_only=False
        )
        n_tokens_full = int(full_features["token_index"].shape[0])
        feat_dict, _ = crop_feature_dict_contiguous(full_features, 0, n_tokens_full)
        feat_dict = _move_features(feat_dict, device)

        trunk = torch.load(str(trunk_file), map_location="cpu", weights_only=False)
        s_inputs = trunk["s_inputs"].to(device)
        s_trunk = trunk["s_trunk"].to(device)
        z_trunk = trunk["z_trunk"].to(device)

        with (rna_dir / "query_atom_array.pkl").open("rb") as fh:
            query_atom_array = pickle.load(fh)

        with np.load(rna_dir / "trajectory.npz") as npz:
            coords_all = npz["coords"]
            coord_mask_all = npz["coord_mask"]
            times_ps_all = npz["times_ps"]
            c1_indices = npz["c1_indices"]
            c3_indices = npz["c3_indices"]
            c4_indices = npz["c4_indices"]
            bond_pairs = npz["bond_pairs"]
            o3p_bond_pairs = npz["o3p_bond_pairs"]
            chiral_quads = npz["chiral_quads"]
            cov_global_true = npz["cov_global"]
            nmc_true = npz["nmc"]
            pg_valid_mask = npz["pg_valid_mask"]

        n_atoms = coords_all.shape[1]
        excluded_12_13 = build_excluded_12_13_pairs(bond_pairs, n_atoms)

        # Precompute shared diffusion static cache once per RNA
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
            if use_amp
            else nullcontext()
        )
        with amp_ctx:
            param_dtype = next(model.diffusion_module.parameters()).dtype
            static_cache = model.diffusion_module.prepare_static_cache(
                input_feature_dict=feat_dict,
                z_trunk=z_trunk.to(dtype=param_dtype),
                inplace_safe=True,
            )

        # Optional single-conformer Physical Grounding descriptor evaluation on frame 0
        if eval_pg_descriptors:
            with amp_ctx:
                pg_pred = model.extract_fingerprint_and_descriptors(
                    x_single=torch.from_numpy(coords_all[0]).to(device),
                    input_feature_dict=feat_dict,
                    s_inputs=s_inputs,
                    s_trunk=s_trunk,
                    z_trunk=z_trunk,
                    c1_indices=torch.from_numpy(c1_indices).to(device),
                    c3_indices=torch.from_numpy(c3_indices).to(device),
                    c4_indices=torch.from_numpy(c4_indices).to(device),
                    coord_mask=torch.from_numpy(coord_mask_all[0]).to(device),
                )
            valid_pg = pg_valid_mask & pg_pred["local_frame_valid"].detach().cpu().numpy().astype(bool)
            desc_metrics = compute_pg_descriptor_metrics(
                pred_cov=pg_pred["cov_global"].detach().float().cpu().numpy(),
                true_cov=cov_global_true,
                pred_nmc=pg_pred["nmc"].detach().float().cpu().numpy(),
                true_nmc=nmc_true,
                valid_mask=valid_pg,
            )
            pg_rows.append(
                {
                    "rna_id": rna_id,
                    "n_tokens": n_tokens_full,
                    "pg_valid_tokens": int(valid_pg.sum()),
                    **desc_metrics,
                }
            )

        # Evaluate each requested window for this RNA
        rna_windows = windows_by_rna[rna_id]
        for win_idx, win in enumerate(rna_windows):
            frame_indices = win["frame_indices"]
            L = len(frame_indices)
            win_coords_gt = coords_all[list(frame_indices)]  # [L, A, 3]
            win_mask_gt = coord_mask_all[list(frame_indices)]  # [L, A]
            win_times_ps = times_ps_all[list(frame_indices)]  # [L]
            frame_times_ns = torch.from_numpy(
                ((win_times_ps - win_times_ps[0]) / 1000.0).astype(np.float32)
            ).to(device)

            # Frame 0 observed, frames 1..L-1 generated jointly
            x_cond = torch.zeros((L, n_atoms, 3), device=device, dtype=torch.float32)
            x_cond[0] = torch.from_numpy(win_coords_gt[0]).to(device)
            cond_mask = torch.zeros((L,), device=device, dtype=torch.bool)
            cond_mask[0] = True

            win_seed = int(seed) + 10007 * rna_idx + 97 * win_idx
            t0 = time.time()
            with amp_ctx:
                pred_trajs = model.sample_trajectory(
                    x_cond=x_cond,
                    cond_frame_mask=cond_mask,
                    frame_times_ns=frame_times_ns,
                    input_feature_dict=feat_dict,
                    s_inputs=s_inputs,
                    s_trunk=s_trunk,
                    z_trunk=z_trunk,
                    n_samples=int(n_samples),
                    sampler_cfg=sampler_cfg,
                    sample_chunk_size=sample_chunk_size,
                    seed=win_seed,
                    coord_mask=torch.from_numpy(win_mask_gt).to(device),
                    static_cache=static_cache,
                )  # [S, L, A, 3]
            gen_sec = time.time() - t0
            pred_trajs_np = pred_trajs.detach().float().cpu().numpy()

            # Save reference PDBs (frame 0 copy baseline + future ground truths)
            ref_dir = out_path / "references" / rna_id
            f0_idx = frame_indices[0]
            f0_pdb = ref_dir / f"frame_{f0_idx}_{int(win_times_ps[0])}ps.pdb"
            if not f0_pdb.is_file():
                save_structure_pdb(f0_pdb, win_coords_gt[0], query_atom_array, win_mask_gt[0])

            gt_pdbs: dict[int, Path] = {}
            baseline_scores: dict[int, dict[str, float]] = {}
            for offset in range(1, L):
                f_idx = frame_indices[offset]
                t_ps = int(win_times_ps[offset])
                ref_pdb = ref_dir / f"frame_{f_idx}_{t_ps}ps.pdb"
                if not ref_pdb.is_file():
                    save_structure_pdb(
                        ref_pdb, win_coords_gt[offset], query_atom_array, win_mask_gt[offset]
                    )
                gt_pdbs[offset] = ref_pdb
                # First-frame copy baseline: frame 0 vs future GT frame
                baseline_scores[offset] = run_usalign(usalign_path, f0_pdb, ref_pdb)

            # Score every generated sample & every future offset
            for s_idx in range(int(n_samples)):
                geom = compute_geometry_metrics(
                    pred_future_coords=pred_trajs_np[s_idx, 1:],
                    ref_frame0_coords=win_coords_gt[0],
                    coord_mask_frame0=win_mask_gt[0],
                    bond_pairs=bond_pairs,
                    o3p_bond_pairs=o3p_bond_pairs,
                    chiral_quads=chiral_quads,
                    excluded_12_13=excluded_12_13,
                )
                for offset in range(1, L):
                    f_idx = frame_indices[offset]
                    t_ps = int(win_times_ps[offset])
                    dt_ps = int(round(float(win_times_ps[offset] - win_times_ps[0])))
                    pred_cif = (
                        out_path
                        / "predictions"
                        / rna_id
                        / f"win_{f0_idx}_sample_{s_idx}_off_{offset}_{t_ps}ps.cif"
                    )
                    saved_cif = save_prediction_cif(
                        path=pred_cif,
                        coordinate=pred_trajs_np[s_idx, offset],
                        atom_array=query_atom_array,
                        sample_name=f"{rna_id}_w{f0_idx}_s{s_idx}_f{f_idx}",
                    )
                    score = run_usalign(usalign_path, saved_cif, gt_pdbs[offset])
                    base = baseline_scores[offset]

                    if not keep_structures:
                        saved_cif.unlink(missing_ok=True)
                        pred_cif.unlink(missing_ok=True)

                    pred_tm = float(score["tm_reference_normalized"])
                    base_tm = float(base["tm_reference_normalized"])
                    pred_rmsd = float(score["rmsd"])
                    base_rmsd = float(base["rmsd"])

                    structure_rows.append(
                        {
                            "rna_id": rna_id,
                            "n_tokens": n_tokens_full,
                            "window_frame_indices": win["window_frame_indices"],
                            "sample_idx": s_idx,
                            "unknown_offset": offset,
                            "frame_index": f_idx,
                            "time_ps": t_ps,
                            "lead_time_ps": dt_ps,
                            "prediction_tm": pred_tm,
                            "prediction_tm_pred_norm": float(score["tm_prediction_normalized"]),
                            "baseline_tm": base_tm,
                            "tm_improvement": pred_tm - base_tm,
                            "prediction_rmsd": pred_rmsd,
                            "baseline_rmsd": base_rmsd,
                            "rmsd_reduction": base_rmsd - pred_rmsd,
                            "bond_mae": geom["bond_mae"],
                            "o3p_max": geom["o3p_max"],
                            "chiral_flip_pct": geom["chiral_flip_pct"],
                            "clash_per_1k": geom["clash_per_1k"],
                            "gen_sec_per_window": gen_sec,
                        }
                    )

            logger.info(
                "[RNA %d/%d %s (N=%d)] win %d/%d (%s) sampled %d trajs in %.2fs",
                rna_idx,
                len(windows_by_rna),
                rna_id,
                n_tokens_full,
                win_idx + 1,
                len(rna_windows),
                win["window_frame_indices"],
                n_samples,
                gen_sec,
            )

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Write detailed tables
    _write_csv(out_path / "structure_metrics.csv", structure_rows)
    if pg_rows:
        _write_csv(out_path / "pg_descriptors.csv", pg_rows)

    # Aggregate: sample-mean and best-of-K per (window, offset), then RNA-balanced macro mean
    by_win_off: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in structure_rows:
        by_win_off[(row["rna_id"], row["window_frame_indices"], int(row["unknown_offset"]))].append(
            row
        )

    per_rna_groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_offset_by_rna: dict[int, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    rna_lengths: dict[str, int] = {}

    for (rna_id, _win_str, offset), s_rows in sorted(by_win_off.items()):
        rna_lengths[rna_id] = int(s_rows[0]["n_tokens"])
        item = {
            "prediction_tm_mean": _finite_mean([r["prediction_tm"] for r in s_rows]),
            "prediction_tm_best": float(max(r["prediction_tm"] for r in s_rows)),
            "baseline_tm": float(s_rows[0]["baseline_tm"]),
            "prediction_rmsd_mean": _finite_mean([r["prediction_rmsd"] for r in s_rows]),
            "prediction_rmsd_best": float(min(r["prediction_rmsd"] for r in s_rows)),
            "baseline_rmsd": float(s_rows[0]["baseline_rmsd"]),
            "bond_mae": _finite_mean([r["bond_mae"] for r in s_rows]),
            "o3p_max": _finite_mean([r["o3p_max"] for r in s_rows]),
            "chiral_flip_pct": _finite_mean([r["chiral_flip_pct"] for r in s_rows]),
            "clash_per_1k": _finite_mean([r["clash_per_1k"] for r in s_rows]),
        }
        item["tm_improvement_mean"] = item["prediction_tm_mean"] - item["baseline_tm"]
        item["tm_improvement_best"] = item["prediction_tm_best"] - item["baseline_tm"]
        item["rmsd_reduction_mean"] = item["baseline_rmsd"] - item["prediction_rmsd_mean"]
        item["rmsd_reduction_best"] = item["baseline_rmsd"] - item["prediction_rmsd_best"]
        per_rna_groups[rna_id].append(item)
        per_offset_by_rna[offset][rna_id].append(item)

    per_rna_rows: list[dict[str, Any]] = []
    for rna_id in sorted(per_rna_groups.keys()):
        items = per_rna_groups[rna_id]
        per_rna_rows.append(
            {
                "rna_id": rna_id,
                "n_tokens": rna_lengths[rna_id],
                "n_window_targets": len(items),
                "prediction_tm": _finite_mean([x["prediction_tm_mean"] for x in items]),
                "best_of_k_tm": _finite_mean([x["prediction_tm_best"] for x in items]),
                "baseline_tm": _finite_mean([x["baseline_tm"] for x in items]),
                "tm_improvement": _finite_mean([x["tm_improvement_mean"] for x in items]),
                "best_of_k_tm_improvement": _finite_mean([x["tm_improvement_best"] for x in items]),
                "prediction_rmsd": _finite_mean([x["prediction_rmsd_mean"] for x in items]),
                "best_of_k_rmsd": _finite_mean([x["prediction_rmsd_best"] for x in items]),
                "baseline_rmsd": _finite_mean([x["baseline_rmsd"] for x in items]),
                "rmsd_reduction": _finite_mean([x["rmsd_reduction_mean"] for x in items]),
                "bond_mae": _finite_mean([x["bond_mae"] for x in items]),
                "o3p_max": _finite_mean([x["o3p_max"] for x in items]),
                "chiral_flip_pct": _finite_mean([x["chiral_flip_pct"] for x in items]),
                "clash_per_1k": _finite_mean([x["clash_per_1k"] for x in items]),
            }
        )
    _write_csv(out_path / "per_rna.csv", per_rna_rows)

    def _summarize_subset(rows_sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows_sub:
            return {"rna_count": 0}
        deltas = [r["tm_improvement"] for r in rows_sub]
        return {
            "rna_count": len(rows_sub),
            "prediction_tm": _finite_mean([r["prediction_tm"] for r in rows_sub]),
            "best_of_k_tm": _finite_mean([r["best_of_k_tm"] for r in rows_sub]),
            "baseline_tm": _finite_mean([r["baseline_tm"] for r in rows_sub]),
            "tm_improvement": _finite_mean(deltas),
            "tm_improvement_ci95": _bootstrap_ci(deltas),
            "best_of_k_tm_improvement": _finite_mean(
                [r["best_of_k_tm_improvement"] for r in rows_sub]
            ),
            "prediction_rmsd": _finite_mean([r["prediction_rmsd"] for r in rows_sub]),
            "best_of_k_rmsd": _finite_mean([r["best_of_k_rmsd"] for r in rows_sub]),
            "baseline_rmsd": _finite_mean([r["baseline_rmsd"] for r in rows_sub]),
            "rmsd_reduction": _finite_mean([r["rmsd_reduction"] for r in rows_sub]),
            "bond_mae": _finite_mean([r["bond_mae"] for r in rows_sub]),
            "o3p_max": _finite_mean([r["o3p_max"] for r in rows_sub]),
            "chiral_flip_pct": _finite_mean([r["chiral_flip_pct"] for r in rows_sub]),
            "clash_per_1k": _finite_mean([r["clash_per_1k"] for r in rows_sub]),
        }

    # Horizon breakdown (+100, +200, +300, +400 ps)
    by_offset_summary: dict[str, dict[str, float]] = {}
    for offset in sorted(per_offset_by_rna.keys()):
        rna_map = per_offset_by_rna[offset]
        by_offset_summary[f"offset_{offset}"] = {
            "prediction_tm": _finite_mean(
                [_finite_mean([x["prediction_tm_mean"] for x in v]) for v in rna_map.values()]
            ),
            "best_of_k_tm": _finite_mean(
                [_finite_mean([x["prediction_tm_best"] for x in v]) for v in rna_map.values()]
            ),
            "baseline_tm": _finite_mean(
                [_finite_mean([x["baseline_tm"] for x in v]) for v in rna_map.values()]
            ),
            "prediction_rmsd": _finite_mean(
                [_finite_mean([x["prediction_rmsd_mean"] for x in v]) for v in rna_map.values()]
            ),
            "baseline_rmsd": _finite_mean(
                [_finite_mean([x["baseline_rmsd"] for x in v]) for v in rna_map.values()]
            ),
        }

    pg_summary: dict[str, float] = {}
    if pg_rows:
        for key in (
            "rmsf_r",
            "rmsf_mae",
            "cov_rmwd",
            "cov_sym_kl",
            "cov_ellipsoid_iou",
            "nmc_r",
            "nmc_mae",
        ):
            pg_summary[key] = _finite_mean([r[key] for r in pg_rows])

    all_summary = _summarize_subset(per_rna_rows)
    ge50_summary = _summarize_subset([r for r in per_rna_rows if r["n_tokens"] >= 50])
    lt50_summary = _summarize_subset([r for r in per_rna_rows if r["n_tokens"] < 50])

    summary = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": ckpt_step,
        "use_ema": bool(use_ema),
        "windows_csv": str(windows_csv),
        "window_count": len(windows),
        "rna_count": len(per_rna_rows),
        "n_samples": int(n_samples),
        "n_steps": int(n_steps),
        "eval_elapsed_sec": float(time.time() - t_eval_start),
        "overall": all_summary,
        "length_groups": {
            "all_rnas": all_summary,
            "at_least_50_tokens": ge50_summary,
            "under_50_tokens": lt50_summary,
        },
        "by_offset": by_offset_summary,
        "pg_descriptors": pg_summary,
    }
    (out_path / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    # Generate human-readable Markdown report
    lines = [
        "# RNADynNet 5-Frame Temporal Evaluation Report",
        "",
        f"- Checkpoint: `{checkpoint_path}` (step={ckpt_step}, EMA={use_ema})",
        f"- Windows: `{windows_csv}` ({len(windows)} windows across {len(per_rna_rows)} RNAs)",
        f"- Sampling: `n_samples={n_samples}`, `n_steps={n_steps}` (frame 0 -> +100, +200, +300, +400 ps)",
        "",
        "## Structural Accuracy (RNA-Balanced Macro Means)",
        "",
        "| Subset | RNAs | Pred TM (mean) | Best-of-K TM | Frame-0 Copy TM | ΔTM (mean) | Pred RMSD (Å) | Best-of-K RMSD (Å) | Copy RMSD (Å) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, sub in [
        ("All RNAs", all_summary),
        (">=50 nt (Flow subset)", ge50_summary),
        ("<50 nt", lt50_summary),
    ]:
        if sub.get("rna_count", 0) == 0:
            continue
        lines.append(
            f"| {label} | {sub['rna_count']} | {sub['prediction_tm']:.4f} | "
            f"{sub['best_of_k_tm']:.4f} | {sub['baseline_tm']:.4f} | "
            f"{sub['tm_improvement']:+.4f} | {sub['prediction_rmsd']:.4f} | "
            f"{sub['best_of_k_rmsd']:.4f} | {sub['baseline_rmsd']:.4f} |"
        )

    lines += [
        "",
        "## Per-Horizon Breakdown",
        "",
        "| Horizon Offset | Pred TM (mean) | Best-of-K TM | Copy TM | Pred RMSD (Å) | Copy RMSD (Å) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for off_key, vals in by_offset_summary.items():
        lines.append(
            f"| {off_key} | {vals['prediction_tm']:.4f} | {vals['best_of_k_tm']:.4f} | "
            f"{vals['baseline_tm']:.4f} | {vals['prediction_rmsd']:.4f} | {vals['baseline_rmsd']:.4f} |"
        )

    lines += [
        "",
        "## Trajectory Geometry Diagnostics (Table 2 Metrics)",
        "",
        "| Subset | Bond MAE (Å) ↓ | O3'-P Max (Å) ↓ | Chiral Flip (%) ↓ | Clash / 1k ↓ |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, sub in [
        ("All RNAs", all_summary),
        (">=50 nt", ge50_summary),
        ("<50 nt", lt50_summary),
    ]:
        if sub.get("rna_count", 0) == 0:
            continue
        lines.append(
            f"| {label} | {sub['bond_mae']:.5f} | {sub['o3p_max']:.4f} | "
            f"{sub['chiral_flip_pct']:.4f} | {sub['clash_per_1k']:.4f} |"
        )

    if pg_summary:
        lines += [
            "",
            "## Single-Conformer Physical Grounding Descriptors (Table 3 Metrics)",
            "",
            "| RMSF r ↑ | RMSF MAE (Å) ↓ | Cov RMWD (Å) ↓ | Cov Sym. KL ↓ | Ellipsoid IoU ↑ | NMC r ↑ | NMC MAE ↓ |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| {pg_summary['rmsf_r']:.4f} | {pg_summary['rmsf_mae']:.4f} | "
            f"{pg_summary['cov_rmwd']:.4f} | {pg_summary['cov_sym_kl']:.4f} | "
            f"{pg_summary['cov_ellipsoid_iou']:.4f} | {pg_summary['nmc_r']:.4f} | "
            f"{pg_summary['nmc_mae']:.4f} |",
        ]

    (out_path / "evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Evaluation complete! Summary written to %s", out_path / "summary.json")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RNADynNet on RNAConformer 5-frame validation windows."
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prepared_dir", type=str, required=True)
    parser.add_argument("--static_trunk_dir", type=str, default="")
    parser.add_argument(
        "--windows_csv",
        type=str,
        default=str(
            Path(__file__).resolve().parents[1]
            / "data"
            / "splits"
            / "formal_windows_31.csv"
        ),
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--usalign_binary",
        type=str,
        default=os.environ.get("USALIGN_BINARY", "/nfs/home/svu/csiv212/projects/USalign"),
    )
    parser.add_argument("--n_samples", type=int, default=8)
    parser.add_argument("--n_steps", type=int, default=50)
    parser.add_argument("--sample_chunk_size", type=int, default=4)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--max_windows", type=int, default=-1)
    parser.add_argument("--skip_pg_descriptors", action="store_true")
    parser.add_argument("--delete_structures", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    summary = evaluate_windows(
        checkpoint_path=args.checkpoint,
        prepared_dir=args.prepared_dir,
        static_trunk_dir=args.static_trunk_dir or None,
        windows_csv=args.windows_csv,
        output_dir=args.output_dir,
        usalign_binary=args.usalign_binary,
        n_samples=args.n_samples,
        n_steps=args.n_steps,
        sample_chunk_size=args.sample_chunk_size,
        dtype=args.dtype,
        seed=args.seed,
        use_ema=not args.no_ema,
        max_windows=args.max_windows,
        eval_pg_descriptors=not args.skip_pg_descriptors,
        keep_structures=not args.delete_structures,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
