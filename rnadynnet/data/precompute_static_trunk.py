# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Precompute frozen Protenix static trunk representations (s_inputs, s_trunk, z_trunk).

Runs Protenix InputFeatureEmbedder + PairformerStack (N_cycle=4, dummy MSA & dummy template,
BF16) ONCE per RNA and saves compact BF16 tensors to `<out_dir>/static_trunk/<rna_id>.pt`.
This removes the entire 48-layer Pairformer from GPU memory during RNADynNet training,
enabling fast single-A40 (48 GB) training on RNAs up to 900 nt.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rnadynnet.utils.checkpoint import (
    atomic_torch_save,
    detect_template_blocks_from_state_dict,
    extract_state_dict,
)

logger = logging.getLogger(__name__)


def build_frozen_protenix_trunk(
    checkpoint_path: str | Path,
    device: torch.device,
    *,
    n_cycle: int = 4,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Instantiate Protenix, load v1.0.0/v0.5.0 checkpoint, and freeze trunk for inference."""
    from configs.configs_base import configs as base_configs
    from configs.configs_data import data_configs
    from ml_collections import ConfigDict
    from protenix.model.protenix import Protenix

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state_dict = extract_state_dict(ckpt)
    n_template_blocks = detect_template_blocks_from_state_dict(state_dict)

    cfg_dict = copy.deepcopy(base_configs)
    # Resolve minimal GlobalConfigValue / ValueMaybeNone placeholders
    from protenix.config.config import parse_configs

    cfg = parse_configs(
        configs={**cfg_dict, "data": copy.deepcopy(data_configs)},
        arg_str="",
        fill_required_with_null=True,
    )
    cfg.model.N_cycle = int(n_cycle)
    cfg.model.template_embedder.n_blocks = int(n_template_blocks)
    cfg.triangle_multiplicative = triangle_multiplicative
    cfg.triangle_attention = triangle_attention
    cfg.enable_tf32 = True

    model = Protenix(cfg)
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        logger.warning(
            "Missing keys when loading Protenix trunk (%d): %s",
            len(incompatible.missing_keys),
            incompatible.missing_keys[:8],
        )
    if incompatible.unexpected_keys:
        logger.warning(
            "Unexpected keys when loading Protenix trunk (%d): %s",
            len(incompatible.unexpected_keys),
            incompatible.unexpected_keys[:8],
        )

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model = model.to(device)

    info = {
        "checkpoint_path": str(checkpoint_path),
        "n_template_blocks": n_template_blocks,
        "n_cycle": int(n_cycle),
    }
    logger.info(
        "Loaded frozen Protenix trunk from %s (template_blocks=%d, N_cycle=%d)",
        checkpoint_path,
        n_template_blocks,
        n_cycle,
    )
    return model, info


@torch.no_grad()
def compute_static_trunk_for_features(
    protenix_model: torch.nn.Module,
    feature_dict: dict[str, Any],
    device: torch.device,
    *,
    n_cycle: int = 4,
    dtype: str = "bf16",
    chunk_size: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen InputFeatureEmbedder + PairformerStack on one RNA's canonical feature_dict."""
    from protenix.data.utils import data_type_transform, make_dummy_feature
    from protenix.model.protenix import update_input_feature_dict

    # Keep all trunk modules strictly in eval() so MSAStack never pads N_msa=1 to 16,384 rows
    protenix_model.eval()

    feats = {}
    for k, v in feature_dict.items():
        if isinstance(v, dict):
            feats[k] = {
                sk: sv.to(device) if isinstance(sv, torch.Tensor) else sv
                for sk, sv in v.items()
            }
        elif isinstance(v, torch.Tensor):
            feats[k] = v.to(device)
        else:
            feats[k] = v

    if "msa" not in feats:
        feats = make_dummy_feature(feats, dummy_feats=["msa"])
        feats = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in data_type_transform(feats).items()
        }

    feats = protenix_model.relative_position_encoding.generate_relp(feats)
    feats = update_input_feature_dict(feats)

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        dtype
    ]
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        if use_amp
        else nullcontext()
    )

    with ctx:
        s_inputs, s_trunk, z_trunk = protenix_model.get_pairformer_output(
            input_feature_dict=feats,
            N_cycle=int(n_cycle),
            inplace_safe=True,
            chunk_size=chunk_size,
        )

    return s_inputs, s_trunk, z_trunk


def precompute_static_trunk(
    prepared_dir: str | Path,
    checkpoint_path: str | Path,
    *,
    out_dir: Optional[str | Path] = None,
    n_cycle: int = 4,
    dtype: str = "bf16",
    max_tokens: int = 900,
    max_rnas: int = -1,
    rna_ids: Optional[Sequence[str]] = None,
    chunk_size: Optional[int] = None,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
    num_shards: int = 1,
    shard_id: int = 0,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Precompute and save static trunk embeddings for all prepared RNAs."""
    prep_path = Path(prepared_dir)
    manifest_path = prep_path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Prepared manifest not found at {manifest_path}. Run prepare_rna_data.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = list(manifest.get("rnas", []))

    if rna_ids:
        wanted = {str(x).strip() for x in rna_ids if str(x).strip()}
        entries = [e for e in entries if e["rna_id"] in wanted]
    if max_tokens > 0:
        entries = [e for e in entries if int(e["n_tokens"]) <= max_tokens]
    entries.sort(key=lambda e: (int(e["n_tokens"]), e["rna_id"]))
    if max_rnas > 0:
        entries = entries[:max_rnas]

    if num_shards > 1:
        entries = [e for i, e in enumerate(entries) if i % num_shards == shard_id]

    trunk_dir = Path(out_dir) if out_dir else (prep_path / "static_trunk")
    trunk_dir.mkdir(parents=True, exist_ok=True)

    # Filter out already-cached entries before loading the model if possible
    todo = [
        e
        for e in entries
        if overwrite or not (trunk_dir / f"{e['rna_id']}.pt").is_file()
    ]
    if not todo:
        logger.info("All %d static trunk files already exist in %s.", len(entries), trunk_dir)
        return {"total": len(entries), "computed": 0, "skipped_existing": len(entries)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_info = build_frozen_protenix_trunk(
        checkpoint_path=checkpoint_path,
        device=device,
        n_cycle=n_cycle,
        triangle_multiplicative=triangle_multiplicative,
        triangle_attention=triangle_attention,
    )

    storage_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
    computed = 0
    for idx, entry in enumerate(todo, start=1):
        rna_id = entry["rna_id"]
        n_tokens = int(entry["n_tokens"])
        feat_path = prep_path / "rnas" / rna_id / "features.pt"
        feature_dict = torch.load(str(feat_path), map_location="cpu", weights_only=False)

        t0 = time.time()
        # Use chunking for very long RNAs to stay safely within 48 GB A40 VRAM
        eff_chunk = chunk_size
        if eff_chunk is None and n_tokens > 512:
            eff_chunk = 128

        s_inputs, s_trunk, z_trunk = compute_static_trunk_for_features(
            protenix_model=model,
            feature_dict=feature_dict,
            device=device,
            n_cycle=n_cycle,
            dtype=dtype,
            chunk_size=eff_chunk,
        )

        payload = {
            "rna_id": rna_id,
            "n_tokens": n_tokens,
            "n_cycle": int(n_cycle),
            "checkpoint": str(checkpoint_path),
            "s_inputs": s_inputs.to(storage_dtype).cpu(),
            "s_trunk": s_trunk.to(storage_dtype).cpu(),
            "z_trunk": z_trunk.to(storage_dtype).cpu(),
        }
        out_file = trunk_dir / f"{rna_id}.pt"
        atomic_torch_save(payload, out_file)
        computed += 1

        if device.type == "cuda":
            torch.cuda.empty_cache()

        logger.info(
            "[%d/%d] Cached static trunk %s (N=%d) in %.2fs -> %s",
            idx,
            len(todo),
            rna_id,
            n_tokens,
            time.time() - t0,
            out_file.name,
        )

    summary = {
        "total": len(entries),
        "computed": computed,
        "skipped_existing": len(entries) - len(todo),
        "trunk_dir": str(trunk_dir),
        **model_info,
    }
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute frozen Protenix static trunk (s_inputs, s_trunk, z_trunk) per RNA."
    )
    parser.add_argument("--prepared_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--n_cycle", type=int, default=4)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--max_tokens", type=int, default=900)
    parser.add_argument("--max_rnas", type=int, default=-1)
    parser.add_argument("--rna_ids", type=str, default="")
    parser.add_argument("--chunk_size", type=int, default=-1)
    parser.add_argument("--triangle_multiplicative", type=str, default="torch")
    parser.add_argument("--triangle_attention", type=str, default="torch")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    os.environ.setdefault("LAYERNORM_TYPE", "torch")
    args = parse_args(argv)
    rna_id_list = [s.strip() for s in args.rna_ids.split(",") if s.strip()] or None
    summary = precompute_static_trunk(
        prepared_dir=args.prepared_dir,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir or None,
        n_cycle=args.n_cycle,
        dtype=args.dtype,
        max_tokens=args.max_tokens,
        max_rnas=args.max_rnas,
        rna_ids=rna_id_list,
        chunk_size=None if args.chunk_size <= 0 else args.chunk_size,
        triangle_multiplicative=args.triangle_multiplicative,
        triangle_attention=args.triangle_attention,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        overwrite=args.overwrite,
    )
    logger.info("Static trunk caching complete: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
