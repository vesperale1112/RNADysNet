# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Prepare RNA MD trajectories for RNADynNet training and evaluation.

Key capabilities:
1. Auto-detects BOTH:
   - Compressed `.zip` trajectory archives (`<rna_id>.zip` containing `*.pdb`)
   - Uncompressed trajectory directories (`<rna_id>/` containing `*.pdb` directly or nested)
   while ignoring stray non-trajectory files (`.pt`, `.json`, `.csv`, hidden files/dirs).
2. Parses timestamps (`_(\\d+)ps\\.pdb$`), sorts strictly ascending.
3. Normalizes GROMACS RNA PDBs (strips H / water / ions, normalizes O1P/O2P -> OP1/OP2,
   blank chain -> "A", renumbers residues 1..N, canonical A/C/G/U).
4. Builds canonical Protenix query features ONCE per RNA via `SampleDictToFeatures`
   (with dummy MSA and dummy template), and maps all T frames' heavy-atom coordinates
   onto `query_atom_array`'s exact `(chain_id, res_id, atom_name)` ordering.
5. Extracts per-residue marker atom indices (C1', C3', C4', O3', P), covalent bonds,
   consecutive O3'-P linkages, ribose sugar stereocenter quads (C1', C2', C3', C4'),
   and within-token heavy-atom pairs (for local-RMSF loss).
6. Precomputes exact 101-frame Physical Grounding (PG) MD reference statistics:
   population covariance Sigma_i [N, 3, 3], RMSF_i [N], motion coupling C_ij [N, N],
   and normalized motion coupling rho_ij [N, N].
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import pickle
import random
import re
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

# Ensure repo root is importable when invoked as a script
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rnadynnet.utils.checkpoint import atomic_torch_save
from rnadynnet.utils.geometry import compute_pg_targets_np

logger = logging.getLogger(__name__)

TIMESTAMP_RE = re.compile(r"_(\d+)ps\.pdb$", re.IGNORECASE)

CANONICAL_RNA = frozenset(("A", "C", "G", "U"))

# Map common GROMACS / Amber / PDB RNA residue aliases to canonical A/C/G/U
RESNAME_ALIAS: dict[str, str] = {
    "A": "A",
    "RA": "A",
    "ADE": "A",
    "A5": "A",
    "A3": "A",
    "RA5": "A",
    "RA3": "A",
    "C": "C",
    "RC": "C",
    "CYT": "C",
    "C5": "C",
    "C3": "C",
    "RC5": "C",
    "RC3": "C",
    "G": "G",
    "RG": "G",
    "GUA": "G",
    "G5": "G",
    "G3": "G",
    "RG5": "G",
    "RG3": "G",
    "U": "U",
    "RU": "U",
    "URA": "U",
    "U5": "U",
    "U3": "U",
    "RU5": "U",
    "RU3": "U",
}

SOLVENT_AND_ION_RESNAMES = frozenset(
    (
        "HOH",
        "WAT",
        "SOL",
        "TIP",
        "TIP3",
        "TIP4",
        "OPC",
        "SPC",
        "NA",
        "NA+",
        "SOD",
        "K",
        "K+",
        "POT",
        "CL",
        "CL-",
        "CLA",
        "MG",
        "MG2+",
        "CA",
        "CA2+",
        "ZN",
        "ZN2+",
        "MN",
        "LI",
        "CS",
        "RB",
        "BR",
        "I",
    )
)

ATOM_NAME_CANONICAL: dict[str, str] = {
    "O1P": "OP1",
    "O2P": "OP2",
    "O3P": "OP3",
    "1OP": "OP1",
    "2OP": "OP2",
    "3OP": "OP3",
    "C5M": "C7",
    "O5T": "O5'",
    "O3T": "O3'",
}


def ensure_protenix_ccd_paths() -> None:
    """Resolve CCD components CIF & RDKit pickle paths across v0.5/v1.0 naming conventions."""
    from configs.configs_data import data_configs

    root = Path(os.environ.get("PROTENIX_ROOT_DIR", str(_REPO_ROOT)))
    search_roots = [root, _REPO_ROOT, _REPO_ROOT.parent / "RNAConformer"]

    cif_candidates = [
        Path(data_configs["ccd_components_file"]),
        *[
            r / rel
            for r in search_roots
            for rel in (
                "common/components.cif",
                "common/components.v20240608.cif",
                "release_data/ccd_cache/components.v20240608.cif",
                "release_data/ccd_cache/components.cif",
            )
        ],
    ]
    pkl_candidates = [
        Path(data_configs["ccd_components_rdkit_mol_file"]),
        *[
            r / rel
            for r in search_roots
            for rel in (
                "common/components.cif.rdkit_mol.pkl",
                "common/components.v20240608.cif.rdkit_mol.pkl",
                "release_data/ccd_cache/components.v20240608.cif.rdkit_mol.pkl",
                "release_data/ccd_cache/components.cif.rdkit_mol.pkl",
            )
        ],
    ]

    resolved_cif = next((p for p in cif_candidates if p.is_file()), None)
    resolved_pkl = next((p for p in pkl_candidates if p.is_file()), None)

    if resolved_cif is not None:
        data_configs["ccd_components_file"] = str(resolved_cif)
    if resolved_pkl is not None:
        data_configs["ccd_components_rdkit_mol_file"] = str(resolved_pkl)

    if "protenix.data.core.ccd" in sys.modules:
        ccd_mod = sys.modules["protenix.data.core.ccd"]
        if resolved_cif is not None:
            ccd_mod.COMPONENTS_FILE = str(resolved_cif)
            ccd_mod.biotite_load_ccd_cif.cache_clear()
        if resolved_pkl is not None:
            ccd_mod.RKDIT_MOL_PKL = Path(resolved_pkl)

# Ribose stereocenters (center, neighbor1, neighbor2, neighbor3)
RIBOSE_CHIRAL_CENTERS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "C1'": (("O4'", "C2'", "N9"), ("O4'", "C2'", "N1")),  # purine vs pyrimidine
    "C2'": (("C1'", "C3'", "O2'"),),
    "C3'": (("C2'", "C4'", "O3'"),),
    "C4'": (("C3'", "O4'", "C5'"),),
}


@dataclass(frozen=True)
class TrajectorySource:
    """Descriptor for one discovered RNA trajectory (zip archive or directory)."""

    rna_id: str
    source_type: str  # "zip" or "dir"
    path: Path


def _int_to_chain_letters(index: int) -> str:
    """Convert 1-based chain index to A..Z, AA.. (matches Protenix int_to_letters)."""
    if index < 1:
        raise ValueError(f"Chain index must be >= 1, got {index}")
    chars: list[str] = []
    while index > 0:
        index, rem = divmod(index - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def canonicalize_atom_name(raw_name: str) -> str:
    """Normalize PDB atom name to PDBv3/CCD convention (O1P->OP1, O2P->OP2, *->')."""
    name = raw_name.strip().replace("*", "'")
    return ATOM_NAME_CANONICAL.get(name, name)


def canonicalize_res_name(raw_name: str) -> Optional[str]:
    """Map GROMACS/Amber RNA residue names to canonical A/C/G/U, or None if excluded."""
    name = raw_name.strip().upper()
    if name in SOLVENT_AND_ION_RESNAMES:
        return None
    return RESNAME_ALIAS.get(name)


def is_hydrogen_atom(atom_name: str, element: str) -> bool:
    """Detect hydrogen atoms from element column or PDB atom naming conventions."""
    elem = element.strip().upper()
    if elem in ("H", "D"):
        return True
    name = atom_name.strip().upper()
    if not name:
        return True
    if name[0] == "H":
        return True
    if len(name) >= 2 and name[0].isdigit() and name[1] == "H":
        return True
    return False


def parse_timestamp_ps(name: str) -> Optional[int]:
    """Extract simulation timestamp in picoseconds from `..._<time>ps.pdb` filename."""
    match = TIMESTAMP_RE.search(os.path.basename(name))
    if match is None:
        return None
    return int(match.group(1))


def discover_trajectory_sources(data_dir: str | Path) -> list[TrajectorySource]:
    """Auto-detect both `.zip` archives and uncompressed subdirectories containing PDB frames.

    Ignores stray non-trajectory files (`.pt`, `.json`, `.csv`, hidden entries, etc.).
    If both `<rna_id>.zip` and `<rna_id>/` exist for the same RNA ID, prefers the
    uncompressed directory (with a warning) so pre-extracted data avoids re-unzipping.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Trajectory data directory does not exist: {root}")

    found_by_id: dict[str, TrajectorySource] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        name = entry.name
        if name.startswith(".") or name.startswith("__"):
            continue
        if entry.is_file() and name.lower().endswith(".zip"):
            rna_id = name[:-4]
            if rna_id not in found_by_id:
                found_by_id[rna_id] = TrajectorySource(
                    rna_id=rna_id, source_type="zip", path=entry
                )
        elif entry.is_dir():
            # Verify directory contains at least one timestamped .pdb (directly or nested)
            has_pdb = any(
                parse_timestamp_ps(p.name) is not None
                for p in entry.rglob("*.pdb")
                if not p.name.startswith(".")
            )
            if not has_pdb:
                continue
            rna_id = name
            if rna_id in found_by_id:
                logger.warning(
                    "Found both %s and %s for %s; preferring uncompressed directory.",
                    found_by_id[rna_id].path.name,
                    entry.name,
                    rna_id,
                )
            found_by_id[rna_id] = TrajectorySource(
                rna_id=rna_id, source_type="dir", path=entry
            )

    return [found_by_id[k] for k in sorted(found_by_id)]


def list_sorted_frames(source: TrajectorySource) -> list[tuple[int, str]]:
    """List (time_ps, frame_locator) sorted strictly ascending by timestamp.

    For zip sources, `frame_locator` is the member name inside the zip archive.
    For dir sources, `frame_locator` is the path relative to `source.path`.
    """
    frames_by_time: dict[int, str] = {}
    if source.source_type == "zip":
        with zipfile.ZipFile(source.path, "r") as zf:
            for member in zf.namelist():
                if member.endswith("/") or os.path.basename(member).startswith("."):
                    continue
                if not member.lower().endswith(".pdb"):
                    continue
                t_ps = parse_timestamp_ps(member)
                if t_ps is None:
                    continue
                if t_ps in frames_by_time:
                    raise ValueError(
                        f"Duplicate timestamp {t_ps}ps in {source.path}: "
                        f"{frames_by_time[t_ps]} vs {member}"
                    )
                frames_by_time[t_ps] = member
    elif source.source_type == "dir":
        for pdb_path in sorted(source.path.rglob("*.pdb")):
            if pdb_path.name.startswith(".") or not pdb_path.is_file():
                continue
            t_ps = parse_timestamp_ps(pdb_path.name)
            if t_ps is None:
                continue
            rel = str(pdb_path.relative_to(source.path))
            if t_ps in frames_by_time:
                raise ValueError(
                    f"Duplicate timestamp {t_ps}ps in {source.path}: "
                    f"{frames_by_time[t_ps]} vs {rel}"
                )
            frames_by_time[t_ps] = rel
    else:
        raise ValueError(f"Unsupported trajectory source type: {source.source_type}")

    if not frames_by_time:
        raise ValueError(f"No timestamped *_<t>ps.pdb frames found in {source.path}")

    return sorted(frames_by_time.items(), key=lambda item: item[0])


def parse_pdb_heavy_atoms(
    pdb_text: str,
) -> list[tuple[str, int, str, str, str, float, float, float]]:
    """Parse model-1 heavy RNA atoms from a PDB string.

    Strips hydrogens, solvent/water, ions, and non-first altlocs.
    Returns a list of tuples:
        (source_chain_id, source_res_id, source_ins_code, canon_res_name, canon_atom_name, x, y, z)
    """
    atoms: list[tuple[str, int, str, str, str, float, float, float]] = []
    seen_model = False
    for line in pdb_text.splitlines():
        rec = line[:6]
        if rec.startswith("MODEL"):
            if seen_model:
                break
            seen_model = True
            continue
        if rec.startswith("ENDMDL"):
            break
        if rec not in ("ATOM  ", "HETATM"):
            continue
        if len(line) < 54:
            continue
        altloc = line[16:17]
        if altloc not in (" ", "", "A", "1"):
            continue
        raw_atom = line[12:16].strip()
        raw_elem = line[76:78].strip() if len(line) >= 78 else ""
        if is_hydrogen_atom(raw_atom, raw_elem):
            continue
        raw_res = line[17:20].strip()
        canon_res = canonicalize_res_name(raw_res)
        if canon_res is None:
            continue
        chain_id = line[21:22].strip()
        try:
            res_id = int(line[22:26].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        ins_code = line[26:27].strip()
        canon_atom = canonicalize_atom_name(raw_atom)
        atoms.append((chain_id, res_id, ins_code, canon_res, canon_atom, x, y, z))
    return atoms


def build_input_spec_and_residue_map_from_atoms(
    atoms: Sequence[tuple[str, int, str, str, str, float, float, float]],
    rna_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Derive canonical Protenix `input_spec` and source->query residue map from frame 0.

    Matches RNAConformer's `build_input_spec_and_residue_map` convention:
    - Blank chain IDs are mapped cleanly to `"A"` (and multi-chain sequentially `A, B, ...`).
    - Residues within each chain are renumbered `1..N_chain` sequentially.
    - Non-contiguous or duplicate residue keys raise an informative error.
    """
    if not atoms:
        raise ValueError(f"Frame 0 for {rna_id} contains no canonical RNA heavy atoms.")

    residues: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    prev_key: Optional[tuple[str, int, str]] = None

    for chain_id, res_id, ins_code, canon_res, _atom_name, _x, _y, _z in atoms:
        key = (chain_id, res_id, ins_code)
        if key == prev_key:
            continue
        if key in seen_keys:
            raise ValueError(f"Duplicate/non-contiguous residue key in {rna_id}: {key}")
        seen_keys.add(key)
        prev_key = key
        if canon_res not in CANONICAL_RNA:
            raise ValueError(
                f"{rna_id} contains unsupported residue {canon_res!r} at {key}."
            )
        residues.append(
            {
                "source_chain_id": chain_id,
                "source_res_id": res_id,
                "source_ins_code": ins_code,
                "res_name": canon_res,
            }
        )

    ordered_chains: list[str] = []
    for res in residues:
        if res["source_chain_id"] not in ordered_chains:
            ordered_chains.append(res["source_chain_id"])

    source_to_query_chain = {
        src_chain: _int_to_chain_letters(idx)
        for idx, src_chain in enumerate(ordered_chains, start=1)
    }

    sequences: list[dict[str, Any]] = []
    chain_res_counter: dict[str, int] = {}
    for src_chain in ordered_chains:
        seq = "".join(
            res["res_name"] for res in residues if res["source_chain_id"] == src_chain
        )
        sequences.append({"rnaSequence": {"sequence": seq, "count": 1}})
        chain_res_counter[src_chain] = 0

    for res in residues:
        src_chain = res["source_chain_id"]
        chain_res_counter[src_chain] += 1
        res["query_chain_id"] = source_to_query_chain[src_chain]
        res["query_res_id"] = chain_res_counter[src_chain]

    input_spec = {"name": rna_id, "sequences": sequences}
    return input_spec, residues


def _seed_feature_generation(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_protenix_query_features(
    input_spec: dict[str, Any],
    feature_seed: int = 42,
) -> tuple[dict[str, torch.Tensor], Any, Any]:
    """Build canonical Protenix query features (with dummy MSA & template) once per RNA."""
    ensure_protenix_ccd_paths()
    from protenix.data.inference.json_to_feature import SampleDictToFeatures
    from protenix.data.utils import data_type_transform, make_dummy_feature

    _seed_feature_generation(feature_seed)
    converter = SampleDictToFeatures(copy.deepcopy(input_spec))
    feature_dict, query_atom_array, token_array = converter.get_feature_dict()
    feature_dict["distogram_rep_atom_mask"] = torch.tensor(
        np.asarray(query_atom_array.distogram_rep_atom_mask), dtype=torch.long
    )
    feature_dict = make_dummy_feature(
        features_dict=feature_dict, dummy_feats=["msa", "template"]
    )
    feature_dict = data_type_transform(feat_or_label_dict=feature_dict)
    return feature_dict, query_atom_array, token_array


def extract_topology_indices(
    query_atom_array: Any,
    atom_to_token_idx: np.ndarray,
    n_tokens: int,
) -> dict[str, np.ndarray]:
    """Extract marker indices, bonds, O3'-P links, chiral quads, and within-token pairs."""
    n_atoms = len(query_atom_array)
    chain_ids = np.asarray(query_atom_array.chain_id).astype(str)
    res_ids = np.asarray(query_atom_array.res_id, dtype=np.int64)
    atom_names = np.asarray(query_atom_array.atom_name).astype(str)

    # Map token_idx -> {atom_name: atom_idx}
    token_atom_maps: list[dict[str, int]] = [{} for _ in range(n_tokens)]
    token_atoms: list[list[int]] = [[] for _ in range(n_tokens)]
    token_chain: list[str] = [""] * n_tokens
    token_res_id: list[int] = [0] * n_tokens

    for a_idx in range(n_atoms):
        t_idx = int(atom_to_token_idx[a_idx])
        aname = canonicalize_atom_name(atom_names[a_idx])
        token_atom_maps[t_idx][aname] = a_idx
        token_atoms[t_idx].append(a_idx)
        if not token_chain[t_idx]:
            token_chain[t_idx] = chain_ids[a_idx]
            token_res_id[t_idx] = int(res_ids[a_idx])

    # 1. Per-residue backbone/sugar marker indices
    marker_names = ("C1'", "C3'", "C4'", "O3'", "P")
    marker_arrays: dict[str, np.ndarray] = {}
    for mname in marker_names:
        key = mname.lower().replace("'", "") + "_indices"
        arr = np.full(n_tokens, -1, dtype=np.int64)
        for t_idx in range(n_tokens):
            if mname in token_atom_maps[t_idx]:
                arr[t_idx] = token_atom_maps[t_idx][mname]
        marker_arrays[key] = arr

    # 2. Covalent heavy-atom bond pairs (from Biotite BondList + consecutive O3'-P check)
    bond_set: set[tuple[int, int]] = set()
    if getattr(query_atom_array, "bonds", None) is not None:
        raw_bonds = query_atom_array.bonds.as_array()
        if raw_bonds.size > 0:
            for row in raw_bonds:
                i, j = int(row[0]), int(row[1])
                if i != j:
                    bond_set.add((min(i, j), max(i, j)))

    o3p_pairs: list[tuple[int, int]] = []
    for t_idx in range(n_tokens - 1):
        if (
            token_chain[t_idx] == token_chain[t_idx + 1]
            and token_res_id[t_idx + 1] == token_res_id[t_idx] + 1
        ):
            o3_idx = token_atom_maps[t_idx].get("O3'", -1)
            p_idx = token_atom_maps[t_idx + 1].get("P", -1)
            if o3_idx >= 0 and p_idx >= 0:
                o3p_pairs.append((o3_idx, p_idx))
                bond_set.add((min(o3_idx, p_idx), max(o3_idx, p_idx)))

    bond_pairs = (
        np.array(sorted(bond_set), dtype=np.int64)
        if bond_set
        else np.zeros((0, 2), dtype=np.int64)
    )
    o3p_bond_pairs = (
        np.array(o3p_pairs, dtype=np.int64)
        if o3p_pairs
        else np.zeros((0, 2), dtype=np.int64)
    )

    # 3. Sugar stereocenter atom quads: (center, n1, n2, n3)
    chiral_list: list[tuple[int, int, int, int]] = []
    for t_idx in range(n_tokens):
        amap = token_atom_maps[t_idx]
        for center_name, neighbor_options in RIBOSE_CHIRAL_CENTERS.items():
            c_idx = amap.get(center_name, -1)
            if c_idx < 0:
                continue
            for n1_name, n2_name, n3_name in neighbor_options:
                if n1_name in amap and n2_name in amap and n3_name in amap:
                    chiral_list.append(
                        (c_idx, amap[n1_name], amap[n2_name], amap[n3_name])
                    )
                    break
    chiral_quads = (
        np.array(chiral_list, dtype=np.int64)
        if chiral_list
        else np.zeros((0, 4), dtype=np.int64)
    )

    # 4. Within-token heavy-atom pairs (i < j within each residue token, for local-RMSF loss)
    within_pairs_list: list[tuple[int, int]] = []
    for t_idx in range(n_tokens):
        a_list = token_atoms[t_idx]
        k = len(a_list)
        for p in range(k):
            ai = a_list[p]
            for q in range(p + 1, k):
                within_pairs_list.append((ai, a_list[q]))
    within_token_pairs = (
        np.array(within_pairs_list, dtype=np.int64)
        if within_pairs_list
        else np.zeros((0, 2), dtype=np.int64)
    )

    return {
        **marker_arrays,
        "bond_pairs": bond_pairs,
        "o3p_bond_pairs": o3p_bond_pairs,
        "chiral_quads": chiral_quads,
        "within_token_pairs": within_token_pairs,
    }


def _read_frame_text(
    source: TrajectorySource,
    locator: str,
    zf: Optional[zipfile.ZipFile],
) -> str:
    if source.source_type == "zip":
        assert zf is not None
        return zf.read(locator).decode("utf-8", errors="replace")
    return (source.path / locator).read_text(encoding="utf-8", errors="replace")


def prepare_single_rna(
    source: TrajectorySource,
    out_dir: Path,
    feature_seed: int = 42,
    n_pg_ref_frames: int = 101,
    max_tokens: int = -1,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Prepare one RNA trajectory into `<out_dir>/rnas/<rna_id>/`."""
    rna_out_dir = out_dir / "rnas" / source.rna_id
    meta_path = rna_out_dir / "metadata.json"
    traj_path = rna_out_dir / "trajectory.npz"
    feat_path = rna_out_dir / "features.pt"
    atom_arr_path = rna_out_dir / "query_atom_array.pkl"

    if (
        not overwrite
        and meta_path.is_file()
        and traj_path.is_file()
        and feat_path.is_file()
        and atom_arr_path.is_file()
    ):
        return json.loads(meta_path.read_text(encoding="utf-8"))

    sorted_frames = list_sorted_frames(source)
    zf = zipfile.ZipFile(source.path, "r") if source.source_type == "zip" else None
    try:
        # 1. Inspect frame 0 to determine canonical topology
        frame0_text = _read_frame_text(source, sorted_frames[0][1], zf)
        frame0_atoms = parse_pdb_heavy_atoms(frame0_text)
        input_spec, residue_map = build_input_spec_and_residue_map_from_atoms(
            frame0_atoms, source.rna_id
        )
        n_tokens = len(residue_map)
        if max_tokens > 0 and n_tokens > max_tokens:
            return {
                "rna_id": source.rna_id,
                "skipped": True,
                "reason": f"n_tokens={n_tokens} > max_tokens={max_tokens}",
                "n_tokens": n_tokens,
            }

        # 2. Build canonical Protenix features ONCE for this RNA
        feature_dict, query_atom_array, _token_array = build_protenix_query_features(
            input_spec=input_spec, feature_seed=feature_seed
        )
        actual_tokens = int(feature_dict["token_index"].shape[0])
        if actual_tokens != n_tokens:
            raise ValueError(
                f"Token count mismatch for {source.rna_id}: "
                f"residue_map={n_tokens}, SampleDictToFeatures={actual_tokens}"
            )
        n_atoms = len(query_atom_array)

        # Build lookup: (source_chain_id, source_res_id, source_ins_code) -> (query_chain, query_res_id, expected_res_name)
        src_to_query_res: dict[tuple[str, int, str], tuple[str, int, str]] = {
            (
                str(r["source_chain_id"]),
                int(r["source_res_id"]),
                str(r["source_ins_code"]),
            ): (str(r["query_chain_id"]), int(r["query_res_id"]), str(r["res_name"]))
            for r in residue_map
        }

        # Build lookup: (query_chain_id, query_res_id, canon_atom_name) -> query_atom_idx
        query_atom_lookup: dict[tuple[str, int, str], int] = {}
        for a_idx in range(n_atoms):
            key = (
                str(query_atom_array.chain_id[a_idx]),
                int(query_atom_array.res_id[a_idx]),
                canonicalize_atom_name(str(query_atom_array.atom_name[a_idx])),
            )
            query_atom_lookup[key] = a_idx

        # 3. Map all T frames onto query_atom_array's exact atom ordering
        n_frames = len(sorted_frames)
        coords = np.zeros((n_frames, n_atoms, 3), dtype=np.float32)
        coord_mask = np.zeros((n_frames, n_atoms), dtype=np.bool_)
        times_ps = np.zeros((n_frames,), dtype=np.float32)

        for f_idx, (t_ps, locator) in enumerate(sorted_frames):
            times_ps[f_idx] = float(t_ps)
            f_atoms = (
                frame0_atoms
                if f_idx == 0
                else parse_pdb_heavy_atoms(_read_frame_text(source, locator, zf))
            )
            for s_chain, s_res, s_ins, res_name, atom_name, x, y, z in f_atoms:
                q_res = src_to_query_res.get((s_chain, s_res, s_ins))
                if q_res is None:
                    continue
                q_chain, q_res_id, expected_name = q_res
                if res_name != expected_name:
                    raise ValueError(
                        f"{source.rna_id} frame {t_ps}ps residue mismatch at "
                        f"{(s_chain, s_res, s_ins)}: expected {expected_name}, got {res_name}"
                    )
                q_atom_idx = query_atom_lookup.get((q_chain, q_res_id, atom_name))
                if q_atom_idx is not None:
                    coords[f_idx, q_atom_idx, 0] = x
                    coords[f_idx, q_atom_idx, 1] = y
                    coords[f_idx, q_atom_idx, 2] = z
                    coord_mask[f_idx, q_atom_idx] = True
    finally:
        if zf is not None:
            zf.close()

    atom_coverage = float(coord_mask.mean())
    frame0_coverage = float(coord_mask[0].mean())
    if frame0_coverage < 0.5:
        raise ValueError(
            f"Low atom coverage for {source.rna_id}: frame0={frame0_coverage:.3f}, "
            f"overall={atom_coverage:.3f}"
        )

    # 4. Extract topology indices (markers, bonds, O3'-P, chiral quads, within-token pairs)
    atom_to_token_np = feature_dict["atom_to_token_idx"].cpu().numpy().astype(np.int64)
    topo = extract_topology_indices(
        query_atom_array=query_atom_array,
        atom_to_token_idx=atom_to_token_np,
        n_tokens=n_tokens,
    )

    # 5. Precompute exact 101-frame Physical Grounding (PG) MD reference statistics
    pg = compute_pg_targets_np(
        coords=coords,
        coord_mask=coord_mask,
        c1_indices=topo["c1_indices"],
        n_ref_frames=n_pg_ref_frames,
    )

    # 6. Save artifacts atomically
    rna_out_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(feature_dict, feat_path)

    # Save query_atom_array pickle atomically
    fd_p, tmp_p = tempfile.mkstemp(
        prefix=".query_atom_array.", suffix=".tmp", dir=str(rna_out_dir)
    )
    os.close(fd_p)
    try:
        with open(tmp_p, "wb") as handle:
            pickle.dump(query_atom_array, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_p, atom_arr_path)
    except BaseException:
        if os.path.exists(tmp_p):
            os.unlink(tmp_p)
        raise

    # Save trajectory + topology + PG arrays atomically
    tmp_npz = rna_out_dir / ".trajectory.tmp.npz"
    try:
        np.savez(
            tmp_npz,
            coords=coords,
            coord_mask=coord_mask,
            times_ps=times_ps,
            **topo,
            **pg,
        )
        os.replace(tmp_npz, traj_path)
    except BaseException:
        if tmp_npz.exists():
            tmp_npz.unlink()
        raise

    sequences = [
        next(iter(item.values()))["sequence"] for item in input_spec["sequences"]
    ]
    metadata = {
        "rna_id": source.rna_id,
        "skipped": False,
        "source_type": source.source_type,
        "source_path": str(source.path),
        "n_frames": int(n_frames),
        "n_tokens": int(n_tokens),
        "n_atoms": int(n_atoms),
        "sequences": sequences,
        "time_start_ps": float(times_ps[0]),
        "time_end_ps": float(times_ps[-1]),
        "median_dt_ps": float(np.median(np.diff(times_ps))) if n_frames > 1 else 0.0,
        "atom_coverage": atom_coverage,
        "frame0_coverage": frame0_coverage,
        "n_bonds": int(topo["bond_pairs"].shape[0]),
        "n_o3p_bonds": int(topo["o3p_bond_pairs"].shape[0]),
        "n_chiral_quads": int(topo["chiral_quads"].shape[0]),
        "n_within_token_pairs": int(topo["within_token_pairs"].shape[0]),
        "pg_valid_tokens": int(pg["pg_valid_mask"].sum()),
        "pg_ref_frames": int(pg["pg_ref_frame_indices"].shape[0]),
        "mean_md_rmsf_angstrom": float(
            pg["rmsf"][pg["pg_valid_mask"]].mean()
            if pg["pg_valid_mask"].any()
            else 0.0
        ),
        "frame_locators": [loc for _t, loc in sorted_frames],
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _worker_prepare(args: tuple[TrajectorySource, Path, int, int, int, bool]) -> dict[str, Any]:
    source, out_dir, feature_seed, n_pg_ref_frames, max_tokens, overwrite = args
    return prepare_single_rna(
        source=source,
        out_dir=out_dir,
        feature_seed=feature_seed,
        n_pg_ref_frames=n_pg_ref_frames,
        max_tokens=max_tokens,
        overwrite=overwrite,
    )


def _resolve_source_by_id(
    rid: str, source_by_id: dict[str, TrajectorySource]
) -> Optional[TrajectorySource]:
    """Resolve `rid` in `source_by_id`, falling back to `<pdb>_1_<chain>_decoys` <-> `<pdb>_<chain>_decoys`."""
    if rid in source_by_id:
        return source_by_id[rid]
    m_with = re.fullmatch(r"([A-Za-z0-9]{4})_1_(.+)_decoys", rid)
    if m_with:
        alt = f"{m_with.group(1)}_{m_with.group(2)}_decoys"
        if alt in source_by_id:
            src = source_by_id[alt]
            logger.info("Resolved split RNA %s via alias archive %s", rid, alt)
            return TrajectorySource(rna_id=rid, source_type=src.source_type, path=src.path)
    m_without = re.fullmatch(r"([A-Za-z0-9]{4})_([A-Za-z0-9-]+)_decoys", rid)
    if m_without and not m_without.group(2).isdigit():
        alt = f"{m_without.group(1)}_1_{m_without.group(2)}_decoys"
        if alt in source_by_id:
            src = source_by_id[alt]
            logger.info("Resolved split RNA %s via alias archive %s", rid, alt)
            return TrajectorySource(rna_id=rid, source_type=src.source_type, path=src.path)
    return None


def prepare_dataset(
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    split_json: Optional[str | Path] = None,
    rna_ids: Optional[Sequence[str]] = None,
    max_tokens: int = 900,
    max_rnas: int = -1,
    feature_seed: int = 42,
    n_pg_ref_frames: int = 101,
    num_workers: int = 4,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Prepare all matching RNA trajectories in `data_dir` and write `manifest.json`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sources = discover_trajectory_sources(data_dir)
    logger.info("Discovered %d trajectory sources in %s", len(sources), data_dir)

    allowed_ids: Optional[list[str]] = None
    if rna_ids:
        allowed_ids = sorted({str(x).strip() for x in rna_ids if str(x).strip()})
    elif split_json:
        sp = json.loads(Path(split_json).read_text(encoding="utf-8"))
        allowed_ids = sorted(
            set(sp.get("train_rna_ids", [])) | set(sp.get("validation_rna_ids", []))
        )

    if allowed_ids is not None:
        source_by_id = {s.rna_id: s for s in sources}
        resolved_sources: list[TrajectorySource] = []
        missing_ids: list[str] = []
        for rid in allowed_ids:
            resolved = _resolve_source_by_id(rid, source_by_id)
            if resolved is None:
                missing_ids.append(rid)
            else:
                resolved_sources.append(resolved)
        sources = resolved_sources
        logger.info(
            "Filtered to %d trajectory sources via split/ID filter (missing=%d)",
            len(sources),
            len(missing_ids),
        )
        if missing_ids:
            logger.warning("Requested RNA IDs not found in %s: %s", data_dir, missing_ids[:10])

    if max_rnas > 0:
        sources = sources[:max_rnas]

    tasks = [
        (src, out_path, feature_seed, n_pg_ref_frames, max_tokens, overwrite)
        for src in sources
    ]

    records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    if num_workers <= 1 or len(tasks) <= 1:
        for idx, t in enumerate(tasks, start=1):
            try:
                rec = _worker_prepare(t)
                records.append(rec)
                logger.info(
                    "[%d/%d] %s: tokens=%s frames=%s skipped=%s",
                    idx,
                    len(tasks),
                    rec["rna_id"],
                    rec.get("n_tokens"),
                    rec.get("n_frames"),
                    rec.get("skipped", False),
                )
            except Exception as exc:
                logger.exception("Failed preparing %s: %s", t[0].rna_id, exc)
                errors.append({"rna_id": t[0].rna_id, "error": str(exc)})
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            future_map = {pool.submit(_worker_prepare, t): t[0].rna_id for t in tasks}
            done = 0
            for fut in as_completed(future_map):
                done += 1
                rna_id = future_map[fut]
                try:
                    rec = fut.result()
                    records.append(rec)
                    logger.info(
                        "[%d/%d] %s: tokens=%s frames=%s skipped=%s",
                        done,
                        len(tasks),
                        rec["rna_id"],
                        rec.get("n_tokens"),
                        rec.get("n_frames"),
                        rec.get("skipped", False),
                    )
                except Exception as exc:
                    logger.exception("Failed preparing %s: %s", rna_id, exc)
                    errors.append({"rna_id": rna_id, "error": str(exc)})

    prepared = sorted(
        [r for r in records if not r.get("skipped", False)],
        key=lambda r: r["rna_id"],
    )
    skipped = sorted(
        [r for r in records if r.get("skipped", False)],
        key=lambda r: r["rna_id"],
    )

    # Compact manifest without verbose per-frame locator lists
    manifest_entries = [
        {k: v for k, v in rec.items() if k != "frame_locators"} for rec in prepared
    ]
    manifest = {
        "data_dir": str(data_dir),
        "out_dir": str(out_path),
        "feature_seed": int(feature_seed),
        "n_pg_ref_frames": int(n_pg_ref_frames),
        "max_tokens": int(max_tokens),
        "n_prepared": len(prepared),
        "n_skipped": len(skipped),
        "n_errors": len(errors),
        "rnas": manifest_entries,
        "skipped": skipped,
        "errors": errors,
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "Preparation finished: prepared=%d, skipped=%d, errors=%d -> %s",
        len(prepared),
        len(skipped),
        len(errors),
        out_path / "manifest.json",
    )
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare RNA MD trajectories (.zip or uncompressed dirs) for RNADynNet."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory containing <rna_id>.zip archives and/or uncompressed <rna_id>/ directories.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory for prepared per-RNA artifacts and manifest.json.",
    )
    parser.add_argument(
        "--split_json",
        type=str,
        default="",
        help="Optional RNAConformer split JSON (filters to train+val RNAs).",
    )
    parser.add_argument(
        "--rna_ids",
        type=str,
        default="",
        help="Optional comma-separated list of RNA IDs to process.",
    )
    parser.add_argument("--max_tokens", type=int, default=900)
    parser.add_argument("--max_rnas", type=int, default=-1)
    parser.add_argument("--feature_seed", type=int, default=42)
    parser.add_argument("--n_pg_ref_frames", type=int, default=101)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    rna_id_list = [s.strip() for s in args.rna_ids.split(",") if s.strip()] or None
    manifest = prepare_dataset(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        split_json=args.split_json or None,
        rna_ids=rna_id_list,
        max_tokens=args.max_tokens,
        max_rnas=args.max_rnas,
        feature_seed=args.feature_seed,
        n_pg_ref_frames=args.n_pg_ref_frames,
        num_workers=args.num_workers,
        overwrite=args.overwrite,
    )
    if manifest["n_errors"] > 0 and manifest["n_prepared"] == 0:
        logger.error(
            "All %d RNAs failed during preparation; exiting with status 1.",
            manifest["n_errors"],
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
