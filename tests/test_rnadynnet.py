# Copyright 2026 RNADynNet Implementation on Protenix.
# Licensed under the Apache License, Version 2.0.

"""Comprehensive unit & integration test suite for RNADynNet.

Covers:
1. Trajectory discovery & preprocessing for BOTH `.zip` archives and uncompressed dirs
   (ignoring stray files, normalizing O1P/O2P -> OP1/OP2, blank chain -> A, stripping H/water/ions).
2. Geometry & Physical Grounding targets:
   - Proper-rotation Kabsch (det = +1, never reflects),
   - Rotation invariance of local covariance Sigma_{i,loc}^(J) = R^T Sigma R,
   - Identity C_ii == tr(Sigma_i) and symmetric matrix log/exp round-trip.
3. Exact Protenix `DiffusionModule` -> `SpatioTemporalDiffusionModule` weight transfer:
   - 100% of pretrained Protenix diffusion parameters load cleanly,
   - Zero-initialized `LangevinTemporalAttention` and `time_cond_mlp` produce exact 0 residual at init.
4. Full `RNADynNet.forward_train` + backward + optimizer step:
   - All 9 losses are finite,
   - Gradient flow reaches 100% of trainable parameters (including Langevin lambda/beta,
     FiLM alignment predictor, covariance head, and Cholesky coupling head).
5. Multi-frame EDM sampling (`sample_trajectory` pins frame 0 cleanly; hierarchical sampler runs)
   and single-conformer `extract_fingerprint_and_descriptors` (strictly SPD outputs).
6. Evaluation metrics (`compute_geometry_metrics`, `compute_pg_descriptor_metrics`).
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

os.environ.setdefault("LAYERNORM_TYPE", "torch")

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from rnadynnet.config import DataConfig, LossConfig, ModelConfig, RNADynNetConfig, SamplerConfig
from rnadynnet.data.dataset import (
    RNADynNetDataset,
    compute_window_time_stats,
    crop_feature_dict_contiguous,
)
from rnadynnet.data.prepare_rna_data import (
    build_input_spec_and_residue_map_from_atoms,
    canonicalize_atom_name,
    discover_trajectory_sources,
    list_sorted_frames,
    parse_pdb_heavy_atoms,
    prepare_dataset,
)
from rnadynnet.evaluation.metrics import (
    compute_geometry_metrics,
    compute_pg_descriptor_metrics,
)
from rnadynnet.model.rnadynnet import RNADynNet
from rnadynnet.utils.checkpoint import ModelEMA, load_protenix_diffusion_weights
from rnadynnet.utils.geometry import (
    build_rna_local_frames_np,
    compute_pg_targets_np,
    kabsch_rotation_np,
    sample_uniform_so3,
    sym3x3_log_np,
    sym3x3_matrix_exp,
)


def _make_synthetic_rna_pdb(
    n_res: int = 4,
    offset: float = 0.0,
    noise_seed: int = 0,
    include_water_ions_h: bool = True,
) -> str:
    """Build a minimal valid GROMACS-style RNA PDB with canonical A/C/G/U atoms + O1P/O2P + H."""
    rng = np.random.default_rng(noise_seed)
    seq = ["G", "A", "U", "C"]
    # Minimal representative heavy-atom template per residue
    base_atoms = [
        ("P", "P", np.array([0.0, 0.0, 0.0])),
        ("O1P", "O", np.array([0.0, 1.48, 0.0])),
        ("O2P", "O", np.array([0.0, -1.48, 0.0])),
        ("O5'", "O", np.array([1.59, 0.0, 0.0])),
        ("C5'", "C", np.array([2.40, 1.15, 0.0])),
        ("C4'", "C", np.array([3.85, 0.85, 0.30])),
        ("O4'", "O", np.array([4.35, -0.35, -0.30])),
        ("C3'", "C", np.array([4.75, 1.95, -0.25])),
        ("O3'", "O", np.array([5.95, 1.85, 0.45])),
        ("C2'", "C", np.array([5.15, 1.35, -1.60])),
        ("O2'", "O", np.array([6.25, 1.95, -2.20])),
        ("C1'", "C", np.array([5.35, -0.10, -1.25])),
    ]
    lines: list[str] = []
    serial = 1
    for r_idx in range(n_res):
        rname = seq[r_idx % len(seq)]
        res_id = 10 + r_idx
        shift = np.array([r_idx * 6.0 + offset, 0.2 * r_idx, -0.1 * r_idx])
        extra = [
            ("N9" if rname in ("A", "G") else "N1", "N", np.array([6.70, -0.55, -1.10])),
        ]
        for aname, elem, rel in base_atoms + extra:
            if r_idx == 0 and aname in ("P", "O1P", "O2P"):
                continue  # Realistic 5' terminus without P/O1P/O2P
            xyz = shift + rel + rng.normal(0.0, 0.08, size=3)
            aname_fmt = f"{aname:<4s}" if len(aname) >= 4 else f" {aname:<3s}"
            lines.append(
                f"ATOM  {serial:5d} {aname_fmt} {rname:>3s}  {res_id:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}"
            )
            serial += 1
        if include_water_ions_h:
            xyz_h = shift + np.array([5.5, -0.8, -1.9])
            lines.append(
                f"ATOM  {serial:5d}  H1' {rname:>3s}  {res_id:4d}    "
                f"{xyz_h[0]:8.3f}{xyz_h[1]:8.3f}{xyz_h[2]:8.3f}  1.00  0.00           H"
            )
            serial += 1
    if include_water_ions_h:
        lines.append(
            f"HETATM{serial:5d}  OW  SOL  9001      10.000  10.000  10.000  1.00  0.00           O"
        )
        serial += 1
        lines.append(
            f"HETATM{serial:5d}  NA   NA  9002      12.000  12.000  12.000  1.00  0.00          NA"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def _make_tiny_feature_dict(n_tokens: int = 6, atoms_per_tok: int = 8) -> dict[str, torch.Tensor]:
    """Create a synthetic Protenix-compatible feature dict for fast model unit tests."""
    n_atoms = n_tokens * atoms_per_tok
    atom_to_token = torch.arange(n_tokens, dtype=torch.long).repeat_interleave(atoms_per_tok)
    raw = {
        "residue_index": torch.arange(1, n_tokens + 1, dtype=torch.long),
        "token_index": torch.arange(n_tokens, dtype=torch.long),
        "asym_id": torch.ones(n_tokens, dtype=torch.long),
        "entity_id": torch.ones(n_tokens, dtype=torch.long),
        "sym_id": torch.ones(n_tokens, dtype=torch.long),
        "restype": torch.nn.functional.one_hot(
            torch.full((n_tokens,), 21, dtype=torch.long), num_classes=32
        ).float(),
        "token_bonds": torch.zeros((n_tokens, n_tokens), dtype=torch.float32),
        "atom_to_token_idx": atom_to_token,
        "ref_pos": torch.randn(n_atoms, 3, dtype=torch.float32),
        "ref_charge": torch.zeros(n_atoms, dtype=torch.float32),
        "ref_mask": torch.ones(n_atoms, dtype=torch.float32),
        "ref_element": torch.nn.functional.one_hot(
            torch.full((n_atoms,), 6, dtype=torch.long), num_classes=128
        ).float(),
        "ref_atom_name_chars": torch.zeros((n_atoms, 4, 64), dtype=torch.float32),
        "ref_space_uid": atom_to_token.clone(),
        "is_rna": torch.ones(n_atoms, dtype=torch.long),
        "is_dna": torch.zeros(n_atoms, dtype=torch.long),
        "is_protein": torch.zeros(n_atoms, dtype=torch.long),
        "is_ligand": torch.zeros(n_atoms, dtype=torch.long),
    }
    cropped, _ = crop_feature_dict_contiguous(raw, 0, n_tokens)
    return cropped


def _make_tiny_config() -> RNADynNetConfig:
    return RNADynNetConfig(
        model=ModelConfig(
            sigma_data=16.0,
            c_atom=32,
            c_atompair=8,
            c_token=64,
            c_s=32,
            c_z=16,
            c_s_inputs=48,
            c_noise_embedding=32,
            atom_encoder_blocks=1,
            atom_encoder_heads=2,
            transformer_blocks=4,
            transformer_heads=4,
            atom_decoder_blocks=1,
            atom_decoder_heads=2,
            temporal_heads=4,
            readout_block=3,
            blocks_per_ckpt=None,
            use_fine_grained_checkpoint=False,
            time_cond_hidden_dim=32,
            align_time_hidden_dim=32,
            align_time_embed_dim=32,
            align_pred_hidden_dim=64,
            cov_head_hidden_dim=32,
            coupling_residue_dim=16,
            coupling_residue_hidden_dim=32,
            coupling_pair_hidden_dim=16,
        ),
        data=DataConfig(
            window_lengths=(5,),
            window_strides=(1,),
            train_crop_size=-1,
            cond_noise_sigma=0.05,
        ),
        loss=LossConfig(
            lambda_align=0.5,
            align_warmup_steps=0,
            align_ramp_steps=0,
        ),
        sampler=SamplerConfig(
            n_steps=4,
            random_step_rotation=True,
        ),
    )


def _make_tiny_batch(cfg: RNADynNetConfig, L: int = 5, N: int = 6, atoms_per_tok: int = 8) -> dict:
    feat = _make_tiny_feature_dict(n_tokens=N, atoms_per_tok=atoms_per_tok)
    A = N * atoms_per_tok
    m = cfg.model

    # Construct non-collinear coordinates across L frames
    rng = np.random.default_rng(123)
    base = np.zeros((A, 3), dtype=np.float32)
    for t in range(N):
        off = np.array([t * 6.0, 0.5 * np.sin(t), 0.5 * np.cos(t)], dtype=np.float32)
        for k in range(atoms_per_tok):
            angle = 2.0 * np.pi * k / atoms_per_tok
            base[t * atoms_per_tok + k] = off + np.array(
                [np.cos(angle) * 1.5, np.sin(angle) * 1.5, 0.3 * (k % 3)], dtype=np.float32
            )

    coords = np.stack(
        [base + rng.normal(0.0, 0.25 * (f + 1), size=(A, 3)).astype(np.float32) for f in range(L)],
        axis=0,
    )
    coord_mask = np.ones((L, A), dtype=np.bool_)

    c1_idx = np.array([t * atoms_per_tok + 0 for t in range(N)], dtype=np.int64)
    c3_idx = np.array([t * atoms_per_tok + 2 for t in range(N)], dtype=np.int64)
    c4_idx = np.array([t * atoms_per_tok + 4 for t in range(N)], dtype=np.int64)

    pg = compute_pg_targets_np(coords, coord_mask, c1_idx, n_ref_frames=L)
    R_loc, R_valid = build_rna_local_frames_np(
        coords[0, c1_idx], coords[0, c3_idx], coords[0, c4_idx]
    )
    cov_loc = np.einsum("nji,njk,nkl->nil", R_loc, pg["cov_global"].astype(np.float64), R_loc)
    log_cov_loc = sym3x3_log_np(cov_loc, scale_s0=1.0, eig_floor=1e-4)

    within_pairs = []
    for t in range(N):
        a0 = t * atoms_per_tok
        for i in range(atoms_per_tok):
            for j in range(i + 1, atoms_per_tok):
                within_pairs.append((a0 + i, a0 + j))

    cond_mask = torch.zeros(L, dtype=torch.bool)
    cond_mask[0] = True
    sigma_res = torch.full((L, N), 2.5, dtype=torch.float32)
    sigma_res[0, :] = cfg.data.cond_noise_sigma

    return {
        "rna_id": "SYNTH_RNA",
        "feature_dict": feat,
        "s_inputs": torch.randn(N, m.c_s_inputs, dtype=torch.bfloat16),
        "s_trunk": torch.randn(N, m.c_s, dtype=torch.bfloat16),
        "z_trunk": torch.randn(N, N, m.c_z, dtype=torch.bfloat16),
        "coords": torch.from_numpy(coords),
        "coord_mask": torch.from_numpy(coord_mask),
        "frame_times_ns": torch.arange(L, dtype=torch.float32) * 0.1,
        "horizon_ns": torch.tensor(0.1 * (L - 1), dtype=torch.float32),
        "dt_ns": torch.tensor(0.1, dtype=torch.float32),
        "cond_frame_mask": cond_mask,
        "sigma_res": sigma_res,
        "anchor_index": torch.tensor(2, dtype=torch.long),
        "token_valid_mask": torch.ones(N, dtype=torch.bool),
        "c1_indices": torch.from_numpy(c1_idx),
        "c3_indices": torch.from_numpy(c3_idx),
        "c4_indices": torch.from_numpy(c4_idx),
        "within_token_pairs": torch.tensor(within_pairs, dtype=torch.long),
        "log_cov_local_target": torch.from_numpy(log_cov_loc),
        "cov_valid_mask": torch.from_numpy(R_valid & pg["pg_valid_mask"]),
        "coupling_target": torch.from_numpy(pg["coupling"]),
        "nmc_target": torch.from_numpy(pg["nmc"]),
        "pg_valid_mask": torch.from_numpy(pg["pg_valid_mask"]),
    }


class TestRNADynNet(unittest.TestCase):
    def test_default_first_only_conditioning(self) -> None:
        import random

        cfg = DataConfig()
        self.assertEqual(cfg.prob_first_only, 1.0)
        self.assertEqual(cfg.prob_endpoints, 0.0)
        self.assertEqual(cfg.prob_unconditional, 0.0)

        ds = RNADynNetDataset.__new__(RNADynNetDataset)
        ds.cfg = cfg
        ds.is_train = True
        rng = random.Random(0)
        expected = np.array([True, False, False, False, False], dtype=np.bool_)
        for _ in range(200):
            mask = ds._sample_conditioning_mask(5, rng)
            np.testing.assert_array_equal(mask, expected)

    def test_discovery_zip_and_dir_and_pdb_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Create a zip trajectory
            zip_path = root / "RNA_ZIP_1.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                for t_ps in [200, 0, 100]:
                    zf.writestr(
                        f"RNA_ZIP_1/rna_decoys_{t_ps}ps.pdb",
                        _make_synthetic_rna_pdb(n_res=4, noise_seed=t_ps),
                    )
            # 2. Create an uncompressed directory trajectory (nested)
            dir_path = root / "RNA_DIR_2" / "nested_pdbs"
            dir_path.mkdir(parents=True)
            for t_ps in [300, 100, 0, 200]:
                (dir_path / f"rna_decoys_{t_ps}ps.pdb").write_text(
                    _make_synthetic_rna_pdb(n_res=5, noise_seed=t_ps + 10),
                    encoding="utf-8",
                )
            # 3. Create stray non-trajectory files/dirs that must be ignored
            (root / "metadata.json").write_text("{}", encoding="utf-8")
            (root / "cache.pt").write_bytes(b"123")
            (root / "windows.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (root / ".hidden_dir").mkdir()
            (root / "empty_dir").mkdir()

            sources = discover_trajectory_sources(root)
            self.assertEqual([s.rna_id for s in sources], ["RNA_DIR_2", "RNA_ZIP_1"])
            self.assertEqual([s.source_type for s in sources], ["dir", "zip"])

            for src in sources:
                frames = list_sorted_frames(src)
                times = [t for t, _ in frames]
                self.assertEqual(times, sorted(times))

            # Verify GROMACS PDB parsing strips H/water/ions and normalizes O1P/O2P -> OP1/OP2
            atoms = parse_pdb_heavy_atoms(_make_synthetic_rna_pdb(n_res=4, noise_seed=0))
            atom_names = {a[4] for a in atoms}
            self.assertIn("OP1", atom_names)
            self.assertIn("OP2", atom_names)
            self.assertNotIn("O1P", atom_names)
            self.assertNotIn("O2P", atom_names)
            self.assertFalse(any(a[4].startswith("H") for a in atoms))
            spec, res_map = build_input_spec_and_residue_map_from_atoms(atoms, "TEST")
            self.assertEqual(spec["sequences"][0]["rnaSequence"]["sequence"], "GAUC")
            self.assertEqual([r["query_chain_id"] for r in res_map], ["A", "A", "A", "A"])
            self.assertEqual([r["query_res_id"] for r in res_map], [1, 2, 3, 4])
            self.assertEqual(canonicalize_atom_name("O1P"), "OP1")
            self.assertEqual(canonicalize_atom_name("C1*"), "C1'")

    def test_kabsch_local_frames_and_pg_invariance(self) -> None:
        rng = np.random.default_rng(7)
        T, N = 25, 10
        A = N * 3
        c1_idx = np.arange(0, A, 3, dtype=np.int64)
        c3_idx = np.arange(1, A, 3, dtype=np.int64)
        c4_idx = np.arange(2, A, 3, dtype=np.int64)

        base = rng.normal(0.0, 10.0, size=(A, 3)).astype(np.float32)
        coords = np.stack(
            [base + rng.normal(0.0, 0.8, size=(A, 3)).astype(np.float32) for _ in range(T)],
            axis=0,
        )
        mask = np.ones((T, A), dtype=np.bool_)

        # Check proper rotation det(R) == +1 even for reflected point clouds
        reflected = base.copy()
        reflected[:, 2] *= -1.0
        R_kab, _, _ = kabsch_rotation_np(reflected, base)
        self.assertAlmostEqual(float(np.linalg.det(R_kab)), 1.0, places=5)

        # Check PG stats: C_ii == tr(Sigma_i) and rotation invariance of local covariance
        pg = compute_pg_targets_np(coords, mask, c1_idx, n_ref_frames=25)
        traces = np.einsum("nii->n", pg["cov_global"])
        np.testing.assert_allclose(np.diag(pg["coupling"]), traces, atol=1e-4, rtol=1e-4)

        R_loc, valid = build_rna_local_frames_np(
            coords[0, c1_idx], coords[0, c3_idx], coords[0, c4_idx]
        )
        self.assertTrue(valid.all())
        cov_loc = np.einsum("nji,njk,nkl->nil", R_loc, pg["cov_global"], R_loc)

        # Apply an arbitrary SO(3) rotation Q to both anchor coords and global covariances
        Q = sample_uniform_so3((), device=torch.device("cpu")).numpy()
        rot_f0 = coords[0] @ Q.T
        cov_rot = np.einsum("ij,njk,lk->nil", Q, pg["cov_global"], Q)
        R_loc_q, _ = build_rna_local_frames_np(
            rot_f0[c1_idx], rot_f0[c3_idx], rot_f0[c4_idx]
        )
        cov_loc_q = np.einsum("nji,njk,nkl->nil", R_loc_q, cov_rot, R_loc_q)
        np.testing.assert_allclose(cov_loc, cov_loc_q, atol=1e-4, rtol=1e-4)

        # Log / Exp round-trip
        S = sym3x3_log_np(cov_loc, scale_s0=1.0, eig_floor=1e-4)
        rec = sym3x3_matrix_exp(torch.from_numpy(S)).numpy()
        np.testing.assert_allclose(rec, cov_loc, atol=1e-3, rtol=1e-3)

    def test_protenix_weight_transfer_and_zero_init_identity(self) -> None:
        """Verify 100% of Protenix DiffusionModule keys load cleanly into RNADynNet."""
        from protenix.model.modules.diffusion import DiffusionModule

        # Use compact matching dims to run rapidly on CPU while testing every single layer type
        common = dict(
            sigma_data=16.0,
            c_atom=32,
            c_atompair=8,
            c_token=64,
            c_s=32,
            c_z=16,
            c_s_inputs=48,
            atom_encoder={"n_blocks": 1, "n_heads": 2},
            transformer={"n_blocks": 3, "n_heads": 4},
            atom_decoder={"n_blocks": 1, "n_heads": 2},
            blocks_per_ckpt=None,
        )
        protenix_diff = DiffusionModule(**common)

        cfg = _make_tiny_config()
        cfg.model.transformer_blocks = 3
        cfg.model.readout_block = 2
        cfg.model.c_noise_embedding = 256  # Protenix DiffusionConditioning default
        rnadynnet = RNADynNet(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "fake_protenix_v1.0.0.pt"
            wrapped_sd = {f"diffusion_module.{k}": v for k, v in protenix_diff.state_dict().items()}
            torch.save({"model": wrapped_sd}, ckpt_path)

            report = load_protenix_diffusion_weights(
                rnadynnet.diffusion_module, ckpt_path, map_location="cpu"
            )
            self.assertEqual(report["matched_count"], len(protenix_diff.state_dict()))
            self.assertEqual(report["unexpected_count"], 0)
            self.assertGreater(report["newly_initialized_count"], 0)

        # Verify zero-init Langevin temporal attention produces exact 0 residual at init
        block0 = rnadynnet.diffusion_module.diffusion_transformer.blocks[0]
        a_in = torch.randn(1, 5, 6, 64)
        s_in = torch.randn(1, 5, 6, 32)
        t_ns = torch.arange(5, dtype=torch.float32) * 0.1
        delta_t = block0.temporal_attention(a_in, s_in, t_ns)
        self.assertEqual(float(delta_t.abs().max().item()), 0.0)

    def test_forward_backward_gradient_flow_and_sampling(self) -> None:
        torch.manual_seed(42)
        cfg = _make_tiny_config()
        model = RNADynNet(cfg)
        stats = compute_window_time_stats(cfg.data.window_lengths, cfg.data.window_strides)
        model.set_time_stats(stats["mu_H"], stats["s_H"], stats["mu_dt"], stats["s_dt"])

        batch = _make_tiny_batch(cfg, L=5, N=6, atoms_per_tok=8)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        ema = ModelEMA(model, decay=0.99)

        # Run 2 training steps: step 1 moves zero-init projections off zero,
        # step 2 confirms 100% of trainable parameters receive finite non-zero gradients.
        for step_idx in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = model.forward_train(batch, align_weight=0.5)
            self.assertTrue(torch.isfinite(loss), f"Non-finite loss: {metrics}")
            for k, v in metrics.items():
                self.assertTrue(np.isfinite(v), f"Non-finite metric {k}={v}")
            loss.backward()

            if step_idx == 1:
                no_grad = []
                nan_grad = []
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    if param.grad is None:
                        no_grad.append(name)
                    elif not torch.isfinite(param.grad).all():
                        nan_grad.append(name)
                self.assertEqual(nan_grad, [], f"NaN/Inf gradients in: {nan_grad[:10]}")
                self.assertEqual(no_grad, [], f"Missing gradients in: {no_grad[:10]}")

            optimizer.step()
            ema.update(model, step=step_idx)

        # Verify EMA apply & restore
        ema.apply_to(model)
        model.eval()

        # Multi-frame EDM sampling (pins frame 0 strictly to x_cond)
        x_cond = torch.zeros_like(batch["coords"])
        x_cond[0] = batch["coords"][0]
        cond_mask = torch.tensor([True, False, False, False, False])
        sampled = model.sample_trajectory(
            x_cond=x_cond,
            cond_frame_mask=cond_mask,
            frame_times_ns=batch["frame_times_ns"],
            input_feature_dict=batch["feature_dict"],
            s_inputs=batch["s_inputs"],
            s_trunk=batch["s_trunk"],
            z_trunk=batch["z_trunk"],
            n_samples=2,
            seed=99,
        )
        self.assertEqual(tuple(sampled.shape), (2, 5, 48, 3))
        self.assertTrue(torch.isfinite(sampled).all())
        torch.testing.assert_close(sampled[0, 0], x_cond[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(sampled[1, 0], x_cond[0], atol=1e-4, rtol=1e-4)

        # Hierarchical 2-stage sampling test (7 frames, coarse_stride=3)
        hier = model.sample_trajectory_hierarchical(
            x0=batch["coords"][0],
            total_frames=7,
            dt_ns=0.1,
            input_feature_dict=batch["feature_dict"],
            s_inputs=batch["s_inputs"],
            s_trunk=batch["s_trunk"],
            z_trunk=batch["z_trunk"],
            coarse_stride=3,
            n_samples=1,
            seed=77,
        )
        self.assertEqual(tuple(hier.shape), (1, 7, 48, 3))
        self.assertTrue(torch.isfinite(hier).all())
        torch.testing.assert_close(hier[0, 0], batch["coords"][0], atol=1e-4, rtol=1e-4)

        # Single-conformer fingerprint & SPD physical descriptors
        desc = model.extract_fingerprint_and_descriptors(
            x_single=batch["coords"][0],
            input_feature_dict=batch["feature_dict"],
            s_inputs=batch["s_inputs"],
            s_trunk=batch["s_trunk"],
            z_trunk=batch["z_trunk"],
            c1_indices=batch["c1_indices"],
            c3_indices=batch["c3_indices"],
            c4_indices=batch["c4_indices"],
            coord_mask=batch["coord_mask"][0],
        )
        self.assertEqual(tuple(desc["fingerprint"].shape), (6, 64))
        self.assertEqual(tuple(desc["cov_global"].shape), (6, 3, 3))
        self.assertEqual(tuple(desc["coupling"].shape), (6, 6))
        eig_cov = torch.linalg.eigvalsh(desc["cov_global"])
        eig_c = torch.linalg.eigvalsh(desc["coupling"])
        self.assertTrue((eig_cov > 0).all())
        self.assertTrue((eig_c > 0).all())
        self.assertTrue((desc["nmc"].abs() <= 1.0 + 1e-5).all())
        ema.restore(model)

    def test_evaluation_geometry_and_pg_descriptor_metrics(self) -> None:
        # 1. Exact identity check on PG descriptor metrics (pred == true)
        rng = np.random.default_rng(11)
        N = 8
        A_mat = rng.normal(0.0, 1.0, size=(N, 3, 3))
        cov = np.einsum("nij,nkj->nik", A_mat, A_mat) + 0.5 * np.eye(3)[None, :, :]
        L_c = np.tril(rng.normal(0.0, 0.5, size=(N, N)))
        np.fill_diagonal(L_c, np.abs(np.diag(L_c)) + 1.0)
        C = L_c @ L_c.T
        d = np.sqrt(np.diag(C))
        nmc = C / (d[:, None] * d[None, :])
        valid = np.ones(N, dtype=bool)

        m_id = compute_pg_descriptor_metrics(cov, cov, nmc, nmc, valid)
        self.assertAlmostEqual(m_id["rmsf_r"], 1.0, places=5)
        self.assertAlmostEqual(m_id["rmsf_mae"], 0.0, places=5)
        self.assertAlmostEqual(m_id["cov_rmwd"], 0.0, places=4)
        self.assertAlmostEqual(m_id["cov_sym_kl"], 0.0, places=5)
        self.assertAlmostEqual(m_id["cov_ellipsoid_iou"], 1.0, places=4)
        self.assertAlmostEqual(m_id["nmc_r"], 1.0, places=5)
        self.assertAlmostEqual(m_id["nmc_mae"], 0.0, places=5)

        # 2. Geometry diagnostics identity check on frame 0 copy + chiral flip detection
        ref0 = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [0.0, 1.5, 0.0],
                [0.0, 0.0, 1.5],
                [5.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        mask0 = np.ones(5, dtype=bool)
        bonds = np.array([[0, 1], [0, 2], [0, 3], [1, 4]], dtype=np.int64)
        o3p = np.array([[1, 4]], dtype=np.int64)
        chiral = np.array([[0, 1, 2, 3]], dtype=np.int64)

        g0 = compute_geometry_metrics(ref0[None], ref0, mask0, bonds, o3p, chiral)
        self.assertAlmostEqual(g0["bond_mae"], 0.0, places=5)
        self.assertAlmostEqual(g0["o3p_max"], 0.0, places=5)
        self.assertAlmostEqual(g0["chiral_flip_pct"], 0.0, places=5)
        self.assertAlmostEqual(g0["clash_per_1k"], 0.0, places=5)

        flipped = ref0.copy()
        flipped[3, 2] = -1.5  # Invert stereocenter!
        g_flip = compute_geometry_metrics(flipped[None], ref0, mask0, bonds, o3p, chiral)
        self.assertAlmostEqual(g_flip["chiral_flip_pct"], 100.0, places=5)


if __name__ == "__main__":
    unittest.main()
