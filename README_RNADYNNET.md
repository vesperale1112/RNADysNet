# RNADynNet on Protenix v1.0.5 (5-Frame RNA Temporal Prediction)

Full implementation of **RNADynNet** (*RNADyn: A Benchmark for Generating and Understanding RNA Dynamics*, arXiv:2610.03712) built cleanly on top of **Protenix v1.0.5** without modifying upstream `protenix/` modules, configured for the exact **5-frame RNA temporal prediction benchmark** (given initial conformer `0 ps`, jointly predict `+100, +200, +300, +400 ps`) and **single-A40 (48 GB) VANDA** training.

---

## Architecture Overview

All new code lives under `rnadynnet/`:

| Module | Paper Section | Key Details |
| --- | --- | --- |
| `rnadynnet/model/temporal_attention.py` | Sec. 3.1, B.1 | `LangevinTemporalAttention` with NaN-free stretched-exponential decay bias $B_{h,f,f'} = -\lambda_h |t_f - t_{f'}|^{\beta_h}$ and zero-initialized output projection; 24-layer `SpatioTemporalDiffusionTransformer` with affine-free LayerNorm readout at **Block 17** (`stop_at_readout=True` for single-frame encoder $\mathcal{E}_\theta$). |
| `rnadynnet/model/st_diffusion.py` | Sec. 3.1, B.1 | `HeterogeneousDiffusionConditioning` (per-(frame, residue) noise $\sigma_{f,i}$ + zero-init $(H, \Delta t)$ embedding) and `SpatioTemporalDiffusionModule` preserving **100% of Protenix `diffusion_module.*` parameter names** for exact `protenix_base_default_v1.0.0.pt` / `v0.5.0.pt` weight transfer. |
| `rnadynnet/model/heads.py` | Sec. 3.1–3.2, B.1, B.4 | `TimeConditionedAlignmentPredictor` ($q_\psi$, zero-init FiLM on standardized $\log H, \log \Delta t$), `CovarianceHead` ($f_\Sigma \to 3\times 3$ symmetric log-cov $S$, SPD recovery $s_0 R \exp(S) R^\top$), `MotionCouplingHead` ($f_C \to$ Cholesky strictly-SPD $\hat{C} = L_C L_C^\top$ and NMC $\hat{\rho}$). |
| `rnadynnet/model/losses.py` | Eq. 2–7, 11, B.3–B.4 | All 9 FP32 losses: global-frame EDM coordinate denoising, sparse/chunked 30 Å smooth-lDDT ($\lambda=4.0$), per-atom RMSF ($\lambda=0.4$), relative C1'-distance RMSF ($\lambda=3.2$), local within-token RMSF ($\lambda=3.2$), short-lag ACF ($\lambda=3.2$), cosine alignment (warmup + linear ramp), all-9-entry log-covariance MSE (FP + traj), and Frobenius + L1 + off-diagonal NMC motion coupling (FP + traj). |
| `rnadynnet/model/rnadynnet.py` | Sec. 3, C.2 | Unified `RNADynNet`: joint two-view training ($R_{\text{traj}}, R_{\text{sf}} \sim \text{SO}(3)$), multi-frame Diffusion Forcing EDM sampler (`sample_trajectory`), 2-stage hierarchical forecasting-and-interpolation sampler (`sample_trajectory_hierarchical`), and single-conformer `extract_fingerprint_and_descriptors`. |
| `rnadynnet/data/` | Sec. 3.2, B.2, B.4 | Auto-detects both `.zip` archives and uncompressed directories; normalizes GROMACS PDBs (`O1P/O2P -> OP1/OP2`, blank chain -> `A`, strips H/water/ions); precomputes 101-frame proper-rotation C1'-aligned PG statistics ($\Sigma_i, C_{ij}, \rho_{ij}$); caches frozen BF16 Protenix static trunk (`s_inputs, s_trunk, z_trunk`); contiguous cropping (`train_crop_size=256`). |

### Vendored RNAConformer Splits & Evaluation Windows

Exact benchmark splits and windows are vendored under `rnadynnet/data/splits/`:
- `main_rna_split.json`: 274 train / 31 validation RNAs ($\le 900$ nt)
- `flow_rna_split.json`: 173 train / 20 validation RNAs ($50$–$900$ nt)
- `formal_windows_31.csv`: 155 non-overlapping 5-frame windows across all 31 validation RNAs
- `formal_windows_20.csv`: 100 windows across the 20 validation RNAs $\ge 50$ nt
- `smoke_windows.csv`: 2 windows (shortest + longest validation RNA) for smoke testing

---

## Step-by-Step VANDA Workflow (Single A40 48 GB)

### 0. Environment & Checkpoint Prerequisites

Ensure your Protenix conda environment (`protenix` / `protenix1.0.5`) has PyTorch, Biotite, SciPy, RDKit, and Protenix dependencies installed, and that `protenix_base_default_v1.0.0.pt` is available (set via `INIT_CHECKPOINT_PATH`).

Verify the implementation with the unit & integration test suite:
```bash
cd /path/to/RNADysNet
LAYERNORM_TYPE=torch python3 -m unittest tests/test_rnadynnet.py -v
```

### 1. Prepare RNA Trajectories & Precompute Frozen Static Trunk Cache

`prepare_rna_data.py` natively supports **both** `.zip` archives (`<rna_id>.zip`) and uncompressed directories (`<rna_id>/`), while ignoring stray non-trajectory files.

**Interactive / Shell:**
```bash
export RNA_TRAJ_DATA_DIR="/scratch/projects/CFP04/CFP04-CF-042/xiran/data/rna_trajectory"
export PREPARED_DIR="/scratch/csiv212/rnadynnet/prepared_rna"
export INIT_CHECKPOINT_PATH="/path/to/protenix_base_default_v1.0.0.pt"

bash rnadynnet/scripts/prepare_rna_data.sh
bash rnadynnet/scripts/precompute_static_trunk.sh
```

**VANDA PBS (runs both steps in one 1×A40 job):**
```bash
qsub -v RNA_TRAJ_DATA_DIR=/scratch/projects/CFP04/CFP04-CF-042/xiran/data/rna_trajectory,\
PREPARED_DIR=/scratch/csiv212/rnadynnet/prepared_rna,\
INIT_CHECKPOINT_PATH=/path/to/protenix_base_default_v1.0.0.pt \
  rnadynnet/scripts/vanda_prepare_and_cache.pbs
```

### 2. Train RNADynNet on 5-Frame RNA Task (Single A40 48 GB)

Because the 48-layer Pairformer is cached once into BF16 `static_trunk/<rna_id>.pt`, training only holds the 24-layer spatiotemporal denoiser + heads on GPU. With `train_crop_size=256`, `window_size=5`, `blocks_per_ckpt=1`, `iters_to_accumulate=4`, and `dtype=bf16`, training fits comfortably on a single 48 GB A40 GPU.

**Fast 4-step Smoke Test:**
```bash
bash rnadynnet/scripts/train_rnadynnet_t5.sh --smoke
```

**Full 30k-step VANDA PBS Training:**
```bash
qsub -v PREPARED_DIR=/scratch/csiv212/rnadynnet/prepared_rna,\
INIT_CHECKPOINT_PATH=/path/to/protenix_base_default_v1.0.0.pt,\
OUTPUT_DIR=/scratch/csiv212/rnadynnet/runs/rnadynnet_t5_main \
  rnadynnet/scripts/vanda_train_rnadynnet_t5.pbs
```

To resume from a checkpoint:
```bash
qsub -v PREPARED_DIR=/scratch/csiv212/rnadynnet/prepared_rna,\
RESUME_CHECKPOINT=/scratch/csiv212/rnadynnet/runs/rnadynnet_t5_main/checkpoints/latest.pt,\
OUTPUT_DIR=/scratch/csiv212/rnadynnet/runs/rnadynnet_t5_main \
  rnadynnet/scripts/vanda_train_rnadynnet_t5.pbs
```

### 3. Evaluate on Formal 5-Frame Benchmark Windows (USalign + Geometry + PG Descriptors)

Evaluates the EMA denoiser on `formal_windows_31.csv` (155 windows across 31 validation RNAs; also supports `formal_windows_20.csv` or `smoke_windows.csv`), generating 8 samples per window and reporting:
- USalign TM-score (reference-normalized) & RMSD vs ground truth and vs Frame-0 copy baseline
- Breakdowns for **All 31 RNAs**, **`>=50 nt` (20-RNA Flow subset)**, **`<50 nt` (11 RNAs)**, and per-horizon (`+100, +200, +300, +400 ps`)
- RNADynNet Table 2 geometry metrics (Bond MAE, O3'-P max, sugar chirality flip %, clash / 1k heavy atoms)
- RNADynNet Table 3 single-conformer PG descriptors (RMSF $r$/MAE, Covariance RMWD / Sym. KL / Ellipsoid IoU, NMC $r$/MAE)

**VANDA PBS Evaluation:**
```bash
qsub -v PREPARED_DIR=/scratch/csiv212/rnadynnet/prepared_rna,\
CHECKPOINT_PATH=/scratch/csiv212/rnadynnet/runs/rnadynnet_t5_main/checkpoints/best_ema.pt,\
EVAL_OUTPUT_DIR=/scratch/csiv212/rnadynnet/evals/rnadynnet_t5_formal_31,\
USALIGN_BINARY=/nfs/home/svu/csiv212/projects/USalign \
  rnadynnet/scripts/vanda_eval_rnadynnet_t5.pbs
```

Outputs saved to `${EVAL_OUTPUT_DIR}`:
- `structure_metrics.csv`
- `per_rna.csv`
- `pg_descriptors.csv`
- `summary.json`
- `evaluation_report.md`
