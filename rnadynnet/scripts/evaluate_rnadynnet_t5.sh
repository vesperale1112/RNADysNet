#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export COMPETITOR_ROOT="${COMPETITOR_ROOT:-/scratch/csiv212/competitor}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${COMPETITOR_ROOT}}"
export LAYERNORM_TYPE="${LAYERNORM_TYPE:-torch}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PREPARED_DIR="${PREPARED_DIR:-${COMPETITOR_ROOT}/outputs/rnadynnet/prepared_rna}"
STATIC_TRUNK_DIR="${STATIC_TRUNK_DIR:-${PREPARED_DIR}/static_trunk}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${COMPETITOR_ROOT}/outputs/rnadynnet/runs/rnadynnet_t5/checkpoints/best_ema.pt}"
WINDOWS_CSV="${WINDOWS_CSV:-${REPO_ROOT}/rnadynnet/data/splits/formal_windows_31.csv}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-${COMPETITOR_ROOT}/outputs/rnadynnet/eval/formal_31}"
USALIGN_BINARY="${USALIGN_BINARY:-${COMPETITOR_ROOT}/USalign}"

PYTHON_BIN="${PYTHON_BIN:-python}"
N_SAMPLES="${N_SAMPLES:-8}"
N_STEPS="${N_STEPS:-50}"
SAMPLE_CHUNK_SIZE="${SAMPLE_CHUNK_SIZE:-4}"
DTYPE="${DTYPE:-bf16}"
SEED="${SEED:-101}"

"${PYTHON_BIN}" -u "${REPO_ROOT}/rnadynnet/evaluation/evaluate_rna_windows.py" \
  --checkpoint "${CHECKPOINT_PATH}" \
  --prepared_dir "${PREPARED_DIR}" \
  --static_trunk_dir "${STATIC_TRUNK_DIR}" \
  --windows_csv "${WINDOWS_CSV}" \
  --output_dir "${EVAL_OUTPUT_DIR}" \
  --usalign_binary "${USALIGN_BINARY}" \
  --n_samples "${N_SAMPLES}" \
  --n_steps "${N_STEPS}" \
  --sample_chunk_size "${SAMPLE_CHUNK_SIZE}" \
  --dtype "${DTYPE}" \
  --seed "${SEED}" \
  "$@"
