#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export COMPETITOR_ROOT="${COMPETITOR_ROOT:-/scratch/csiv212/competitor}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${COMPETITOR_ROOT}}"
export LAYERNORM_TYPE="${LAYERNORM_TYPE:-torch}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON_BIN="${PYTHON_BIN:-python}"
PREPARED_DIR="${PREPARED_DIR:-${COMPETITOR_ROOT}/outputs/rnadynnet/prepared_rna}"
STATIC_TRUNK_DIR="${STATIC_TRUNK_DIR:-${PREPARED_DIR}/static_trunk}"
INIT_CHECKPOINT_PATH="${INIT_CHECKPOINT_PATH:-${COMPETITOR_ROOT}/protenix_base_default_v1.0.0.pt}"
N_CYCLE="${N_CYCLE:-4}"
DTYPE="${DTYPE:-bf16}"
MAX_TOKENS="${MAX_TOKENS:-900}"

"${PYTHON_BIN}" -u "${REPO_ROOT}/rnadynnet/data/precompute_static_trunk.py" \
  --prepared_dir "${PREPARED_DIR}" \
  --out_dir "${STATIC_TRUNK_DIR}" \
  --checkpoint "${INIT_CHECKPOINT_PATH}" \
  --n_cycle "${N_CYCLE}" \
  --dtype "${DTYPE}" \
  --max_tokens "${MAX_TOKENS}" \
  "$@"
