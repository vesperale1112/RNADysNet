#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export COMPETITOR_ROOT="${COMPETITOR_ROOT:-/scratch/csiv212/competitor}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${COMPETITOR_ROOT}}"
export LAYERNORM_TYPE="${LAYERNORM_TYPE:-torch}"

RNA_TRAJ_DATA_DIR="${RNA_TRAJ_DATA_DIR:-/scratch/projects/CFP04/CFP04-CF-042/zyh/rnaconformers/data/RNA_monomers_decoys}"
PREPARED_DIR="${PREPARED_DIR:-${COMPETITOR_ROOT}/outputs/rnadynnet/prepared_rna}"
SPLIT_JSON="${SPLIT_JSON:-${REPO_ROOT}/rnadynnet/data/splits/main_rna_split.json}"
MAX_TOKENS="${MAX_TOKENS:-900}"
NUM_WORKERS="${NUM_WORKERS:-16}"

PYTHON_BIN="${PYTHON_BIN:-python}"
mkdir -p "${PREPARED_DIR}"

"${PYTHON_BIN}" -u "${REPO_ROOT}/rnadynnet/data/prepare_rna_data.py" \
  --data_dir "${RNA_TRAJ_DATA_DIR}" \
  --out_dir "${PREPARED_DIR}" \
  --split_json "${SPLIT_JSON}" \
  --max_tokens "${MAX_TOKENS}" \
  --num_workers "${NUM_WORKERS}" \
  "$@"
