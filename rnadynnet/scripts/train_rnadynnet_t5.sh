#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export COMPETITOR_ROOT="${COMPETITOR_ROOT:-/scratch/csiv212/competitor}"
export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-${COMPETITOR_ROOT}}"
export LAYERNORM_TYPE="${LAYERNORM_TYPE:-torch}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

PYTHON_BIN="${PYTHON_BIN:-python}"
PREPARED_DIR="${PREPARED_DIR:-${COMPETITOR_ROOT}/outputs/rnadynnet/prepared_rna}"
STATIC_TRUNK_DIR="${STATIC_TRUNK_DIR:-${PREPARED_DIR}/static_trunk}"
SPLIT_JSON="${SPLIT_JSON:-${REPO_ROOT}/rnadynnet/data/splits/main_rna_split.json}"
INIT_CHECKPOINT_PATH="${INIT_CHECKPOINT_PATH:-${COMPETITOR_ROOT}/protenix_base_default_v1.0.0.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-${COMPETITOR_ROOT}/outputs/rnadynnet/runs/rnadynnet_t5}"

DTYPE="${DTYPE:-bf16}"
MAX_STEPS="${MAX_STEPS:-30000}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
LR="${LR:-1e-4}"
ITERS_TO_ACCUMULATE="${ITERS_TO_ACCUMULATE:-4}"
TRAIN_CROP_SIZE="${TRAIN_CROP_SIZE:-256}"
BLOCKS_PER_CKPT="${BLOCKS_PER_CKPT:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LOG_INTERVAL="${LOG_INTERVAL:-50}"
VAL_INTERVAL="${VAL_INTERVAL:-1000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-2000}"
PROB_FIRST_ONLY="${PROB_FIRST_ONLY:-1.0}"
PROB_ENDPOINTS="${PROB_ENDPOINTS:-0.0}"
PROB_UNCONDITIONAL="${PROB_UNCONDITIONAL:-0.0}"

EXTRA_ARGS=()
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  EXTRA_ARGS+=(--resume_checkpoint "${RESUME_CHECKPOINT}")
fi
if [[ "${USE_WANDB:-false}" == "true" ]]; then
  EXTRA_ARGS+=(--use_wandb --wandb_project "${WANDB_PROJECT:-rnadynnet}")
fi

"${PYTHON_BIN}" -u "${REPO_ROOT}/rnadynnet/runner/train_rnadynnet.py" \
  --prepared_dir "${PREPARED_DIR}" \
  --static_trunk_dir "${STATIC_TRUNK_DIR}" \
  --split_json "${SPLIT_JSON}" \
  --init_checkpoint "${INIT_CHECKPOINT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --dtype "${DTYPE}" \
  --max_steps "${MAX_STEPS}" \
  --warmup_steps "${WARMUP_STEPS}" \
  --lr "${LR}" \
  --iters_to_accumulate "${ITERS_TO_ACCUMULATE}" \
  --train_crop_size "${TRAIN_CROP_SIZE}" \
  --blocks_per_ckpt "${BLOCKS_PER_CKPT}" \
  --window_lengths "5" \
  --window_strides "1" \
  --prob_first_only "${PROB_FIRST_ONLY}" \
  --prob_endpoints "${PROB_ENDPOINTS}" \
  --prob_unconditional "${PROB_UNCONDITIONAL}" \
  --num_workers "${NUM_WORKERS}" \
  --log_interval "${LOG_INTERVAL}" \
  --val_interval "${VAL_INTERVAL}" \
  --save_interval "${SAVE_INTERVAL}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
