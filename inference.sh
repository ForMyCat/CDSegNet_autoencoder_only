#!/usr/bin/env bash

# If invoked via `sh inference.sh`, re-exec under bash to support pipefail.
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

set -euo pipefail

# Basic inference convenience script. Override defaults by exporting the
# corresponding environment variable or passing extra flags via "$@".

DATASET_ROOT=${DATASET_ROOT:-../E_data/replica_dataset/preprocessed}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-./outputs/checkpoints/best.pt}
META_PATH=${META_PATH:-./outputs/dataset_meta.pt}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/inference}
SAVE_FORMAT=${SAVE_FORMAT:-pcd}
FULL_SCENE=${FULL_SCENE:-1}
CHUNK_SIZE=${CHUNK_SIZE:-}

EXTRA_ARGS=()

if [ "${FULL_SCENE}" = "1" ]; then
  EXTRA_ARGS+=(--full-scene)
  if [ -n "${CHUNK_SIZE}" ]; then
    EXTRA_ARGS+=(--chunk-size "${CHUNK_SIZE}")
  fi
fi

python inference.py \
  --checkpoint "${CHECKPOINT_PATH}" \
  --meta-path "${META_PATH}" \
  --dataset-path "${DATASET_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --split val \
  --batch-size 4 \
  --workers 4 \
  --save-format "${SAVE_FORMAT}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
