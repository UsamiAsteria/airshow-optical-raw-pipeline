#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/load_and_run_offline.sh <tar/tar.gz/tar.zst> [raw_in] [work_dir] [out_dir] [port] [cuda|rocm|intel]
TAR_PATH="${1:-dist/airshow-optical-pipeline-v10-cuda-linux-amd64.tar.gz}"
RAW_IN="${2:-$(pwd)/data/input}"
WORK_DIR="${3:-$(pwd)/data/work}"
OUT_DIR="${4:-$(pwd)/data/output}"
PORT="${5:-8765}"
VENDOR="${6:-cuda}"

if [ -f "${TAR_PATH}" ]; then
  echo ">>> Loading offline Docker image from ${TAR_PATH} (ZERO internet required)..."
  if [[ "${TAR_PATH}" == *.tar.zst ]]; then
    zstd -dc "${TAR_PATH}" | docker load
  else
    docker load -i "${TAR_PATH}"
  fi
fi

mkdir -p "${RAW_IN}" "${WORK_DIR}" "${OUT_DIR}"
TAG="airshow-optical-pipeline:v10-${VENDOR}"

case "${VENDOR}" in
  cuda)  GPU_ARGS=(--gpus all -e AIRSHOW_BACKEND=cuda -e AIRSHOW_VRAM_TARGET_UTIL=0.95) ;;
  rocm)  GPU_ARGS=(--device=/dev/kfd --device=/dev/dri --group-add video --group-add render --security-opt seccomp=unconfined -e AIRSHOW_BACKEND=rocm -e AIRSHOW_VRAM_TARGET_UTIL=0.95) ;;
  intel) GPU_ARGS=(--device=/dev/dri --group-add video --group-add render -e AIRSHOW_BACKEND=auto) ;;
  *)     GPU_ARGS=(-e AIRSHOW_BACKEND=cpu) ;;
esac

echo ">>> Starting Airshow Optical RAW Pipeline v10 (${VENDOR}) -> http://localhost:${PORT}"
docker run --rm -it --ipc=host "${GPU_ARGS[@]}" \
  -p "${PORT}:8765" \
  -v "${RAW_IN}:/data/input" \
  -v "${WORK_DIR}:/data/work" \
  -v "${OUT_DIR}:/data/output" \
  "${TAG}" \
  ui --host 0.0.0.0 --port 8765 --data-dir /data
