#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/build_offline_bundle.sh [cuda|rocm|intel] [--with-wheelhouse]
VENDOR="${1:-cuda}"
OPT="${2:-}"
if [ "${VENDOR}" = "--with-wheelhouse" ]; then
  VENDOR="cuda"
  OPT="--with-wheelhouse"
fi

case "${VENDOR}" in
  cuda)  DF="Dockerfile";       REQ="requirements-cuda.txt"; TAG="airshow-optical-pipeline:v10-cuda" ;;
  rocm)  DF="Dockerfile.rocm";  REQ="requirements-rocm.txt"; TAG="airshow-optical-pipeline:v10-rocm" ;;
  intel) DF="Dockerfile.intel"; REQ="requirements-core.txt"; TAG="airshow-optical-pipeline:v10-intel" ;;
  *) echo "Unknown vendor '${VENDOR}'. Use: cuda | rocm | intel"; exit 1 ;;
esac

OUT_DIR="dist"
mkdir -p "${OUT_DIR}"

if [ "${OPT}" = "--with-wheelhouse" ]; then
  echo ">>> Downloading Linux manylinux Python wheels (${REQ}) for 100% air-gapped Docker rebuilds..."
  rm -rf wheelhouse && mkdir -p wheelhouse
  python3 -m pip download --dest wheelhouse --platform manylinux2014_x86_64 --only-binary=:all: -r "${REQ}" || \
    python3 -m pip download --dest wheelhouse -r "${REQ}"
  docker build -f "${DF}" --build-arg OFFLINE_WHEELS=1 -t "${TAG}" .
  rm -rf wheelhouse
else
  echo ">>> Building ultra-slim ${VENDOR} Docker image ${TAG} (${DF})..."
  docker build -f "${DF}" -t "${TAG}" .
fi

if command -v zstd >/dev/null 2>&1; then
  OUT_TAR="${OUT_DIR}/airshow-optical-pipeline-v10-${VENDOR}-linux-amd64.tar.zst"
  echo ">>> Exporting high-compression zstd archive -> ${OUT_TAR} ..."
  docker save "${TAG}" | zstd -T0 -12 -q > "${OUT_TAR}"
else
  OUT_TAR="${OUT_DIR}/airshow-optical-pipeline-v10-${VENDOR}-linux-amd64.tar.gz"
  echo ">>> Exporting high-compression gzip -9 archive -> ${OUT_TAR} ..."
  docker save "${TAG}" | gzip -9 > "${OUT_TAR}"
fi

ls -lh "${OUT_TAR}"
echo ">>> DONE! Copy ${OUT_TAR} + scripts/load_and_run_offline.sh to any offline host."
