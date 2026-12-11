# ==============================================================================
# Airshow Optical RAW Pipeline v10 — Ultra-Slim NVIDIA CUDA Image (~1.1GB vs ~5.5GB!)
#   - Base: python:3.12-slim-bookworm (~130MB instead of 3.2GB nvidia/cuda!)
#   - Zero cuBLAS (-450MB), zero cuRAND (-80MB), zero scipy (-135MB), zero PyTorch!
#   - Supports BOTH online build AND 100% air-gapped offline build:
#       Online : docker build -t airshow-optical-pipeline:v10-cuda .
#       Offline: docker build --build-arg OFFLINE_WHEELS=1 -t airshow-optical-pipeline:v10-cuda .
# ==============================================================================
ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM ${BASE_IMAGE}

ARG OFFLINE_WHEELS=0
ARG PIP_INDEX_URL=""
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    AIRSHOW_BACKEND=cuda \
    AIRSHOW_VRAM_TARGET_UTIL=0.95 \
    CUPY_CACHE_DIR=/tmp/.cupy_kernel_cache

# Minimal native runtime shared libraries for OpenCV/LibRaw only
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 libglib2.0-0 liblcms2-2 \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

WORKDIR /app

COPY requirements-core.txt requirements-cuda.txt requirements.txt /app/
COPY wheelhouse* /app/wheelhouse/

# Install lean CUDA runtime + strip test suites, caches & unused static archives in the SAME layer
RUN IDX_FLAG=""; \
    if [ -n "${PIP_INDEX_URL}" ]; then IDX_FLAG="-i ${PIP_INDEX_URL}"; fi; \
    if [ "${OFFLINE_WHEELS}" = "1" ]; then \
        pip install --no-cache-dir --no-index --find-links=/app/wheelhouse -r /app/requirements-cuda.txt; \
    else \
        pip install --no-cache-dir ${IDX_FLAG} -r /app/requirements-cuda.txt; \
    fi \
    && rm -rf /app/wheelhouse /root/.cache/pip \
    && find /usr/local/lib/python3.12/site-packages -type d \( -name "tests" -o -name "test" -o -name "__pycache__" -o -name "include" \) \
         ! -path "*/cupy/_core/include*" -exec rm -rf {} + 2>/dev/null || true \
    && find /usr/local/lib/python3.12/site-packages -name "*.a" -delete 2>/dev/null || true

# Copy self-contained codebase, 3144B sRGB ICC, camera_profiles.json, 7 skills, prompts & schemas
COPY pyproject.toml README.md LICENSE /app/
COPY airshow_pipeline /app/airshow_pipeline
COPY skills /app/skills
COPY prompts /app/prompts
COPY schemas /app/schemas
COPY scripts /app/scripts

RUN pip install --no-cache-dir --no-deps --no-build-isolation -e /app \
    && mkdir -p /data/input /data/work /data/output /tmp/.cupy_kernel_cache

EXPOSE 8765

ENTRYPOINT ["airshow-pipeline"]
CMD ["ui", "--host", "0.0.0.0", "--port", "8765", "--data-dir", "/data"]
