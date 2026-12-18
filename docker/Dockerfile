# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# Land Cover Segmentation inference service (FastAPI + SegFormer/OEM).
#
# One Dockerfile, ARG-driven torch channel:
#   CPU (default):  docker build -f docker/Dockerfile -t landcover-seg:cpu .
#   CUDA / T4:      docker build -f docker/Dockerfile \
#                     --build-arg TORCH_CHANNEL=cu124 -t landcover-seg:cu124 .
#
# The torch CUDA wheels bundle the CUDA runtime, so the same python:slim base
# serves both; the CUDA image just needs the host NVIDIA driver at run time
# (`--gpus all` + nvidia-container-toolkit). Device is chosen at run time by
# LCS_DEVICE=auto (cuda if visible, else cpu).
#
# The model is NOT baked in -- it is fetched at startup (download-at-startup)
# from LCS_WEIGHTS_URI (s3:// or https://) into LCS_WEIGHTS, or mounted. See
# docker/fetch_weights.py and docker/README.md.
# ---------------------------------------------------------------------------
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim AS base

# torch wheel channel: cpu (default) or a CUDA channel such as cu124 for the T4.
ARG TORCH_CHANNEL=cpu
# Empty = install the newest torch available in TORCH_CHANNEL. Version numbers
# differ by channel (e.g. cu124 currently tops out at 2.6.0 while cpu has newer),
# so do NOT hard-pin one version across channels. Pin per build for
# reproducibility, e.g. --build-arg TORCH_VERSION=2.6.0
ARG TORCH_VERSION=

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/app/.cache/huggingface \
    # service defaults -- this image ships the OEM land-cover model
    LCS_BACKEND=segformer \
    LCS_SCHEME=oem \
    LCS_DEVICE=auto \
    LCS_PORT=8400 \
    LCS_WEIGHTS=/models/current

# runtime libs: libgomp for torch OpenMP, curl for the healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libexpat1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch first, from the channel-specific index; then the rest from PyPI.
RUN pip install --upgrade pip && \
    pip install "torch${TORCH_VERSION:+==${TORCH_VERSION}}" \
        --index-url "https://download.pytorch.org/whl/${TORCH_CHANNEL}"

COPY docker/requirements-service.txt /app/requirements-service.txt
RUN pip install -r /app/requirements-service.txt

# application code (the service + its modules) and the startup scripts.
COPY service.py backends.py landcover_seg.py corine_crosswalk.py /app/
COPY docker/fetch_weights.py docker/entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh && mkdir -p /models /app/.cache

EXPOSE 8400
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${LCS_PORT}/health" || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
