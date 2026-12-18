#!/usr/bin/env bash
set -euo pipefail
# Build the land-cover service image.
#
#   docker/build.sh                        # CPU, linux/amd64 (deploy target)
#   TORCH_CHANNEL=cu124 docker/build.sh    # CUDA build for the T4
#   PLATFORM=linux/arm64 docker/build.sh   # native Apple-silicon build for local testing
#
# Env:
#   IMAGE          image name           (default: landcover-seg)
#   TAG            image tag            (default: cpu, or the TORCH_CHANNEL)
#   TORCH_CHANNEL  cpu | cu124 | ...    (default: cpu)
#   TORCH_VERSION  torch pin            (default: Dockerfile's 2.16.0)
#   PLATFORM       target platform      (default: linux/amd64)

IMAGE="${IMAGE:-landcover-seg}"
TORCH_CHANNEL="${TORCH_CHANNEL:-cpu}"
TAG="${TAG:-$TORCH_CHANNEL}"
PLATFORM="${PLATFORM:-linux/amd64}"

cd "$(dirname "$0")/.."

docker buildx build \
  --platform "$PLATFORM" \
  -f docker/Dockerfile \
  --build-arg TORCH_CHANNEL="$TORCH_CHANNEL" \
  ${TORCH_VERSION:+--build-arg TORCH_VERSION="$TORCH_VERSION"} \
  -t "${IMAGE}:${TAG}" \
  --load \
  .

echo "built ${IMAGE}:${TAG}  (platform ${PLATFORM}, torch channel ${TORCH_CHANNEL})"
