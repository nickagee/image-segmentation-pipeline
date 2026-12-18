#!/usr/bin/env bash
set -euo pipefail
# Package a trained checkpoint and upload it to S3 for download-at-startup.
# The container then fetches it via LCS_WEIGHTS_URI=<the s3 dest>.
#
# Usage:
#   docker/upload_weights.sh s3://my-bucket/models/oem_segformer_b2.tar.gz [checkpoint_dir]
#
# checkpoint_dir defaults to weights/oem_segformer_b2. The tarball contains the
# checkpoint directory (config.json, model.safetensors, preprocessor_config.json);
# fetch_weights.py locates config.json inside it automatically.
#
# AWS auth: set AWS_PROFILE to pick a named profile (also honored directly by
# the AWS CLI), e.g.  AWS_PROFILE=myprofile docker/upload_weights.sh s3://...

DEST="${1:?Usage: upload_weights.sh s3://bucket/key.tar.gz [checkpoint_dir]}"
SRC="${2:-weights/oem_segformer_b2}"

# Pass --profile to aws when AWS_PROFILE is set.
awsx() { aws ${AWS_PROFILE:+--profile "$AWS_PROFILE"} "$@"; }

if [ ! -f "${SRC}/config.json" ]; then
  echo "ERROR: ${SRC}/config.json not found -- is ${SRC} a SegFormer checkpoint dir?" >&2
  exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
tar -C "$(dirname "$SRC")" -czf "$tmp/weights.tar.gz" "$(basename "$SRC")"
echo "packaged $(du -h "$tmp/weights.tar.gz" | cut -f1) -> uploading to $DEST"
awsx s3 cp "$tmp/weights.tar.gz" "$DEST"
echo "done. Run the container with  -e LCS_WEIGHTS_URI=$DEST"
