#!/usr/bin/env bash
set -euo pipefail

# Materialize the model checkpoint (download-at-startup) unless LCS_WEIGHTS
# already points at a directory holding config.json (e.g. a mounted volume).
python /app/fetch_weights.py

# Hand off to uvicorn (bind all interfaces so HQ-in-Docker / remote clients can reach it).
exec uvicorn service:app --host 0.0.0.0 --port "${LCS_PORT:-8400}"
