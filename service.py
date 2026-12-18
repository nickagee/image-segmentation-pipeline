"""FastAPI inference service wrapping the land-cover segmentation core.

Run:
    uvicorn service:app --host 127.0.0.1 --port 8400

Endpoints:
    GET  /health            -> {"status":"ok","backend":...}
    POST /segment           -> multipart file upload "image"; returns fields+detail
    POST /segment_path      -> {"path": "..."} for a file already on this host

The Voyager pipeline step is a thin HTTP client to this service (HQ Docker on the
Mac cannot see the Mac GPU, and torch deps do not belong in HQ's Python env).
Model and device come from env: LCS_BACKEND, LCS_WEIGHTS, LCS_DEVICE.
"""

__version__ = "1"
__build__ = "2"

import os
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from landcover_seg import segment_image

app = FastAPI(title="landcover_seg", version=f"{__version__}.{__build__}")

_BACKEND = None
# "segformer" is the only backend get_backend implements; default to it so a
# bare launch (no LCS_BACKEND) does not 500 with "unknown backend".
_BACKEND_NAME = os.environ.get("LCS_BACKEND", "segformer")
_BACKEND_WEIGHTS = os.environ.get("LCS_WEIGHTS")
_BACKEND_SCHEME = os.environ.get("LCS_SCHEME")
_BACKEND_DEVICE = os.environ.get("LCS_DEVICE", "auto")


def _backend():
    global _BACKEND
    if _BACKEND is None:
        from backends import get_backend
        _BACKEND = get_backend(
            _BACKEND_NAME,
            weights=_BACKEND_WEIGHTS,
            device=_BACKEND_DEVICE,
            scheme=_BACKEND_SCHEME,
        )
    return _BACKEND


@app.get("/health")
def health():
    # Report the EFFECTIVE config so a glance confirms the OEM model is live and
    # not the ADE20K stand-in. `loaded` is false until the first /segment call
    # loads the model; `scheme` then reflects what actually loaded.
    loaded = _BACKEND is not None
    return {
        "status": "ok",
        "backend": _BACKEND_NAME,
        "weights": _BACKEND_WEIGHTS or f"(default: {_BACKEND_NAME} built-in)",
        "scheme": getattr(_BACKEND, "scheme", _BACKEND_SCHEME),
        "device": getattr(_BACKEND, "device", _BACKEND_DEVICE),
        "loaded": loaded,
    }


class PathReq(BaseModel):
    path: str
    tile: int | None = None
    overlap: int = 0


@app.post("/segment_path")
def segment_path(req: PathReq):
    if not os.path.isfile(req.path):
        raise HTTPException(status_code=404, detail=f"not found: {req.path}")
    return segment_image(req.path, _backend(), tile=req.tile, overlap=req.overlap)


@app.post("/segment")
async def segment(image: UploadFile = File(...)):
    suffix = os.path.splitext(image.filename or "")[1] or ".img"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tf:
        tf.write(await image.read())
        tf.flush()
        return segment_image(tf.name, _backend())
