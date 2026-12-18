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
__build__ = "1"

import os
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from landcover_seg import segment_image

app = FastAPI(title="landcover_seg", version=f"{__version__}.{__build__}")

_BACKEND = None
_BACKEND_NAME = os.environ.get("LCS_BACKEND", "smp_unet")


def _backend():
    global _BACKEND
    if _BACKEND is None:
        from backends import get_backend
        _BACKEND = get_backend(
            _BACKEND_NAME,
            weights=os.environ.get("LCS_WEIGHTS"),
            device=os.environ.get("LCS_DEVICE", "auto"),
            scheme=os.environ.get("LCS_SCHEME"),
        )
    return _BACKEND


@app.get("/health")
def health():
    return {"status": "ok", "backend": _BACKEND_NAME}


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
