"""Segmentation model backends.

A backend exposes:
    .class_names : list[str]   # model class id -> source class name
    .scheme      : str         # crosswalk scheme ("ade20k", "oem", ...)
    .tile_size   : int
    .infer_tile(rgb_uint8_HxWx3) -> np.ndarray[int32] HxW

get_backend(name, weights=..., device=..., scheme=...) returns one.

Current backend: "segformer" -- any HuggingFace SegformerForSemanticSegmentation
checkpoint, loaded via transformers. Default is a small ADE20K model used as a
turnkey STAND-IN to prove the pipeline end to end; swap `weights` for a
domain-appropriate land-cover checkpoint when one is available (the crosswalk
scheme is chosen by `scheme`, inferred from the model id if not given).
"""

__version__ = "1"
__build__ = "1"

import numpy as np

DEFAULT_SEGFORMER = "nvidia/segformer-b0-finetuned-ade-512-512"


def _pick_device(device):
    import torch
    if device and device != "auto":
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _infer_scheme(model_id):
    m = model_id.lower()
    if "ade" in m:
        return "ade20k"
    if "oem" in m or "openearthmap" in m or "open_earth_map" in m:
        return "oem"
    return None


class TransformersSegFormerBackend:
    def __init__(self, model_id=DEFAULT_SEGFORMER, device="auto", scheme=None, tile_size=512):
        import torch
        from transformers import SegformerForSemanticSegmentation, AutoImageProcessor

        self._torch = torch
        self.model_id = model_id
        self.device = _pick_device(device)
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = (
            SegformerForSemanticSegmentation.from_pretrained(model_id).to(self.device).eval()
        )
        id2label = self.model.config.id2label
        n = max(int(k) for k in id2label) + 1
        self.class_names = [
            str(id2label.get(i, id2label.get(str(i), f"class_{i}"))).lower() for i in range(n)
        ]
        self.scheme = scheme or _infer_scheme(model_id)
        if self.scheme is None:
            raise ValueError(
                f"could not infer a crosswalk scheme for {model_id!r}; pass scheme=..."
            )
        self.tile_size = tile_size

    def infer_tile(self, rgb_uint8):
        torch = self._torch
        import torch.nn.functional as F

        with torch.no_grad():
            inputs = self.proc(images=rgb_uint8, return_tensors="pt").to(self.device)
            logits = self.model(**inputs).logits  # (1, C, h/4, w/4)
            logits = F.interpolate(
                logits, size=rgb_uint8.shape[:2], mode="bilinear", align_corners=False
            )
            ids = logits.argmax(dim=1)[0].to("cpu").numpy().astype(np.int32)
        return ids


def get_backend(name="segformer", weights=None, device="auto", scheme=None):
    if name == "segformer":
        model_id = weights or DEFAULT_SEGFORMER
        return TransformersSegFormerBackend(model_id=model_id, device=device, scheme=scheme)
    raise ValueError(f"unknown backend: {name!r}")
