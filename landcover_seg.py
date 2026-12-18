"""landcover_seg core: tile a high-res aerial RGB image, run a semantic
segmentation backend per tile, stitch pixel counts, and roll them up to
CORINE coverage fields for a Voyager document.

Backend-agnostic: any object exposing
    .oem_names : list[str]   # model class id -> canonical OEM name (incl. "background")
    .infer_tile(rgb_uint8_HxWx3) -> np.ndarray[int] HxW   # class ids in model index space
    .tile_size : int         # preferred input size (e.g. 512 or 1000)
can be dropped in (see backends.py).

Coverage percentages are measured pixel counts, not estimates.
"""

__version__ = "1"
__build__ = "1"

import numpy as np

from corine_crosswalk import rollup

try:
    import rasterio
    _HAVE_RASTERIO = True
except Exception:  # pragma: no cover
    _HAVE_RASTERIO = False

from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # allow large aerial frames


def load_rgb(path, max_dim=None):
    """Return (rgb_uint8 HxWx3, valid_mask HxW bool). valid_mask is False on nodata.

    max_dim: if set and the image's longest side exceeds it, read decimated so the
    longest side is ~max_dim (whole-scene / lower-GSD mode). Uses overviews via
    rasterio when present.
    """
    if _HAVE_RASTERIO:
        with rasterio.open(path) as ds:
            h0, w0 = ds.height, ds.width
            if max_dim and max(h0, w0) > max_dim:
                scale = max(h0, w0) / float(max_dim)
                oh, ow = max(1, round(h0 / scale)), max(1, round(w0 / scale))
            else:
                oh, ow = h0, w0
            n = min(ds.count, 3)
            bands = ds.read(indexes=list(range(1, n + 1)), out_shape=(n, oh, ow))
            arr = np.transpose(bands, (1, 2, 0))  # (H, W, C)
            if arr.shape[2] >= 3:
                rgb = arr[:, :, :3]
            else:  # single band -> grey to rgb
                rgb = np.repeat(arr[:, :, :1], 3, axis=2)
            try:
                m = ds.read_masks(1, out_shape=(oh, ow))
                valid = m > 0
            except Exception:
                valid = np.ones(rgb.shape[:2], dtype=bool)
    else:
        im = Image.open(path).convert("RGB")
        if max_dim and max(im.size) > max_dim:
            im.thumbnail((max_dim, max_dim))
        rgb = np.asarray(im)
        valid = np.ones(rgb.shape[:2], dtype=bool)
    if rgb.dtype != np.uint8:
        # scale assuming the dynamic range is in the data (simple min-max per image)
        a = rgb.astype(np.float32)
        lo, hi = np.percentile(a, 2), np.percentile(a, 98)
        if hi <= lo:
            hi = lo + 1.0
        rgb = np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb), valid


def iter_tiles(h, w, tile, overlap=0):
    """Yield (y0, y1, x0, x1) tile boxes covering HxW, last row/col clamped."""
    step = tile - overlap
    ys = list(range(0, max(1, h - overlap), step))
    xs = list(range(0, max(1, w - overlap), step))
    for y0 in ys:
        y1 = min(y0 + tile, h)
        for x0 in xs:
            x1 = min(x0 + tile, w)
            yield y0, y1, x0, x1


def segment_image(path, backend, tile=None, overlap=0, min_valid_frac=0.0, max_dim=None):
    """Segment an image file and return CORINE coverage fields.

    Returns a dict with: fields (Voyager-ready), and detail (per-class pixels).
    """
    tile = tile or getattr(backend, "tile_size", 512)
    rgb, valid = load_rgb(path, max_dim=max_dim)
    h, w = rgb.shape[:2]
    names = backend.class_names
    scheme = backend.scheme

    counts = {}
    valid_total = 0

    for y0, y1, x0, x1 in iter_tiles(h, w, tile, overlap):
        chip = rgb[y0:y1, x0:x1]
        vchip = valid[y0:y1, x0:x1]
        if min_valid_frac and vchip.mean() < min_valid_frac:
            continue
        # pad to tile so backends with fixed input size are happy
        ph, pw = chip.shape[0], chip.shape[1]
        if (ph, pw) != (tile, tile):
            pad = np.zeros((tile, tile, 3), dtype=np.uint8)
            pad[:ph, :pw] = chip
            chip_in = pad
        else:
            chip_in = chip
        ids = backend.infer_tile(chip_in)[:ph, :pw]
        for cid in np.unique(ids):
            name = names[cid] if cid < len(names) else "background"
            m = (ids == cid) & vchip
            c = int(m.sum())
            if c:
                counts[name] = counts.get(name, 0) + c
                valid_total += c

    fields = build_fields(counts, scheme)
    return {
        "fields": fields,
        "detail": {
            "scheme": scheme,
            "class_pixels": {k: v for k, v in sorted(counts.items(), key=lambda kv: -kv[1]) if v},
            "classified_pixels": valid_total,
            "image_size": [h, w],
            "tile": tile,
        },
    }


def build_fields(counts_by_name, scheme):
    """Turn per-class pixel counts into Voyager document fields (CORINE)."""
    l1 = rollup(counts_by_name, scheme, "L1")
    l2 = rollup(counts_by_name, scheme, "L2")
    if not l1:
        return {
            "landcover_classes": [],
            "landcover_codes": [],
            "landcover_coverage": {},
            "landcover_dominant": None,
            "landcover_desc": "No land cover detected.",
        }
    desc = ", ".join(f"{r['label']} {r['pct']:.0f}%" for r in l1)
    return {
        "landcover_classes": [r["label"] for r in l1],
        "landcover_codes": [r["code"] for r in l2],
        "landcover_coverage": {r["label"]: r["pct"] for r in l1},
        "landcover_dominant": l1[0]["label"],
        "landcover_desc": desc,
    }
