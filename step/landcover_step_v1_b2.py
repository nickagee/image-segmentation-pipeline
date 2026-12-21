# ---------------------------------------------------------------------------
# Land Cover Segmentation -- Voyager custom Python pipeline step (thin client)
# Version: 1.0
# Build:   1
#
# During image indexing, this step sends a decimated copy of the source image
# to an external land-cover segmentation SERVICE (service.py, which hosts the
# SegFormer/OEM model on a GPU host) and writes the returned CORINE land-cover
# coverage onto the document:
#     fss_landcover_class        multi string  CORINE Level-1 classes present
#     fss_landcover_code         multi string  CORINE Level-2 codes present
#     fs_landcover_dominant      string        dominant CLC L1 class
#     fs_landcover_desc          string        human summary (e.g.
#                                              "Forest and semi-natural areas 61%, ...")
#     fu_landcover_pct_<class>   double        measured coverage % per CLC L1 class
#
# fs_landcover_desc is the field meant to be copied into the main `text` field
# (built-in copyField step, APPEND, before textEmbed) so the land cover reaches
# both lexical (text^3) and semantic search.
#
# WHY A THIN CLIENT: HQ runs in Docker and cannot reach the Mac GPU, and the
# torch/transformers model deps do not belong in HQ's Python env (which has no
# torch and no rasterio). So the model lives in an external HTTP service and
# this step only: reads a decimated overview of the image (GDAL in the HQ env),
# normalises it to 8-bit RGB with a nodata alpha mask, POSTs it to the service,
# and writes the JSON the service returns. See service.py / backends.py.
#
# The step decimates to `target_px` (default 2048) BEFORE POSTing: the service
# tiles whatever it receives at the model tile size (512) with no further
# decimation, so 2048 px here reproduces the validated CLI config
# (cli.py ... --max-dim 2048). Nodata/black-fill is carried as the PNG alpha
# channel; the service counts only valid (alpha>0) pixels.
#
# Build notes (b1):
#   - Initial release. Reader (GDAL/rasterio/Pillow fallback, decimated read,
#     nodata mask, non-8-bit percentile stretch) is the proven cloud_cover
#     reader. requests POST to <service_url>/segment. --check self-check probes
#     the env and (optionally) a file + the live service.
# Build notes (b2):
#   - CLOUD CONNECTORS (S3/Azure/GCS). b1 fed `absolute_path` straight to the
#     raster readers, which works for local/folder repos but NOT for cloud repos:
#     there `absolute_path` is a remote URI (e.g. s3://bucket/key.tif) that
#     GDAL/Pillow cannot open (GDAL wants /vsis3/..., and there are usually no
#     cloud creds in the HQ env), so run() silently wrote nothing. b2 resolves a
#     cloud URI to the LOCAL copy HQ already stages for extraction at
#     <VOYAGER_HOME_DIR>/temp/cloud/<scheme>/<bucket>/<key> -- no cloud
#     credentials needed. If that staged copy is absent, it falls back to GDAL's
#     /vsi* path so a creds-equipped env can still stream directly. Local/folder
#     repos are unaffected (a plain path resolves to itself).
# ---------------------------------------------------------------------------

__version__     = "1.0"
__build__       = 2
__build_label__ = "v1_b%d" % __build__

import os
import sys

if sys.platform == "win32":
    os.environ.setdefault("USERPROFILE", "C:/Users/Public")
    os.environ.setdefault("HOMEDRIVE", "C:")
    os.environ.setdefault("HOMEPATH", "/Users/Public")

import io
import re
import json
import logging
import tempfile

try:
    import numpy as np
except Exception:
    np = None


# ---------------------------------------------------------------------------
# Logging (cross-platform; no top-level basicConfig(filename=...) -- that line
# crashes when the step is loaded on a host whose cwd is not writable).
# ---------------------------------------------------------------------------

LOG_FILENAME = "landcover_seg_step.log"


def _resolve_log_file():
    override = os.environ.get("LANDCOVER_LOG_FILE")
    if override:
        return override
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        base_dir = tempfile.gettempdir()
    return os.path.join(base_dir, LOG_FILENAME)


LOG_FILE = _resolve_log_file()


def _build_log_handler():
    for path in (LOG_FILE, os.path.join(tempfile.gettempdir(), LOG_FILENAME)):
        try:
            handler = logging.FileHandler(path, mode="a")
            handler.setFormatter(logging.Formatter(
                "%(asctime)s  %(levelname)-8s  %(message)s", "%Y-%m-%d %H:%M:%S"))
            return handler
        except OSError:
            continue
    return logging.NullHandler()


log = logging.getLogger(__name__)
log.setLevel(getattr(logging, os.environ.get("LANDCOVER_LOG_LEVEL", "WARNING").upper(), logging.WARNING))
log.propagate = False
if not log.handlers:
    log.addHandler(_build_log_handler())


# ---------------------------------------------------------------------------
# Parameters and defaults
# ---------------------------------------------------------------------------

class PARAMS:
    SERVICE_URL      = "service_url"
    TARGET_PX        = "target_px"
    TIMEOUT_SEC      = "timeout_sec"
    MIN_VALID_PCT    = "min_valid_pct"
    DROP_BLACK_FILL  = "drop_black_fill"
    STRETCH_LOW_PCT  = "stretch_low_pct"
    STRETCH_HIGH_PCT = "stretch_high_pct"
    WRITE_PCT_FIELDS = "write_pct_fields"


# host.docker.internal lets the step (HQ in Docker) reach a service on the Mac
# host. Override per deployment via the param or the LCS_SERVICE_URL env var.
_DEFAULT_SERVICE_URL = os.environ.get("LCS_SERVICE_URL", "http://host.docker.internal:8400")

DEFAULTS = {
    PARAMS.SERVICE_URL:      _DEFAULT_SERVICE_URL,
    PARAMS.TARGET_PX:        2048,
    PARAMS.TIMEOUT_SEC:      120,
    PARAMS.MIN_VALID_PCT:    2,
    PARAMS.DROP_BLACK_FILL:  True,
    PARAMS.STRETCH_LOW_PCT:  2.0,
    PARAMS.STRETCH_HIGH_PCT: 98.0,
    PARAMS.WRITE_PCT_FIELDS: True,
}

RASTER_EXTS = {
    ".tif", ".tiff", ".gtif", ".gtiff", ".ntf", ".nitf",
    ".jp2", ".j2k", ".jpf", ".png", ".jpg", ".jpeg", ".img",
}


# ---------------------------------------------------------------------------
# Cloud source resolution (b2)
#
# For a CLOUD connector (S3/Azure/GCS) HQ sets `absolute_path` to a remote URI
# like s3://bucket/key.tif, which the raster readers cannot open directly. But
# HQ downloads the object to a local cache before extraction, mirroring the
# remote path under <VOYAGER_HOME_DIR>/temp/cloud/<scheme>/<bucket>/<key>. We
# read that staged copy -- no cloud credentials required. If it is missing we
# fall back to GDAL's /vsi* virtual filesystem (which DOES need creds in the env)
# so the step still works where the operator has configured them.
# ---------------------------------------------------------------------------

_CLOUD_URI_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9+.\-]*)://(.+)$")

# scheme (lowercased) -> GDAL /vsi* prefix for the creds-based fallback
_VSI_PREFIX = {
    "s3": "/vsis3/",
    "gs": "/vsigs/", "gcs": "/vsigs/",
    "azure": "/vsiaz/", "az": "/vsiaz/",
    "wasb": "/vsiaz/", "wasbs": "/vsiaz/",
    "abfs": "/vsiadls/", "abfss": "/vsiadls/",
}


def _cloud_cache_root():
    home = (os.environ.get("VOYAGER_HOME_DIR")
            or os.environ.get("HOME_DIR")
            or "/hq/home")
    return os.path.join(home, "temp", "cloud")


def is_remote_uri(src_path):
    m = _CLOUD_URI_RE.match(src_path or "")
    return bool(m) and m.group(1).lower() in _VSI_PREFIX


def resolve_source_path(src_path):
    """Return a locally-readable path for `src_path`.

    A plain local path resolves to itself. A cloud URI resolves to HQ's staged
    local copy if present, else to the GDAL /vsi* path for a credentialed env.
    """
    if not src_path:
        return src_path
    m = _CLOUD_URI_RE.match(src_path)
    if not m:
        return src_path  # ordinary local path
    scheme = m.group(1).lower()
    if scheme not in _VSI_PREFIX:
        return src_path  # unknown scheme -- let the readers try as-is
    rest = m.group(2)  # bucket/key...
    staged = os.path.join(_cloud_cache_root(), scheme, *rest.split("/"))
    if os.path.isfile(staged):
        log.debug("cloud src %s -> staged local copy %s", src_path, staged)
        return staged
    vsipath = _VSI_PREFIX[scheme] + rest
    log.warning("cloud src %s: no staged copy at %s; falling back to GDAL %s "
                "(needs cloud credentials in the HQ env)", src_path, staged, vsipath)
    return vsipath


# ---------------------------------------------------------------------------
# Raster reading -- decimated read + nodata mask, backend fallback.
# (Proven reader from the cloud_cover step; bands returned RAW float32.)
# ---------------------------------------------------------------------------

def _read_gdal(path, target):
    from osgeo import gdal
    gdal.UseExceptions()
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError("gdal.Open returned None (unsupported/corrupt)")
    xs, ys, nb = ds.RasterXSize, ds.RasterYSize, ds.RasterCount
    if xs == 0 or ys == 0 or nb == 0:
        raise RuntimeError("zero-size raster")
    scale = max(xs, ys) / float(target)
    bx = max(1, int(round(xs / scale))) if scale > 1 else xs
    by = max(1, int(round(ys / scale))) if scale > 1 else ys

    bands, color_interp, dtype = [], [], "uint8"
    for i in range(1, nb + 1):
        b = ds.GetRasterBand(i)
        arr = b.ReadAsArray(buf_xsize=bx, buf_ysize=by)
        if arr is None:
            raise RuntimeError("ReadAsArray returned None for band %d" % i)
        if i == 1:
            dtype = str(arr.dtype)
        bands.append(arr.astype("float32"))
        color_interp.append(gdal.GetColorInterpretationName(b.GetColorInterpretation()))

    band1 = ds.GetRasterBand(1)
    GMF_ALL_VALID = 0x01
    if band1.GetMaskFlags() & GMF_ALL_VALID:
        valid = np.ones((by, bx), dtype=bool)
    else:
        m = band1.GetMaskBand().ReadAsArray(buf_xsize=bx, buf_ysize=by)
        valid = (m > 0) if m is not None else np.ones((by, bx), dtype=bool)

    ds = None
    return {"bands": bands, "valid": valid, "nbands": nb,
            "color_interp": color_interp, "dtype": dtype, "backend": "gdal"}


def _read_rasterio(path, target):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as ds:
        xs, ys, nb = ds.width, ds.height, ds.count
        if xs == 0 or ys == 0 or nb == 0:
            raise RuntimeError("zero-size raster")
        scale = max(xs, ys) / float(target)
        bx = max(1, int(round(xs / scale))) if scale > 1 else xs
        by = max(1, int(round(ys / scale))) if scale > 1 else ys

        data = ds.read(out_shape=(nb, by, bx), resampling=Resampling.average)
        dtype = str(data.dtype)
        bands = [data[i].astype("float32") for i in range(nb)]
        try:
            valid = ds.read_masks(1, out_shape=(by, bx)) > 0
        except Exception:
            valid = np.ones((by, bx), dtype=bool)
        try:
            color_interp = [ci.name.capitalize() for ci in ds.colorinterp]
        except Exception:
            color_interp = [""] * nb
    return {"bands": bands, "valid": valid, "nbands": nb,
            "color_interp": color_interp, "dtype": dtype, "backend": "rasterio"}


def _read_pillow(path, target):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path)
    try:
        im.draft(None, (target, target))
    except Exception:
        pass
    im.thumbnail((target, target))
    arr = np.asarray(im)
    dtype = str(arr.dtype)
    if arr.ndim == 2:
        bands = [arr.astype("float32")]
        valid = np.ones(arr.shape, dtype=bool)
        ci = ["Gray"]
    else:
        nb = arr.shape[2]
        bands = [arr[:, :, i].astype("float32") for i in range(min(nb, 4))]
        if nb >= 4:
            valid = arr[:, :, 3] > 0
            bands = bands[:3]
            ci = ["Red", "Green", "Blue"]
        else:
            valid = np.ones(arr.shape[:2], dtype=bool)
            ci = (["Red", "Green", "Blue"] if nb == 3 else [""] * nb)
    return {"bands": bands, "valid": valid, "nbands": len(bands),
            "color_interp": ci, "dtype": dtype, "backend": "pillow"}


_BACKENDS = (("gdal", _read_gdal), ("rasterio", _read_rasterio), ("pillow", _read_pillow))


def read_decimated(path, target):
    """Try each backend; return the first that succeeds, else a single WARNING
    naming every backend and why it failed."""
    reasons = []
    for name, fn in _BACKENDS:
        try:
            res = fn(path, target)
            log.debug("read %s via %s: %d band(s) %s %dx%d", path, name, res["nbands"],
                      res["dtype"], res["valid"].shape[1], res["valid"].shape[0])
            return res
        except ImportError as e:
            reasons.append("%s: not installed (%s)" % (name, e))
        except Exception as e:
            reasons.append("%s: %s: %s" % (name, type(e).__name__, e))
    log.warning("no raster backend could read %s -- %s", path, "; ".join(reasons))
    return None


# ---------------------------------------------------------------------------
# Decimated read -> 8-bit RGBA (alpha = valid mask) -> PNG bytes
# ---------------------------------------------------------------------------

def _order_rgb(bands, color_interp):
    idx = {ci.lower(): i for i, ci in enumerate(color_interp) if ci}
    if {"red", "green", "blue"} <= set(idx) and len(bands) >= 3:
        return bands[idx["red"]], bands[idx["green"]], bands[idx["blue"]]
    if len(bands) >= 3:
        return bands[0], bands[1], bands[2]
    # 1-2 bands: replicate the first to grey RGB
    return bands[0], bands[0], bands[0]


def _normalize_to_byte(bands, valid, dtype, cfg):
    """Return bands scaled to 0..255 float. 8-bit passes through; non-8-bit gets
    a single robust percentile stretch shared across bands (keeps chroma valid)."""
    if dtype in ("uint8", "int8"):
        return [np.clip(b, 0, 255) for b in bands]
    if valid is not None and bool(valid.any()):
        sample = np.concatenate([b[valid].ravel() for b in bands])
    else:
        sample = np.concatenate([b.ravel() for b in bands])
    if sample.size == 0:
        return bands
    lo = float(np.percentile(sample, cfg[PARAMS.STRETCH_LOW_PCT]))
    hi = float(np.percentile(sample, cfg[PARAMS.STRETCH_HIGH_PCT]))
    if hi <= lo:
        lo, hi = float(sample.min()), float(sample.max())
    if hi <= lo:
        return [np.zeros_like(b) for b in bands]
    log.debug("non-8-bit (%s) stretch: [%.0f, %.0f] -> [0,255]", dtype, lo, hi)
    return [np.clip((b - lo) / (hi - lo) * 255.0, 0.0, 255.0) for b in bands]


def read_to_png(path, cfg):
    """Read a decimated RGBA PNG of the image. Alpha carries the valid mask.
    Returns (png_bytes, valid_pct) or (None, 0.0)."""
    read = read_decimated(path, int(cfg[PARAMS.TARGET_PX]))
    if read is None:
        return None, 0.0
    bands, valid, ci, dtype = read["bands"], read["valid"], read["color_interp"], read["dtype"]

    if cfg[PARAMS.DROP_BLACK_FILL]:
        nonzero = np.zeros(valid.shape, dtype=bool)
        for bnd in bands:
            nonzero |= (bnd > 0)
        valid = valid & nonzero

    valid_pct = 100.0 * int(valid.sum()) / float(valid.size) if valid.size else 0.0
    if valid_pct < cfg[PARAMS.MIN_VALID_PCT]:
        log.debug("only %.1f%% valid pixels (< %s) -- skipping %s",
                  valid_pct, cfg[PARAMS.MIN_VALID_PCT], path)
        return None, valid_pct

    bands = _normalize_to_byte(bands, valid, dtype, cfg)
    r, g, b = _order_rgb(bands, ci)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    alpha = (valid.astype(np.uint8) * 255)
    rgba = np.dstack([rgb, alpha])

    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue(), valid_pct


# ---------------------------------------------------------------------------
# Service call + response -> Voyager fields
# ---------------------------------------------------------------------------

def _slug(label):
    s = re.sub(r"[^a-z0-9]+", "_", str(label).lower()).strip("_")
    return s or "unknown"


def call_service(png_bytes, cfg):
    """POST the image to <service_url>/segment and return the parsed 'fields'
    dict, or None on any failure."""
    import requests
    url = str(cfg[PARAMS.SERVICE_URL]).rstrip("/") + "/segment"
    try:
        resp = requests.post(
            url,
            files={"image": ("tile.png", png_bytes, "image/png")},
            timeout=float(cfg[PARAMS.TIMEOUT_SEC]),
        )
    except Exception as e:
        log.warning("land-cover service unreachable at %s -- %s: %s", url, type(e).__name__, e)
        return None
    if resp.status_code != 200:
        log.warning("land-cover service %s returned HTTP %d: %.200s", url, resp.status_code, resp.text)
        return None
    try:
        body = resp.json()
    except Exception as e:
        log.warning("land-cover service returned non-JSON: %s", e)
        return None
    fields = body.get("fields") if isinstance(body, dict) else None
    if not isinstance(fields, dict):
        log.warning("land-cover service response missing 'fields': %.200s", resp.text)
        return None
    return fields


def to_voyager_fields(seg_fields, cfg):
    """Map the service 'fields' dict onto typed Voyager document fields."""
    out = {}
    classes = seg_fields.get("landcover_classes") or []
    codes = seg_fields.get("landcover_codes") or []
    dominant = seg_fields.get("landcover_dominant")
    desc = seg_fields.get("landcover_desc")
    coverage = seg_fields.get("landcover_coverage") or {}

    if classes:
        out["fss_landcover_class"] = [str(c) for c in classes]
    if codes:
        out["fss_landcover_code"] = [str(c) for c in codes]
    if dominant:
        out["fs_landcover_dominant"] = str(dominant)
    if desc:
        out["fs_landcover_desc"] = str(desc)
    if cfg[PARAMS.WRITE_PCT_FIELDS] and isinstance(coverage, dict):
        for label, pct in coverage.items():
            try:
                out["fu_landcover_pct_%s" % _slug(label)] = float(pct)
            except (TypeError, ValueError):
                continue
    return out


# ---------------------------------------------------------------------------
# Voyager Pipeline Step
# ---------------------------------------------------------------------------

try:
    from voyager import PipelineStep
except ImportError:
    # Standalone/diagnostic fallback so the file imports and runs the self-check
    # outside HQ. Inside HQ the real base class is used.
    class PipelineStep(object):
        def __init__(self):
            pass

        @staticmethod
        def main(step):
            pass


def _num(config, key):
    try:
        return type(DEFAULTS[key])(config.get(key, DEFAULTS[key]))
    except (TypeError, ValueError):
        return DEFAULTS[key]


def _bool(config, key):
    v = config.get(key, DEFAULTS[key])
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


class LandCoverSegmentation(PipelineStep):

    def __init__(self):
        super(LandCoverSegmentation, self).__init__()

    def info(self):
        return {
            "name": "Land Cover Segmentation %s" % __build_label__,
            "title": "Land Cover Segmentation %s" % __build_label__,
            "description": (
                "Sends a decimated copy of the source image to an external land-cover "
                "segmentation service and writes CORINE coverage onto the document: "
                "fss_landcover_class, fss_landcover_code, fs_landcover_dominant, "
                "fs_landcover_desc, and fu_landcover_pct_<class>. Pair with a copyField "
                "step (fs_landcover_desc -> text, APPEND, before textEmbed) to feed "
                "lexical and semantic search. Requires numpy + GDAL (or rasterio/Pillow) "
                "and requests in the HQ Python; the model runs in the service, not here."
            ),
            "params": [
                {"name": PARAMS.SERVICE_URL, "title": "Segmentation service URL",
                 "description": "Base URL of the land-cover service (its /segment endpoint is called). "
                                "From HQ-in-Docker, the Mac host is http://host.docker.internal:8400.",
                 "type": "string", "default": DEFAULTS[PARAMS.SERVICE_URL]},
                {"name": PARAMS.TARGET_PX, "title": "Decimation target (px, long side)",
                 "description": "The image is read decimated to this long-side size before POSTing. "
                                "The service tiles it at 512 with no further decimation.",
                 "type": "integer", "default": DEFAULTS[PARAMS.TARGET_PX]},
                {"name": PARAMS.TIMEOUT_SEC, "title": "Service timeout (s)",
                 "description": "HTTP timeout for the segmentation call.",
                 "type": "integer", "default": DEFAULTS[PARAMS.TIMEOUT_SEC]},
                {"name": PARAMS.MIN_VALID_PCT, "title": "Minimum valid pixels (%)",
                 "description": "Skip the image if fewer than this percent of pixels are valid (non-nodata).",
                 "type": "integer", "default": DEFAULTS[PARAMS.MIN_VALID_PCT]},
                {"name": PARAMS.DROP_BLACK_FILL, "title": "Drop black fill pixels",
                 "description": "Treat pixels zero in every band (raw) as nodata (carried as PNG alpha).",
                 "type": "boolean", "default": DEFAULTS[PARAMS.DROP_BLACK_FILL]},
                {"name": PARAMS.STRETCH_LOW_PCT, "title": "Stretch low percentile (non-8-bit)",
                 "description": "Low percentile of valid pixels mapped to 0 when scaling 16-bit/float imagery.",
                 "type": "double", "default": DEFAULTS[PARAMS.STRETCH_LOW_PCT]},
                {"name": PARAMS.STRETCH_HIGH_PCT, "title": "Stretch high percentile (non-8-bit)",
                 "description": "High percentile of valid pixels mapped to 255 when scaling 16-bit/float imagery.",
                 "type": "double", "default": DEFAULTS[PARAMS.STRETCH_HIGH_PCT]},
                {"name": PARAMS.WRITE_PCT_FIELDS, "title": "Write per-class percent fields",
                 "description": "Also write fu_landcover_pct_<class> doubles for each CLC L1 class present.",
                 "type": "boolean", "default": DEFAULTS[PARAMS.WRITE_PCT_FIELDS]},
            ],
        }

    def _config(self, config):
        if not hasattr(config, "get"):
            config = {}
        cfg = dict(DEFAULTS)
        cfg[PARAMS.SERVICE_URL]      = str(config.get(PARAMS.SERVICE_URL, DEFAULTS[PARAMS.SERVICE_URL]))
        cfg[PARAMS.TARGET_PX]        = max(256, _num(config, PARAMS.TARGET_PX))
        cfg[PARAMS.TIMEOUT_SEC]      = max(1, _num(config, PARAMS.TIMEOUT_SEC))
        cfg[PARAMS.MIN_VALID_PCT]    = _num(config, PARAMS.MIN_VALID_PCT)
        cfg[PARAMS.DROP_BLACK_FILL]  = _bool(config, PARAMS.DROP_BLACK_FILL)
        cfg[PARAMS.STRETCH_LOW_PCT]  = _num(config, PARAMS.STRETCH_LOW_PCT)
        cfg[PARAMS.STRETCH_HIGH_PCT] = _num(config, PARAMS.STRETCH_HIGH_PCT)
        cfg[PARAMS.WRITE_PCT_FIELDS] = _bool(config, PARAMS.WRITE_PCT_FIELDS)
        return cfg

    def run(self, entry, config):
        src_path = "unknown"
        try:
            if np is None:
                log.error("numpy is not available -- land cover step cannot run")
                return

            fields = entry["fields"]
            if "absolute_path" not in fields:
                return
            src_path = fields["absolute_path"]
            if not src_path:
                return

            # ext from the LOGICAL path (works for both /local.tif and s3://.../x.tif)
            ext = os.path.splitext(src_path)[1].lower()
            if ext not in RASTER_EXTS:
                return

            # resolve cloud URIs to HQ's staged local copy (b2)
            read_path = resolve_source_path(src_path)

            cfg = self._config(config)
            png_bytes, valid_pct = read_to_png(read_path, cfg)
            if png_bytes is None:
                return

            seg_fields = call_service(png_bytes, cfg)
            if not seg_fields:
                return

            new_fields = to_voyager_fields(seg_fields, cfg)
            if not new_fields:
                return
            fields.update(new_fields)
            log.info("%s -> %s (valid %.1f%%)", src_path,
                     new_fields.get("fs_landcover_desc", "(no desc)"), valid_pct)

        except Exception as e:
            log.exception("unhandled exception processing '%s': %s", src_path, e)


# ---------------------------------------------------------------------------
# Standalone diagnostic / self-check.
#   <hq-python> landcover_step_v1_b2.py --check [image.tif ...]
# Prints numpy + reader-backend + requests availability, the configured service
# URL and its /health, and (for any image paths) the fields that WOULD be written.
# ONLY --check runs this; `info` / `run` / bare go to PipelineStep.main so HQ's
# subcommand contract is never swallowed.
# ---------------------------------------------------------------------------

def _self_check(args):
    print("Land Cover Segmentation %s -- environment self-check" % __build_label__)
    print("python    : %s" % sys.version.split()[0])
    print("executable: %s" % sys.executable)
    print("numpy     : %s" % (np.__version__ if np is not None else "MISSING (required)"))
    for label, mod in (("gdal(osgeo)", "osgeo.gdal"), ("rasterio", "rasterio"),
                       ("Pillow(PIL)", "PIL"), ("requests", "requests")):
        try:
            m = __import__(mod, fromlist=["_"])
            print("  %-12s: OK (%s)" % (label, getattr(m, "__version__", "?")))
        except Exception as e:
            print("  %-12s: MISSING -- %s: %s" % (label, type(e).__name__, e))

    cfg = dict(DEFAULTS)
    print("service   : %s" % cfg[PARAMS.SERVICE_URL])
    try:
        import requests
        h = requests.get(cfg[PARAMS.SERVICE_URL].rstrip("/") + "/health", timeout=10)
        print("  /health   : HTTP %d %s" % (h.status_code, h.text.strip()[:200]))
    except Exception as e:
        print("  /health   : unreachable -- %s: %s" % (type(e).__name__, e))

    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("  log %(levelname)s: %(message)s"))
    log.addHandler(h)
    log.setLevel(logging.DEBUG)
    for p in [a for a in args if not a.startswith("-")]:
        print("\nimage: %s" % p)
        rp = resolve_source_path(p)
        if rp != p:
            print("  resolved: %s" % rp)
        # /vsi* paths are not real files; only guard genuine local paths
        if not rp.startswith("/vsi") and not os.path.isfile(rp):
            print("  file not found (no local/staged copy)")
            continue
        png, valid_pct = read_to_png(rp, cfg)
        if png is None:
            print("  -> not sent (unreadable or below min valid %%)")
            continue
        print("  decimated PNG: %d bytes, valid %.1f%%" % (len(png), valid_pct))
        seg = call_service(png, cfg)
        if not seg:
            print("  -> service returned nothing (see log above)")
            continue
        print("  fields -> %s" % json.dumps(to_voyager_fields(seg, cfg), indent=2))


if __name__ == "__main__":
    if "--check" in sys.argv[1:]:
        _self_check(sys.argv[1:])
    else:
        PipelineStep.main(LandCoverSegmentation())
