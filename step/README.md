# Land Cover Segmentation — Voyager HQ pipeline step (thin client)

`landcover_step_v1_b1.py` is a custom Voyager HQ Python pipeline step. During
image indexing it sends a decimated copy of each image to the external
land-cover segmentation **service** (`../service.py`, which hosts the trained
OEM SegFormer model) and writes the returned CORINE land-cover coverage onto
the document.

The model does **not** run in HQ. HQ's Python env (`voyager-py312`) has no torch
and no rasterio, and HQ-in-Docker cannot reach the Mac GPU — so the step is a
thin HTTP client and the model runs in the service on a GPU host.

## The two-step design

1. **This step** writes the land-cover fields (below), including
   `fs_landcover_desc` (a human summary like
   *"Forest and semi-natural areas 62%, Artificial surfaces 26%, …"*).
2. **A built-in `copyField` step** copies `fs_landcover_desc` → `text`
   (`transferMode` APPEND), placed **before** `textEmbed`. That lands the land
   cover in the main lexical body field (`qf` text^3) and, because `textEmbed`
   chunks `text`, in semantic search too. No custom code needed for step 2.

## Fields written

| Field | Type | Contents |
|---|---|---|
| `fss_landcover_class` | string, multi | CORINE Level-1 classes present |
| `fss_landcover_code`  | string, multi | CORINE Level-2 codes present |
| `fs_landcover_dominant` | string | Dominant CLC L1 class |
| `fs_landcover_desc` | string | Human summary (→ copyField to `text`) |
| `fu_landcover_pct_<class>` | double | Measured coverage % per CLC L1 class |

(Prefixes verified against the live HQ schema: `fss_` = multi string, `fs_` =
string, `fu_` = double.)

## Prerequisites

- **The service is running and reachable from HQ.** From HQ-in-Docker on the
  Mac, the Mac host is `http://host.docker.internal:8400`. Start it with the
  trained weights:
  ```bash
  cd landcover_seg
  LCS_BACKEND=segformer \
  LCS_WEIGHTS="$(pwd)/weights/oem_segformer_b2" \
  LCS_SCHEME=oem \
  LCS_DEVICE=auto \
  python -m uvicorn service:app --host 0.0.0.0 --port 8400
  ```
- **HQ Python env** needs `numpy`, `requests`, and one raster reader
  (`osgeo`/GDAL, `rasterio`, or `Pillow`). The bundled `voyager-py312` env has
  numpy, requests, GDAL and Pillow — nothing to install. The step uses GDAL in
  HQ; it falls back to rasterio/Pillow elsewhere.

## Deploy

1. Copy `landcover_step_v1_b1.py` into HQ's user pipeline dir and restart HQ:
   - Docker (Mac): `/hq/home/py/pipeline/`
   - Windows native: `%APPDATA%\Voyager\hq\py\pipeline\`
   ```bash
   docker cp step/landcover_step_v1_b1.py <hq-container>:/hq/home/py/pipeline/
   # then restart HQ so the step registers
   ```
2. Confirm it registered: `GET /api/pipelines/steps` (or MCP `list_pipeline_steps`)
   should list **Land Cover Segmentation v1_b1**.
3. Add it to the image pipeline **before** `textEmbed`. Set `service_url` if the
   default is wrong (or set the `LCS_SERVICE_URL` env var on HQ).
4. Add a `copyField` step: `fs_landcover_desc` → `text`, APPEND, also before
   `textEmbed`.
5. Index one image and check the fields on the document; then verify a search.

## Parameters

| Param | Default | Notes |
|---|---|---|
| `service_url` | `http://host.docker.internal:8400` | Service base URL; `/segment` is called. Env override: `LCS_SERVICE_URL`. |
| `target_px` | `2048` | Long-side decimation before POST. The service tiles at 512 with no further decimation — 2048 reproduces the validated `--max-dim 2048` run. |
| `timeout_sec` | `120` | HTTP timeout. |
| `min_valid_pct` | `2` | Skip images with fewer valid (non-nodata) pixels. |
| `drop_black_fill` | `true` | Zero-in-every-band pixels treated as nodata (carried as PNG alpha; the service counts only valid pixels). |
| `stretch_low_pct` / `stretch_high_pct` | `2.0` / `98.0` | Robust percentile stretch for non-8-bit (16-bit DN / float) imagery. |
| `write_pct_fields` | `true` | Also write `fu_landcover_pct_<class>` doubles. |

## Self-check (off-host diagnostic)

HQ drives the step with `info` / `run` subcommands; **only** `--check` runs the
diagnostic, so it never collides with HQ's contract. Run it with HQ's own Python
to confirm the env and the service before indexing:

```bash
<hq-python> landcover_step_v1_b1.py --check /path/to/image.tif
```

It prints numpy / GDAL / rasterio / Pillow / requests availability, the service
URL and its `/health`, and the fields that **would** be written for the image.

## Tests

`tests/test_step.py` (numpy + Pillow; no HQ or live service):

```bash
cd step && python tests/test_step.py
```

Covers the `info`→JSON dispatch, the service-response→Voyager-field mapping,
slugging, and the decimated-read→RGBA-PNG path with a nodata mask. 18/18 pass.

## Validation (2026-12-18)

End-to-end against the **trained OEM model** (`weights/oem_segformer_b2`,
val mIoU 0.655) via the live service on a Maxar `104001008B463900-visual.tif`:
`fs_landcover_desc` = *"Forest and semi-natural areas 62%, Artificial surfaces
26%, Water bodies 12%, Agricultural areas 0%"*, matching the direct CLI run
(60.9 / 27.4 / 11.6 / 0.1) to within ~1% (resampling difference). Fields mapped
to the correct Voyager types. **Not yet deployed into a live HQ pipeline.**
