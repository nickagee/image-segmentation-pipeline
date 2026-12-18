# Land Cover Segmentation — container image

A reusable Docker image for the land-cover segmentation **service** (`service.py`):
a FastAPI app that runs the trained SegFormer/OEM model and returns CORINE
coverage. The Voyager HQ pipeline step (`../step/`) is a thin client to it.

**Design choices**
- **One Dockerfile, ARG-driven torch** — CPU by default (runs anywhere, incl.
  Docker on the Mac), or a CUDA build for the g4dn T4 via `--build-arg TORCH_CHANNEL=cu124`.
- **Weights are NOT baked in** — the checkpoint is fetched at startup from
  `LCS_WEIGHTS_URI` (S3 or HTTPS), or supplied by a mounted volume. Improving the
  model needs no image rebuild; improving the code does.
- **Registry: AWS ECR.**

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | ARG-driven CPU/CUDA image; fetches weights at startup. |
| `requirements-service.txt` | Pinned runtime deps (torch installed separately by channel). |
| `fetch_weights.py` | Startup: materialize the checkpoint from `LCS_WEIGHTS_URI` or a mount. |
| `entrypoint.sh` | Runs `fetch_weights.py`, then `uvicorn`. |
| `build.sh` | Build the image (CPU or CUDA, platform-aware). |
| `push_ecr.sh` | Create-if-needed + push to ECR. |
| `upload_weights.sh` | Tar a checkpoint and upload it to S3. |

## 1. Build

```bash
# CPU image, linux/amd64 (the deploy target). Run from the repo root.
docker/build.sh

# CUDA image for the T4
TORCH_CHANNEL=cu124 docker/build.sh

# Native Apple-silicon build for local testing on the Mac
PLATFORM=linux/arm64 docker/build.sh
```

`torch` is pulled from `https://download.pytorch.org/whl/<TORCH_CHANNEL>`
(`cpu` default; `cu124`/`cu126` for CUDA). The CUDA wheel bundles the CUDA
runtime — no `nvidia/cuda` base needed, just the host driver at run time.

**torch version:** by default the build installs the **newest torch in the chosen
channel** — don't hard-pin one version across channels, because the numbers
differ (the `cu124` channel currently tops out at `2.6.0+cu124`, which still
satisfies `transformers>=2.6`; the `cpu` channel has newer). Pin per build for
reproducibility, e.g. `TORCH_VERSION=2.6.0 TORCH_CHANNEL=cu124 docker/build.sh`.

## 2. Publish the weights (once per model)

```bash
# Package weights/oem_segformer_b2 and upload it to S3.
docker/upload_weights.sh s3://YOUR-BUCKET/models/oem_segformer_b2.tar.gz

# ...with a named AWS profile:
AWS_PROFILE=myprofile docker/upload_weights.sh s3://YOUR-BUCKET/models/oem_segformer_b2.tar.gz
```

Supported `LCS_WEIGHTS_URI` forms: `s3://bucket/key.tar.gz`, `s3://bucket/prefix/`
(a dir of checkpoint files), `https://host/path.tar.gz`, or a local dir/tarball.

## 3. Push the image to ECR

```bash
AWS_REGION=us-east-1 ECR_ACCOUNT=123456789012 TAG=cpu   docker/push_ecr.sh
AWS_REGION=us-east-1 ECR_ACCOUNT=123456789012 TAG=cu124 docker/push_ecr.sh

# ...with a named AWS profile:
AWS_PROFILE=myprofile AWS_REGION=us-east-1 ECR_ACCOUNT=123456789012 TAG=cu124 docker/push_ecr.sh
```

Both scripts take `AWS_PROFILE` (passed as `--profile`, and also read directly by
the AWS CLI). For the container fetching `s3://` weights at runtime, prefer an
instance IAM role on the T4; to use a profile there instead, the profile's
credentials must be visible inside the container (e.g. mount `~/.aws` and set
`-e AWS_PROFILE=...`).

## 4. Run

**On the T4 (CUDA, weights from S3)** — needs the nvidia-container-toolkit; the
container reads S3 via the instance's IAM role:

```bash
docker run -d --name landcover-seg --gpus all -p 8400:8400 \
  -e LCS_WEIGHTS_URI=s3://YOUR-BUCKET/models/oem_segformer_b2.tar.gz \
  <account>.dkr.ecr.us-east-1.amazonaws.com/landcover-seg:cu124
```

**Locally (CPU, weights mounted — no S3 needed)** — the fastest way to smoke-test:

```bash
docker run --rm -p 8400:8400 \
  -v "$PWD/weights/oem_segformer_b2:/models/current:ro" \
  landcover-seg:cpu
```

Verify, then point the HQ step's `service_url` at it (`http://host.docker.internal:8400`
from HQ-in-Docker):

```bash
curl -s http://127.0.0.1:8400/health      # expect scheme:oem, loaded:true after first call
```

## Configuration (env vars)

| Var | Default | Meaning |
|---|---|---|
| `LCS_WEIGHTS_URI` | — | Where to fetch the checkpoint (S3/HTTPS/local). Required unless weights are mounted or `LCS_ALLOW_DEFAULT=1`. |
| `LCS_WEIGHTS` | `/models/current` | Local checkpoint dir. If it already holds `config.json` (a mount), no download happens. |
| `LCS_SCHEME` | `oem` | CORINE crosswalk scheme. |
| `LCS_BACKEND` | `segformer` | Model backend. |
| `LCS_DEVICE` | `auto` | `auto` → cuda if visible else cpu; or force `cuda`/`cpu`. |
| `LCS_PORT` | `8400` | Service port. |
| `LCS_ALLOW_DEFAULT` | — | `1` to serve the built-in ADE20K stand-in when no weights are supplied (dev only). |
| AWS creds | IAM role / `AWS_*` | Needed only for `s3://` weights. `AWS_PROFILE` selects a named profile (honored by both the scripts and the container's boto3). |

The container also has a Docker `HEALTHCHECK` hitting `/health`.

## How to "improve upon" it

- **Better model** — retrain, `upload_weights.sh` a new tarball (or new S3 key),
  and restart the container pointing `LCS_WEIGHTS_URI` at it. No image rebuild.
- **Better code** (service/backends/crosswalk) — edit, `build.sh`, `push_ecr.sh`
  with a new `TAG`, redeploy. Pin bumps go in `requirements-service.txt`.
- **GPU** — rebuild with `TORCH_CHANNEL=cu124` and run with `--gpus all`.

## Notes / hardening

- Runs as root for forgiving volume mounts; add a non-root `USER` if your
  environment requires it (ensure `/models` and `HF_HOME` stay writable).
- For multi-arch publishing, use `docker buildx build --platform linux/amd64,linux/arm64 --push`
  (CPU only; the CUDA image is amd64).
