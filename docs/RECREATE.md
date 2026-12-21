# How to Build a Land-Cover Segmentation Pipeline for Voyager — from scratch

**Audience:** an engineer who has *not* trained a model before and has *not* built a
Voyager HQ pipeline step before. By the end you will have:

1. a semantic-segmentation model you trained yourself that labels every pixel of an
   aerial image as forest / water / urban / cropland / etc., and
2. a Voyager HQ pipeline step that runs that model during indexing and writes the
   land cover into **searchable** document fields, so a user can type
   *"forest near water"* and find the right image.

This document is the *why* and the *how* in one place. The per-component READMEs
(`train/TRAIN.md`, `step/README.md`, `docker/README.md`) are the terse reference;
this is the narrated walkthrough. Every major decision has a **Why** box — those are
the parts worth copying into your own project even if your data is different.

---

## 0. The shape of the whole thing

Before any code, understand the end-to-end data flow. It drives every decision below.

```
                    TRAINING (once, offline, on a GPU)
  OpenEarthMap  ->  fine-tune SegFormer  ->  checkpoint  (weights/oem_segformer_b2/)
  (labelled                                   |
   aerial tiles)                              |  a standard HuggingFace model dir
                                             v
                    SERVING (a long-running HTTP service on a GPU host)
                  service.py (FastAPI)  --  loads the checkpoint, exposes POST /segment
                                             ^
                                             |  HTTP (image in, JSON coverage out)
                    INDEXING (inside Voyager HQ, per image)
  image doc  ->  landcover_step (thin client)  ->  land-cover fields on the doc
                        |                                 |
                        | reads pixels, POSTs to service  |  copyField -> text -> textEmbed
                        v                                 v
                                            lexical + semantic SEARCH
```

The single most important architectural decision is the **split between the model
and the pipeline step** — they do *not* run in the same process. The Why box in
Part 5 explains it; keep the picture above in mind until then.

**Prerequisites**

- Python 3.10+ and a machine with an NVIDIA GPU for training. We used an AWS
  `g4dn.xlarge` (one T4, 16 GB). A Mac (Apple MPS) can *smoke-test* the code path but
  is too slow for a real run.
- A running Voyager HQ (we used a local 26.2 build with the Nova embedding service
  wired up, so semantic search works).
- Docker, if you want the reusable container (Part 6).
- Comfort with the command line. No prior ML needed.

---

## Part 1 — Frame the problem

### 1.1 Segmentation, not captioning

The job is "what land cover is in this image, and how much of each." Two families of
model can answer:

- a **vision-language model (VLM)** that writes a caption ("a forest beside a river"), or
- a **semantic-segmentation model** that classifies *every pixel* into a class, from
  which you compute exact coverage percentages.

> **Why segmentation.** We need *proportions* ("62 % forest, 26 % urban"), not prose.
> A caption can't be trusted for coverage and is hard to turn into a filterable field.
> Per-pixel classification gives a defensible number per class, which maps cleanly to
> structured Voyager fields (`fu_landcover_pct_forest = 62.0`) *and* to a readable
> summary string. Segmentation is also cheaper and more deterministic at inference
> than a large VLM. (A VLM/caption approach is a reasonable *second* product — it
> lives in a separate project — but it answers a different question.)

### 1.2 Pick the output vocabulary: CORINE

A model's raw classes ("rangeland", "developed") are not what a searcher thinks in.
Pick a **published taxonomy** as your output vocabulary and map the model's classes
onto it. We chose **CORINE Land Cover (CLC)**, Level 1:

```
1 Artificial surfaces   2 Agricultural areas   3 Forest and semi-natural areas
4 Wetlands              5 Water bodies
```

> **Why a standard taxonomy, and why CORINE.** (1) Searchers and downstream systems
> recognise standard terms; "Artificial surfaces" is self-describing, "developed" is
> jargon. (2) It's *hierarchical* — Level 1 is the five confident buckets above,
> Level 2 is ~44 finer codes — so you can expose a coarse, reliable field and an
> indicative fine one without re-labelling. (3) It decouples the taxonomy from the
> model: swap the model later and only the crosswalk changes. See
> `corine_crosswalk.py` — `rollup()` aggregates `{class_name: pixel_count}` into
> CORINE rows and *drops* pixels that don't map (so sky/indoor classes from a
> general model never pollute the denominator).

The crosswalk is a plain dict, e.g. OpenEarthMap → CORINE L1:

```python
OEM_MAP = {
    "tree":      ("3", "311", "Forests"),
    "water":     ("5", "512", "Water bodies"),
    "building":  ("1", "112", "Discontinuous urban fabric"),
    "agriculture": ("2", "211", "Arable land"),
    ...
}
```

Writing the crosswalk *first*, before training, is worth it: it forces you to confirm
your training data's classes actually cover the taxonomy you promised.

---

## Part 2 — Choose and get the training data

A supervised segmentation model is only as good as its labelled data. You need
**images paired with per-pixel label masks** in the right domain.

We used **OpenEarthMap (OEM)**: high-resolution (sub-metre) aerial/satellite RGB tiles
with 8 land-cover classes + background:

```
0 background  1 bareland  2 rangeland  3 developed  4 road
5 tree        6 water     7 agriculture 8 building
```

> **Why OpenEarthMap.** (1) *Domain match* — it's overhead RGB at the resolution our
> imagery actually is. A model trained on ground-level photos (ADE20K, Cityscapes)
> fails on nadir imagery; roofs, fields and tree canopy look nothing like what those
> datasets contain. This is the single biggest driver of accuracy. (2) Its 8 classes
> map cleanly onto all of CORINE Level 1 except Wetlands. (3) It's an established
> benchmark, so there's a published accuracy bar to compare against (~0.68 mIoU for a
> SegFormer-class model), which tells you whether your run went right. (4) The licence
> permits non-commercial research use — **check the Zenodo terms for your own use.**

Fetch it:

```bash
cd train
python fetch_oem.py --out ~/data/openearthmap     # --list-only first to preview
```

The loader (`oem_dataset.py`) auto-discovers `(images/*.tif, labels/*.tif)` pairs
under the root, so the exact subfolder layout doesn't matter.

> **Lesson — the label mask is the contract.** A segmentation label is an image where
> each pixel's *value is the class id* (not a colour). `0` here is "background" and we
> deliberately exclude it from the loss and the metric (next part). If your masks are
> colour-coded, convert them to id masks first, or everything silently learns garbage.

---

## Part 3 — Choose the model

We fine-tuned **SegFormer** (`nvidia/mit-b2` backbone) via HuggingFace `transformers`.

> **Why SegFormer.**
> - **It's a semantic-segmentation architecture out of the box** — a hierarchical
>   transformer encoder (MiT) plus a lightweight all-MLP decoder. You get per-pixel
>   logits directly; no detection/box machinery to adapt.
> - **Accuracy-per-parameter is excellent** and it has *no hand-tuned components*
>   (no fixed positional encodings that break at new resolutions), so it transfers
>   well to imagery sizes it wasn't trained at — which matters because we tile real
>   scenes at 512 px but run them at any size.
> - **First-class HuggingFace support** — `SegformerForSemanticSegmentation` loads a
>   pretrained backbone and lets you swap the classifier head to *your* number of
>   classes in one call (`num_labels=9, ignore_mismatched_sizes=True`). The saved
>   checkpoint is a standard model dir that the inference code loads with **zero code
>   change**. That interoperability is why the backend (`backends.py`) stays tiny.
> - **It comes in sizes (b0…b5)** so you can trade accuracy for GPU memory without
>   changing any code.
>
> **Why b2 specifically.** `mit-b2` fits a 16 GB T4 comfortably at `batch 8,
> img-size 512` and trains in a few hours. It's the sweet spot to get a *working,
> validated* model first. `mit-b5` reaches higher mIoU but needs `batch 2–4` and much
> longer — a worthwhile *later* iteration, not the first one. **Start with the model
> that lets you finish the whole pipeline, then climb.**

> **Why fine-tune instead of train from scratch.** The backbone is pretrained on
> ImageNet; you're only teaching it *your* classes. Fine-tuning needs far less data,
> far less time, and generalises better than training a segmentation network from
> random weights. This is the default for almost all applied CV.

A few specific training choices worth understanding (all in
`train/train_oem_segformer.py`):

- `model.config.semantic_loss_ignore_index = 0` — don't compute loss on "background".
  You don't want the model rewarded for labelling filler.
- mIoU (mean Intersection-over-Union) is the metric, **also ignoring class 0**. IoU
  per class = correct pixels / (predicted + actual − correct); mean over the real
  classes. It's the standard segmentation metric because, unlike raw pixel accuracy,
  it isn't fooled by one class dominating the image.
- a polynomial LR decay and (on CUDA) AMP mixed precision — standard, and AMP roughly
  halves memory so the batch fits.

---

## Part 4 — Train the model

> **Smoke-test the code path before spending GPU money.** `dry_run_train.py` builds two
> synthetic tiles, runs one step, saves, and reloads the checkpoint through the
> inference backend. Run it locally first; if it passes, your code works and only the
> data/compute remains.

On the T4:

```bash
# 1. environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r train/requirements-train.txt

# 2. fine-tune (a few hours on one T4)
python train/train_oem_segformer.py \
  --data-root ~/data/openearthmap \
  --model nvidia/mit-b2 \
  --out weights/oem_segformer_b2 \
  --epochs 50 --batch 8 --img-size 512 \
  --device cuda --amp
```

Each epoch prints `train_loss` and `val_mIoU`, and the **best** checkpoint (model +
image processor) is saved to `--out`. What "good" looks like:

```
epoch 48: train_loss 0.18  val_mIoU 0.6552  [saved best]
epoch 49: train_loss 0.18  val_mIoU 0.6539
done. checkpoint -> weights/oem_segformer_b2  (best val_mIoU 0.6552)
```

> **How to read this.** `val_mIoU 0.6552` against a published OEM baseline of ~0.68 is
> a solid b2 result — the model learned the task. It *converged*: the best is at
> epoch 48 and epoch 49 is flat, so more epochs won't help much (you'd switch to a
> bigger backbone instead). Watch for the failure signatures: mIoU stuck near 0 (label
> masks wrong, or the ignore-index misconfigured), or train_loss falling while
> val_mIoU stalls (overfitting — more augmentation or less training).

> **Caveat we hit.** The script prints only *mean* IoU, not per-class. A rare class
> (agriculture was ~0.1 % of pixels in our scenes) can score poorly and barely move the
> mean. If a specific class matters to you, add per-class IoU printing and inspect it —
> a good mean can hide a weak class.

Verify the checkpoint on a real image via the CLI (no service needed):

```bash
python cli.py SOME_AERIAL.tif --weights weights/oem_segformer_b2 --scheme oem --max-dim 2048 --pretty
# -> Forest 60.9 / Artificial 27.4 / Water 11.6 / Agriculture 0.1  (CORINE L1 %)
```

You now have a trained model. Everything after this is **plumbing it into Voyager.**

---

## Part 5 — Wrap the model in an inference service

The trained model is a Python object that needs `torch` and a GPU. Voyager HQ is a
Java application that runs custom Python steps in a **restricted embedded interpreter**
(`voyager-py312`) — which has numpy, requests, GDAL and Pillow, but **no torch and no
rasterio**, and which (in Docker) **cannot see the host GPU.** So the model cannot run
inside HQ.

> **Why an external HTTP service — the key decision.** Three independent reasons, each
> sufficient on its own:
> 1. **GPU reachability** — HQ-in-Docker can't use the Mac/host GPU; a separate
>    process on the GPU host can.
> 2. **Dependency isolation** — `torch` + `transformers` are large and version-touchy;
>    they do not belong in HQ's interpreter, and you can't freely `pip install` into it.
> 3. **Lifecycle** — loading the model takes seconds; you want to load it *once* and
>    keep it warm, not per document. A long-running service does that; a per-call
>    subprocess can't.
>
> The result: the model lives behind a tiny FastAPI app, and the Voyager step becomes a
> **thin HTTP client** (Part 7). This separation is reusable far beyond this project —
> any "heavy model + light indexer" problem wants it.

`service.py` is deliberately small — load-on-first-use, three endpoints:

```
GET  /health        -> {status, backend, weights, scheme, device, loaded}
POST /segment       -> multipart image upload; returns the CORINE fields + detail
POST /segment_path  -> {"path": "..."} for a file already on the service host
```

Config is all environment variables (`LCS_BACKEND`, `LCS_WEIGHTS`, `LCS_SCHEME`,
`LCS_DEVICE`, `LCS_PORT`), so the same code serves any checkpoint. Run it:

```bash
cd landcover_seg
LCS_BACKEND=segformer \
LCS_WEIGHTS="$(pwd)/weights/oem_segformer_b2" \
LCS_SCHEME=oem \
LCS_DEVICE=auto \
python -m uvicorn service:app --host 0.0.0.0 --port 8400

curl -s http://127.0.0.1:8400/health   # expect scheme:oem; loaded:true after first /segment
```

> **Gotcha we hit.** `/health` reports the *effective* config on purpose. We once
> launched the service without `LCS_BACKEND` and an old default (`smp_unet`, a backend
> that was never implemented) made every `/segment` return HTTP 500
> `unknown backend`. The fix: the default backend is now `segformer`, and `/health`
> echoes `backend`/`scheme`/`weights` so one glance confirms the OEM model is live and
> not a stand-in. **Make your service self-describing; it saves hours.**

---

## Part 6 — Containerize the service (optional but recommended)

To make the service reusable ("pull it and improve upon it"), there's a Docker image
under `docker/`. Design decisions, each with its reason:

> - **One Dockerfile, torch channel chosen by `ARG`.** `TORCH_CHANNEL=cpu` (default,
>   runs anywhere incl. Docker-on-Mac) or `cu124` for the T4. The CUDA torch wheel
>   *bundles* the CUDA runtime, so a plain `python:3.12-slim` base serves both — you
>   only need the host GPU driver + `nvidia-container-toolkit` at run time, not an
>   `nvidia/cuda` base image.
> - **Weights are NOT baked into the image.** They're fetched at startup
>   (`fetch_weights.py`) from `LCS_WEIGHTS_URI` (S3 / HTTPS / tarball) or a mounted
>   volume. **Why:** improving the *model* then needs no image rebuild — upload a new
>   tarball and restart. Rebuild only when the *code* changes. Model and code iterate
>   on different clocks; don't couple them.
> - **Don't hard-pin torch across channels.** The `cu124` channel tops out at a
>   different version than `cpu` (e.g. `2.6.0+cu124`), so a single pin breaks one of
>   them. Default to "newest in the chosen channel"; pin per-build only for
>   reproducibility (`TORCH_VERSION=2.6.0 TORCH_CHANNEL=cu124`). We learned this from a
>   build that failed on `torch==2.16.0 not found` in the CUDA channel.

```bash
# build (from repo root)
docker/build.sh                         # CPU, linux/amd64
TORCH_CHANNEL=cu124 docker/build.sh     # CUDA, for the T4

# run locally on CPU with mounted weights (fastest smoke test)
docker run --rm -p 8400:8400 \
  -v "$PWD/weights/oem_segformer_b2:/models/current:ro" \
  landcover-seg:cpu

# publish weights + image (AWS ECR); AWS_PROFILE is honoured by the scripts
AWS_PROFILE=you docker/upload_weights.sh s3://YOUR-BUCKET/models/oem_segformer_b2.tar.gz
AWS_PROFILE=you AWS_REGION=us-east-1 ECR_ACCOUNT=123456789012 TAG=cu124 docker/push_ecr.sh
```

The CUDA image is `linux/amd64` only; build it on the T4 (native) rather than emulated
on an Apple-silicon Mac.

---

## Part 7 — Build the Voyager pipeline step (the thin client)

Now the Voyager-specific part, in depth. A **custom Python pipeline step** is a single
`.py` file that Voyager HQ runs during indexing to add or change a document's fields.
This section is a self-contained primer: if you only want to learn how to build a
Voyager step, you can read Part 7 on its own.

### 7.1 How HQ actually runs your step (the execution model)

Voyager HQ is a Java application. It does **not** import your Python — it runs the file
as an **out-of-process subprocess** in a restricted embedded interpreter
(`voyager-py312`), talking to it over argv + stdout with JSON. Two consequences, both
of which shape the whole design:

- **A fresh subprocess, _per document_.** HQ launches `python your_step.py …` again for
  every document it indexes. There is no shared memory between documents and no warm
  state — which is *exactly* why a heavy model must live in the long-running service
  (Part 5) and not in the step. It is also why swapping the step file body takes effect
  on the *next* document with no restart (each document re-execs the file), while
  registering a new step *name* does need a restart (see 7.6).
- **Two subcommands: `info` and `run`.** Concretely, HQ invokes the file roughly as:
  ```
  python your_step.py info <config.json>               # to learn the step
  python your_step.py run  <config.json> <entry.json>  # once per document, to do the work
  ```
  `PipelineStep.main()` (from the `voyager` module) parses that argv for you, calls the
  matching method, prints the result as JSON on stdout, and exits. **You never parse
  argv or touch stdin/stdout yourself** — you implement `info()` and `run()` and let
  `main()` wire them together.

```
   HQ (Java)                         your_step.py (subprocess, voyager-py312)
   ─────────                         ───────────────────────────────────────
   render pipeline editor  ──info──> info()  → prints descriptor JSON → stdout
   index document D        ──run───> run(entry, config)  mutates entry["fields"]
                                     → prints the mutated entry JSON → stdout
   merge returned fields  <────────── (HQ reads stdout, updates the document)
```

### 7.2 The skeleton

```python
import voyager

class LandCoverStep(voyager.PipelineStep):
    def info(self):
        return {"name": ..., "title": ..., "description": ..., "params": [...]}

    def run(self, entry, config):
        fields = entry["fields"]      # the document's fields — mutate in place
        ...                           # add/replace keys on `fields`
        # no return value needed; main() serialises the mutated entry for you

if __name__ == "__main__":
    voyager.PipelineStep.main(LandCoverStep())
```

Make the `voyager` import optional, so the *same file* also imports and runs your
off-HQ tests and `--check` on a plain laptop where the `voyager` module doesn't exist:

```python
try:
    from voyager import PipelineStep
except ImportError:
    class PipelineStep(object):          # standalone shim for local testing only
        def __init__(self): pass
        @staticmethod
        def main(step): pass
```

### 7.3 `info()` — the descriptor HQ reads

`info()` returns a dict telling HQ how to present the step and what knobs to show.

| key | purpose |
|---|---|
| `name` | the **registered step type** — the identity HQ stores and the pipeline references. Shown in the editor. Change it and HQ registers a *new* step, leaving the old pipeline reference dangling. |
| `title` / `description` | human text shown in the pipeline editor. |
| `params` | a list of parameter descriptors; HQ renders each as a form control and passes the chosen values to `run()` as `config`. |

Each `params` entry is `{"name", "title", "description", "type", "default"}`. The
`type` drives both the editor widget and the value you receive in `config`: `string`,
`integer`, `double`, `boolean` (there are also field-picker types such as `fieldList`).
Abbreviated from our step:

```python
def info(self):
    return {
        "name":  "Land Cover Segmentation %s" % __build_label__,   # e.g. "… v1_b2"
        "title": "Land Cover Segmentation %s" % __build_label__,
        "description": "Sends a decimated copy of the source image to an external "
                       "land-cover segmentation service and writes CORINE coverage …",
        "params": [
            {"name": "service_url", "title": "Segmentation service URL",
             "description": "Base URL of the service (its /segment endpoint is called).",
             "type": "string", "default": "http://host.docker.internal:8400"},
            {"name": "target_px", "title": "Decimation target (px, long side)",
             "description": "Image is read decimated to this long side before POSTing.",
             "type": "integer", "default": 2048},
            {"name": "write_pct_fields", "title": "Write per-class percent fields",
             "type": "boolean", "default": True},
            # … timeout_sec, min_valid_pct, drop_black_fill, stretch_low/high_pct
        ],
    }
```

> **Deriving `name` from a build number.** Ours is
> `"Land Cover Segmentation %s" % __build_label__`, where `__build_label__ = "v1_b2"`.
> That surfaces the version in the editor — but mind the trade-off in 7.6: bumping the
> build **renames** the step, which re-registers it and orphans any pipeline still
> pointing at the old name.

### 7.4 `run()` — doing the work

```python
def run(self, entry, config):
    fields = entry["fields"]
    # 1. find the source file
    src_path = fields.get("absolute_path")
    # 2. read config (HQ passes the chosen param values; apply your own defaults)
    url = str(config.get("service_url", DEFAULT_URL))
    # 3. do the work, then write TYPED fields back onto the document
    fields["fss_landcover_class"]    = ["Forest and semi-natural areas", "Water bodies"]
    fields["fs_landcover_desc"]      = "Forest and semi-natural areas 62%, Water bodies 12%"
    fields["fu_landcover_pct_water"] = 12.0
```

Three things to internalise about `run()`:

- **`entry["fields"]` _is_ the document.** Its keys include `absolute_path` (the source
  file), the connector's `meta_*` fields, and anything earlier steps added. You read
  from it and write to it; mutating it in place *is* the output.
- **`config` holds your declared params.** Always `config.get(name, default)` — a param
  the user never touched may be absent. Values usually arrive as the declared type, but
  coerce defensively (a number can arrive as a string).
- **Field-name prefixes are the type system, verified against the live schema:** `fss_`
  multi-valued string, `fs_` single string, `fu_` double, `ft_` text, `fi_` int. Name a
  percentage `fs_…` instead of `fu_…` and it indexes as an unqueryable string, silently.

> **Fail soft — never raise out of `run()`.** An uncaught exception fails the *entire
> document's* indexing. Enrichment is optional; indexing the image is not. Wrap the body
> in `try/except`, log the problem, and return having written nothing. The cost is that a
> misconfiguration (service down, wrong path) then looks like "no land-cover fields"
> rather than an error — which is exactly why the `--check` self-test and a log file
> (next) earn their keep.

### 7.5 `__main__`, logging, and the environment traps

> **Contract gotchas that will bite you (all learned the hard way):**
> - **`__main__` must defer to `PipelineStep.main()`** for the `info`/`run` subcommands.
>   You may intercept only a *distinct explicit flag* for your own tooling — ours uses
>   `--check`. Never write `if len(sys.argv) > 1: …`; that hijacks HQ's `run` call and
>   the step mysteriously does nothing.
> - **No top-level `logging.basicConfig(filename=…)`.** It runs at import and crashes
>   when HQ loads the step from a directory it can't write. Build the log handler lazily
>   with a temp-dir fallback (see `_build_log_handler` / `_resolve_log_file`), and log to
>   a file beside the step so you can actually see what a per-document subprocess did.
> - **The HQ interpreter is not your laptop.** `voyager-py312` ships numpy, requests,
>   GDAL and Pillow but **no torch and no rasterio**. Any third-party dependency your
>   step imports must be installed into HQ's own interpreter (the `pyService`), and that
>   is **restart-gated**. Keep the step's imports lean — ours needs only numpy, a raster
>   backend, and requests, precisely so it runs in the stock HQ env.

### 7.6 A robustness trap worth its own heading: cloud connectors

`fields["absolute_path"]` is a real filesystem path for a **local/folder** repository —
but for an **S3 / Azure / GCS** repository it is a *remote URI* such as
`s3://bucket/key.tif`. GDAL/rasterio/Pillow cannot open that scheme, and the HQ
container usually has no cloud credentials, so a naive step reads nothing and writes
nothing — *silently*, because (correctly) it fails soft.

The fix is to resolve the URI to the **local copy HQ already stages for its own
extraction**, which needs no credentials:

```python
#  s3://bucket/key.tif  ->  ${VOYAGER_HOME_DIR}/temp/cloud/s3/bucket/key.tif
staged = os.path.join(home, "temp", "cloud", scheme, *rest.split("/"))
read_path = staged if os.path.isfile(staged) else vsi_fallback(uri)  # /vsis3/… needs creds
```

The file *extension* is taken from the logical URI (so `.tif` is still detected), but the
*bytes* are read from the resolved local path. This one change is the whole difference
between build `v1_b1` (local repos only) and `v1_b2` (local **and** cloud). See
`resolve_source_path()` in the full listing (Appendix C).

### 7.7 What our step does, end to end

Because the model is remote, the step is small and I/O-shaped:

1. read `absolute_path` (resolved per 7.6) with GDAL — falling back to rasterio/Pillow —
   decimating to `target_px` (2048) **on read**, so a 20k-px scene never lands in RAM;
2. normalise to 8-bit RGB and carry nodata/black-fill as a **PNG alpha mask** so the
   service counts only valid pixels; percentile-stretch non-8-bit imagery;
3. `POST` the RGBA PNG to `<service_url>/segment`;
4. map the returned JSON to the typed Voyager fields below.

| Field | Type | Contents |
|---|---|---|
| `fss_landcover_class` | multi string | CORINE L1 classes present |
| `fss_landcover_code` | multi string | CORINE L2 codes present |
| `fs_landcover_dominant` | string | dominant L1 class |
| `fs_landcover_desc` | string | human summary — *"Forest and semi-natural areas 62%, …"* |
| `fu_landcover_pct_<class>` | double | measured coverage % per L1 class |

> **Why decimate in the step, before the POST.** The service tiles whatever it receives
> at the model's 512-px tile size with *no further* decimation, so sending 2048 px
> reproduces exactly the config validated at the CLI (`--max-dim 2048`). It also keeps
> the HTTP payload small. Match client and server assumptions explicitly, or results drift.

### 7.8 Test it off-HQ first

`step/tests/test_step.py` runs with just numpy + Pillow — no HQ, no live service — and
covers the `info`→JSON dispatch, the response→field mapping, slugging, and the
read→RGBA path with a synthetic nodata mask:

```bash
cd step && python tests/test_step.py        # 18/18 pass
```

Then the on-host self-check against the real service (this is the `--check` flag that
`__main__` reserves):

```bash
<hq-python> landcover_step_v1_b2.py --check /path/to/image.tif
```

It prints the interpreter, which raster/`requests` deps are present, the configured
service URL and its `/health`, and the fields that *would* be written for the image —
the fastest way to tell a config problem from a genuinely featureless image.

---

## Part 8 — Make the land cover *searchable*

Writing fields isn't enough — they have to reach the search index the way users query.
This is a **two-step design**, and step 2 needs no custom code:

1. **The segmentation step** writes `fs_landcover_desc` (the human summary).
2. **A built-in `copyField` step** copies `fs_landcover_desc` → `text` with
   `transferMode = APPEND`, placed **before `textEmbed`** in the pipeline.

> **Why this lands it in *both* search modes.**
> - `text` is Voyager's main lexical body field (queried as `text^3`), so appending the
>   summary makes the land cover match **keyword** search immediately.
> - `textEmbed` chunks `text` and embeds it (via Nova), so the same words also reach
>   **semantic/vector** search. One copyField, both retrieval paths. Order matters:
>   copyField must run *before* textEmbed, or the embedding won't include the land
>   cover.

That's the whole reason the step emits a readable `fs_landcover_desc` string and not
only numeric fields — numbers filter, but prose is what the embedder and the lexical
index consume.

---

## Part 9 — Deploy and verify end to end

1. **Start the service** on the GPU host with the trained weights (Part 5), reachable
   from HQ. From HQ-in-Docker on a Mac, the host is `http://host.docker.internal:8400`.
2. **Deploy the step:** copy it into HQ's user pipeline dir and restart HQ (the step
   list only refreshes on restart):
   - Docker (Mac): `/hq/home/py/pipeline/`
   - Windows native: `%APPDATA%\Voyager\hq\py\pipeline\`
   ```bash
   docker cp step/landcover_step_v1_b2.py <hq-container>:/hq/home/py/pipeline/
   # restart HQ
   ```
3. **Confirm it registered** — `list_pipeline_steps` (or `GET /api/pipelines/steps`)
   shows *Land Cover Segmentation v1_b2*.
4. **Wire the pipeline:** add the segmentation step, then a `copyField`
   (`fs_landcover_desc` → `text`, APPEND), **both before `textEmbed`**.
5. **Index one image**, open the document, confirm the `landcover_*` fields and that
   `text` now contains the summary (`has_text: true`).
6. **Search.** A hybrid query like `text:"semi-natural areas"` should return the image,
   scoring on both the lexical hit (text^3) and a vector hit from the embedded chunk.
   That round trip — image pixels → classes → a field a search finds — is the whole goal.

> **What "done" looked like for us.** On a Maxar scene, `fs_landcover_desc` =
> *"Forest and semi-natural areas 62%, Artificial surfaces 26%, Water bodies 12%,
> Agricultural areas 0%"*, matching the direct CLI run to within ~1 % (resampling
> difference), and a `"semi-natural areas"` query returned the image as the top hit.

---

## Appendix A — File map

| Path | What it is |
|---|---|
| `train/TRAIN.md`, `train/*.py` | Dataset fetch, dataset loader, the fine-tune script, dry run |
| `weights/oem_segformer_b2/` | The trained checkpoint (standard HF model dir) |
| `corine_crosswalk.py` | Model-class → CORINE mapping + `rollup()` coverage aggregation |
| `landcover_seg.py`, `backends.py` | The inference core and the SegFormer backend |
| `cli.py` | Run the model on one image from the shell (no service) |
| `service.py` | FastAPI wrapper — the long-running inference service |
| `docker/` | Reusable container for the service (+ S3/ECR publish scripts) |
| `step/landcover_step_v1_b2.py` | The Voyager HQ pipeline step (thin client; `v1_b2` adds cloud-connector support) |
| `step/README.md`, `step/tests/` | Step deploy runbook and off-host tests |

## Appendix B — The transferable lessons

If you build a *different* "run a CV model during indexing" pipeline, these are the
parts that carry over regardless of data or taxonomy:

1. **Decide segmentation vs captioning by what the output must be** — proportions and
   filterable fields → segmentation.
2. **Map to a published taxonomy, and write the crosswalk before you train** — it
   validates your class coverage and decouples the model from the vocabulary.
3. **Domain-matched training data beats a bigger model** — overhead data for overhead
   imagery was the biggest accuracy lever.
4. **Start with the smaller backbone** that lets you finish and validate the whole
   pipeline; climb to a bigger one only once the plumbing works.
5. **Split the heavy model from the light indexer** — model behind an HTTP service,
   step as a thin client. Solves GPU reachability, dependency isolation, and model
   warm-up in one move.
6. **Make the service self-describing** (`/health` echoes the effective config).
7. **Respect the host's step contract exactly** — CLI subcommands, the source path
   key, no import-time file side effects, type-prefixed field names.
8. **A readable summary field + copyField→text→textEmbed** is what turns a model output
   into something both lexical and semantic search can find.

## Appendix C — The final pipeline step (full source)

The complete, deployed step — `step/landcover_step_v1_b2.py`. This is the exact file copied into HQ's `py/pipeline/` directory; it registers as **Land Cover Segmentation v1_b2** and is the build that handles both local and cloud (S3/Azure/GCS) connectors (Part 7.6). Everything it needs is in the standard HQ interpreter — numpy, a raster backend (GDAL/rasterio/Pillow), and requests.

```python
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
```
