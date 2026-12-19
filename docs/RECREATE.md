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

Now the Voyager-specific part. A **custom Python pipeline step** is a file HQ runs
during indexing, once per document, to add/modify fields.

### 7.1 The contract

Subclass `voyager.PipelineStep` and implement two methods:

```python
import voyager

class LandCoverStep(voyager.PipelineStep):
    def info(self):
        # name/title/description + declared params (HQ reads this to show the step)
        return {"name": "Land Cover Segmentation", "title": ..., "params": [...]}

    def run(self, entry, config):
        # edit entry["fields"] in place; this is where the work happens
        ...

if __name__ == "__main__":
    voyager.PipelineStep.main(LandCoverStep())
```

> **Contract gotchas that will bite you (all learned the hard way):**
> - **HQ drives the step via CLI subcommands** `info` and `run`. `info` must print
>   JSON. So your `__main__` must hand those to `PipelineStep.main()` and may only
>   intercept a *distinct explicit flag* for anything else. Ours uses `--check` for a
>   self-test; it never does `if len(sys.argv) > 1`, which would hijack HQ's `run`.
> - **The source file is `entry["fields"]["absolute_path"]`.** That's how you find the
>   image bytes to read.
> - **No top-level `logging.basicConfig(filename=...)`.** It executes at import and
>   crashes when HQ loads the step from a non-writable cwd. Build the handler lazily
>   with fallbacks (see `_build_log_handler` in the step).
> - **Field names encode their type** via prefix, and these are *verified against the
>   live HQ schema*: `fss_` = multi-valued string, `fs_` = single string, `fu_` =
>   double, `ft_` = text, `fi_` = int. Name a field wrong and it won't index as the
>   type you expect.

### 7.2 What our step actually does

Because the model is remote, the step is small and I/O-shaped:

1. read `absolute_path` with GDAL (falls back to rasterio/Pillow off-HQ), decimating
   to `target_px` (2048) on read — never load a full 20k-px scene into RAM;
2. normalise to 8-bit RGB, carry nodata/black-fill as a **PNG alpha mask** (so the
   service counts only valid pixels), percentile-stretch non-8-bit imagery;
3. `POST` the RGBA PNG to `<service_url>/segment`;
4. map the returned JSON to typed Voyager fields:

| Field | Type | Contents |
|---|---|---|
| `fss_landcover_class` | multi string | CORINE L1 classes present |
| `fss_landcover_code` | multi string | CORINE L2 codes present |
| `fs_landcover_dominant` | string | dominant L1 class |
| `fs_landcover_desc` | string | human summary — *"Forest and semi-natural areas 62%, …"* |
| `fu_landcover_pct_<class>` | double | measured coverage % per L1 class |

> **Why decimate in the step, before the POST.** The service tiles whatever it receives
> at the model's 512-px tile size with *no further* decimation, so sending 2048 px
> reproduces exactly the config we validated at the CLI (`--max-dim 2048`). Decimating
> client-side also keeps the HTTP payload small. Match your client and server
> assumptions explicitly or results drift.

### 7.3 Test it off-HQ first

`step/tests/test_step.py` runs with just numpy + Pillow — no HQ, no live service — and
covers the `info`→JSON dispatch, the response→field mapping, slugging, and the
read→RGBA path with a synthetic nodata mask:

```bash
cd step && python tests/test_step.py        # 18/18 pass
```

Then the on-host self-check against the real service:

```bash
<hq-python> landcover_step_v1_b1.py --check /path/to/image.tif
```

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
   docker cp step/landcover_step_v1_b1.py <hq-container>:/hq/home/py/pipeline/
   # restart HQ
   ```
3. **Confirm it registered** — `list_pipeline_steps` (or `GET /api/pipelines/steps`)
   shows *Land Cover Segmentation v1_b1*.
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
| `step/landcover_step_v1_b1.py` | The Voyager HQ pipeline step (thin client) |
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
