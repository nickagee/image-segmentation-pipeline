# landcover_seg

Semantic-segmentation land-cover tagging for high-res aerial RGB imagery, output
as **CORINE** coverage fields for a Voyager HQ document. Built to become a custom
HQ pipeline step; for now it runs standalone (no HQ, no truth set yet).

## Approach

- **Pixel-level segmentation**, not a VLM. A pretrained model labels pixels into
  the OpenEarthMap (OEM) 8-class scheme; `corine_crosswalk.py` maps those onto
  CORINE Land Cover. Coverage percentages are **measured pixel counts**.
- No labeled data yet, so we use a **pretrained** model + a class **crosswalk**.
  A CLC-native model would need training labels (a later project).

## Architecture

```
aerial image --> [tiling] --> seg backend (per tile) --> stitch pixel counts
             --> OEM->CORINE rollup --> document fields
```

HQ runs as Docker on the Mac and cannot see the Mac GPU, and heavy torch deps do
not belong in HQ's Python env. So the model runs here as a small **inference
service** (`service.py`), and the future HQ pipeline step is a **thin HTTP
client** to it. The same service runs on the Mac (MPS) now and the g4dn T4 later.

## Files

| file | purpose |
|------|---------|
| `corine_crosswalk.py` | OEM 8-class -> CORINE L1 (confident) / L2 (approx) lookup + rollup |
| `landcover_seg.py` | core: image load, tiling, per-tile inference, coverage fields (v1_b1) |
| `backends.py` | concrete seg model loader(s); `get_backend(name, weights, device)` |
| `cli.py` | run on one image, print CORINE fields JSON |
| `service.py` | FastAPI service (`/segment`, `/segment_path`, `/health`) |

## Output fields (draft)

`landcover_classes` (CLC L1 labels present), `landcover_codes` (CLC L2 codes),
`landcover_coverage` ({label: pct}), `landcover_dominant`, `landcover_desc`.

## Usage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# then (once a checkpoint is wired in backends.py):
python cli.py /path/to/aerial.tif --weights weights/oem_unet.pth --pretty
```

## OEM -> CORINE Level 1 crosswalk

| OEM class | CLC L1 |
|-----------|--------|
| building, developed, road | 1 Artificial surfaces |
| agriculture | 2 Agricultural areas |
| tree, rangeland, bareland | 3 Forest and semi-natural areas |
| water | 5 Water bodies |

(OEM has nothing that maps to CLC "4 Wetlands".)

## Status

- **Pipeline works end-to-end (v1_b1)** on Mac MPS: decimated read -> 512px tiling
  -> SegFormer -> stitch -> CORINE crosswalk -> fields. ~10 s for a 17408x17408
  Maxar scene at `--max-dim 2048`.
- **Model is a STAND-IN:** `nvidia/segformer-b0-finetuned-ade-512-512` (ADE20K,
  150 classes, scheme `ade20k`). ADE20K is ground-level training data, so it
  hallucinates indoor classes (`wall`, `floor`, `ceiling`) on overhead imagery.
  The crosswalk drops unmapped classes, but **coverage numbers are not trustworthy
  yet** — this proves the plumbing only. `backends.py` is model-agnostic; swap
  `--weights <hf-id-or-path> --scheme <name>` for a domain model.
- **Real model = training** (no turnkey aerial land-cover weights exist; Satlas has
  no trained land-cover head). `train/` fine-tunes a SegFormer on OpenEarthMap and
  saves a HF checkpoint that loads here with `--scheme oem`, no code change. The
  training code path is validated (`train/dry_run_train.py` passes). Run the full
  fine-tune on the g4dn T4 — see `train/TRAIN.md`. Truth set / accuracy eval after.
- HQ pipeline-step wrapper: blocked on the HQ default-Python-env bug fix.

### Smoke-test oracle (stand-in model, not ground truth)

`10300100E6747500-visual.tif` (17408x17408, 3-band) @ `--max-dim 2048`, ADE20K b0:
CORINE L1 = Forest/semi-natural 65%, Artificial 28%, Water 6%. Re-run after a
model swap should keep the *pipeline* behaviour identical; the *percentages* will
change with the model.

See the knowledge note `project-landcover-seg-pipeline` for the full plan.
