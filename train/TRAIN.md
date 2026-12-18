# Training an OpenEarthMap SegFormer (for the landcover_seg pipeline)

Fine-tune a SegFormer on OpenEarthMap (OEM) so the Voyager step segments the
actual image pixels into the 8 OEM land-cover classes, which the pipeline then
crosswalks to CORINE. The output is a standard HuggingFace checkpoint that loads
in `../backends.py` with **no code change**.

OEM classes (ids): `0 background, 1 bareland, 2 rangeland, 3 developed, 4 road,
5 tree, 6 water, 7 agriculture, 8 building`. These names match the CORINE
crosswalk `oem` scheme in `../corine_crosswalk.py`.

## Where to run

The **g4dn.xlarge T4** (CUDA). A full fine-tune is a few hours. The Mac (MPS)
can run a tiny smoke test but is too slow for the full run.

## 1. Environment (on the T4)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt
```

## 2. Get the dataset

```bash
python fetch_oem.py --out ~/data/openearthmap           # or --list-only first
```

OEM is several GB and is for non-commercial research use — check the Zenodo
record terms. If Zenodo serves one big archive, the script unpacks it under
`--out`. The loader auto-discovers `(images/*.tif, labels/*.tif)` pairs under
that root, so the exact subfolder layout does not matter. If the release ships
`train.txt` / `val.txt`, pass them with `--train-list` / `--val-list`.

## 3. Fine-tune

```bash
python train_oem_segformer.py \
  --data-root ~/data/openearthmap \
  --model nvidia/mit-b2 \
  --out ../weights/oem_segformer_b2 \
  --epochs 50 --batch 8 --img-size 512 \
  --device cuda --amp
```

- **b2 vs b5:** start with `nvidia/mit-b2` (fast, fits the T4 comfortably). For
  more accuracy later, `nvidia/mit-b5` with `--batch 2-4` (watch the 16 GB VRAM).
- The script reports `val_mIoU` and saves the best checkpoint (model + image
  processor) to `--out`.
- Background loss ignores class 0 (`semantic_loss_ignore_index = 0`).

## 4. Use the checkpoint

Copy `../weights/oem_segformer_b2` back to the Mac (or run the service on the
T4), then:

```bash
python ../cli.py SOME_AERIAL.tif --weights ../weights/oem_segformer_b2 --scheme oem --max-dim 2048 --pretty
```

The path contains "oem", so `--scheme oem` is also auto-inferred. The service
picks it up via `LCS_WEIGHTS=../weights/oem_segformer_b2 LCS_SCHEME=oem`.

## Smoke test (no dataset, local)

`dry_run_train.py` builds two synthetic image/label tiles, runs one training
step, saves, and reloads the checkpoint through the pipeline backend — use it to
verify the code path before spending T4 time.
