"""Smoke test for the training code path -- no real dataset, no T4.

Builds two synthetic OEM-style (image, label) tiles, runs one training step,
saves the checkpoint, then reloads it through the pipeline backend and runs
inference. Proves the loop + save/reload work before spending T4 time.

    python dry_run_train.py
"""

import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))  # for ../backends.py


def _write_tif(path, arr):
    import rasterio

    if arr.ndim == 2:
        count, dtype = 1, arr.dtype
        data = arr[None]
    else:
        count, dtype = arr.shape[2], arr.dtype
        data = np.transpose(arr, (2, 0, 1))
    with rasterio.open(
        path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
        count=count, dtype=str(dtype),
    ) as dst:
        dst.write(data)


def main():
    root = tempfile.mkdtemp(prefix="oem_dry_")
    img_dir = os.path.join(root, "region", "images")
    lbl_dir = os.path.join(root, "region", "labels")
    os.makedirs(img_dir)
    os.makedirs(lbl_dir)
    rng = np.random.default_rng(0)
    for i in range(2):
        rgb = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        lbl = rng.integers(0, 9, (512, 512), dtype=np.uint8)
        _write_tif(os.path.join(img_dir, f"t{i}.tif"), rgb)
        _write_tif(os.path.join(lbl_dir, f"t{i}.tif"), lbl)
    print("synthetic data at", root)

    out = os.path.join(root, "ckpt")
    import train_oem_segformer as T

    rc = T.main([
        "--data-root", root, "--out", out,
        "--epochs", "1", "--batch", "1", "--num-workers", "0",
        "--val-frac", "0.5", "--device", "auto", "--model", "nvidia/mit-b2",
    ])
    assert rc == 0, f"train returned {rc}"
    assert os.path.exists(os.path.join(out, "config.json")), "no checkpoint saved"
    print("checkpoint files:", sorted(os.listdir(out)))

    # reload through the pipeline backend
    from backends import get_backend

    be = get_backend("segformer", weights=out, device="auto")
    print("backend scheme:", be.scheme, "| classes:", be.class_names)
    tile = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    ids = be.infer_tile(tile)
    print("infer_tile ->", ids.shape, ids.dtype, "unique ids:", sorted(set(ids.flatten().tolist())))
    print("DRY RUN OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
