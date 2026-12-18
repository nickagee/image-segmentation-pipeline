"""OpenEarthMap dataset for SegFormer fine-tuning.

OEM provides per-image RGB tiles and single-band label rasters with integer
values 0..8 (0 = unknown/background). The on-disk layout varies by release;
this loader discovers (image, label) pairs by finding label rasters under any
`labels/` directory and matching the same-named file under a sibling `images/`.
An optional split list (one relative path per line, pointing at the label or
image file) selects a subset.

OEM class ids used here (match the CORINE crosswalk "oem" scheme):
    0 background  1 bareland  2 rangeland  3 developed  4 road
    5 tree  6 water  7 agriculture  8 building
"""

__version__ = "1"
__build__ = "1"

import os

import numpy as np
from torch.utils.data import Dataset

try:
    import rasterio
    _HAVE_RASTERIO = True
except Exception:
    _HAVE_RASTERIO = False
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

OEM_ID2LABEL = {
    0: "background",
    1: "bareland",
    2: "rangeland",
    3: "developed",
    4: "road",
    5: "tree",
    6: "water",
    7: "agriculture",
    8: "building",
}
NUM_CLASSES = 9


def _read_rgb(path):
    if _HAVE_RASTERIO:
        with rasterio.open(path) as ds:
            n = min(ds.count, 3)
            arr = np.transpose(ds.read(indexes=list(range(1, n + 1))), (1, 2, 0))
        if arr.shape[2] < 3:
            arr = np.repeat(arr[:, :, :1], 3, axis=2)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr
    return np.asarray(Image.open(path).convert("RGB"))


def _read_label(path):
    if _HAVE_RASTERIO:
        with rasterio.open(path) as ds:
            lbl = ds.read(1)
    else:
        lbl = np.asarray(Image.open(path))
        if lbl.ndim == 3:
            lbl = lbl[:, :, 0]
    return lbl.astype(np.int64)


def find_pairs(root, list_file=None):
    """Return [(image_path, label_path), ...]."""
    root = os.path.expanduser(root)
    label_paths = []
    if list_file:
        with open(os.path.expanduser(list_file)) as f:
            names = [ln.strip() for ln in f if ln.strip()]
        for name in names:
            p = name if os.path.isabs(name) else os.path.join(root, name)
            # the list may point at the image or the label; normalise to label
            if os.sep + "images" + os.sep in p:
                p = p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
            label_paths.append(p)
    else:
        for dirpath, _dirs, files in os.walk(root):
            if os.path.basename(dirpath) != "labels":
                continue
            for fn in files:
                if fn.lower().endswith((".tif", ".tiff", ".png")):
                    label_paths.append(os.path.join(dirpath, fn))

    pairs = []
    for lp in sorted(label_paths):
        ip = lp.replace(os.sep + "labels" + os.sep, os.sep + "images" + os.sep)
        if os.path.exists(ip):
            pairs.append((ip, lp))
    return pairs


class OEMDataset(Dataset):
    def __init__(self, pairs, processor, augment=False):
        self.pairs = pairs
        self.processor = processor
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, lp = self.pairs[i]
        img = _read_rgb(ip)
        lbl = _read_label(lp)
        if self.augment and np.random.rand() < 0.5:
            img = img[:, ::-1, :].copy()
            lbl = lbl[:, ::-1].copy()
        enc = self.processor(images=img, segmentation_maps=lbl, return_tensors="pt")
        return {
            "pixel_values": enc["pixel_values"][0],
            "labels": enc["labels"][0],
        }
