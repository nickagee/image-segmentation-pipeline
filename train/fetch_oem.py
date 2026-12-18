"""Fetch the OpenEarthMap dataset from Zenodo (record 7223446).

Uses the Zenodo REST API to list the record's files and download them, then
extracts any .zip/.tar/.tar.gz archives. Stdlib only.

    python fetch_oem.py --out ~/data/openearthmap
    python fetch_oem.py --out ~/data/openearthmap --list-only

Note: OpenEarthMap is distributed for non-commercial research use; check the
Zenodo record's terms. The dataset is several GB. If the record serves a single
large archive, this downloads and unpacks it under --out.
"""

__version__ = "1"
__build__ = "1"

import argparse
import json
import os
import sys
import tarfile
import urllib.request
import zipfile

RECORD = "7223446"
API = f"https://zenodo.org/api/records/{RECORD}"


def _get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "landcover-seg-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _download(url, dest):
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "landcover-seg-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        chunk = 1 << 20
        with open(tmp, "wb") as f:
            while True:
                buf = r.read(chunk)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
                if total:
                    pct = 100.0 * done / total
                    sys.stdout.write(f"\r  {os.path.basename(dest)}: {done>>20}/{total>>20} MB ({pct:4.1f}%)")
                    sys.stdout.flush()
    sys.stdout.write("\n")
    os.replace(tmp, dest)


def _extract(path, out):
    if zipfile.is_zipfile(path):
        print(f"  extracting (zip) {os.path.basename(path)}")
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
        return True
    if tarfile.is_tarfile(path):
        print(f"  extracting (tar) {os.path.basename(path)}")
        with tarfile.open(path) as t:
            t.extractall(out)
        return True
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fetch OpenEarthMap from Zenodo")
    ap.add_argument("--out", required=True, help="download/extract directory")
    ap.add_argument("--list-only", action="store_true", help="just list the record's files")
    ap.add_argument("--no-extract", action="store_true")
    args = ap.parse_args(argv)

    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)

    rec = _get_json(API)
    files = rec.get("files", [])
    if not files:
        print("No files listed on the record. The dataset may require manual "
              "download from https://zenodo.org/record/" + RECORD)
        return 1

    print(f"Record {RECORD}: {len(files)} file(s)")
    for f in files:
        key = f.get("key") or f.get("filename")
        size = f.get("size", 0)
        print(f"  - {key}  ({size>>20} MB)")
    if args.list_only:
        return 0

    for f in files:
        key = f.get("key") or f.get("filename")
        url = (f.get("links", {}) or {}).get("self") or f.get("download")
        if not url:
            print(f"  ! no download link for {key}; skipping")
            continue
        dest = os.path.join(out, key)
        if os.path.exists(dest):
            print(f"  have {key}")
        else:
            print(f"  downloading {key}")
            _download(url, dest)
        if not args.no_extract:
            _extract(dest, out)

    print(f"Done. Data under {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
