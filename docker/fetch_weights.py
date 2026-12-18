#!/usr/bin/env python3
"""Materialize the model checkpoint at container startup (download-at-startup).

Resolution order:
  1. If LCS_WEIGHTS points at a directory that already holds config.json
     (e.g. a mounted volume), use it as-is -- no download.
  2. Else download LCS_WEIGHTS_URI into LCS_WEIGHTS. Supported URIs:
       s3://bucket/key.tar.gz  (or .tgz/.tar)   tarball of the checkpoint
       s3://bucket/prefix/                       directory of checkpoint files
       https://host/path.tar.gz                  tarball over HTTP(S)
       /local/dir  or  file:///local/dir         local dir (or tarball)
  3. Else, if LCS_ALLOW_DEFAULT is truthy, do nothing (the service loads its
     built-in default model). Otherwise exit with a clear error.

Leaves LCS_WEIGHTS as a directory containing config.json + the model weights,
which backends.py loads via transformers.
"""
import os
import sys
import shutil
import tarfile
import tempfile
import urllib.request
from urllib.parse import urlparse

TARGET = os.environ.get("LCS_WEIGHTS", "/models/current")


def _log(msg):
    print("[fetch_weights] %s" % msg, flush=True)


def _has_ckpt(d):
    return os.path.isdir(d) and os.path.isfile(os.path.join(d, "config.json"))


def _find_ckpt_root(root):
    """Return the directory holding config.json (a tarball may nest one level)."""
    if os.path.isfile(os.path.join(root, "config.json")):
        return root
    for dirpath, _dirs, files in os.walk(root):
        if "config.json" in files:
            return dirpath
    return None


def _populate_from_dir(src_root):
    ck = _find_ckpt_root(src_root)
    if not ck:
        _log("ERROR: no config.json found in the downloaded weights")
        sys.exit(3)
    os.makedirs(TARGET, exist_ok=True)
    for name in os.listdir(ck):
        s = os.path.join(ck, name)
        d = os.path.join(TARGET, name)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)


def _extract_tar(path, dest):
    with tarfile.open(path) as t:
        try:
            t.extractall(dest, filter="data")  # py3.12: block path traversal
        except TypeError:
            t.extractall(dest)


def _download_http(uri, dest_file):
    _log("downloading %s" % uri)
    urllib.request.urlretrieve(uri, dest_file)


def _download_s3(bucket, key, dest_file):
    import boto3
    _log("downloading s3://%s/%s" % (bucket, key))
    boto3.client("s3").download_file(bucket, key, dest_file)


def _download_s3_prefix(bucket, prefix, dest_dir):
    import boto3
    s3 = boto3.client("s3")
    _log("downloading s3://%s/%s (prefix)" % (bucket, prefix))
    paginator = s3.get_paginator("list_objects_v2")
    n = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            rel = key[len(prefix):].lstrip("/")
            out = os.path.join(dest_dir, rel)
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            s3.download_file(bucket, key, out)
            n += 1
    if n == 0:
        _log("ERROR: no objects under s3://%s/%s" % (bucket, prefix))
        sys.exit(3)


def _truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def main():
    if _has_ckpt(TARGET):
        _log("using existing checkpoint at %s" % TARGET)
        return

    uri = os.environ.get("LCS_WEIGHTS_URI", "").strip()
    if not uri:
        if _truthy(os.environ.get("LCS_ALLOW_DEFAULT", "")):
            _log("no LCS_WEIGHTS_URI; LCS_ALLOW_DEFAULT set -> service loads its built-in default model")
            return
        _log("ERROR: no checkpoint at %s and no LCS_WEIGHTS_URI set." % TARGET)
        _log("Set LCS_WEIGHTS_URI=s3://bucket/key.tar.gz, or mount weights at %s," % TARGET)
        _log("or set LCS_ALLOW_DEFAULT=1 to serve the built-in stand-in.")
        sys.exit(2)

    is_tar = uri.endswith((".tar.gz", ".tgz", ".tar"))
    tmp = tempfile.mkdtemp(prefix="lcsw_")
    try:
        u = urlparse(uri)
        if u.scheme == "s3":
            bucket, path = u.netloc, u.path.lstrip("/")
            if uri.endswith("/") or not is_tar:
                _download_s3_prefix(bucket, path, tmp)
                _populate_from_dir(tmp)
            else:
                f = os.path.join(tmp, os.path.basename(path))
                _download_s3(bucket, path, f)
                ex = os.path.join(tmp, "x")
                os.makedirs(ex)
                _extract_tar(f, ex)
                _populate_from_dir(ex)
        elif u.scheme in ("http", "https"):
            f = os.path.join(tmp, os.path.basename(u.path) or "weights.tar.gz")
            _download_http(uri, f)
            ex = os.path.join(tmp, "x")
            os.makedirs(ex)
            _extract_tar(f, ex)
            _populate_from_dir(ex)
        elif u.scheme in ("file", ""):
            local = u.path if u.scheme == "file" else uri
            if os.path.isdir(local):
                _populate_from_dir(local)
            elif is_tar and os.path.isfile(local):
                ex = os.path.join(tmp, "x")
                os.makedirs(ex)
                _extract_tar(local, ex)
                _populate_from_dir(ex)
            else:
                _log("ERROR: unsupported local weights path %s" % local)
                sys.exit(2)
        else:
            _log("ERROR: unsupported URI scheme %r" % u.scheme)
            sys.exit(2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if not _has_ckpt(TARGET):
        _log("ERROR: checkpoint not materialized at %s" % TARGET)
        sys.exit(3)
    _log("checkpoint ready at %s" % TARGET)


if __name__ == "__main__":
    main()
