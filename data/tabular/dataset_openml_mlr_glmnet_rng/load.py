"""Self-contained loader for dataset openml_mlr_glmnet_rng.

mlr glmnet random configurations: misclassification error and log-loss on OpenML tasks
Source: https://www.openml.org/d/42455
Imported from MT_ScoringBench_Datasets (entry 'openml/mlr_glmnet_rng', commit a3fbbcb).

load(out_dir=None)               -> (X, Y) from X.parquet / Y.parquet next to this file (or in out_dir)
download_and_build(out_dir=None) -> downloads the source file(s) into <repo>/downloads/openml_mlr_glmnet_rng/ and builds the parquets
Run as a script to print the shapes (add --build to rebuild from source).
Needs numpy, pandas, pyarrow.
"""
import functools
import hashlib
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import re

# --- resilient downloads (added for reproducibility): retries with backoff on timeouts/5xx, and CRAN current<->Archive fallback ---
import time as _time
import urllib.error as _uerr
import urllib.request as _ur
_orig_urlopen = _ur.urlopen


def _cran_alt(url):
    m = re.match(r"(https?://cran\.r-project\.org/src/contrib)/Archive/[^/]+/([^/]+)$", url)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    m = re.match(r"(https?://cran\.r-project\.org/src/contrib)/([^/]+\.tar\.gz)$", url)
    if m:
        pkg = m.group(2).split("_")[0]
        return f"{m.group(1)}/Archive/{pkg}/{m.group(2)}"
    return None


def _resilient_urlopen(req, *args, **kwargs):
    url = getattr(req, "full_url", req)
    headers = dict(getattr(req, "headers", {}) or {})
    cands = [url] + ([a] if (a := _cran_alt(url)) else [])
    last = None
    for cand in cands:
        for attempt in range(6):
            try:
                return _orig_urlopen(_ur.Request(cand, headers=headers), *args, **kwargs)
            except _uerr.HTTPError as e:
                last = e
                if e.code == 404 or e.code in (401, 403):
                    break  # try the alternative URL, retrying will not help
                _time.sleep(min(60, 5 * 2 ** attempt))
            except (_uerr.URLError, TimeoutError, ConnectionError) as e:
                last = e
                _time.sleep(min(60, 5 * 2 ** attempt))
    raise last


_ur.urlopen = _resilient_urlopen

HERE = Path(__file__).resolve().parent
SLUG = "openml_mlr_glmnet_rng"
URLS = [
    "https://data.openml.org/datasets/0004/42455/dataset_42455.pq"
]
NAMES = ["dataset_42455.pq"]  # local file names of the downloads
TARGET_COLS = ["perf.mmce", "perf.logloss"]
FEATURE_COLS = None  # None: every column that is neither a target nor in DROP_COLS
DROP_COLS = ["dataset", "learner", "traintime", "predicttime"]  # 1:1 with task_id; constant; run times measured with the targets
REDISTRIBUTION = "full"
DL_DIR = HERE.parents[2] / "downloads" / SLUG
SIZE_CAP = 100000
CAP_SEED = 0


def _fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (dataset-builder)"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
        size = r.headers.get("Content-Length")
    got = tmp.stat().st_size
    if size is not None and got != int(size):  # connection dropped: do not keep a truncated file
        tmp.unlink()
        raise IOError(f"incomplete download of {url}: {got} of {size} bytes")
    tmp.replace(dest)


def download():
    DL_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for url, name in zip(URLS, NAMES):
        p = DL_DIR / name
        if not p.exists() or p.stat().st_size == 0:
            _fetch(url, p)
        paths.append(p)
    return paths


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- reading the source file
# OpenML dataset 42455 (version 1): the parquet file of the OpenML server; the row-id / ignore
# attributes are left out, as openml-python's get_data() does.
LEAVE_OUT = []


def read(paths):
    df = pd.read_parquet(paths[0])
    return df.drop(columns=[c for c in LEAVE_OUT if c in df.columns])


# ---------------------------------------------------------------- targets / features
def parse(paths):
    df = read(paths)
    df.columns = [str(c) for c in df.columns]
    df = df[df[TARGET_COLS].notna().any(axis=1)]  # before the categories are built: no levels without rows
    Y = df[TARGET_COLS]
    X = df[FEATURE_COLS] if FEATURE_COLS is not None else df.drop(columns=TARGET_COLS + DROP_COLS)
    # the OpenML task id is a category, not a number (string levels: parquet keeps them as category)
    X = X.assign(task_id=X["task_id"].astype(int).astype(str).astype("category"))
    return X, Y


def download_and_build(out_dir=None):
    out = Path(out_dir) if out_dir else HERE
    out.mkdir(parents=True, exist_ok=True)
    paths = download()
    X, Y = parse(paths)
    X = X.reset_index(drop=True)
    Y = Y.reset_index(drop=True).apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Y.notna().any(axis=1).to_numpy()
    X, Y = X.loc[keep].reset_index(drop=True), Y.loc[keep].reset_index(drop=True)
    target_cols = [str(c) for c in Y.columns]
    Y.columns = [f"target_{i}" for i in range(Y.shape[1])]
    X.columns = [str(c) for c in X.columns]
    n_obs = len(Y)
    capped = n_obs > SIZE_CAP
    if capped:
        idx = np.sort(np.random.default_rng(CAP_SEED).choice(n_obs, SIZE_CAP, replace=False))
        X, Y = X.iloc[idx].reset_index(drop=True), Y.iloc[idx].reset_index(drop=True)
    X.to_parquet(out / "X.parquet", index=False)
    Y.to_parquet(out / "Y.parquet", index=False)
    info = {"n_observations": n_obs, "size_capped": capped, "target_cols": target_cols,
            "feature_cols": list(X.columns), "sha256": {p.name: sha256(p) for p in paths}}
    return X, Y, info


def load(out_dir=None):
    d = Path(out_dir) if out_dir else HERE
    return pd.read_parquet(d / "X.parquet"), pd.read_parquet(d / "Y.parquet")


if __name__ == "__main__":
    if "--build" in sys.argv:
        X, Y, info = download_and_build()
        (HERE / "_build_info.json").write_text(json.dumps(info))
    X, Y = load()
    print("X", X.shape, "Y", Y.shape)
