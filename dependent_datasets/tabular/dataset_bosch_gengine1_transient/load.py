"""Self-contained loader for dataset bosch_gengine1_transient.

Bosch gengine1: 10 Hz time series of a gasoline engine on transient test runs; one row per time step,
5 engine inputs, 8 measured emission and temperature outputs. Rows are NOT i.i.d.: split by measurement.
Source: https://github.com/boschresearch/Bosch-Engine-Datasets (folder gengine1/)

Besides X / Y, download_and_build() writes split.parquet (the creators' train / test measurements) and
groups.parquet (measurement id and time step t within the measurement), row-aligned with X and Y.

load(out_dir=None)               -> (X, Y) from X.parquet / Y.parquet next to this file (or in out_dir)
download_and_build(out_dir=None) -> downloads the source file(s) into <repo>/downloads/<slug>/ and builds the parquets
Run as a script to print the shapes (add --build to rebuild from source).
Needs numpy, pandas, pyarrow.

Only the block marked EDIT needs changes: URLS / NAMES, TARGET_COLS / FEATURE_COLS / DROP_COLS, REDISTRIBUTION,
and read() / prepare(). Everything below that block is the same for every dataset (see CONTRIBUTING.md).
"""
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
DL_DIR = HERE.parents[2] / "downloads" / HERE.name[len("dataset_"):]
SIZE_CAP = 100000  # more rows: random subsample of SIZE_CAP rows (seed CAP_SEED), size_capped = true
CAP_SEED = 0

# ================================================================ EDIT ==========================================
TRAIN_IDS = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]  # README: "We used the measurements [...] for training"
TEST_IDS = [53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65]  # README: "[...] and the measurements [...] for testing"
NAMES = [f"raw_{i:06d}_measurement_000000.csv" for i in TRAIN_IDS + TEST_IDS]
URLS = ["https://raw.githubusercontent.com/boschresearch/Bosch-Engine-Datasets/16d1bae048f5aa9459a5d1f98c695a05ba63c032/gengine1/" + n for n in NAMES]
# The csv files have no header; the names are the README's lists of inputs and outputs, verbatim (typos included)
FEATURE_COLS = ['Speed', 'Load', 'Lambda', 'Ignition Angle', 'Fuel Cutoff']
TARGET_COLS = ['Particle Numbers', 'CO', 'CO2', 'HC', 'Nox', 'O2', 'Temperatue (Exhaus Manifold)', 'Temperate (Catalyst 1)']
DROP_COLS = []
REDISTRIBUTION = "full"
SIDE = None  # split / measurement / t of every row, set by read()


def read(paths):
    """Concatenate the measurements in NAMES order; record each row's measurement id, time step and split."""
    global SIDE
    frames, side = [], []
    for p in paths:
        d = pd.read_csv(p, header=None, names=FEATURE_COLS + TARGET_COLS)
        m = int(re.match(r"raw_(\d+)_", p.name).group(1))
        frames.append(d)
        side.append(pd.DataFrame({"split": "train" if m in TRAIN_IDS else "test", "measurement": m, "t": np.arange(len(d))}))
    SIDE = pd.concat(side, ignore_index=True)
    return pd.concat(frames, ignore_index=True)


def prepare(df):
    return df
# ================================================================================================================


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


def parse(paths):
    df = prepare(read(paths))
    df.columns = [str(c) for c in df.columns]
    Y = df[TARGET_COLS]
    X = df[FEATURE_COLS] if FEATURE_COLS is not None else df.drop(columns=TARGET_COLS + DROP_COLS)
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
    side = SIDE.loc[keep].reset_index(drop=True)
    capped = n_obs > SIZE_CAP
    if capped:
        idx = np.sort(np.random.default_rng(CAP_SEED).choice(n_obs, SIZE_CAP, replace=False))
        X, Y = X.iloc[idx].reset_index(drop=True), Y.iloc[idx].reset_index(drop=True)
        side = side.iloc[idx].reset_index(drop=True)
    X.to_parquet(out / "X.parquet", index=False)
    Y.to_parquet(out / "Y.parquet", index=False)
    side[["split"]].to_parquet(out / "split.parquet", index=False)
    side[["measurement", "t"]].to_parquet(out / "groups.parquet", index=False)
    info = {"n_observations": n_obs, "size_capped": capped, "target_cols": target_cols,
            "feature_cols": list(X.columns), "sha256": {p.name: sha256(p) for p in paths}}
    return X, Y, info


def load(out_dir=None):
    d = Path(out_dir) if out_dir else HERE
    return pd.read_parquet(d / "X.parquet"), pd.read_parquet(d / "Y.parquet")


if __name__ == "__main__":
    if "--build" in sys.argv:
        X, Y, info = download_and_build()
        (HERE / "_build_info.json").write_text(json.dumps(info, indent=1))
        print("build info (copy into description.json):", json.dumps(info)[:300], "...")
    X, Y = load()
    print("X", X.shape, "Y", Y.shape)
