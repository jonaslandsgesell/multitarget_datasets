"""Self-contained loader for dataset ucsb_thermoelectrics_s_sigma_kappa.

UCSB experimental thermoelectrics: Seebeck coefficient, electrical and thermal conductivity
Source: https://hackingmaterials.lbl.gov/matminer/dataset_summary.html
Imported from MT_ScoringBench_Datasets (entry 'matminer/ucsb_thermoelectrics', commit a3fbbcb).
Recipe-only dataset: the licence does not allow shipping the data, so this folder has no parquets;
multitarget_datasets.load() builds them from the source into MTD_CACHE_DIR on first use.

load(out_dir=None)               -> (X, Y) from X.parquet / Y.parquet next to this file (or in out_dir)
download_and_build(out_dir=None) -> downloads the source file(s) into <repo>/downloads/ucsb_thermoelectrics_s_sigma_kappa/ and builds the parquets
Run as a script to print the shapes (add --build to rebuild from source).
Needs numpy, pandas, pyarrow; matminer, pymatgen.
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
SLUG = "ucsb_thermoelectrics_s_sigma_kappa"
URLS = [
    "https://ndownloader.figshare.com/files/28333845"
]
NAMES = ["ucsb_thermoelectrics.json.gz"]  # local file names of the downloads
TARGET_COLS = ["S [muV/K]", "sigma [S/cm]", "kappa [W/mK]"]
FEATURE_COLS = None  # None: every column that is neither a target nor in DROP_COLS
DROP_COLS = []
REDISTRIBUTION = "recipe_only"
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
# matminer dataset "ucsb_thermoelectrics" (json.gz as published by matminer on figshare), read with matminer's own reader.
def read(paths):
    from matminer.utils.io import load_dataframe_from_json
    return load_dataframe_from_json(str(paths[0]), pbar=False)


# ---------------------------------------------------------------- preparation (MT_ScoringBench_Datasets tools/prepare/ucsb_thermoelectrics.py)
# matminer/ucsb_thermoelectrics: Seebeck coefficient, electrical and thermal conductivity.
#
# Features: temperature, crystallinity and Magpie composition statistics.
# rho = 1/sigma, PF = S^2 sigma and zT = PF T / kappa are functions of the
# targets and are not used.
import pandas as pd

TARGETS = ["S [muV/K]", "sigma [S/cm]", "kappa [W/mK]"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    from matminer.featurizers.composition import ElementProperty
    from pymatgen.core import Composition

    df = df.dropna(subset=TARGETS + ["T [K]"]).reset_index(drop=True)
    magpie = ElementProperty.from_preset("magpie")
    features = pd.DataFrame([magpie.featurize(Composition(c)) for c in df.composition],
                            columns=magpie.feature_labels())
    crystallinity = pd.get_dummies(df.crystallinity, prefix="crystallinity", dtype=int)
    return df[TARGETS + ["T [K]"]].join(crystallinity).join(features)


# ---------------------------------------------------------------- targets / features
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
