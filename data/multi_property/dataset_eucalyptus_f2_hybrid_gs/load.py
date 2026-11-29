"""Self-contained loader for dataset_eucalyptus_f2_hybrid_gs (built by miner m4_env_agri_bio).

load() -> (X, Y) from local parquets; download_and_build() re-downloads and rebuilds.
Uses only stdlib + numpy/pandas/pyarrow.
"""
import hashlib
import io
import json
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

SLUG = "eucalyptus_f2_hybrid_gs"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DL = ROOT / "downloads" / SLUG


def _fetch(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (dataset-builder)"})
    with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _zip_read(zpath, member):
    """Read one member of a zip into memory (no extraction to disk)."""
    with zipfile.ZipFile(zpath) as z:
        return z.read(member)

B = "https://zenodo.org/api/records/5006496/files/"
URLS = [(B + "Phenotypic_data.txt/content", "Phenotypic_data.txt"), (B + "SNP_Data.txt/content", "SNP_Data.txt")]
TARGET_COLS = ["MAI", "BWD", "SPY"]
DROP_COLS = ["id (join key)", "male", "female", "family", "block", "landscape", "soil", "spacing (site descriptors, collinear with tph)"]
def build(paths):
    p = pd.read_csv(paths["Phenotypic_data.txt"], sep=r"\s+")
    G = pd.read_csv(paths["SNP_Data.txt"], sep=r"\s+")
    G.index = G.index.astype(int)
    p = p[p["id"].astype(int).isin(G.index)].reset_index(drop=True)
    site = pd.get_dummies(p["tph"].astype(str), prefix="tph").astype("int8")
    M = G.loc[p["id"].astype(int).to_numpy()].reset_index(drop=True).astype("int8")
    X = pd.concat([site, p[["age"]].astype(float), M], axis=1)
    # groups: full-sib family of each tree (pedigree columns of the phenotype file), trial and block; not features
    groups = pd.DataFrame({"family": p["family"].astype(str), "male": p["male"].astype(int), "female": p["female"].astype(int),
                           "trial": p["tph"].astype(str), "block": p["block"].astype(str)})
    groups[["family", "trial", "block"]] = groups[["family", "trial", "block"]].astype("string")
    return X, p[TARGET_COLS], groups


def download_and_build():
    DL.mkdir(parents=True, exist_ok=True)
    paths, shas = {}, {}
    for url, fn in URLS:
        p = DL / fn
        if not p.exists():
            _fetch(url, p)
        paths[fn] = p
        shas[url] = _sha256(p)
    X, Yr, groups = build(paths)
    Yr = Yr[TARGET_COLS].apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Yr.notna().any(axis=1).to_numpy()
    X, Yr, groups = X.loc[keep], Yr.loc[keep], groups.loc[keep]
    n_obs = len(X)
    capped = n_obs > 100000
    if capped:
        idx = np.sort(np.random.default_rng(0).choice(n_obs, 100000, replace=False))
        X, Yr, groups = X.iloc[idx], Yr.iloc[idx], groups.iloc[idx]
    X = X.reset_index(drop=True)
    Y = Yr.reset_index(drop=True)
    groups = groups.reset_index(drop=True)
    Y.columns = [f"target_{i}" for i in range(Y.shape[1])]
    X.columns = [str(c) for c in X.columns]
    X.to_parquet(HERE / "X.parquet", index=False)
    Y.to_parquet(HERE / "Y.parquet", index=False)
    groups.to_parquet(HERE / "groups.parquet", index=False)  # row-aligned with X and Y
    info = {"n_observations": n_obs, "size_capped": capped, "sha256": shas,
            "feature_cols": list(X.columns), "target_cols": TARGET_COLS, "drop_cols": DROP_COLS}
    return X, Y, info


def load():
    return pd.read_parquet(HERE / "X.parquet"), pd.read_parquet(HERE / "Y.parquet")


def load_groups():
    """Columns family (full-sib family), male, female (parent ids), trial (tph), block; same row order as X and Y."""
    return pd.read_parquet(HERE / "groups.parquet")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        X, Y, info = download_and_build()
        print("BUILDINFO " + json.dumps(info))
    else:
        if not (HERE / "X.parquet").exists():
            download_and_build()
        X, Y = load()
    print("X", X.shape, "Y", Y.shape)
