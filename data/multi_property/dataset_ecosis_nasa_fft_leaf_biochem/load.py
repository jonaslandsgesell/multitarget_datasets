"""Self-contained loader for dataset_ecosis_nasa_fft_leaf_biochem (built by miner m4_env_agri_bio).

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

SLUG = "ecosis_nasa_fft_leaf_biochem"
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

import re
PKG = 'nasa-fft-project-leaf-reflectance-morphology-and-biochemistry-for-northern-temperate-forests'
URLS = [("https://ecosis.org/api/package/" + PKG + "/export?metadata=true", PKG + ".csv")]
TARGET_COLS = ['LMA_gDW_m2', 'LDMC_g_g', 'Cmass_perc', 'Nmass_perc']
DROP_COLS = ['SampleID', 'Sample_Name', 'Spectra_Name', 'Plot', 'Site', 'Site_Name', 'Location Name', 'State', 'Latitude', 'Longitude', 'Project', 'PI', 'Affiliation', 'Species', 'USDA Symbol', 'Common Name', 'Latin Genus', 'Latin Species', 'Age', 'Height_Age', 'Sample_Year', 'QC/rep flag columns', 'COMMENTS', 'LMA_gDW_cm2, SLA_cm2_gDW, SLA_m2_kgDW (unit transforms of LMA)', 'H2O_perc (=100*(1-LDMC)), EWT_gDW_cm2 (=LMA*(1/LDMC-1))', 'CNRatio (=Cmass/Nmass)', 'ADF/ADL/CELL fibre fractions and d15N (measured on <30% of samples)']
CAT_FEATS = ['Height']
NUM_FEATS = []
ROW_FILTER = None
PIVOT = None
SENTINEL = -9999
def build(paths):
    d = pd.read_csv(paths[PKG + ".csv"], low_memory=False)
    wl = [c for c in d.columns if re.fullmatch(r"[0-9.]+", str(c))]
    if SENTINEL is not None:
        meta = [c for c in d.columns if c not in wl]
        d[meta] = d[meta].replace(SENTINEL, np.nan)
    if ROW_FILTER:
        col, val = ROW_FILTER
        d = d[d[col].astype(str) == str(val)]
    for c in TARGET_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if PIVOT:
        key, typecol, a, b = PIVOT
        A = d[d[typecol].astype(str) == a].drop_duplicates(key).set_index(key)
        B = d[d[typecol].astype(str) == b].drop_duplicates(key).set_index(key).reindex(A.index)
        S = pd.concat([A[wl].add_prefix(a[:1].upper() + "_"), B[wl].add_prefix(b[:1].upper() + "_")], axis=1)
        base = A.reset_index()
        S = S.reset_index(drop=True)
    else:
        base = d.reset_index(drop=True)
        S = base[wl].add_prefix("R_")
    parts = []
    for c in CAT_FEATS:
        parts.append(pd.get_dummies(base[c].astype(str).str.strip(), prefix=c).astype("int8"))
    if NUM_FEATS:
        parts.append(base[NUM_FEATS].apply(pd.to_numeric, errors="coerce").astype(float))
    X = pd.concat(parts + [S.apply(pd.to_numeric, errors="coerce").astype(float)], axis=1)
    return X.reset_index(drop=True), base[TARGET_COLS].reset_index(drop=True)


def download_and_build():
    DL.mkdir(parents=True, exist_ok=True)
    paths, shas = {}, {}
    for url, fn in URLS:
        p = DL / fn
        if not p.exists():
            _fetch(url, p)
        paths[fn] = p
        shas[url] = _sha256(p)
    X, Yr = build(paths)
    Yr = Yr[TARGET_COLS].apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Yr.notna().any(axis=1).to_numpy()
    X, Yr = X.loc[keep], Yr.loc[keep]
    n_obs = len(X)
    capped = n_obs > 100000
    if capped:
        idx = np.sort(np.random.default_rng(0).choice(n_obs, 100000, replace=False))
        X, Yr = X.iloc[idx], Yr.iloc[idx]
    X = X.reset_index(drop=True)
    Y = Yr.reset_index(drop=True)
    Y.columns = [f"target_{i}" for i in range(Y.shape[1])]
    X.columns = [str(c) for c in X.columns]
    X.to_parquet(HERE / "X.parquet", index=False)
    Y.to_parquet(HERE / "Y.parquet", index=False)
    info = {"n_observations": n_obs, "size_capped": capped, "sha256": shas,
            "feature_cols": list(X.columns), "target_cols": TARGET_COLS, "drop_cols": DROP_COLS}
    return X, Y, info


def load():
    return pd.read_parquet(HERE / "X.parquet"), pd.read_parquet(HERE / "Y.parquet")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        X, Y, info = download_and_build()
        print("BUILDINFO " + json.dumps(info))
    else:
        if not (HERE / "X.parquet").exists():
            download_and_build()
        X, Y = load()
    print("X", X.shape, "Y", Y.shape)
