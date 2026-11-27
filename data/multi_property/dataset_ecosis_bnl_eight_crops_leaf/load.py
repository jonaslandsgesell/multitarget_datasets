"""Self-contained loader for dataset_ecosis_bnl_eight_crops_leaf (built by miner m4_env_agri_bio).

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

SLUG = "ecosis_bnl_eight_crops_leaf"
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

PKG = 'leaf-spectra--structural-and-biochemical-leaf-traits-of-eight-crop-species'
URLS = [("https://ecosis.org/api/package/" + PKG + "/export?metadata=true", PKG + ".csv")]
TARGET_COLS = ['C_pc_dry', 'N_pc_dry', 'LMA_g_m2', 'H2O_pc', 'starch_nmol_Glc_mg_DW', 'sucrose_nmol_Glc_mg_DW', 'glucose_nmol_Glc_mg_DW', 'fructose_nmol_Glc_mg_DW', 'protein_ug_mg_DW', 'aa_nmol_mg_DW', 'nitrate_nmol_mg_DW']
DROP_COLS = ['(per-area *_m2, per-fresh-mass *_fr, per-extract *_extract, C_N ratios, DW_FW, H20_g_m2, cryo_mass_mg: alternative expressions/derivations of the same measurements)', 'sample_id', 'pot_size', 'manipulations', '(taxonomy metadata)']
EXTRA_FEATS = []
PIVOT_RT = False
ROW_FILTER = None
SENTINEL = None
import re
def build(paths):
    d = pd.read_csv(paths[PKG + ".csv"], low_memory=False)
    wl = [c for c in d.columns if re.fullmatch(r"[0-9.]+", str(c))]
    meta = [c for c in d.columns if c not in wl]
    if SENTINEL is not None:
        d[meta] = d[meta].replace(SENTINEL, np.nan)
    for c in TARGET_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if ROW_FILTER:
        col, val = ROW_FILTER
        d = d[d[col] == val]
    if PIVOT_RT:
        r = d[d["Measurement_type"] == "reflectance"].set_index("Sample_#")
        t = d[d["Measurement_type"] == "transmittance"].set_index("Sample_#")
        XR = r[wl].add_prefix("R_")
        XT = t[wl].add_prefix("T_").reindex(r.index)
        X = pd.concat([XR, XT], axis=1)
        Y = r[TARGET_COLS]
    else:
        X = pd.concat([d[list(EXTRA_FEATS)], d[wl].add_prefix("R_")], axis=1)
        Y = d[TARGET_COLS]
    X = X.apply(pd.to_numeric, errors="coerce") if not EXTRA_FEATS else X
    return X.reset_index(drop=True), Y.reset_index(drop=True)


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
