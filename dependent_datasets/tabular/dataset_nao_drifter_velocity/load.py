"""Self-contained loader for dataset nao_drifter_velocity (miner m5_prob_mogp).

load()               -> (X, Y) from the local parquet files
download_and_build() -> re-downloads the source file(s) and rebuilds X.parquet / Y.parquet
Run as a script to print the shapes (add --build to rebuild from source).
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

HERE = Path(__file__).resolve().parent
SLUG = "nao_drifter_velocity"
URLS = [
    "https://zenodo.org/api/records/5644972/files/daily_data_nao_drogue_zenado.h5/content"
]
DL_DIR = HERE.parents[2] / "downloads" / SLUG
CAP = 100000
SEED = 0


def _fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (dataset-builder)"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    dest.write_bytes(data)


def download():
    DL_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, url in enumerate(URLS):
        name = f"{i}_" + url.rstrip("/").split("/")[-1].split("?")[0][-80:]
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


def read_zip_member(zpath, member):
    """Read one member of a zip archive in memory (no extraction to disk)."""
    with zipfile.ZipFile(zpath) as z:
        return z.read(member)


def read_arff(text):
    """Minimal ARFF reader (numeric / nominal attributes, dense data). Returns DataFrame."""
    names, types, rows, in_data = [], [], [], False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        low = s.lower()
        if not in_data:
            if low.startswith("@attribute"):
                rest = s[len("@attribute"):].strip()
                if rest.startswith("'") or rest.startswith('"'):
                    q = rest[0]
                    end = rest.index(q, 1)
                    nm, tp = rest[1:end], rest[end + 1:].strip()
                else:
                    nm, tp = rest.split(None, 1)
                names.append(nm)
                types.append("nominal" if tp.startswith("{") else tp.lower())
            elif low.startswith("@data"):
                in_data = True
        else:
            rows.append([v.strip().strip("'\"") for v in s.split(",")])
    df = pd.DataFrame(rows, columns=names).replace("?", np.nan)
    for nm, tp in zip(names, types):
        if tp in ("numeric", "real", "integer"):
            df[nm] = pd.to_numeric(df[nm], errors="coerce")
    return df


# ---------------------------------------------------------------- dataset-specific parsing
def parse(paths):
    # pandas 'fixed'-format HDF5 written by pandas/PyTables; read the raw numeric blocks with h5py
    # (no pickle involved). h5py is required in addition to numpy/pandas for this one dataset.
    import h5py
    with h5py.File(paths[0], "r") as f:
        g = f["drifters"]
        cols = {}
        for i in range(4):
            items = [b.decode() for b in g[f"block{i}_items"][:]]
            vals = g[f"block{i}_values"][:]
            for j, nm in enumerate(items):
                cols[nm] = vals[:, j]
        order = [b.decode() for b in g["axis0"][:]]
    df = pd.DataFrame({c: cols[c] for c in order})
    Y = df[["u", "v"]].astype(float)
    X = df[["Tx", "Ty", "Wx", "Wy", "u_av", "v_av", "lon", "lat", "t"]].astype(float)
    groups = pd.DataFrame({"drifter": df["id"].astype(np.int64)})  # GDP drifter (buoy) id, not a feature
    return X, Y, groups

# ----------------------------------------------------------------------------------------


def download_and_build():
    paths = download()
    X, Y, groups = parse(paths)
    X = X.reset_index(drop=True)
    groups = groups.reset_index(drop=True)
    Y = Y.reset_index(drop=True).apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Y.notna().any(axis=1).to_numpy()
    X, Y = X.loc[keep].reset_index(drop=True), Y.loc[keep].reset_index(drop=True)
    groups = groups.loc[keep].reset_index(drop=True)
    target_cols = [str(c) for c in Y.columns]
    Y.columns = [f"target_{i}" for i in range(Y.shape[1])]
    X.columns = [str(c) for c in X.columns]
    n_obs = len(Y)
    capped = n_obs > CAP
    if capped:
        idx = np.sort(np.random.default_rng(SEED).choice(n_obs, CAP, replace=False))
        X, Y = X.iloc[idx].reset_index(drop=True), Y.iloc[idx].reset_index(drop=True)
        groups = groups.iloc[idx].reset_index(drop=True)  # same subsample as X and Y
    X.to_parquet(HERE / "X.parquet", index=False)
    Y.to_parquet(HERE / "Y.parquet", index=False)
    groups.to_parquet(HERE / "groups.parquet", index=False)  # row-aligned with X and Y
    info = {"n_observations": n_obs, "size_capped": capped, "target_cols": target_cols,
            "feature_cols": list(X.columns), "sha256": [sha256(p) for p in paths]}
    return X, Y, info


def load():
    return pd.read_parquet(HERE / "X.parquet"), pd.read_parquet(HERE / "Y.parquet")


def load_groups():
    """Column drifter (GDP buoy id); same row order as X and Y."""
    return pd.read_parquet(HERE / "groups.parquet")


if __name__ == "__main__":
    if "--build" in sys.argv:
        X, Y, info = download_and_build()
        (HERE / "_build_info.json").write_text(json.dumps(info))
    X, Y = load()
    print("X", X.shape, "Y", Y.shape)
