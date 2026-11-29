"""Self-contained loader for dataset uci_ujiindoorloc (miner m5_prob_mogp).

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
SLUG = "uci_ujiindoorloc"
URLS = [
    "https://archive.ics.uci.edu/static/public/310/ujiindoorloc.zip"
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
    parts, sp = [], []
    for m, part in [("UJIndoorLoc/trainingData.csv", "train"), ("UJIndoorLoc/validationData.csv", "test")]:
        parts.append(pd.read_csv(io.BytesIO(read_zip_member(paths[0], m))))
        sp.append(pd.DataFrame({"file": m.split("/")[-1], "split": part}, index=range(len(parts[-1]))))
    df = pd.concat(parts, ignore_index=True)
    # creators' split: trainingData.csv = training/reference, validationData.csv = validation/test (stored as test)
    split = pd.concat(sp, ignore_index=True)
    Y = df[["LONGITUDE", "LATITUDE"]].astype(float)
    wap = [c for c in df.columns if c.startswith("WAP")]
    X = df[wap].astype(float).replace(100.0, np.nan)  # +100 = WAP not detected (documented sentinel)
    # drop WAPs detected in < 30 of 21048 scans (55 are never detected; near-empty columns carry no signal)
    X = X.loc[:, X.notna().sum() >= 30]
    return X, Y, split

# ----------------------------------------------------------------------------------------


def download_and_build():
    paths = download()
    X, Y, split = parse(paths)
    X = X.reset_index(drop=True)
    Y = Y.reset_index(drop=True).apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Y.notna().any(axis=1).to_numpy()
    X, Y = X.loc[keep].reset_index(drop=True), Y.loc[keep].reset_index(drop=True)
    split = split.reset_index(drop=True).loc[keep].reset_index(drop=True)
    target_cols = [str(c) for c in Y.columns]
    Y.columns = [f"target_{i}" for i in range(Y.shape[1])]
    X.columns = [str(c) for c in X.columns]
    n_obs = len(Y)
    capped = n_obs > CAP
    if capped:
        idx = np.sort(np.random.default_rng(SEED).choice(n_obs, CAP, replace=False))
        X, Y = X.iloc[idx].reset_index(drop=True), Y.iloc[idx].reset_index(drop=True)
        split = split.iloc[idx].reset_index(drop=True)
    X.to_parquet(HERE / "X.parquet", index=False)
    Y.to_parquet(HERE / "Y.parquet", index=False)
    split.to_parquet(HERE / "split.parquet", index=False)  # row-aligned with X and Y
    info = {"n_observations": n_obs, "size_capped": capped, "target_cols": target_cols,
            "feature_cols": list(X.columns), "sha256": [sha256(p) for p in paths]}
    return X, Y, info


def load():
    return pd.read_parquet(HERE / "X.parquet"), pd.read_parquet(HERE / "Y.parquet")


def load_split():
    """Columns file (source csv), split (train = trainingData.csv, test = validationData.csv); same row order as X and Y."""
    return pd.read_parquet(HERE / "split.parquet")


if __name__ == "__main__":
    if "--build" in sys.argv:
        X, Y, info = download_and_build()
        (HERE / "_build_info.json").write_text(json.dumps(info))
    X, Y = load()
    print("X", X.shape, "Y", Y.shape)
