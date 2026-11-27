"""Self-contained loader for dataset uci_porto_taxi_destination.

Porto taxi trips 2013-2014: destination (last GPS point) from pickup point, time and call type
Source: https://archive.ics.uci.edu/dataset/339
Imported from MT_ScoringBench_Datasets (entry 'uci/porto_taxi', commit a3fbbcb).

load(out_dir=None)               -> (X, Y) from X.parquet / Y.parquet next to this file (or in out_dir)
download_and_build(out_dir=None) -> downloads the source file(s) into <repo>/downloads/uci_porto_taxi_destination/ and builds the parquets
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
SLUG = "uci_porto_taxi_destination"
URLS = [
    "https://archive.ics.uci.edu/static/public/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015.zip"
]
NAMES = ["0_taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015.zip"]  # local file names of the downloads
TARGET_COLS = ["dropoff_lat", "dropoff_lon"]
FEATURE_COLS = None  # None: every column that is neither a target nor in DROP_COLS
DROP_COLS = []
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
FORMAT = 'csv'  # csv | xlsx | mat | arff
MEMBERS = ['train.csv.zip/train.csv']  # zip members to read and concatenate (None: the downloaded file itself)
FILE_COLUMN = None  # column that keeps the member name (None: not kept)
READ = {'usecols': ['CALL_TYPE', 'TIMESTAMP', 'MISSING_DATA', 'POLYLINE']}  # keyword arguments of the pandas reader (for .mat: matrix key and column names)


def read_member(archive, name):
    """A zip member, read in memory; "inner.zip/member.csv" reads from a zip inside the zip."""
    if ".zip/" in name:
        inner, rest = name.split(".zip/", 1)
        return read_member(zipfile.ZipFile(io.BytesIO(archive.read(inner + ".zip"))), rest)
    return archive.read(name)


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


def read_table(content):
    if FORMAT == "arff":
        return read_arff(content.decode("utf-8", errors="replace"))
    if FORMAT == "mat":
        from scipy.io import loadmat
        return pd.DataFrame(loadmat(io.BytesIO(content))[READ["key"]], columns=READ["names"])
    if FORMAT == "xlsx":
        return pd.read_excel(io.BytesIO(content), **READ)
    return pd.read_csv(io.BytesIO(content), **READ)


def read(paths):
    if MEMBERS is None:
        return read_table(paths[0].read_bytes())
    frames = []
    with zipfile.ZipFile(paths[0]) as z:
        for m in MEMBERS:
            frame = read_table(read_member(z, m))
            if FILE_COLUMN:
                frame[FILE_COLUMN] = m
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- preparation (MT_ScoringBench_Datasets tools/prepare/porto_taxi.py)
# uci/porto_taxi: trip destination (last GPS point) from pickup point, time and call type.
#
# POLYLINE holds one GPS point every 15 s; its first point is the pickup, its last
# the destination (the target of the ECML/PKDD 2015 challenge). Trips with
# missing GPS data, fewer than two points or points outside the Porto region are
# removed. 600k trips are sampled before parsing (tools/download.py keeps 500k).
import json

import pandas as pd

N_ROWS, SEED = 600_000, 0
LAT, LON = (40.5, 41.8), (-9.0, -7.8)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.MISSING_DATA.astype(str) == "False"]
    df = df.sample(n=min(N_ROWS, len(df)), random_state=SEED)
    points = df.POLYLINE.map(json.loads)
    df, points = df[points.map(len) >= 2], points[points.map(len) >= 2]
    time = pd.to_datetime(df.TIMESTAMP, unit="s")
    out = pd.DataFrame({
        "dropoff_lat": points.map(lambda p: p[-1][1]), "dropoff_lon": points.map(lambda p: p[-1][0]),
        "pickup_lat": points.map(lambda p: p[0][1]), "pickup_lon": points.map(lambda p: p[0][0]),
        "month": time.dt.month, "weekday": time.dt.weekday, "hour": time.dt.hour + time.dt.minute / 60,
    }).join(pd.get_dummies(df.CALL_TYPE, prefix="call", dtype=int))
    inside = (out.dropoff_lat.between(*LAT) & out.pickup_lat.between(*LAT)
              & out.dropoff_lon.between(*LON) & out.pickup_lon.between(*LON))
    return out[inside].reset_index(drop=True)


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
