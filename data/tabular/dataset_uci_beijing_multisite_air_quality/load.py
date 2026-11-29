"""Self-contained loader for dataset uci_beijing_multisite_air_quality.

Beijing multi-site air quality: six pollutants (hourly, 12 stations, 2013-2017)
Source: https://archive.ics.uci.edu/dataset/501
Imported from MT_ScoringBench_Datasets (entry 'uci/beijing_air_quality', commit a3fbbcb).

load(out_dir=None)               -> (X, Y) from X.parquet / Y.parquet next to this file (or in out_dir)
download_and_build(out_dir=None) -> downloads the source file(s) into <repo>/downloads/uci_beijing_multisite_air_quality/ and builds the parquets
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
SLUG = "uci_beijing_multisite_air_quality"
URLS = [
    "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
]
NAMES = ["0_beijing+multi+site+air+quality+data.zip"]  # local file names of the downloads
TARGET_COLS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
FEATURE_COLS = None  # None: every column that is neither a target nor in DROP_COLS
DROP_COLS = ["No"]
REDISTRIBUTION = "full"
DL_DIR = HERE.parents[2] / "downloads" / SLUG
SIZE_CAP = 100000
CAP_SEED = 0
WEEK0 = pd.Timestamp("2013-03-01")  # first day of the series (a Friday): week k = days k*7 .. k*7+6 after it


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
MEMBERS = ['PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Aotizhongxin_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Changping_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Dingling_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Dongsi_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Guanyuan_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Gucheng_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Huairou_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Nongzhanguan_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Shunyi_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Tiantan_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Wanliu_20130301-20170228.csv', 'PRSA2017_Data_20130301-20170228.zip/PRSA_Data_20130301-20170228/PRSA_Data_Wanshouxigong_20130301-20170228.csv']  # zip members to read and concatenate (None: the downloaded file itself)
FILE_COLUMN = None  # column that keeps the member name (None: not kept)
READ = {}  # keyword arguments of the pandas reader (for .mat: matrix key and column names)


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


# ---------------------------------------------------------------- preparation (MT_ScoringBench_Datasets tools/prepare/beijing_air_quality.py)
# uci/beijing_air_quality: wind direction as sin/cos, station as one-hot feature.
import numpy as np
import pandas as pd

COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    angle = np.radians(df.pop("wd").map({d: 22.5 * i for i, d in enumerate(COMPASS)}).astype(float))
    station = pd.get_dummies(df.pop("station"), prefix="station", dtype=int)
    return df.assign(wd_sin=np.sin(angle), wd_cos=np.cos(angle)).join(station)


# ---------------------------------------------------------------- targets / features
def parse(paths):
    df = prepare(read(paths))
    df.columns = [str(c) for c in df.columns]
    # as in CoCoNet (load_beijing_aq_6d): only rows with all six targets (420,768 -> 383,980)
    df = df.dropna(subset=TARGET_COLS).reset_index(drop=True)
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
    # groups: calendar week of the hour, derived from the features year, month, day (all 12 stations share the clock)
    date = pd.to_datetime(X[["year", "month", "day"]].astype(int))
    groups = pd.DataFrame({"week": ((date - WEEK0).dt.days // 7).astype(int), "date": date.dt.strftime("%Y-%m-%d"),
                           "hour": X["hour"].astype(int)})
    target_cols = [str(c) for c in Y.columns]
    Y.columns = [f"target_{i}" for i in range(Y.shape[1])]
    X.columns = [str(c) for c in X.columns]
    n_obs = len(Y)
    capped = n_obs > SIZE_CAP
    if capped:
        idx = np.sort(np.random.default_rng(CAP_SEED).choice(n_obs, SIZE_CAP, replace=False))
        X, Y = X.iloc[idx].reset_index(drop=True), Y.iloc[idx].reset_index(drop=True)
        groups = groups.iloc[idx].reset_index(drop=True)  # same subsample as X and Y
    X.to_parquet(out / "X.parquet", index=False)
    Y.to_parquet(out / "Y.parquet", index=False)
    groups.to_parquet(out / "groups.parquet", index=False)  # row-aligned with X and Y
    info = {"n_observations": n_obs, "size_capped": capped, "target_cols": target_cols,
            "feature_cols": list(X.columns), "sha256": {p.name: sha256(p) for p in paths}}
    return X, Y, info


def load(out_dir=None):
    d = Path(out_dir) if out_dir else HERE
    return pd.read_parquet(d / "X.parquet"), pd.read_parquet(d / "Y.parquet")


def load_groups(out_dir=None):
    """Columns week (7-day blocks from Friday 2013-03-01, 0..208), date, hour; same row order as X and Y."""
    d = Path(out_dir) if out_dir else HERE
    return pd.read_parquet(d / "groups.parquet")


if __name__ == "__main__":
    if "--build" in sys.argv:
        X, Y, info = download_and_build()
        (HERE / "_build_info.json").write_text(json.dumps(info))
    X, Y = load()
    print("X", X.shape, "Y", Y.shape)
