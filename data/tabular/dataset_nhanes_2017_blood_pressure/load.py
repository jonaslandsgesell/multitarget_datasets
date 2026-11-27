"""Self-contained loader for dataset nhanes_2017_blood_pressure.

NHANES 2017-2018 adults: mean systolic and diastolic blood pressure from demographics and body measures
Source: https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017
Imported from MT_ScoringBench_Datasets (entry 'nhanes/blood_pressure', commit a3fbbcb).

load(out_dir=None)               -> (X, Y) from X.parquet / Y.parquet next to this file (or in out_dir)
download_and_build(out_dir=None) -> downloads the source file(s) into <repo>/downloads/nhanes_2017_blood_pressure/ and builds the parquets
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
SLUG = "nhanes_2017_blood_pressure"
URLS = [
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt",
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.xpt",
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPX_J.xpt"
]
NAMES = ["0_2017_DEMO_J.xpt", "1_2017_BMX_J.xpt", "2_2017_BPX_J.xpt"]  # local file names of the downloads
TARGET_COLS = ["systolic_bp", "diastolic_bp"]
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


# ---------------------------------------------------------------- reading the source files
# CDC NHANES SAS transport (XPT) files, joined on the participant id SEQN per survey cycle; several cycles are
# stacked, and the cycle (first survey year) is kept in the column "cycle".
CYCLES = {'2017': ['DEMO_J', 'BMX_J', 'BPX_J']}


def read(paths):
    it = iter(paths)
    stacked = []
    for cycle, names in CYCLES.items():
        frames = [pd.read_sas(next(it), format="xport") for _ in names]
        stacked.append(functools.reduce(lambda left, right: left.merge(right, on="SEQN"), frames).assign(cycle=int(cycle)))
    return pd.concat(stacked, ignore_index=True)


# ---------------------------------------------------------------- preparation (MT_ScoringBench_Datasets tools/prepare/nhanes_blood_pressure.py)
# nhanes/blood_pressure: mean systolic and diastolic blood pressure of adults (NHANES 2017-2018).
#
# Targets are the means of the up to four auscultatory readings (a diastolic
# reading of 0 is a failed measurement). Features are demographics and body
# measures; NHANES codes 7/9 (refused / don't know) become missing.
import numpy as np
import pandas as pd


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "systolic_bp": df.filter(regex=r"^BPXSY\d$").mean(axis=1),
        "diastolic_bp": df.filter(regex=r"^BPXDI\d$").replace(0, np.nan).mean(axis=1),
        "age": df.RIDAGEYR, "male": (df.RIAGENDR == 1).astype(int),
        "education": df.DMDEDUC2.where(df.DMDEDUC2 <= 5), "income_poverty_ratio": df.INDFMPIR,
        "weight": df.BMXWT, "height": df.BMXHT, "bmi": df.BMXBMI, "waist": df.BMXWAIST,
    }).join(pd.get_dummies(df.RIDRETH3.astype(int), prefix="race", dtype=int))
    return out[df.RIDAGEYR >= 18].dropna(subset=["systolic_bp", "diastolic_bp"]).reset_index(drop=True)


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
