"""Self-contained loader for dataset nuclear_subsized_tensile (miner m2_materials_chem).

load()               -> (X, Y) from the local parquets
download_and_build() -> re-download the raw file(s) and rebuild the parquets
Run as a script to print shapes.
"""
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import re
import sys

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

SLUG = "nuclear_subsized_tensile"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "Tensile_Properties_of_Sub-sized_Specimens.xlsx": "https://archive.materialscloud.org/api/records/vywsz-wxn79/files/Tensile_Properties_of_Sub-sized_Specimens.xlsx/content"
}

TARGET_COLS = ["Yield Strength (MPa)", "Ultimate Tensile Strength (MPa)", "Uniform Elongation (%)", "Total Elongation (%)"]


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    expected = {}
    dj = HERE / "description.json"
    if dj.exists():
        expected = (json.loads(dj.read_text()).get("download_recipe") or {}).get("sha256") or {}
    paths = {}
    for name, url in URLS.items():
        p = RAW / name
        if not p.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/3 dataset-builder"})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            p.write_bytes(data)
        if isinstance(expected, dict) and name in expected and expected[name] != _sha256(p):
            print(f"WARNING: sha256 mismatch for {name}")
        paths[name] = p
    return paths


def _safe_zip_read(zpath, member):
    with zipfile.ZipFile(zpath) as z:
        return z.read(member)


def _make_Y(df):
    Y = df[TARGET_COLS].apply(pd.to_numeric, errors="coerce").astype(float)
    Y.columns = [f"target_{i}" for i in range(len(TARGET_COLS))]
    return Y.reset_index(drop=True)


def _build(paths):
    xlsx = paths["Tensile_Properties_of_Sub-sized_Specimens.xlsx"]
    d = pd.read_excel(xlsx, sheet_name="Tensile Data", header=1)
    d.columns = [str(c).strip() for c in d.columns]
    for c in TARGET_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d[TARGET_COLS].notna().sum(axis=1) >= 2]
    X = d.drop(columns=["Reference"] + TARGET_COLS)
    for c in X.columns:
        num = pd.to_numeric(X[c], errors="coerce")
        if num.notna().sum() >= 0.9 * X[c].notna().sum() and X[c].notna().sum() > 0:
            X[c] = num.astype(float)
        else:
            X[c] = X[c].astype("string")
    # groups: the source article of each row ("Reference" = ID into the sheet "References"); not a feature
    refs = pd.read_excel(xlsx, sheet_name="References")
    refs = dict(zip(refs["ID"].astype(int), refs["Reference"].astype(str).str.strip()))
    groups = pd.DataFrame({"reference_id": d["Reference"].astype(int).to_numpy()})
    groups["reference"] = groups["reference_id"].map(refs).astype("string")
    return X, _make_Y(d), groups


def download_and_build():
    paths = _fetch()
    X, Y, groups = _build(paths)
    X = X.reset_index(drop=True)
    Y = Y.reset_index(drop=True)
    X.to_parquet(HERE / "X.parquet", index=False)
    Y.to_parquet(HERE / "Y.parquet", index=False)
    groups.to_parquet(HERE / "groups.parquet", index=False)  # row-aligned with X and Y (same filter, no subsample)
    return X, Y


def load():
    return pd.read_parquet(HERE / "X.parquet"), pd.read_parquet(HERE / "Y.parquet")


def load_groups():
    """Columns reference_id (source article, ID of the sheet 'References') and reference (citation); same row order as X and Y."""
    return pd.read_parquet(HERE / "groups.parquet")


if __name__ == "__main__":
    if "--build" in sys.argv:
        X, Y = download_and_build()
    elif (HERE / "X.parquet").exists() and (HERE / "Y.parquet").exists():
        X, Y = load()
    else:
        X, Y = download_and_build()
    print("X", X.shape, "Y", Y.shape)
