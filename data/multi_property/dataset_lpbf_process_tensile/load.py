"""Self-contained loader for dataset lpbf_process_tensile (miner m2_materials_chem).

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

SLUG = "lpbf_process_tensile"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "Process Parameters and Properties LPBF v1.1.xlsx": "https://zenodo.org/api/records/6514897/files/Process%20Parameters%20and%20Properties%20LPBF%20v1.1.xlsx/content"
}

TARGET_COLS = ["Yield strength (MPa)", "Ultimate tensile strength (MPa)", "Enlongation (%)"]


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
    d = pd.read_excel(paths["Process Parameters and Properties LPBF v1.1.xlsx"], header=1)
    d.columns = [str(c).replace("\n", " ").strip() for c in d.columns]
    tg = TARGET_COLS
    for c in tg:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=tg, how="all")
    num = ["Laser power (W)", "Laser speed (mm/s)", "Layer thickness (um)", "Hatch spacing (um)", "Beam size (um)",
           "layer rotation (degree)", "Build plate temperature (°C)", "Linear energy density (J/m)",
           "Area energy density (J/mm2)", "Volumetric energy density (J/mm3)", "Temperature (°C)", "Time (Hrs)",
           "Pressure (bar)", "Temperature 2 (°C)", "Time 2 (Hrs)", "Temperature 3 (°C)", "Time 3 (Hrs)"]
    X = pd.DataFrame(index=d.index)
    X["Material"] = d["Material"].astype(str)
    X["Manufacturer"] = d["Manufacturer"].astype(str)
    X["Scanning strategy"] = d["Scanning strategy"].astype(str)
    for c in num:
        X[c] = pd.to_numeric(d[c], errors="coerce")
    X["Heat treated"] = d["Treated (HIP/Y/N)"].astype(str).str.upper()
    tt = d["Test Temerature"]
    X["Test temperature (°C)"] = pd.to_numeric(tt, errors="coerce")
    bd = d["Build direction"].astype(str)
    bd = bd.where(~tt.astype(str).isin(["BD", "TD"]), tt.astype(str))
    X["Build direction"] = bd
    return X, _make_Y(d)


def download_and_build():
    paths = _fetch()
    X, Y = _build(paths)
    X = X.reset_index(drop=True)
    Y = Y.reset_index(drop=True)
    X.to_parquet(HERE / "X.parquet", index=False)
    Y.to_parquet(HERE / "Y.parquet", index=False)
    return X, Y


def load():
    return pd.read_parquet(HERE / "X.parquet"), pd.read_parquet(HERE / "Y.parquet")


if __name__ == "__main__":
    if (HERE / "X.parquet").exists() and (HERE / "Y.parquet").exists():
        X, Y = load()
    else:
        X, Y = download_and_build()
    print("X", X.shape, "Y", Y.shape)
