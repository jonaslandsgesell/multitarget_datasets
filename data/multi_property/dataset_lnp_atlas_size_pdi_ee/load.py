"""Self-contained loader for dataset lnp_atlas_size_pdi_ee (miner m2_materials_chem).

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

SLUG = "lnp_atlas_size_pdi_ee"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "LNP_Atlas_DB_202509_v1.csv": "https://zenodo.org/api/records/17243733/files/LNP_Atlas_DB_202509_v1.csv/content"
}

TARGET_COLS = ["particle_size_nm_std", "pdi_std", "encapsulation_efficiency_percent_std"]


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
    import re
    d = pd.read_csv(paths["LNP_Atlas_DB_202509_v1.csv"], encoding="latin1")
    def num(s):
        s = str(s).strip().lstrip("~").strip()
        return float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else np.nan
    for c in TARGET_COLS:
        d[c] = d[c].map(num)
    d = d[d[TARGET_COLS].notna().sum(axis=1) >= 2]
    X = pd.DataFrame(index=d.index)
    for c in ["ionizable_lipid", "peg_lipid", "sterol_lipid", "helper_lipid", "target_type", "nucleic_acid_sequence"]:
        X[c] = d[c].astype("string")
    def ratio(s):
        m = re.match(r"\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", str(s))
        return [float(v) for v in m.groups()] if m else [np.nan] * 4
    R = pd.DataFrame([ratio(s) for s in d["lipid_molar_ratio"]], index=d.index,
                     columns=["molar_ratio_1", "molar_ratio_2", "molar_ratio_3", "molar_ratio_4"])
    X = X.join(R)
    def field(s, key):
        m = re.search(key + r":\s*([^;]*)", str(s))
        v = m.group(1).strip() if m else ""
        return v if v else None
    X["synthesis_method"] = d["synthesis_info"].map(lambda s: field(s, "synthesis_method")).astype("string")
    X["total_flow_rate_ml_min"] = d["synthesis_info"].map(lambda s: field(s, "total_flow_rate_ml_min")).map(num)
    X["loading_spec"] = d["loading_capacity_std"].astype("string")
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
