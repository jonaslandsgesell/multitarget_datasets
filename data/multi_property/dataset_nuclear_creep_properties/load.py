"""Self-contained loader for dataset nuclear_creep_properties (miner m2_materials_chem).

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

SLUG = "nuclear_creep_properties"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "Creep_Data.csv": "https://archive.materialscloud.org/api/records/s60kq-qg914/files/Creep_Data.csv/content",
    "Column_Descriptions.csv": "https://archive.materialscloud.org/api/records/s60kq-qg914/files/Column_Descriptions.csv/content"
}

TARGET_COLS = ["Creep Rupture Life (h)", "Minimum Creep Rate (%/h)", "Strain to Rupture (%)"]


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
    d = pd.read_csv(paths["Creep_Data.csv"], encoding="latin1", header=1)
    d.columns = [str(c).strip() for c in d.columns]
    for c in TARGET_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d[TARGET_COLS].notna().sum(axis=1) >= 2]
    drop = ["Reference", "Reduction of Area (%)", "Time (h)", "Strain (%)", "Comments and Notes", "Sample Identiefiers", "Source", "Heat"]
    X = d.drop(columns=[c for c in drop if c in d.columns] + TARGET_COLS)
    for c in X.columns:
        num = pd.to_numeric(X[c], errors="coerce")
        if X[c].notna().sum() > 0 and num.notna().sum() >= 0.9 * X[c].notna().sum():
            X[c] = num.astype(float)
        else:
            X[c] = X[c].astype("string")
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
