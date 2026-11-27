"""Self-contained loader for dataset copolymer_md_properties (miner m2_materials_chem).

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

SLUG = "copolymer_md_properties"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "Dataset.xlsx": "https://zenodo.org/api/records/13752405/files/Dataset.xlsx/content",
    "Descriptors.xlsx": "https://zenodo.org/api/records/13752405/files/Descriptors.xlsx/content"
}

TARGET_COLS = ["Density(gcm-\u00b3)_simulated", "Rg_simulated", "Cp(Jkg-1 K-1)_simulated", "Cv(Jkg-1 K-1)_simulated", "bulk_modulus(Pa)_simulated", "volume_expansion(k-1)_simulated"]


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
    d = pd.read_excel(paths["Dataset.xlsx"])
    xl = pd.ExcelFile(paths["Descriptors.xlsx"])
    parts = [pd.read_excel(xl, sheet_name=s) for s in xl.sheet_names]
    D = pd.concat(parts, axis=1)
    D.columns = [str(c).strip() for c in D.columns]
    D = D.loc[:, ~pd.Index(D.columns).duplicated()]
    D = D.apply(pd.to_numeric, errors="coerce").astype(float)
    assert len(D) == len(d)
    base = d[["fraction monomer A", "fraction monomer B"]].astype(float)
    pt = d["poly_type"].astype(str).rename("poly_type")
    X = pd.concat([pt, base, D], axis=1)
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
