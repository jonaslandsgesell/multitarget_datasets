"""Self-contained loader for dataset aluminum_alloy_textmined_tensile (miner m2_materials_chem).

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

SLUG = "aluminum_alloy_textmined_tensile"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "property.csv": "https://archive.materialscloud.org/api/records/jxxnh-d0p49/files/property.csv/content",
    "README.txt": "https://archive.materialscloud.org/api/records/jxxnh-d0p49/files/README.txt/content"
}

TARGET_COLS = ["YS", "UTS", "elong"]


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
    d = pd.read_csv(paths["property.csv"], encoding="utf-8-sig")
    d = d.dropna(subset=TARGET_COLS, how="all")
    X = pd.DataFrame(index=d.index)
    X["series"] = d["series"].astype(float)
    X["AA_designation"] = d["table_extr_AA_des"].astype("Int64").astype("string")
    X["temper"] = d["temper"].astype("string")
    X["flag_special_processing"] = d["flag"].astype(str).str.upper().map({"TRUE": 1.0, "FALSE": 0.0})
    X["flag_note"] = d["flag_note"].astype("string")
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
