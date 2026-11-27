"""Self-contained loader for dataset olympus_redoxmers (miner m2_materials_chem).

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

SLUG = "olympus_redoxmers"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "data.csv": "https://raw.githubusercontent.com/the-matter-lab/olympus/main/src/olympus/datasets/dataset_redoxmers/data.csv",
    "descriptors.csv": "https://raw.githubusercontent.com/the-matter-lab/olympus/main/src/olympus/datasets/dataset_redoxmers/descriptors.csv"
}

TARGET_COLS = ["abs_lam_diff", "ered", "gsol"]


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
    labs = ["r1_label", "r3_label", "r4_label", "r5_label"]
    tg = ["abs_lam_diff", "ered", "gsol"]
    df = pd.read_csv(paths["data.csv"], header=None, names=labs + tg)
    de = pd.read_csv(paths["descriptors.csv"], header=None, names=["param", "option", "desc", "value"])
    X = df[labs].copy()
    for p in labs:
        w = de[de.param == p].pivot(index="option", columns="desc", values="value")
        w.columns = [f"{p.split('_')[0]}_{c}" for c in w.columns]
        X = X.join(w, on=p)
    X = X.drop(columns=labs)
    return X.astype(float), _make_Y(df)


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
