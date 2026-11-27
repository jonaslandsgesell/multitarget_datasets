"""Self-contained loader for dataset lipodb_liposome_physchem (miner m2_materials_chem).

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

SLUG = "lipodb_liposome_physchem"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "LipoDB_v2.0.zip": "https://zenodo.org/api/records/24273550/files/LipoDB_v2.0.zip/content"
}

TARGET_COLS = ["particle_size_nm", "pdi", "zeta_potential_mV", "encapsulation_efficiency_pct"]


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
    z = zipfile.ZipFile(paths["LipoDB_v2.0.zip"])
    d = pd.read_csv(io.BytesIO(z.read("LipoDB_v2.0/LipoDB_v2.0_dataset.csv")), encoding="utf-8")
    for c in TARGET_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d[TARGET_COLS].notna().sum(axis=1) >= 2]
    cats = ["drug_class", "liposome_type", "carrier_type_group", "targeting_ligand", "phospholipid", "helper_lipid",
            "cholesterol", "other_lipid_components", "peg_lipid_type", "cationic_lipid", "drug_to_lipid_ratio",
            "lipid_ratio", "lipid_ratio_unit", "preparation_method_group", "organic_solvent", "hydration_medium",
            "sonication_type", "extrusion", "size_reduction_method", "particle_size_measurement_method"]
    X = d[cats].astype("string")
    X["hydration_pH"] = pd.to_numeric(d["hydration_pH"], errors="coerce")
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
