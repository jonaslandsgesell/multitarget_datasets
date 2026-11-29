"""Self-contained loader for dataset moleculenet_qm8_rdkit.

QM8: four excited-state properties (RI-CC2) of small organic molecules from RDKit 2D descriptors
Source: https://github.com/raghurama123/ExcitedStatesQM8 (targets, MIT); QM9 (SMILES, CC0)

load(out_dir=None)               -> (X, Y) from X.parquet / Y.parquet next to this file (or in out_dir)
download_and_build(out_dir=None) -> downloads the source file(s) into <repo>/downloads/moleculenet_qm8_rdkit/ and builds the parquets
Run as a script to print the shapes (add --build to rebuild from source).
Needs numpy, pandas, pyarrow; rdkit.
"""
import hashlib
import json
import shutil
import sys
import urllib.request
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
SLUG = "moleculenet_qm8_rdkit"
URLS = [
    # targets: supplementary data of Ramakrishnan et al. (2015), first author's repository, pinned commit
    "https://raw.githubusercontent.com/raghurama123/ExcitedStatesQM8/319f6f183b3ab5587cc4548efde628217d35601b/22k_electronic_spectra_TDDFT_CC2/gdb8_22k_elec_spec.txt",
    # SMILES: QM9 table of DeepChem/MoleculeNet (mol_id = gdb_<index in the GDB-9 database>)
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm9.csv",
]
NAMES = ["0_gdb8_22k_elec_spec.txt", "1_qm9.csv"]  # local file names of the downloads
LEVELS = ["CC2", "PBE0svp", "PBE0tzvp", "CAM"]  # columns 2-5, 6-9, 10-13, 14-17 of the source file
TARGET_COLS = ["E1-CC2", "E2-CC2", "f1-CC2", "f2-CC2"]  # the reference level; the three TDDFT levels are not used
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
def read(paths):
    rows = [line.split() for line in paths[0].read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    cols = ["index"] + [f"{q}-{level}" for level in LEVELS for q in ("E1", "E2", "f1", "f2")]
    df = pd.DataFrame(rows, columns=cols).astype(float)
    qm9 = pd.read_csv(paths[1], usecols=["mol_id", "smiles"])
    qm9["index"] = qm9.mol_id.str.removeprefix("gdb_").astype(float)
    # "Index - indices of the 21786 GDB-8 molecule in the GDB-9 database" (header of the source file)
    return df.merge(qm9[["index", "smiles"]], on="index", how="left", validate="one_to_one")


# ---------------------------------------------------------------- targets / features
def descriptors(smiles: pd.Series) -> pd.DataFrame:
    """All RDKit 2D descriptors per SMILES string (rows of unparsable molecules are all-NaN)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    rows = {}
    for index, text in smiles.items():
        molecule = Chem.MolFromSmiles(text)
        if molecule is not None:
            rows[index] = Descriptors.CalcMolDescriptors(molecule)
    return pd.DataFrame.from_dict(rows, orient="index").reindex(smiles.index).replace([np.inf, -np.inf], np.nan)


def parse(paths):
    df = read(paths)
    features = descriptors(df.smiles)
    keep = features.notna().any(axis=1)
    return features.loc[keep], df.loc[keep, TARGET_COLS]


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
