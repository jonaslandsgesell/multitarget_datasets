"""Self-contained loader for dataset_tamu_maize_uav_growth_n (built by miner m4_env_agri_bio).

load() -> (X, Y) from local parquets; download_and_build() re-downloads and rebuilds.
Uses only stdlib + numpy/pandas/pyarrow.
"""
import hashlib
import io
import json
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

SLUG = "tamu_maize_uav_growth_n"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DL = ROOT / "downloads" / SLUG


def _fetch(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (dataset-builder)"})
    with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _zip_read(zpath, member):
    """Read one member of a zip into memory (no extraction to disk)."""
    with zipfile.ZipFile(zpath) as z:
        return z.read(member)

import zipfile
def _xlsx_sheets(path):
    """Stdlib-only xlsx reader: returns dict sheet_name -> list of rows."""
    import re as _re
    import xml.etree.ElementTree as ET
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    out = {}
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.get("Id"): r.get("Target") for r in rels}
        for sh in wb.find("m:sheets", ns):
            rid = sh.get("{%s}id" % ns["r"])
            tgt = rmap[rid].lstrip("/")
            tgt = tgt if tgt.startswith("xl/") else "xl/" + tgt
            root = ET.fromstring(z.read(tgt))
            rows = []
            for row in root.iter("{%s}row" % ns["m"]):
                vals = {}
                for c in row.findall("m:c", ns):
                    ref = c.get("r")
                    col = 0
                    for ch in _re.match(r"[A-Z]+", ref).group(0):
                        col = col * 26 + (ord(ch) - 64)
                    t = c.get("t")
                    v = c.find("m:v", ns)
                    if t == "s" and v is not None:
                        val = shared[int(v.text)]
                    elif t == "inlineStr":
                        val = "".join(x.text or "" for x in c.iter("{%s}t" % ns["m"]))
                    elif v is not None and v.text is not None:
                        try:
                            val = float(v.text)
                        except ValueError:
                            val = v.text
                    else:
                        val = None
                    vals[col - 1] = val
                r_idx = int(row.get("r")) - 1
                while len(rows) < r_idx:
                    rows.append([])
                if vals:
                    rows.append([vals.get(i) for i in range(max(vals) + 1)])
                else:
                    rows.append([])
            out[sh.get("name")] = rows
    return out


def _sheet_df(rows, header_row=0):
    hdr = rows[header_row]
    width = max(len(r) for r in rows[header_row:])
    hdr = list(hdr) + [None] * (width - len(hdr))
    body = [list(r) + [None] * (width - len(r)) for r in rows[header_row + 1:] if any(x is not None and x != "" for x in r)]
    return pd.DataFrame(body, columns=[str(h).strip() if h is not None else f"col{i}" for i, h in enumerate(hdr)])



URLS = [("https://zenodo.org/api/records/19176737/files/All_variables.xlsx/content", "All_variables.xlsx")]
TARGET_COLS = ["Height (cm)", "LAI", "Biomass (Mg/ha)", "SPAD", "N Uptake (kg/ha)"]
SPEC = ["NIR", "Rededge", "Red", "Green", "Blue", "NDVI", "NDRE", "GNDVI", "SR", "SRre", "CIre", "CIg", "EVI"]
DROP_COLS = ["Rep", "GY (Mg/ha) (end-of-season plot yield, repeated over stages)", "HI (%) (end-of-season, repeated over stages)"]
def build(paths):
    d = _sheet_df(list(_xlsx_sheets(paths["All_variables.xlsx"]).values())[0])
    d = d[d["Year"].notna()].reset_index(drop=True)
    gs = pd.get_dummies(d["Growth Stage"].astype(str), prefix="Growth Stage").astype("int8")
    tr = pd.get_dummies(d["Treatment"].astype(str), prefix="Treatment").astype("int8")
    X = pd.concat([d[["Year"]].astype(float), gs, tr, d[SPEC].astype(float)], axis=1)
    return X, d[TARGET_COLS]


def download_and_build():
    DL.mkdir(parents=True, exist_ok=True)
    paths, shas = {}, {}
    for url, fn in URLS:
        p = DL / fn
        if not p.exists():
            _fetch(url, p)
        paths[fn] = p
        shas[url] = _sha256(p)
    X, Yr = build(paths)
    Yr = Yr[TARGET_COLS].apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Yr.notna().any(axis=1).to_numpy()
    X, Yr = X.loc[keep], Yr.loc[keep]
    n_obs = len(X)
    capped = n_obs > 100000
    if capped:
        idx = np.sort(np.random.default_rng(0).choice(n_obs, 100000, replace=False))
        X, Yr = X.iloc[idx], Yr.iloc[idx]
    X = X.reset_index(drop=True)
    Y = Yr.reset_index(drop=True)
    Y.columns = [f"target_{i}" for i in range(Y.shape[1])]
    X.columns = [str(c) for c in X.columns]
    X.to_parquet(HERE / "X.parquet", index=False)
    Y.to_parquet(HERE / "Y.parquet", index=False)
    info = {"n_observations": n_obs, "size_capped": capped, "sha256": shas,
            "feature_cols": list(X.columns), "target_cols": TARGET_COLS, "drop_cols": DROP_COLS}
    return X, Y, info


def load():
    return pd.read_parquet(HERE / "X.parquet"), pd.read_parquet(HERE / "Y.parquet")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        X, Y, info = download_and_build()
        print("BUILDINFO " + json.dumps(info))
    else:
        if not (HERE / "X.parquet").exists():
            download_and_build()
        X, Y = load()
    print("X", X.shape, "Y", Y.shape)
