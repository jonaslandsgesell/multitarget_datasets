"""Self-contained loader for dataset_tomato_nir_taste_compounds (built by miner m4_env_agri_bio).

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

SLUG = "tomato_nir_taste_compounds"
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



FN = "Data Journal of Food Engineering 2019_Non-destructive determination of taste-related compounds in tomato using NIR.xlsx"
URLS = [("https://zenodo.org/api/records/10633732/files/" + FN.replace(" ", "%20") + "/content", "tomato_nir.xlsx")]
TARGET_COLS = ["SSC (\u00baBrix)", "MALIC (g kg-1)", "CITRIC (g kg-1)", "GLUTAMIC (g kg-1)", "FRUCTOSE (g kg-1)", "GLUCOSE (g kg-1)"]
TYPES = {"Processing tomato N": "type_processing_N", "Processing tomato E": "type_processing_E", "Cherry&cocktail": "type_cherry_cocktail", "Mid-sized tomato": "type_mid_sized", "Tomato landraces": "type_landrace"}
DROP_COLS = ["Sample", "CAL/VAL split flag (sheet suffix; kept in split.parquet)", "General model sheets (duplicate union of the specific sheets)"]
def build(paths):
    sh = _xlsx_sheets(paths["tomato_nir.xlsx"])
    parts = []
    for name, rows in sh.items():
        base = name.rsplit("_", 1)[0]
        if base not in TYPES or not name.endswith(("_CAL", "_VAL")):
            continue
        d = _sheet_df(rows, header_row=1)
        d = d[pd.to_numeric(d["Sample"], errors="coerce").notna()]
        for t, col in TYPES.items():
            d[col] = int(t == base)
        d["_split"] = "train" if name.endswith("_CAL") else "test"
        parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    split = D.pop("_split").rename("split").to_frame()  # calibration / validation sets of the authors
    wl = [c for c in D.columns if c not in TARGET_COLS and c != "Sample" and not c.startswith("type_")]
    X = D[list(TYPES.values()) + wl].astype(float)
    X.columns = list(TYPES.values()) + [f"{float(c):.3f}" for c in wl]
    return X, D[TARGET_COLS], split


def download_and_build():
    DL.mkdir(parents=True, exist_ok=True)
    paths, shas = {}, {}
    for url, fn in URLS:
        p = DL / fn
        if not p.exists():
            _fetch(url, p)
        paths[fn] = p
        shas[url] = _sha256(p)
    X, Yr, split = build(paths)
    Yr = Yr[TARGET_COLS].apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Yr.notna().any(axis=1).to_numpy()
    X, Yr, split = X.loc[keep], Yr.loc[keep], split.loc[keep]
    n_obs = len(X)
    capped = n_obs > 100000
    if capped:
        idx = np.sort(np.random.default_rng(0).choice(n_obs, 100000, replace=False))
        X, Yr, split = X.iloc[idx], Yr.iloc[idx], split.iloc[idx]
    X = X.reset_index(drop=True)
    Y = Yr.reset_index(drop=True)
    Y.columns = [f"target_{i}" for i in range(Y.shape[1])]
    X.columns = [str(c) for c in X.columns]
    X.to_parquet(HERE / "X.parquet", index=False)
    Y.to_parquet(HERE / "Y.parquet", index=False)
    split.reset_index(drop=True).to_parquet(HERE / "split.parquet", index=False)  # row-aligned with X and Y
    info = {"n_observations": n_obs, "size_capped": capped, "sha256": shas,
            "feature_cols": list(X.columns), "target_cols": TARGET_COLS, "drop_cols": DROP_COLS}
    return X, Y, info


def load():
    return pd.read_parquet(HERE / "X.parquet"), pd.read_parquet(HERE / "Y.parquet")


def load_split():
    """Column split (train = calibration set, test = validation set of the authors); same row order as X and Y."""
    return pd.read_parquet(HERE / "split.parquet")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        X, Y, info = download_and_build()
        print("BUILDINFO " + json.dumps(info))
    else:
        if not (HERE / "X.parquet").exists():
            download_and_build()
        X, Y = load()
    print("X", X.shape, "Y", Y.shape)
