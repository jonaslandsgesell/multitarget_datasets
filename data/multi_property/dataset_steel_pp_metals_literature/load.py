"""Self-contained loader for dataset steel_pp_metals_literature (miner m2_materials_chem).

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

SLUG = "steel_pp_metals_literature"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "steel_pp_v1_data.zip": "https://zenodo.org/api/records/24231683/files/steel_pp_v1_data.zip/content"
}

TARGET_COLS = ["YS", "UTS", "elongation_total"]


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
    z = zipfile.ZipFile(paths["steel_pp_v1_data.zip"])
    rd = lambda m, **k: pd.read_csv(io.BytesIO(z.read("steel_pp_v1/" + m)), **k)
    st = rd("states.csv")
    me = rd("measurements.csv", low_memory=False)
    co = rd("composition_norm.csv", dtype=str)
    st = st[st.tier.isin(["core", "strict"]) & (st.specimen_type == "base")]
    me = me[me.state_id.isin(st.state_id) & (me.value_nature == "measured_this_work")
            & me.value_stat.isin(["single", "mean", "median"])]
    me = me[me.property.isin(["YS", "UTS", "elongation_total"])].copy()
    me["v"] = np.where(me.property.isin(["YS", "UTS"]), pd.to_numeric(me.value_mpa, errors="coerce"), np.nan)
    el = (me.property == "elongation_total") & me.unit.astype(str).str.startswith("%")
    me.loc[el, "v"] = pd.to_numeric(me.loc[el, "value"], errors="coerce")
    Yw = me.dropna(subset=["v"]).groupby(["state_id", "property"]).v.mean().unstack()
    Yw = Yw[["YS", "UTS", "elongation_total"]]
    els = ["C", "Si", "Mn", "P", "S", "Cr", "Ni", "Mo", "V", "Cu", "Al", "Ti", "Nb", "N", "B", "W", "Co"]
    num = lambda s: pd.to_numeric(s.where(s.astype(str).str.fullmatch(r"\s*[0-9]*\.?[0-9]+\s*")), errors="coerce")
    C = co.set_index("state_id")[els].apply(num)
    C.columns = [f"{e}_wt_pct" for e in els]
    S = st.set_index("state_id")
    def temp(t):
        t = str(t).strip().lower()
        if t.startswith("rt") or "room" in t:
            return 25.0
        try:
            return float(t)
        except ValueError:
            return np.nan
    F = pd.DataFrame(index=S.index)
    F["test_temperature_C"] = S.test_temperature_C.map(temp)
    F["composition_type"] = S.composition_type.astype(str)
    F["ht_status"] = S.ht_status.astype(str)
    F["tier"] = S.tier.astype(str)
    df = Yw.join(C, how="left").join(F, how="left")
    df = df.dropna(subset=["YS", "UTS", "elongation_total"], how="all").sort_index()
    X = df[list(C.columns) + list(F.columns)]
    return X, _make_Y(df)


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
