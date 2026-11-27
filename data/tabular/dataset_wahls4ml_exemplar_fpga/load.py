"""Self-contained loader for dataset wahls4ml_exemplar_fpga (miner m7_moo_realworld).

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

SLUG = "wahls4ml_exemplar_fpga"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "exemplar_models.json": "https://huggingface.co/datasets/fastmachinelearning/wa-hls4ml/resolve/main/exemplar/exemplar_models.json"
}

TARGET_COLS = ["lut", "ff", "dsp", "bram", "cycles_max", "interval_max"]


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
    recs = json.loads(Path(paths["exemplar_models.json"]).read_text())
    rows = []
    for r in recs:
        m = r["hls_config"]["Model"]
        tot, integ = [int(v) for v in re.findall(r"\d+", m["Precision"])[:2]]
        row = {
            "exemplar_model": r["meta_data"]["model_name"].split("_")[0],
            "precision_total_bits": float(tot),
            "precision_integer_bits": float(integ),
            "reuse_factor": float(m["ReuseFactor"]),
            "strategy": m["Strategy"],
            "target_part": r["target_part"],
            "vivado_version": r["vivado_version"],
            "target_clock_ns": float(r["latency_report"]["target_clock"]),
        }
        for k in ["lut", "ff", "dsp", "bram"]:
            row[k] = float(r["resource_report"].get(k, "nan"))
        for k in ["cycles_max", "interval_max"]:
            row[k] = float(r["latency_report"].get(k, "nan"))
        rows.append(row)
    df = pd.DataFrame(rows)
    X = df[["exemplar_model", "precision_total_bits", "precision_integer_bits", "reuse_factor", "strategy", "target_part", "vivado_version", "target_clock_ns"]]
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
