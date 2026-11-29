"""Self-contained loader for dataset spector_sobel (miner m7_moo_realworld).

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

SLUG = "spector_sobel"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "downloads" / SLUG

# local file name -> URL
URLS = {
    "sobel.mat": "https://raw.githubusercontent.com/KastnerRG/spector/master/results_and_analysis/sobel.mat"
}

TARGET_COLS = ["run_results_timing", "logic_util"]  # plot_all_DS.m line 65 and Gautier et al. (2016), Sec. III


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
    import struct, zlib
    _NP = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 9: "f8", 12: "i8", 13: "u8", 16: "u1", 17: "u2", 18: "u4"}

    def _elems(buf, pos, end):
        while pos + 8 <= end:
            t, n = struct.unpack_from("<II", buf, pos)
            if t >> 16:  # small data element
                n = t >> 16; t &= 0xFFFF
                yield t, buf[pos + 4:pos + 4 + n]
                pos += 8
            else:
                yield t, buf[pos + 8:pos + 8 + n]
                pos += 8 + n + (0 if t == 15 else (8 - n % 8) % 8)

    def _matrix(b):
        parts = list(_elems(b, 0, len(b)))
        cls = struct.unpack_from("<I", parts[0][1], 0)[0] & 0xFF
        dims = np.frombuffer(parts[1][1], dtype="<i4")
        name = parts[2][1].decode("latin1")
        if cls == 1:  # cell
            return name, [_matrix(p[1])[1] for p in parts[3:]]
        t, data = parts[3]
        arr = np.frombuffer(data, dtype="<" + _NP[t])
        if cls == 4:  # char
            return name, "".join(chr(c) for c in arr)
        return name, arr.astype(float).reshape(tuple(dims[::-1])).T

    def read_mat5(path):
        buf = Path(path).read_bytes()
        out = {}
        for t, data in _elems(buf, 128, len(buf)):
            if t == 15:
                data = zlib.decompress(data)
                t, n = struct.unpack_from("<II", data, 0)
                data = data[8:8 + n]
            if t == 14:
                name, val = _matrix(data)
                out[name] = val
        return out

    m = read_mat5(paths["sobel.mat"])
    names = m["knob_names"]
    X = pd.DataFrame(np.asarray(m["knob_settings"], dtype=float), columns=["knob_" + n for n in names])
    df = pd.DataFrame({c: np.asarray(m[c], dtype=float).ravel() for c in TARGET_COLS})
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
