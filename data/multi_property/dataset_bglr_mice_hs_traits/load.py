"""Self-contained loader for dataset_bglr_mice_hs_traits (built by miner m4_env_agri_bio).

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

SLUG = "bglr_mice_hs_traits"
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

# --- minimal, safe reader for R .rda / .RData (XDR serialization v2/v3) ---
# Only decodes data (vectors, lists, attributes); never evaluates anything.
import bz2 as _bz2, gzip as _gzip, lzma as _lzma, struct as _struct


class _RObj:
    def __init__(self, typ, value=None, attr=None):
        self.typ, self.value, self.attr = typ, value, attr or {}


class _RReader:
    def __init__(self, b):
        self.b, self.p, self.refs = b, 0, []

    def i(self):
        v = _struct.unpack(">i", self.b[self.p:self.p + 4])[0]
        self.p += 4
        return v

    def _len(self):
        n = self.i()
        if n == -1:
            hi, lo = self.i(), self.i()
            n = (hi << 32) + lo
        return n

    def _attrs(self, pl):
        out = {}
        while pl is not None and pl.typ == 2:
            out[pl.value[0]] = pl.value[1]
            pl = pl.value[2]
        return out

    def item(self):
        flags = self.i()
        t = flags & 0xFF
        has_attr, has_tag = flags & (1 << 9), flags & (1 << 10)
        if t == 254 or t == 242 or t == 241 or t == 253 or t == 252 or t == 251 or t == 250:
            return None
        if t == 255:
            idx = flags >> 8
            if idx == 0:
                idx = self.i()
            return self.refs[idx - 1]
        if t == 1:  # SYMSXP
            s = self.item()
            self.refs.append(s)
            return s
        if t in (247, 249, 248):  # persistent / namespace / package: string vector
            self.i()
            n = self.i()
            v = [self.item() for _ in range(n)]
            o = _RObj(t, v)
            self.refs.append(o)
            return o
        if t == 4:  # ENVSXP
            o = _RObj(4)
            self.refs.append(o)
            self.i()
            enc, frame, hasht, at = self.item(), self.item(), self.item(), self.item()
            o.value = (frame, hasht)
            return o
        if t in (2, 6, 17, 239, 240, 3, 5):  # pairlist-like
            attr = self.item() if has_attr else None
            tag = self.item() if has_tag else None
            car = self.item()
            cdr = self.item()
            o = _RObj(2 if t in (2, 239) else t, (tag, car, cdr))
            o.attr = self._attrs(attr) if attr is not None else {}
            return o
        if t == 238:  # ALTREP
            info = self.item()
            state = self.item()
            attr = self.item()
            cls = info.value[1] if info is not None and info.typ == 2 else None
            if cls == "compact_intseq" or cls == "compact_realseq":
                n, start, step = state.value[0], state.value[1], state.value[2]
                v = [start + k * step for k in range(int(n))]
                o = _RObj(13 if cls == "compact_intseq" else 14, v)
            elif cls is not None and cls.startswith("wrap_"):
                o = state.value[1] if state.typ == 2 else state.value[0]
                o = _RObj(o.typ, o.value, dict(o.attr))
            elif cls == "deferred_string":
                arg = state.value[1] if state.typ == 2 else state
                o = _RObj(16, [str(x) for x in arg.value])
            else:
                raise ValueError("unsupported ALTREP class %r" % cls)
            if attr is not None and attr.typ == 2:
                o.attr.update(self._attrs(attr))
            return o
        if t == 9:  # CHARSXP
            n = self.i()
            if n == -1:
                return None
            s = self.b[self.p:self.p + n].decode("utf-8", "replace")
            self.p += n
            return s
        if t in (10, 13):
            n = self._len()
            v = list(_struct.unpack(">%di" % n, self.b[self.p:self.p + 4 * n]))
            self.p += 4 * n
            v = [None if x == -2147483648 else x for x in v]
        elif t == 14:
            n = self._len()
            v = list(_struct.unpack(">%dd" % n, self.b[self.p:self.p + 8 * n]))
            self.p += 8 * n
        elif t == 15:
            n = self._len()
            v = list(_struct.unpack(">%dd" % (2 * n), self.b[self.p:self.p + 16 * n]))
            self.p += 16 * n
        elif t == 24:
            n = self._len()
            v = self.b[self.p:self.p + n]
            self.p += n
        elif t in (16, 19, 20):
            n = self._len()
            v = [self.item() for _ in range(n)]
        elif t == 25:  # S4: only attributes
            v = None
        else:
            raise ValueError("unsupported SEXP type %d" % t)
        o = _RObj(t, v)
        if has_attr:
            o.attr = self._attrs(self.item())
        return o


def read_rda(path):
    """Return dict name -> _RObj for an .rda/.RData file."""
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = _gzip.decompress(raw)
    elif raw[:3] == b"BZh":
        raw = _bz2.decompress(raw)
    elif raw[:6] == b"\xfd7zXZ\x00":
        raw = _lzma.decompress(raw)
    assert raw[:5] in (b"RDX2\n", b"RDX3\n"), raw[:5]
    assert raw[5:7] == b"X\n", "only XDR format supported"
    r = _RReader(raw[7:])
    ver = r.i()
    r.i(); r.i()
    if ver == 3:
        n = r.i()
        r.p += n
    top = r.item()
    out = {}
    while top is not None and top.typ == 2:
        out[top.value[0]] = top.value[1]
        top = top.value[2]
    return out


def r_to_py(o):
    """Convert an _RObj to pandas DataFrame / Series / list (factors -> strings)."""
    if o is None:
        return None
    a = o.attr
    cls = a.get("class").value if a.get("class") is not None else []
    if o.typ == 19 and "data.frame" in cls:
        names = a["names"].value
        rn = a.get("row.names")
        cols = {}
        for nm, col in zip(names, o.value):
            cols[nm] = r_to_py(col)
        df = pd.DataFrame(cols)
        if rn is not None and rn.typ == 16:
            df.index = rn.value
        return df
    if o.typ in (10, 13, 14, 16):
        vals = o.value
        if "factor" in cls:
            lev = a["levels"].value
            vals = [None if v is None else lev[v - 1] for v in vals]
            return pd.Series(vals, dtype=object)
        if o.typ == 14:
            arr = np.array(vals, dtype=float)
            # R NA_real_ is a NaN payload; numpy treats it as NaN already
        elif o.typ in (10, 13):
            arr = np.array([np.nan if v is None else v for v in vals], dtype=float)
        else:
            arr = np.array(vals, dtype=object)
        dim = a.get("dim")
        if dim is not None and len(dim.value) == 2:
            nr, nc = dim.value
            arr = arr.reshape((nc, nr)).T
            dn = a.get("dimnames")
            rows = cols = None
            if dn is not None:
                rows = dn.value[0].value if dn.value[0] is not None else None
                cols = dn.value[1].value if dn.value[1] is not None else None
            return pd.DataFrame(arr, index=rows, columns=cols)
        nm = a.get("names")
        return pd.Series(arr, index=nm.value if nm is not None else None)
    if o.typ == 19:
        nm = a.get("names")
        items = [r_to_py(x) for x in o.value]
        return dict(zip(nm.value, items)) if nm is not None else items
    return o.value
# --- end rda reader ---

import tarfile
URLS = [("https://cran.r-project.org/src/contrib/Archive/BGLR/BGLR_1.1.4.tar.gz", "BGLR_1.1.4.tar.gz")]
TARGET_COLS = ["Obesity.BMI", "Obesity.BodyLength", "Biochem.Albumin", "Biochem.ALP", "Biochem.ALT", "Biochem.AST",
    "Biochem.Calcium", "Biochem.Chloride", "Biochem.Creatinine", "Biochem.Glucose", "Biochem.HDL", "Biochem.LDL",
    "Biochem.Phosphorous", "Biochem.Sodium", "Biochem.Tot.Cholesterol", "Biochem.Tot.Protein",
    "Biochem.Triglycerides", "Biochem.Urea"]
COVS = ["GENDER", "CageDensity", "Litter", "Biochem.Age"]
DROP_COLS = ["Biochem.Potassium (<50% observed)", "SUBJECT.NAME", "cage", "CoatColour", "Obesity.EndNormalBW", "Biochem.EndNormalBW", "Obesity.Date.*", "Biochem.Date.*", "mice.A (pedigree matrix)", "mice.map"]
def build(paths):
    with tarfile.open(paths["BGLR_1.1.4.tar.gz"]) as t:
        raw = t.extractfile("BGLR/data/mice.RData").read()
    tmp = DL / "mice.RData"
    tmp.write_bytes(raw)
    d = read_rda(tmp)
    ph = r_to_py(d["mice.pheno"]).reset_index(drop=True)
    M = r_to_py(d["mice.X"]).reset_index(drop=True)
    X = pd.concat([ph[COVS], M], axis=1)
    return X, ph[TARGET_COLS]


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
