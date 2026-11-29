"""Self-contained loader for dataset ucph_sugar_process_fluorescence (miner m9_data_descriptors).

load()               -> (X, Y) from the local parquet files
download_and_build() -> re-downloads the source file(s) and rebuilds X.parquet / Y.parquet
Run as a script to print the shapes (add --build to rebuild from source).
"""
import hashlib
import io
import json
import sys
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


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
SLUG = "ucph_sugar_process_fluorescence"
URLS = [
    "https://sid.erda.dk/share_redirect/E0z0V0negi/Sugar%20Process%20Data.zip"
]
DL_DIR = HERE.parents[2] / "downloads" / SLUG
CAP = 100000
SEED = 0


def _fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (dataset-builder)"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    dest.write_bytes(data)


def download():
    DL_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, url in enumerate(URLS):
        name = f"{i}_" + url.rstrip("/").split("/")[-1].split("?")[0][-80:]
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


def read_zip_member(zpath, member):
    """Read one member of a zip archive in memory (no extraction to disk)."""
    with zipfile.ZipFile(zpath) as z:
        return z.read(member)


def read_arff(text):
    """Minimal ARFF reader (numeric / nominal attributes, dense data). Returns DataFrame."""
    names, types, rows, in_data = [], [], [], False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        low = s.lower()
        if not in_data:
            if low.startswith("@attribute"):
                rest = s[len("@attribute"):].strip()
                if rest.startswith("'") or rest.startswith('"'):
                    q = rest[0]
                    end = rest.index(q, 1)
                    nm, tp = rest[1:end], rest[end + 1:].strip()
                else:
                    nm, tp = rest.split(None, 1)
                names.append(nm)
                types.append("nominal" if tp.startswith("{") else tp.lower())
            elif low.startswith("@data"):
                in_data = True
        else:
            rows.append([v.strip().strip("'\"") for v in s.split(",")])
    df = pd.DataFrame(rows, columns=names).replace("?", np.nan)
    for nm, tp in zip(names, types):
        if tp in ("numeric", "real", "integer"):
            df[nm] = pd.to_numeric(df[nm], errors="coerce")
    return df


def read_rda(path):
    """Minimal pure-python reader for R .rda/.RData/.rds (XDR serialization v2/v3).
    Returns dict name -> python object; data.frames become pandas DataFrames, factors become strings.
    Never executes anything (pure data parsing)."""
    import bz2, gzip, lzma, struct
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    elif raw[:3] == b"BZh":
        raw = bz2.decompress(raw)
    elif raw[:6] == b"\xfd7zXZ\x00":
        raw = lzma.decompress(raw)
    is_rds = True
    if raw[:5] in (b"RDX2\n", b"RDX3\n"):
        raw = raw[5:]
        is_rds = False
    assert raw[:2] == b"X\n", "only XDR format supported"
    pos = [2]
    refs = []

    def rint():
        v = struct.unpack(">i", raw[pos[0]:pos[0] + 4])[0]
        pos[0] += 4
        return v

    def rlen():
        n = rint()
        if n == -1:
            a, b = rint(), rint()
            n = (a << 32) + b
        return n

    class RObj:
        def __init__(self, kind, value, attr=None):
            self.kind, self.value, self.attr = kind, value, attr or {}

    def pairlist_to_dict(pl):
        out = {}
        while isinstance(pl, RObj) and pl.kind == "pairlist":
            out[pl.value[0]] = pl.value[1]
            pl = pl.value[2]
        return out

    def item():
        flags = rint()
        t = flags & 0xFF
        has_attr = bool(flags & (1 << 9))
        has_tag = bool(flags & (1 << 10))
        if t == 254 or t in (253, 252, 251, 250, 242, 241):
            return None
        if t == 255:
            idx = flags >> 8
            if idx == 0:
                idx = rint()
            return refs[idx - 1]
        if t in (249, 248, 247):
            rint(); n = rint()
            v = [item() for _ in range(n)]
            o = RObj("persist", v)
            refs.append(o)
            return o
        if t == 1:
            nm = item()
            refs.append(nm)
            return nm
        if t in (2, 6, 3, 5, 17, 239, 240):
            attr = item() if has_attr else None
            tag = item() if has_tag else None
            car = item()
            cdr = item()
            return RObj("pairlist", (tag, car, cdr), pairlist_to_dict(attr) if attr is not None else None)
        if t == 4:
            rint()
            o = RObj("env", None)
            refs.append(o)
            item(); item(); item(); item()
            return o
        if t == 9:
            n = rint()
            if n == -1:
                return None
            s = raw[pos[0]:pos[0] + n].decode("utf-8", "replace")
            pos[0] += n
            return s
        if t == 238:
            info = item(); state = item(); attr = item()
            cls = info.value[1] if isinstance(info, RObj) else None
            if cls == "compact_intseq" or cls == "compact_realseq":
                n, start, step = [float(x) for x in state]
                v = np.arange(int(n)) * step + start
                v = v.astype(np.int64) if cls == "compact_intseq" else v
            elif isinstance(cls, str) and cls.startswith("wrap_"):
                v = state.value[0] if isinstance(state, RObj) and state.kind == "vec" else state
                if isinstance(v, RObj):
                    v = v.value
            elif cls == "deferred_string":
                v = state.value[1] if isinstance(state, RObj) else state
                v = [str(x) for x in (v.value if isinstance(v, RObj) else v)]
            else:
                raise ValueError(f"unsupported ALTREP class {cls}")
            a = pairlist_to_dict(attr) if attr is not None else {}
            return RObj("vec", v, a) if a else v
        if t in (10, 13):
            n = rlen()
            v = np.frombuffer(raw[pos[0]:pos[0] + 4 * n], dtype=">i4").astype(np.int64)
            pos[0] += 4 * n
            v = np.where(v == -2147483648, np.nan, v) if (v == -2147483648).any() else v
            val = v
        elif t == 14:
            n = rlen()
            val = np.frombuffer(raw[pos[0]:pos[0] + 8 * n], dtype=">f8").astype(float)
            pos[0] += 8 * n
        elif t == 15:
            n = rlen()
            val = np.frombuffer(raw[pos[0]:pos[0] + 16 * n], dtype=">f8").astype(float)
            pos[0] += 16 * n
        elif t == 16:
            n = rlen()
            val = [item() for _ in range(n)]
        elif t in (19, 20):
            n = rlen()
            val = [item() for _ in range(n)]
        elif t == 24:
            n = rlen()
            val = raw[pos[0]:pos[0] + n]
            pos[0] += n
        elif t == 25:
            val = None
        else:
            raise ValueError(f"unsupported SEXP type {t}")
        attr = pairlist_to_dict(item()) if has_attr else {}
        return RObj("vec", val, attr) if attr or t in (19, 20) else val

    def to_py(o):
        if isinstance(o, RObj) and o.kind == "vec":
            a = o.attr
            cls = a.get("class")
            cls = [cls] if isinstance(cls, str) else list(cls.value if isinstance(cls, RObj) else (cls or []))
            if "factor" in cls:
                levels = a["levels"]
                levels = levels.value if isinstance(levels, RObj) else levels
                codes = np.asarray(o.value, dtype=float)
                return np.array([levels[int(c) - 1] if np.isfinite(c) else None for c in codes], dtype=object)
            if "data.frame" in cls:
                names = a["names"]
                names = names.value if isinstance(names, RObj) else names
                cols = {nm: to_py(v) for nm, v in zip(names, o.value)}
                cols = {k: (np.asarray(v, dtype=object) if isinstance(v, list) else v) for k, v in cols.items()}
                cols = {k: (v[:, 0] if getattr(v, "ndim", 1) == 2 and v.shape[1] == 1 else v) for k, v in cols.items()}
                flat = {}
                for k, v in cols.items():
                    if isinstance(v, pd.DataFrame):  # matrix column (e.g. spectra) -> expand
                        for c in v.columns:
                            flat[f"{k}.{c}"] = v[c].to_numpy()
                    else:
                        flat[k] = v
                df = pd.DataFrame(flat)
                rn = a.get("row.names")
                rn = rn.value if isinstance(rn, RObj) else rn
                if isinstance(rn, list) and len(rn) == len(df):
                    df.index = rn
                return df
            dim = a.get("dim")
            if dim is not None and not isinstance(o.value, list):
                dim = [int(x) for x in (dim.value if isinstance(dim, RObj) else dim)]
                arr = np.asarray(o.value).reshape(dim[::-1]).T
                dn = a.get("dimnames")
                if len(dim) == 2:
                    df = pd.DataFrame(arr)
                    if isinstance(dn, RObj) and isinstance(dn.value, list):
                        rn, cn = dn.value
                        cn = cn.value if isinstance(cn, RObj) else cn
                        rn = rn.value if isinstance(rn, RObj) else rn
                        if cn is not None:
                            df.columns = list(cn)
                        if rn is not None:
                            df.index = list(rn)
                    return df
                return arr
            if isinstance(o.value, list):
                vals = [to_py(v) for v in o.value]
                nm = a.get("names")
                nm = nm.value if isinstance(nm, RObj) else nm
                if nm is not None and len(nm) == len(vals):
                    return dict(zip(nm, vals))
                return vals
            return o.value
        if isinstance(o, list):
            return [to_py(v) for v in o]
        return o

    rint(); rint(); rint()
    ver_pos = pos[0]
    # serialization v3 carries a native-encoding string
    pos[0] = 2
    ver = rint(); rint(); rint()
    if ver == 3:
        n = rint(); pos[0] += n
    top = item()
    if is_rds:
        return {"rds": to_py(top)}
    out = {}
    while isinstance(top, RObj) and top.kind == "pairlist":
        out[top.value[0]] = to_py(top.value[1])
        top = top.value[2]
    return out


def read_mat_v5(path):
    """Minimal MATLAB v5 .mat reader for numeric dense arrays (optionally zlib-compressed).
    Returns dict name -> numpy array. Pure data parsing."""
    import struct, zlib
    buf = open(path, "rb").read()
    endian = "<" if buf[126:128] == b"IM" else ">"
    DT = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 9: "f8", 12: "i8", 13: "u8"}

    def elements(b):
        p = 0
        while p + 8 <= len(b):
            t, n = struct.unpack(endian + "II", b[p:p + 8])
            if t >> 16:  # small data element
                n, t = t >> 16, t & 0xFFFF
                yield t, b[p + 4:p + 4 + n]
                p += 8
                continue
            yield t, b[p + 8:p + 8 + n]
            p += 8 + n + ((8 - n % 8) % 8 if t != 15 else 0)

    out = {}

    def matrix(data):
        parts = list(elements(data))
        dims = np.frombuffer(parts[1][1], dtype=endian + "i4")
        name = parts[2][1].decode("latin1")
        if len(parts) >= 4 and parts[3][0] in (16, 4, 17):  # char array -> list of row strings
            raw = parts[3][1]
            if parts[3][0] == 16:
                chars = list(raw.decode("utf-8"))
            else:
                chars = [chr(c) for c in np.frombuffer(raw, dtype=endian + ("u2" if parts[3][0] in (4, 17) else "u1"))]
            r, c = int(dims[0]), int(dims[1])
            grid = np.array(chars[: r * c]).reshape(c, r).T if False else np.array(chars[: r * c]).reshape(r, c, order='F')
            out[name] = ["".join(row).rstrip() for row in grid]
            return
        t, raw = parts[3]
        arr = np.frombuffer(raw, dtype=endian + DT[t]).astype(float)
        out[name] = arr.reshape(tuple(dims[::-1])).T if len(dims) > 1 else arr

    for t, data in elements(buf[128:]):
        if t == 15:
            for t2, d2 in elements(zlib.decompress(data)):
                if t2 == 14:
                    matrix(d2)
        elif t == 14:
            matrix(data)
    return out


# ---------------------------------------------------------------- dataset-specific parsing
import xml.etree.ElementTree as ET
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
def _col(ref):
    s = re.match(r"([A-Z]+)", ref).group(1); n = 0
    for ch in s: n = n * 26 + ord(ch) - 64
    return n - 1
def read_xlsx(data, sheet=1):
    z = zipfile.ZipFile(io.BytesIO(data))
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            ss.append("".join(t.text or "" for t in si.iter("{%s}t" % _NS["m"])))
    root = ET.fromstring(z.read(f"xl/worksheets/sheet{sheet}.xml"))
    rows = []
    for r in root.iter("{%s}row" % _NS["m"]):
        row = {}
        for c in r.findall("m:c", _NS):
            v = c.find("m:v", _NS); t = c.get("t")
            if t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter("{%s}t" % _NS["m"]))
            elif v is None: continue
            elif t == "s": val = ss[int(v.text)]
            elif t in ("str", "b", "e"): val = v.text
            else: val = float(v.text)
            row[_col(c.get("r"))] = val
        rows.append(row)
    w = max((max(r) for r in rows if r), default=-1) + 1
    return pd.DataFrame([[r.get(i) for i in range(w)] for r in rows])



def read_mat4(path):
    """MATLAB v4 .mat reader (full numeric/text matrices). Pure data parsing."""
    import struct
    b = open(path, "rb").read(); p = 0; out = {}
    while p + 20 <= len(b):
        mopt, m, n, imagf, nl = struct.unpack("<5i", b[p:p + 20])
        E = "<"
        if mopt < 0 or mopt > 5000:
            mopt, m, n, imagf, nl = struct.unpack(">5i", b[p:p + 20]); E = ">"
        p += 20
        name = b[p:p + nl].rstrip(b"\0").decode("latin1"); p += nl
        P = (mopt // 10) % 10; T = mopt % 10
        dt = {0: "f8", 1: "f4", 2: "i4", 3: "i2", 4: "u2", 5: "u1"}[P]
        cnt = m * n * (2 if imagf else 1)
        a = np.frombuffer(b[p:p + cnt * np.dtype(dt).itemsize], dtype=E + dt).astype(float)
        p += cnt * np.dtype(dt).itemsize
        a = a[:m * n].reshape(n, m).T
        if T == 1:
            a = ["".join(chr(int(c)) for c in row) for row in a]
        out[name] = a
    return out


def parse(paths):
    with zipfile.ZipFile(paths[0]) as z:
        inner = zipfile.ZipFile(io.BytesIO(z.read("sugar_Process.zip")))
        (DL_DIR / "data.mat").write_bytes(inner.read("data.mat"))
    m = read_mat4(DL_DIR / "data.mat")
    em = m["EmAx"].ravel()
    cols = [f"fl_block{k}_em{w:g}" for k in range(7) for w in em]
    X = pd.DataFrame(m["X"], columns=cols)
    Y = pd.DataFrame(m["y"][:, 1:3], columns=["Color", "Ash*1000"])
    # y[:, 0] = date code xyyz: x month (2 Oct, 3 Nov, 4 Dec, 5 Jan), yy day, z shift (1 morning, 2 afternoon, 3 night)
    code = m["y"][:, 0].astype(int)
    date = pd.to_datetime([f"{1996 if c // 1000 == 5 else 1995}-{ {2: 10, 3: 11, 4: 12, 5: 1}[c // 1000]}-{c // 10 % 100}" for c in code])
    groups = pd.DataFrame({"date": date.strftime("%Y-%m-%d"), "shift": code % 10, "block": (date - date.min()).days // 7})
    return X, Y, groups

# ----------------------------------------------------------------------------------------


def download_and_build():
    paths = download()
    X, Y, groups = parse(paths)
    X = X.reset_index(drop=True)
    Y = Y.reset_index(drop=True).apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Y.notna().any(axis=1).to_numpy()
    X, Y = X.loc[keep].reset_index(drop=True), Y.loc[keep].reset_index(drop=True)
    groups = groups.loc[keep].reset_index(drop=True)  # 268 rows, no subsample
    target_cols = [str(c) for c in Y.columns]
    Y.columns = [f"target_{i}" for i in range(Y.shape[1])]
    X.columns = [str(c) for c in X.columns]
    n_obs = len(Y)
    capped = n_obs > CAP
    if capped:
        idx = np.sort(np.random.default_rng(SEED).choice(n_obs, CAP, replace=False))
        X, Y = X.iloc[idx].reset_index(drop=True), Y.iloc[idx].reset_index(drop=True)
    X.to_parquet(HERE / "X.parquet", index=False)
    Y.to_parquet(HERE / "Y.parquet", index=False)
    groups.to_parquet(HERE / "groups.parquet", index=False)  # row-aligned with X and Y
    info = {"n_observations": n_obs, "size_capped": capped, "target_cols": target_cols,
            "feature_cols": list(X.columns), "sha256": [sha256(p) for p in paths]}
    return X, Y, info


def load():
    return pd.read_parquet(HERE / "X.parquet"), pd.read_parquet(HERE / "Y.parquet")


def load_groups():
    """Columns date, shift, block (week of the campaign); same row order as X and Y."""
    return pd.read_parquet(HERE / "groups.parquet")


if __name__ == "__main__":
    if "--build" in sys.argv:
        X, Y, info = download_and_build()
        (HERE / "_build_info.json").write_text(json.dumps(info))
    X, Y = load()
    print("X", X.shape, "Y", Y.shape)
