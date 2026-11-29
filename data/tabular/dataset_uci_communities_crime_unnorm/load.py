"""Self-contained loader for dataset uci_communities_crime_unnorm (miner m5_prob_mogp).

load()               -> (X, Y) from the local parquet files
download_and_build() -> re-downloads the source file(s) and rebuilds X.parquet / Y.parquet
Run as a script to print the shapes (add --build to rebuild from source).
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

HERE = Path(__file__).resolve().parent
SLUG = "uci_communities_crime_unnorm"
URLS = [
    "https://archive.ics.uci.edu/static/public/211/communities+and+crime+unnormalized.zip"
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
                df = pd.DataFrame(cols)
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


# ---------------------------------------------------------------- dataset-specific parsing
COLS = ["communityname", "State", "countyCode", "communityCode", "fold", "pop", "perHoush", "pctBlack", "pctWhite", "pctAsian", "pctHisp", "pct12-21", "pct12-29", "pct16-24", "pct65up", "persUrban", "pctUrban", "medIncome", "pctWwage", "pctWfarm", "pctWdiv", "pctWsocsec", "pctPubAsst", "pctRetire", "medFamIncome", "perCapInc", "whitePerCap", "blackPerCap", "NAperCap", "asianPerCap", "otherPerCap", "hispPerCap", "persPoverty", "pctPoverty", "pctLowEdu", "pctNotHSgrad", "pctCollGrad", "pctUnemploy", "pctEmploy", "pctEmployMfg", "pctEmployProfServ", "pctOccupManu", "pctOccupMgmt", "pctMaleDivorc", "pctMaleNevMar", "pctFemDivorc", "pctAllDivorc", "persPerFam", "pct2Par", "pctKids2Par", "pctKids-4w2Par", "pct12-17w2Par", "pctWorkMom-6", "pctWorkMom-18", "kidsBornNevrMarr", "pctKidsBornNevrMarr", "numForeignBorn", "pctFgnImmig-3", "pctFgnImmig-5", "pctFgnImmig-8", "pctFgnImmig-10", "pctImmig-3", "pctImmig-5", "pctImmig-8", "pctImmig-10", "pctSpeakOnlyEng", "pctNotSpeakEng", "pctLargHousFam", "pctLargHous", "persPerOccupHous", "persPerOwnOccup", "persPerRenterOccup", "pctPersOwnOccup", "pctPopDenseHous", "pctSmallHousUnits", "medNumBedrm", "houseVacant", "pctHousOccup", "pctHousOwnerOccup", "pctVacantBoarded", "pctVacant6up", "medYrHousBuilt", "pctHousWOphone", "pctHousWOplumb", "ownHousLowQ", "ownHousMed", "ownHousUperQ", "ownHousQrange", "rentLowQ", "rentMed", "rentUpperQ", "rentQrange", "medGrossRent", "medRentpctHousInc", "medOwnCostpct", "medOwnCostPctWO", "persEmergShelt", "persHomeless", "pctForeignBorn", "pctBornStateResid", "pctSameHouse-5", "pctSameCounty-5", "pctSameState-5", "numPolice", "policePerPop", "policeField", "policeFieldPerPop", "policeCalls", "policCallPerPop", "policCallPerOffic", "policePerPop2", "racialMatch", "pctPolicWhite", "pctPolicBlack", "pctPolicHisp", "pctPolicAsian", "pctPolicMinority", "officDrugUnits", "numDiffDrugsSeiz", "policAveOT", "landArea", "popDensity", "pctUsePubTrans", "policCarsAvail", "policOperBudget", "pctPolicPatrol", "gangUnit", "pctOfficDrugUnit", "policBudgetPerPop", "murders", "murdPerPop", "rapes", "rapesPerPop", "robberies", "robbbPerPop", "assaults", "assaultPerPop", "burglaries", "burglPerPop", "larcenies", "larcPerPop", "autoTheft", "autoTheftPerPop", "arsons", "arsonsPerPop", "violentPerPop", "nonViolPerPop"]
TARGETS = ["murdPerPop", "rapesPerPop", "robbbPerPop", "assaultPerPop", "burglPerPop", "larcPerPop", "autoTheftPerPop", "arsonsPerPop"]
OTHER_OUTCOMES = ["murders", "rapes", "robberies", "assaults", "burglaries", "larcenies", "autoTheft", "arsons", "violentPerPop", "nonViolPerPop"]
IDS = ["communityname", "countyCode", "communityCode", "fold"]


def parse(paths):
    raw = read_zip_member(paths[0], "CommViolPredUnnormalizedData.txt")
    df = pd.read_csv(io.BytesIO(raw), header=None, names=COLS, na_values=["?"], encoding="latin1")
    Y = df[TARGETS].astype(float)
    X = df.drop(columns=TARGETS + OTHER_OUTCOMES + IDS)
    X["State"] = X["State"].astype(str)
    # UCI 'fold': fold number for non-random 10-fold CV (not a feature; kept in split.parquet)
    split = df[["fold"]].astype(int)
    return X, Y, split

# ----------------------------------------------------------------------------------------


def download_and_build():
    paths = download()
    X, Y, split = parse(paths)
    X = X.reset_index(drop=True)
    Y = Y.reset_index(drop=True).apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Y.notna().any(axis=1).to_numpy()
    X, Y = X.loc[keep].reset_index(drop=True), Y.loc[keep].reset_index(drop=True)
    split = split.reset_index(drop=True).loc[keep].reset_index(drop=True)
    target_cols = [str(c) for c in Y.columns]
    Y.columns = [f"target_{i}" for i in range(Y.shape[1])]
    X.columns = [str(c) for c in X.columns]
    n_obs = len(Y)
    capped = n_obs > CAP
    if capped:
        idx = np.sort(np.random.default_rng(SEED).choice(n_obs, CAP, replace=False))
        X, Y = X.iloc[idx].reset_index(drop=True), Y.iloc[idx].reset_index(drop=True)
        split = split.iloc[idx].reset_index(drop=True)
    X.to_parquet(HERE / "X.parquet", index=False)
    Y.to_parquet(HERE / "Y.parquet", index=False)
    split.to_parquet(HERE / "split.parquet", index=False)  # row-aligned with X and Y
    info = {"n_observations": n_obs, "size_capped": capped, "target_cols": target_cols,
            "feature_cols": list(X.columns), "sha256": [sha256(p) for p in paths]}
    return X, Y, info


def load():
    return pd.read_parquet(HERE / "X.parquet"), pd.read_parquet(HERE / "Y.parquet")


def load_split():
    """Column fold (1..10, UCI fold for non-random 10-fold cross-validation); same row order as X and Y."""
    return pd.read_parquet(HERE / "split.parquet")


if __name__ == "__main__":
    if "--build" in sys.argv:
        X, Y, info = download_and_build()
        (HERE / "_build_info.json").write_text(json.dumps(info))
    X, Y = load()
    print("X", X.shape, "Y", Y.shape)
