"""Standalone model-free conditional-dependence screen for multi-target datasets (no ScoringBench dependency).

Question answered per dataset: do the targets stay dependent *after conditioning on the inputs*?
    H0: Q(Y_1..Y_d | X) = prod_j Q(Y_j | X)
tested with the kernel conditional independence test (KCI, Zhang et al. 2011) on the chain of block hypotheses
Y_j ⊥ Y_{<j} | X (j = 2..d), Bonferroni-combined, plus a residual distance-correlation effect-size gate.
The protocol (v3) was developed in ScoringBench's former `scripts/multivariate_screening`;
this module is now its only implementation, and ScoringBench's multivariate `scoringbench` source reads the flag below.
v4 screens all targets of a dataset and gates on the largest pairwise residual dcor (v3: first 2 targets).

Steps per dataset (all its targets):
 1. rows with all used targets present; curation split = random max(20% of rows, min(n, 200)) rows, capped at 1000 (seed 0)
 2. quality gates: ordinal/discrete targets, features that are near-linear functions of the targets (leakage),
    redundant (collinear) targets
 3. KCI block tests at ALPHA=0.05, max pairwise residual dcor >= EFFECT_MIN=0.18, scale ratio <= SCALE_RATIO_MAX=500
 4. Holm correction across the family of candidates (recorded; the selection rule uses the raw p-value, as in ScoringBench)
 5. exact-duplicate detection through data fingerprints

The all-targets result is the dataset's conditional-dependence flag: a full run (no --only / --quality_only) writes
`has_conditional_multitarget_dependence` (bool) and the details (`kci_screen`) into every description.json.
The flag is true when the decision is `selected` or `scale_ratio` (KCI significant, max residual dcor >= 0.18, continuous
targets; the scale-ratio gate is recorded in `kci_screen.decision` but does not concern dependence).

Needs the optional extra:  pip install -e ".[screen]"   (causal-learn, scikit-learn)
CLI: mtd-kci-screen [--workers 4] [--only slug ...] [--quality_only] [--out file.csv]
     mtd-kci-screen                                         # data/ -> metadata/kci_screen.csv + flags
     mtd-kci-screen --dependent                             # dependent_datasets/ -> metadata/kci_screen_dependent.csv + flags
     mtd-kci-screen --apply_csv metadata/kci_screen.csv     # write the flags from a committed result, no screening
     mtd-kci-screen --only <slug>                           # ad-hoc; does not touch description.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ._core import REPO, _dependent_folders, _folders, read_xy

ALPHA = 0.05
EFFECT_MIN = 0.18
CURATION_FRACTION = 0.2
CURATION_CAP = 1000
CURATION_MIN = 200  # small datasets: at least min(n, 200) rows, else KCI has too little power
SCALE_RATIO_MAX = 500.0
PROTOCOL = "kci_continuous_audited_v4 (all targets, max pairwise residual dcor)"

#: description.json key of the conditional-dependence flag (set by the all-targets screen)
FLAG = "has_conditional_multitarget_dependence"
FLAG_DECISIONS = ("selected", "scale_ratio")  # KCI significant + max residual dcor >= EFFECT_MIN on continuous targets

# target discreteness detector thresholds (same constants as ScoringBench's univariate/discreteness.py)
MIN_UNIQUE, ECF_TOL, LATTICE_UNIQUE_RATIO, LATTICE_MAX_UNIQUE, ATOM_MASS_MAX = 20, 1e-2, 0.10, 100, 0.10


# ---------------------------------------------------------------- target discreteness
def _lattice_span(u, scale):
    if u.size < 2:
        return float("nan")
    gaps = np.diff(u); gaps = gaps[gaps > 0.0]
    if gaps.size == 0:
        return float("nan")
    atol = 1e-9 + 1e-6 * float(scale)
    h = float(gaps[0])
    for g in gaps[1:]:
        a, b = h, float(g)
        while b > atol:
            a, b = b, a - np.floor(a / b) * b
        h = a
        if h <= atol:
            return float("nan")
    return h


def target_discreteness(y) -> dict:
    """Is target y ordinal / lattice-valued / carrying a dominant point mass? (few_unique | lattice | atom_mass)."""
    y = np.asarray(y, float); y = y[np.isfinite(y)]
    n = int(y.size)
    if n == 0:
        return dict(is_discrete=True, rule="empty")
    u, counts = np.unique(y, return_counts=True)
    k = int(u.size); frac = k / n; atom = float(counts.max()) / n
    scale = float(u[-1] - u[0]) if k > 1 else abs(float(u[0]))
    h = _lattice_span(u, scale) if k > 1 else float("nan")
    ecf = float(np.abs(np.mean(np.exp(1j * 2 * np.pi / h * y)))) if np.isfinite(h) and h > 0 else 0.0
    if k <= MIN_UNIQUE:
        rule = "few_unique"
    elif ecf >= 1 - ECF_TOL and frac <= LATTICE_UNIQUE_RATIO and k <= LATTICE_MAX_UNIQUE:
        rule = "lattice"
    elif atom >= ATOM_MASS_MAX:
        rule = "atom_mass"
    else:
        rule = None
    return dict(is_discrete=rule is not None, rule=rule, n_unique=k, max_atom_mass=atom)


# ---------------------------------------------------------------- KCI + effect size
_KCI_CACHE: dict = {}
_RESID_CACHE: dict = {}


def _key(*arrays, extra=()):
    h = hashlib.sha1(repr(extra).encode())
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a, dtype=float)); h.update(repr(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def _2d(a):
    a = np.asarray(a, float); return a.reshape(len(a), -1)


def curation_split(n, seed=0):
    k = min(max(int(round(CURATION_FRACTION * n)), min(n, CURATION_MIN)), CURATION_CAP)
    return np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))


def kci_pvalue(y, block, x):
    """KCI p-value for y ⊥ block | x (Gaussian kernels, causal-learn defaults)."""
    from causallearn.utils.KCI.KCI import KCI_CInd
    key = _key(y, block, x)
    if key not in _KCI_CACHE:
        _KCI_CACHE[key] = float(KCI_CInd().compute_pvalue(_2d(y), _2d(block), _2d(x))[0])
    return _KCI_CACHE[key]


def block_pvalues(Y, X):
    return [kci_pvalue(Y[:, j], Y[:, :j], X) for j in range(1, Y.shape[1])]


def task_pvalue(block_p):
    return 1.0 if not block_p else float(min(1.0, len(block_p) * min(block_p)))


def leaky_features(X, Y, r2=0.999):
    """Features that are (near-)linear functions of the targets (copies, affine maps, sums)."""
    if len(Y) < max(20, 5 * (Y.shape[1] + 1)):
        return np.zeros(X.shape[1], dtype=bool)
    A = np.c_[np.ones(len(Y)), Y]
    resid = X - A @ np.linalg.lstsq(A, X, rcond=None)[0]
    var = X.var(axis=0)
    return (var > 0) & (resid.var(axis=0) <= (1 - r2) * var)


def _u_centered(v):
    a = np.abs(v[:, None] - v[None, :]); n = a.shape[0]
    A = a - a.sum(1, keepdims=True) / (n - 2) - a.sum(0, keepdims=True) / (n - 2) + a.sum() / ((n - 1) * (n - 2))
    np.fill_diagonal(A, 0.0)
    return A


def distance_correlation(a, b, max_rows=1500, seed=0):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    if a.size > max_rows:
        idx = np.random.default_rng(seed).choice(a.size, max_rows, replace=False); a, b = a[idx], b[idx]
    n = a.size
    if n < 5 or a.std() == 0 or b.std() == 0:
        return 0.0
    A, B = _u_centered(a), _u_centered(b)
    dv = lambda M, N: float((M * N).sum() / (n * (n - 3)))
    va, vb = dv(A, A), dv(B, B)
    return float(np.sqrt(max(dv(A, B) / np.sqrt(va * vb), 0.0))) if va > 0 and vb > 0 else 0.0


def residualize_oof(y, X, seed=0):
    """Cross-fitted residuals of y on X (RidgeCV for wide X, else gradient boosting)."""
    from sklearn.model_selection import KFold
    y = np.asarray(y, float).ravel(); X = np.asarray(X, float)
    if X.shape[1] == 0:
        return y - y.mean()
    key = _key(y, X, extra=(seed,))
    if key in _RESID_CACHE:
        return _RESID_CACHE[key].copy()
    resid = np.empty_like(y)
    for tr, te in KFold(min(5, max(2, len(y) // 10)), shuffle=True, random_state=seed).split(X):
        if X.shape[1] > 50:
            from sklearn.linear_model import RidgeCV
            m = RidgeCV(alphas=np.logspace(-3, 3, 7)).fit(X[tr], y[tr])
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            m = HistGradientBoostingRegressor(max_iter=100, random_state=seed).fit(X[tr], y[tr])
        resid[te] = y[te] - m.predict(X[te])
    _RESID_CACHE[key] = resid.copy()
    return resid


def residual_distance_correlation(Y, X, max_rows=1500, seed=0):
    """Largest pairwise distance correlation of the targets' residuals given X.

    The max, not the mean: with many targets a mean over all pairs dilutes one strongly dependent pair below the
    effect-size gate."""
    Y = np.asarray(Y, float); d = Y.shape[1]
    if d < 2:
        return 0.0
    res = [residualize_oof(Y[:, j], X, seed=seed + j) for j in range(d)]
    c = [distance_correlation(res[j], res[k], max_rows=max_rows, seed=seed) for j in range(d) for k in range(j + 1, d)]
    return float(np.max(c)) if c else 0.0


def screen_kci(X, Y, alpha=ALPHA, effect_min=EFFECT_MIN, scale_max=SCALE_RATIO_MAX, seed=0) -> dict:
    """KCI + residual dcor + scale gates on explicit curation data (finite X, Y)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    X = X[:, X.std(axis=0) > 0]
    r = dict(selected=False, scale_ablation=False, kci_p=None, residual_dcor=None, scale_ratio=None,
             n_features=X.shape[1], n_targets=Y.shape[1], block_pvalues=None, reason=None)
    if len(Y) < 20 or Y.shape[1] < 2:
        r["reason"] = "insufficient_curation_data"; return r
    scales = Y.std(axis=0, ddof=1)
    if np.any(scales == 0):
        r["reason"] = "constant_target"; return r
    r["scale_ratio"] = float(scales.max() / scales.min())
    if X.shape[1] == 0:
        r["reason"] = "no_conditioning_features"; return r
    blocks = block_pvalues(Y, X)
    r.update(kci_p=task_pvalue(blocks), block_pvalues=blocks)
    if r["kci_p"] >= alpha:
        r["reason"] = "kci_not_significant"; return r
    r["residual_dcor"] = residual_distance_correlation(Y, X, seed=seed)
    if r["residual_dcor"] < effect_min:
        r["reason"] = "small_effect"; return r
    r["scale_ablation"] = r["scale_ratio"] > scale_max
    r["selected"] = not r["scale_ablation"]
    r["reason"] = "scale_ratio" if r["scale_ablation"] else "selected"
    return r


def data_fingerprint(X, Y):
    frame = pd.DataFrame(np.c_[np.asarray(X, float), np.asarray(Y, float)])
    hs = np.sort(pd.util.hash_pandas_object(frame, index=False).to_numpy())
    h = hashlib.sha256(); h.update(str((frame.shape, np.shape(Y)[1])).encode()); h.update(hs.tobytes())
    return h.hexdigest()


def screen_dataset(X: pd.DataFrame, Y: pd.DataFrame, seed=0, run_test=True) -> dict:
    """Quality gates + KCI screen for one (X, Y) with Y = the d targets used."""
    from sklearn.impute import SimpleImputer
    disc = [target_discreteness(Y[c].to_numpy(float)) for c in Y.columns]
    Xn = X.to_numpy(float); Yn = Y.to_numpy(float)
    valid = np.isfinite(Yn).all(axis=1)
    cur = curation_split(len(Yn), seed=seed); cur = cur[valid[cur]]
    out = dict(selected=False, scale_ablation=False, kci_p=None, residual_dcor=None, scale_ratio=None,
               n_features=Xn.shape[1], n_targets=Yn.shape[1], n_curation=len(cur), fingerprint=data_fingerprint(Xn, Yn),
               is_ordinal=any(t["is_discrete"] and t["rule"] != "atom_mass" for t in disc))
    if out["is_ordinal"]:
        return dict(out, reason="noncontinuous_target")
    F = Xn[cur]; usable = np.isfinite(F).any(axis=0); F = F[:, usable]; F[~np.isfinite(F)] = np.nan
    if F.shape[1]:
        F = SimpleImputer(strategy="median").fit_transform(F)
    if len(cur) >= max(20, 5 * (Yn.shape[1] + 1)):
        leak = leaky_features(F, Yn[cur])
        if leak.any():
            return dict(out, reason="target_leakage", leaky_features=np.asarray(X.columns)[usable][leak].astype(str).tolist())
        c = Yn[cur] - Yn[cur].mean(axis=0); s = c.std(axis=0)
        if np.all(s > 0) and np.linalg.matrix_rank(c / s) < Yn.shape[1]:
            return dict(out, reason="redundant_targets")
    if not run_test:
        return dict(out, reason="quality_checked")
    return dict(out, **screen_kci(F, Yn[cur], seed=seed))


def holm(pvalues):
    v = np.asarray(pvalues, float); order = np.argsort(v, kind="stable"); adj = np.empty(len(v))
    adj[order] = np.minimum(1, np.maximum.accumulate(v[order] * np.arange(len(v), 0, -1)))
    return adj.tolist()


# ---------------------------------------------------------------- dataset-level driver
def load_xy(folder):
    """All targets, rows with all targets present, numeric features only (non-coercible columns dropped)."""
    X, Y = read_xy(folder, build_missing=False)  # recipe-only datasets: only when built locally
    Y = Y.apply(pd.to_numeric, errors="coerce").astype(float)
    keep = Y.notna().all(axis=1)
    if int(keep.sum()) < 10:
        raise ValueError("fewer than 10 rows with all targets present")
    cols = {}
    for c in X.columns:
        s = X[c]
        try:
            s = s if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) else pd.to_numeric(s, errors="coerce")
        except Exception:
            continue
        cols[str(c)] = s.astype(float)
    X = pd.DataFrame(cols); X = X.loc[:, X.notna().any()]
    if X.shape[1] == 0:
        raise ValueError("no usable numeric feature columns")
    return X.loc[keep.values].reset_index(drop=True), Y.loc[keep].reset_index(drop=True)


def _one(args):
    slug, folder, quality_only = args
    t0 = time.time()
    try:
        X, Y = load_xy(folder)
        dec = screen_dataset(X, Y, run_test=not quality_only)
    except Exception as exc:
        dec = dict(selected=False, scale_ablation=False, reason="error", kci_p=None,
                   error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc(limit=2))
    dec["seconds"] = round(time.time() - t0, 1)
    return slug, dec


def screen_all(only=None, workers: int = 4, quality_only: bool = False, verbose: bool = True,
               dependent: bool = False) -> pd.DataFrame:
    """Screen the datasets; returns one row per dataset (decision, KCI p, Holm p, residual dcor, scale ratio, ...)."""
    folders = _dependent_folders() if dependent else _folders()
    slugs = [s for s in folders if not only or s in set(only)]
    jobs = [(s, folders[s], quality_only) for s in slugs]
    res = {}
    # one BLAS thread per worker (inherited by the freshly spawned interpreters), else workers oversubscribe the CPU
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for i, (slug, dec) in enumerate(ex.map(_one, jobs), 1):
            res[slug] = dec
            if verbose:
                print(f"[{i}/{len(jobs)}] {slug}: {dec.get('reason')} p={dec.get('kci_p')} dcor={dec.get('residual_dcor')} ({dec['seconds']}s)", flush=True)
    ps = [res[s].get("kci_p") if res[s].get("kci_p") is not None else 1.0 for s in slugs]
    seen = {}
    for s, hp in zip(slugs, holm(ps)):
        r = res[s]; r["holm_p"] = hp
        fp = r.get("fingerprint")
        if fp and fp in seen:
            r.update(selected=False, scale_ablation=False, reason="duplicate_dataset", duplicate_of=seen[fp])
        elif fp:
            seen[fp] = s
    rows = [dict(dataset=s, d=r.get("n_targets"), decision=r.get("reason"), selected=bool(r.get("selected")),
                 scale_ablation=bool(r.get("scale_ablation")), kci_p=r.get("kci_p"), holm_p=r.get("holm_p"),
                 residual_dcor=r.get("residual_dcor"), scale_ratio=r.get("scale_ratio"), n_curation=r.get("n_curation"),
                 n_features=r.get("n_features"), is_ordinal=r.get("is_ordinal"), error=r.get("error")) for s, r in res.items()]
    return pd.DataFrame(rows)


def _clean(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return v.item() if isinstance(v, np.generic) else v


def _dump_like(original: str, obj: dict) -> str:
    """Re-serialise with the file's own convention (indent 2, ASCII-escaped unless the file holds raw non-ASCII)."""
    ascii_ok = json.dumps(json.loads(original), indent=2, default=str) == original
    return json.dumps(obj, indent=2, default=str, ensure_ascii=ascii_ok)


def _results_file(dependent: bool) -> str:
    return f"metadata/kci_screen{'_dependent' if dependent else ''}.csv"


def write_flags(df: pd.DataFrame, verbose: bool = True, dependent: bool = False) -> int:
    """Store an all-targets screen result (rows of screen_all / kci_screen.csv) in each dataset's description.json.

    Sets FLAG (bool) and `kci_screen` (decision, p-values, effect size, thresholds). Returns the number of
    datasets flagged as conditionally dependent."""
    folders = _dependent_folders() if dependent else _folders()
    n_true = 0
    for row in df.to_dict("records"):
        folder = folders.get(row["dataset"])
        if folder is None:
            continue
        f = folder / "description.json"
        text = f.read_text(encoding="utf-8")
        desc = json.loads(text)
        flag = row["decision"] in FLAG_DECISIONS
        n_true += flag
        desc.pop(FLAG, None); desc.pop("kci_screen", None)
        desc[FLAG] = bool(flag)
        desc["kci_screen"] = {
            "protocol": PROTOCOL, "target_dim": _clean(row.get("d")),
            "targets": list(desc.get("target_cols", [])),
            "decision": row["decision"],
            "kci_p": _clean(row.get("kci_p")), "holm_p": _clean(row.get("holm_p")),
            "residual_dcor": _clean(row.get("residual_dcor")), "scale_ratio": _clean(row.get("scale_ratio")),
            "n_curation": _clean(row.get("n_curation")),
            "thresholds": {"alpha": ALPHA, "effect_min": EFFECT_MIN, "scale_ratio_max": SCALE_RATIO_MAX},
            "results_file": _results_file(dependent),
        }
        f.write_text(_dump_like(text, desc), encoding="utf-8")
    if verbose:
        print(f"wrote {FLAG} into {len(df)} description.json files ({n_true} true)")
    return n_true


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--quality_only", action="store_true")
    ap.add_argument("--out", help="CSV path (default: metadata/kci_screen.csv, or kci_screen_dependent.csv with --dependent)")
    ap.add_argument("--dependent", action="store_true",
                    help="screen dependent_datasets/ (its own Holm family) -> metadata/kci_screen_dependent.csv")
    ap.add_argument("--apply_csv", help=f"only write {FLAG} into description.json from this result CSV")
    a = ap.parse_args(argv)
    if a.apply_csv:
        write_flags(pd.read_csv(a.apply_csv), dependent=a.dependent)
        return
    df = screen_all(a.only, a.workers, a.quality_only, dependent=a.dependent)
    out = a.out or str(REPO / _results_file(a.dependent))
    df.to_csv(out, index=False)
    dep = int((df.selected | df.scale_ablation).sum())
    print(f"\n{len(df)} datasets, {dep} conditionally dependent ({100 * dep / len(df):.1f}%) -> {out}")
    print(df["decision"].value_counts().to_string())
    if not a.only and not a.quality_only:
        write_flags(df, dependent=a.dependent)


if __name__ == "__main__":
    main()
