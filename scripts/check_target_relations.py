"""Transparent check: is any target a deterministic function (binning, monotone map, formula) of
another target, of the other targets jointly, or of a single feature?  Uses only X.parquet/Y.parquet.

Usage: python scripts/check_target_relations.py [--out index/target_relation_report.csv]

Tests (all thresholds fixed here, no tuning per dataset; rows capped to 20000, seed 0):
 T1  pair  a->b : leave-one-out "neighbour in rank order" predictor. Sort rows by a, predict b_i as the mean of
     b at the two adjacent distinct-rank neighbours (ties: mean of the other rows with equal a). R2 = 1-SSE/SST.
     A binning, step, monotone or smooth deterministic map of a gives R2 ~ 1; noisy real relations give much less.
     Needs >=2 distinct a values.  FLAG if R2 >= R2_PAIR (0.995).
 T2  joint : target b vs ALL other targets, degree-2 polynomial ridge (tiny alpha), 5-fold CV R2.
     FLAG if CV R2 >= R2_JOINT (0.9999)  (catches sums / ratios / formulas over several targets).
 T3  feature->target: same predictor as T1 with a = one feature (numeric). REVIEW only (never auto-drop):
     a target that is a function of one input can be legitimate (noise-free simulators), but is reported.
 T4  low cardinality: target with <= 10 distinct values (ordinal / class-like). REVIEW only.
Decision: DROP if T1 or T2 fires (a target is a deterministic function of the other targets);
          REVIEW if only T3/T4 fire; else OK. Every number is written to the CSV.
"""
import csv, sys, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from multitarget_datasets._core import read_xy, xy_dir  # noqa: E402
R2_PAIR, R2_JOINT, MAXN = 0.995, 0.9999, 20000

def nn_r2(a, b):
    """LOO R2 of predicting b from a with rank-neighbour means."""
    m = np.isfinite(a) & np.isfinite(b); a, b = a[m], b[m]
    n = len(a)
    if n < 30 or np.unique(a).size < 2 or np.var(b) == 0: return np.nan
    o = np.argsort(a, kind="mergesort"); a, b = a[o], b[o]
    ua, inv = np.unique(a, return_inverse=True)
    cnt = np.bincount(inv); sm = np.bincount(inv, weights=b)
    # ties: mean of the other rows with the same a; single rows: mean of the group means of the previous/next distinct a
    mean_g = sm / cnt
    prev, nxt = np.r_[np.nan, mean_g[:-1]], np.r_[mean_g[1:], np.nan]
    nb = np.where(np.isnan(prev), nxt, np.where(np.isnan(nxt), prev, (prev + nxt) / 2))
    cnt_i = cnt[inv]
    pred = np.where(cnt_i > 1, (sm[inv] - b) / np.maximum(cnt_i - 1, 1), nb[inv])
    sst = ((b - b.mean())**2).sum()
    return float(1 - ((b - pred)**2).sum() / sst)

def joint_cv_r2(Z, y, folds=5, alpha=1e-8):
    m = np.isfinite(Z).all(1) & np.isfinite(y); Z, y = Z[m], y[m]
    n = len(y)
    if n < 60 or Z.shape[1] == 0 or np.var(y) == 0: return np.nan
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    cols = [np.ones(n)] + [Z[:, i] for i in range(Z.shape[1])]
    for i in range(Z.shape[1]):
        for j in range(i, Z.shape[1]): cols.append(Z[:, i] * Z[:, j])
    P = np.column_stack(cols)
    if P.shape[1] > n // 2: P = P[:, :1 + Z.shape[1]]            # too few rows: linear only
    idx = np.random.default_rng(0).permutation(n); parts = np.array_split(idx, folds)
    sse = 0.0
    for p in parts:
        tr = np.setdiff1d(idx, p)
        A = P[tr]; w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ y[tr])
        sse += ((y[p] - P[p] @ w)**2).sum()
    return float(1 - sse / ((y - y.mean())**2).sum())

def check(folder):
    X, Y = read_xy(folder, build_missing=False)
    if len(Y) > MAXN:
        s = np.random.default_rng(0).choice(len(Y), MAXN, replace=False); X, Y = X.iloc[s], Y.iloc[s]
    Yv = Y.to_numpy(float); d = Yv.shape[1]
    desc = json.loads((folder / "description.json").read_text())
    names = desc["target_cols"]
    t1 = []; t2 = []
    for i in range(d):
        for j in range(d):
            if i != j:
                r = nn_r2(Yv[:, i], Yv[:, j])
                if np.isfinite(r) and r >= R2_PAIR: t1.append((names[i], names[j], round(r, 5)))
    best_pair = max([nn_r2(Yv[:, i], Yv[:, j]) for i in range(d) for j in range(d) if i != j] + [np.nan], key=lambda v: -1 if not np.isfinite(v) else v)
    for j in range(d):
        r = joint_cv_r2(np.delete(Yv, j, 1), Yv[:, j])
        if np.isfinite(r) and r >= R2_JOINT: t2.append((names[j], round(r, 6)))
    t3 = []
    Xn = X.apply(pd.to_numeric, errors="coerce")
    for c in Xn.columns:
        xv = Xn[c].to_numpy(float)
        for j in range(d):
            r = nn_r2(xv, Yv[:, j])
            if np.isfinite(r) and r >= R2_PAIR: t3.append((str(c), names[j], round(r, 5)))
    t4 = [names[j] for j in range(d) if np.unique(Yv[np.isfinite(Yv[:, j]), j]).size <= 10]
    dec = "DROP" if (t1 or t2) else ("REVIEW" if (t3 or t4) else "OK")
    return dict(dataset=folder.name, family=folder.parent.name, n=len(Y), d_y=d, decision=dec,
                max_pair_r2=None if not np.isfinite(best_pair) else round(best_pair, 4),
                T1_pair_function=json.dumps(t1), T2_joint_function=json.dumps(t2),
                T3_feature_function=json.dumps(t3[:10]), T4_low_cardinality=json.dumps(t4))

def main():
    out = ROOT / "index" / "target_relation_report.csv"
    if "--out" in sys.argv: out = Path(sys.argv[sys.argv.index("--out") + 1])
    rows = []
    for f in sorted((ROOT / "data").glob("*/dataset_*")):
        if xy_dir(f) is None:
            print(f.name, "skipped (recipe-only, not built locally)", flush=True); continue
        rows.append(check(f)); print(rows[-1]["dataset"], rows[-1]["decision"], flush=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    from collections import Counter; print(Counter(r["decision"] for r in rows))
main()
