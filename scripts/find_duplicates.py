"""Find datasets that contain the same data, also when one copy was filtered, subsampled or uses other targets.

    python scripts/find_duplicates.py

Three checks over all datasets (recipe-only ones only if built locally); numeric columns with more than
MIN_UNIQUE distinct values only:

1. Identical columns: same sorted values (row order does not matter): the same rows of the same measurement.
2. Similar targets: std and all 9 deciles of two targets agree within 1% of the std: catches copies with rows
   removed and other random subsamples of the same source.
3. Contained targets: at least 90% of a target's distinct values occur in one column (feature or target) of another
   dataset that has at most twice as many distinct values: catches subsets / filtered copies, and the same data
   published with other target columns.
   (Compared on a hash-based sample of the values of non-integer columns; values found in more than COMMON datasets
   are ignored, so only rare values such as 0.183724 count.)

Every pair needs a decision by hand: drop one copy, or explain in the notes why both are kept.
"""
import hashlib
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multitarget_datasets._core import _folders, read_xy, xy_dir  # noqa: E402

MIN_UNIQUE = 20  # fewer distinct values (codes, one-hot, calendar) match by chance
DECILE_TOL = 0.01  # check 2: max decile difference, in units of the target's std
CONTAINED, SAMPLE, COMMON = 0.9, 8, 3  # check 3: share of values, keep values with hash % SAMPLE == 0, drop common values


def numeric(values):
    values = pd.to_numeric(values, errors="coerce").dropna()
    return values.to_numpy(np.float64) if values.nunique() > MIN_UNIQUE else None


def main():
    columns = defaultdict(set)  # check 1: fingerprint -> {(dataset, column)}
    deciles = []  # check 2: (dataset, target, deciles, std)
    sampled = []  # check 3: one DataFrame (value hash, dataset, column, is_target) per column
    n = 0
    for slug, folder in _folders().items():
        if xy_dir(folder) is None:
            continue
        X, Y = read_xy(folder, build_missing=False)
        Y.columns = json.loads((folder / "description.json").read_text())["target_cols"]
        n += 1
        for c, values in pd.concat([X, Y], axis=1).items():
            if (v := numeric(values)) is None:
                continue
            columns[hashlib.sha1(np.sort(v.astype(np.float32)).tobytes()).hexdigest()].add((slug, c))
            if not np.all(v == np.round(v)):  # integer ranges overlap by chance
                h = pd.util.hash_array(np.unique(v.astype(np.float32)))
                sampled.append(pd.DataFrame({"h": h[h % SAMPLE == 0], "ds": slug, "col": c, "target": c in Y.columns}))
            if c in Y.columns:
                deciles.append((slug, c, np.quantile(v, np.linspace(0.1, 0.9, 9)), v.std()))

    pairs = defaultdict(lambda: ([], [], []))  # (a, b) -> (identical columns, similar targets, contained targets)
    for members in columns.values():
        for (a, ca), (b, cb) in combinations(sorted(members), 2):
            if a != b:
                pairs[a, b][0].append((ca, cb))
    for (a, ca, qa, sa), (b, cb, qb, sb) in combinations(sorted(deciles, key=lambda t: t[:2]), 2):
        tol = DECILE_TOL * min(sa, sb)
        if a != b and abs(sa - sb) <= tol and np.abs(qa - qb).max() <= tol:
            pairs[a, b][1].append((ca, cb))
    s = pd.concat(sampled, ignore_index=True)
    s = s[s.groupby("h").ds.transform("nunique") <= COMMON]
    t = s[s.target]
    size = s.groupby(["ds", "col"]).size()
    m = t.merge(s, on="h", suffixes=("", "_b"))
    hits = m[m.ds != m.ds_b].groupby(["ds", "col", "ds_b", "col_b"]).size()
    for (a, ca, b, cb), k in hits.items():
        if size[a, ca] >= 10 and k / size[a, ca] >= CONTAINED and size[b, cb] <= 2 * size[a, ca]:
            pairs[tuple(sorted((a, b)))][2].append((ca, cb) if a < b else (cb, ca))

    for (a, b), (same, similar, contained) in sorted(pairs.items()):
        print(f"{a}  <->  {b}")
        for name, found in (("identical columns", same), ("similar targets", similar), ("contained targets", contained)):
            found = sorted(set(found))
            if found:
                print(f"    {name} ({len(found)}): {found[:6]}{' ...' if len(found) > 6 else ''}")
    print(f"\n{n} datasets compared, {len(pairs)} pairs share data")
    return int(bool(pairs))


if __name__ == "__main__":
    sys.exit(main())
