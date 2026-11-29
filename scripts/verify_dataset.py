"""Shared verifier for a data/<family>/dataset_<slug>/ folder.

Usage (from the repository root, isolated mode):
    python -I scripts/verify_dataset.py data/<family>/dataset_<slug> [--write]

A folder is ACCEPTED only if this script exits 0. With --write the
verification block in description.json is (re)written from the actual data.

Checks (all computed on X.parquet / Y.parquet, never taken from the paper):
  - required description.json fields present; d_y > 1; shapes match JSON
  - Y columns are target_0..target_{d-1}; len(target_cols) == d_y
  - every target numeric, finite share >= 50%, not binary/constant, not one-hot block
  - at least 3 distinct values per target (>= 10 recommended, else warning)
  - Y has full column rank; no pair of targets with |corr| > 0.999
  - no target identical / near-identical (|corr| > 0.9999) to a feature column (promotion / leakage)
  - not a content duplicate of another accepted folder (Y fingerprint)
  - target_provenance has a quote + location; download_recipe has urls; source_papers non-empty;
    LICENSE.txt present; provenance_tier in A/B/C; redistribution in full/recipe_only

Recipe-only datasets (redistribution = "recipe_only": the licence does not allow shipping the data) must not have
parquets in the folder; they are checked on the local build in MTD_CACHE_DIR, which is made from the source
via load.py if it is missing.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # the package, also when it is not installed
from multitarget_datasets._core import is_recipe_only, read_xy  # noqa: E402
REQUIRED = [
    "dataset_id", "source_id", "name", "n_observations", "n_rows", "d_x", "d_y",
    "target_cols", "feature_cols", "drop_cols", "size_capped", "download_recipe",
    "license", "source_papers", "target_provenance", "task_family",
]
TASK_FAMILIES = {"tabular", "multi_property", "multi_output_sim", "multi_horizon"}
TIERS = {"A", "B", "C"}
REDISTRIBUTION = {"full", "recipe_only"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def y_fingerprint(Y: pd.DataFrame) -> str:
    """Order-invariant content fingerprint of the target block."""
    stats = []
    for c in Y.columns:
        v = pd.to_numeric(Y[c], errors="coerce").dropna().to_numpy(dtype=float)
        stats.append((round(float(np.mean(v)), 4), round(float(np.std(v)), 4), len(v)))
    stats.sort()
    return hashlib.sha256(json.dumps(stats).encode()).hexdigest()[:16]


def verify(folder: Path):
    errors: list[str] = []
    warnings: list[str] = []
    desc_path = folder / "description.json"
    if not desc_path.exists():
        return False, {}, ["missing description.json"], []
    desc = json.loads(desc_path.read_text())
    for k in REQUIRED:
        if k not in desc:
            errors.append(f"description.json missing field '{k}'")
    if desc.get("task_family") not in TASK_FAMILIES:
        errors.append(f"task_family must be one of {sorted(TASK_FAMILIES)}")
    if desc.get("dataset_id") != folder.name:
        errors.append("dataset_id must equal folder name")
    if desc.get("provenance_tier") not in TIERS:
        errors.append(f"provenance_tier must be one of {sorted(TIERS)}")
    if desc.get("redistribution", "full") not in REDISTRIBUTION:
        errors.append(f"redistribution must be one of {sorted(REDISTRIBUTION)}")
    recipe = is_recipe_only(desc)
    for f in ("load.py", "LICENSE.txt") + (() if recipe else ("X.parquet", "Y.parquet")):
        if not (folder / f).exists():
            errors.append(f"missing {f}")
    if recipe and any((folder / f).exists() for f in ("X.parquet", "Y.parquet")):
        errors.append("recipe_only dataset must not ship X.parquet / Y.parquet")
    if errors:
        return False, desc, errors, warnings

    X, Y = read_xy(folder)
    n, d_y = Y.shape
    d_x = X.shape[1]
    checks: dict = {}

    if d_y <= 1:
        errors.append(f"d_y={d_y} (must be > 1)")
    if len(X) != n:
        errors.append(f"X rows {len(X)} != Y rows {n}")
    if list(Y.columns) != [f"target_{i}" for i in range(d_y)]:
        errors.append("Y columns must be target_0..target_{d-1}")
    if len(desc["target_cols"]) != d_y:
        errors.append("len(target_cols) != d_y")
    if desc["d_y"] != d_y or desc["d_x"] != d_x or desc["n_rows"] != n:
        errors.append(f"JSON (n_rows,d_x,d_y)=({desc['n_rows']},{desc['d_x']},{desc['d_y']}) "
                      f"!= data ({n},{d_x},{d_y})")
    if desc["n_observations"] < n:
        errors.append("n_observations < n_rows")
    if not desc["size_capped"] and desc["n_observations"] != n:
        errors.append("n_observations != n_rows but size_capped is false")

    # target-level checks
    Yn = Y.apply(pd.to_numeric, errors="coerce")
    per_target = {}
    for c in Y.columns:
        if not pd.api.types.is_numeric_dtype(Y[c]):
            errors.append(f"{c} not numeric dtype ({Y[c].dtype})")
        v = Yn[c]
        finite = np.isfinite(v.to_numpy(dtype=float))
        nun = int(v[finite].nunique())
        per_target[c] = {"nunique": nun, "finite_share": round(float(finite.mean()), 4)}
        if finite.mean() < 0.5:
            errors.append(f"{c}: <50% finite values")
        if nun <= 2:
            errors.append(f"{c}: only {nun} distinct values (binary/constant -> not regression)")
        elif nun < 10:
            warnings.append(f"{c}: only {nun} distinct values (check it is not ordinal/class)")
    vals = Yn.to_numpy(dtype=float)
    complete = vals[np.isfinite(vals).all(axis=1)]
    if len(complete) >= max(d_y + 1, 10):
        if np.isin(complete, [0.0, 1.0]).all() and np.allclose(complete.sum(axis=1), 1):
            errors.append("Y is a one-hot block (classification)")
        std = complete.std(axis=0)
        z = (complete - complete.mean(axis=0)) / np.where(std > 0, std, 1)
        rank = int(np.linalg.matrix_rank(z, tol=1e-8 * max(z.shape)))
        checks["y_rank"] = rank
        if rank < d_y:
            errors.append(f"Y rank {rank} < d_y {d_y} (a target is a linear function of others)")
        C = np.corrcoef(complete, rowvar=False)
        iu = np.triu_indices(d_y, 1)
        maxc = float(np.nanmax(np.abs(C[iu]))) if d_y > 1 else 0.0
        checks["max_abs_target_corr"] = round(maxc, 5)
        if maxc > 0.999:
            errors.append(f"two targets near-identical (|corr|={maxc:.5f})")
        elif maxc > 0.99:
            warnings.append(f"targets highly correlated (|corr|={maxc:.4f})")
    else:
        errors.append("fewer than 10 complete target rows")

    # promotion / leakage: target equal to some feature
    Xn = X.apply(pd.to_numeric, errors="coerce")
    leak = []
    for c in Y.columns:
        y = Yn[c]
        for xc in Xn.columns:
            x = Xn[xc]
            m = y.notna() & x.notna()
            if m.sum() < 10:
                continue
            if np.allclose(x[m].to_numpy(float), y[m].to_numpy(float)):
                leak.append((c, xc, 1.0)); continue
            if x[m].std() > 0 and y[m].std() > 0:
                r = abs(np.corrcoef(x[m], y[m])[0, 1])
                if r > 0.9999:
                    leak.append((c, xc, round(float(r), 6)))
    if leak:
        errors.append(f"target(s) duplicated in X (leak/promotion): {leak[:5]}")

    # provenance fields
    tp = desc.get("target_provenance") or {}
    if not tp.get("quote") or not tp.get("location"):
        errors.append("target_provenance needs 'quote' and 'location'")
    if not (desc.get("download_recipe") or {}).get("urls"):
        errors.append("download_recipe.urls empty")
    if not desc.get("source_papers"):
        errors.append("source_papers empty")
    if desc.get("task_family") == "multi_horizon":
        warnings.append("multi_horizon family (allowed but least preferred)")

    # dedupe: content duplicate of another dataset (Y fingerprint)
    fp = y_fingerprint(Y)
    checks["y_fingerprint"] = fp
    for other in (ROOT / "data").glob("*/dataset_*"):
        if other == folder or not (other / "description.json").exists():
            continue
        try:
            od = json.loads((other / "description.json").read_text())
            ofp = (od.get("verification") or {}).get("checks", {}).get("y_fingerprint")
        except Exception:
            continue
        if ofp == fp:
            errors.append(f"content duplicate of {other.name}")

    checks.update({
        "n_rows": n, "d_x": d_x, "d_y": d_y, "per_target": per_target,
        "y_dtypes": {c: str(t) for c, t in Y.dtypes.items()},
        "shape_fingerprint": f"{n}x{d_x}+{d_y}",
        "content_hash_X": hashlib.sha256(pd.util.hash_pandas_object(X, index=False).values.tobytes()).hexdigest()[:16],
        "content_hash_Y": hashlib.sha256(pd.util.hash_pandas_object(Y, index=False).values.tobytes()).hexdigest()[:16],
    })
    return _pack(not errors, desc, errors, warnings, checks)


def _pack(ok, desc, errors, warnings, checks):
    desc = dict(desc)
    desc["verification"] = {
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "verifier": "scripts/verify_dataset.py",
        "passed": ok, "errors": errors, "warnings": warnings, "checks": checks,
    }
    return ok, desc, errors, warnings


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    folder = (ROOT / argv[0]).resolve() if not Path(argv[0]).is_absolute() else Path(argv[0])
    ok, desc, errors, warnings = verify(folder)
    if "--write" in argv and desc:
        (folder / "description.json").write_text(json.dumps(desc, indent=2, default=str))
    print(json.dumps({"folder": folder.name, "passed": ok, "errors": errors, "warnings": warnings}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
