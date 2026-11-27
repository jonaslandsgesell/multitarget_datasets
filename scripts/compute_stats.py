"""Precompute X/Y statistics for show_datasets(): writes metadata/dataset_stats.csv.
Recipe-only datasets are included when they were built locally (MTD_CACHE_DIR), else skipped."""
import pandas as pd
from multitarget_datasets import _core
rows = []
for slug, f in _core._folders().items():
    if _core.xy_dir(f) is None:
        print("skipped (recipe-only, not built locally):", slug); continue
    X, Y = _core.read_xy(f, build_missing=False)
    rows.append({"slug": slug, **_core._stats(X, Y)})
pd.DataFrame(rows).to_csv(_core.REPO / "metadata" / "dataset_stats.csv", index=False)
print(len(rows), "datasets")
