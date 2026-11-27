"""Precompute X/Y statistics for show_datasets(): writes metadata/dataset_stats.csv."""
import pandas as pd
from multitarget_datasets import _core
rows = []
for slug, f in _core._folders().items():
    X, Y = pd.read_parquet(f / "X.parquet"), pd.read_parquet(f / "Y.parquet")
    rows.append({"slug": slug, **_core._stats(X, Y)})
pd.DataFrame(rows).to_csv(_core.REPO / "metadata" / "dataset_stats.csv", index=False)
print(len(rows), "datasets")
