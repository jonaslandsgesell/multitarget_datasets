from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    d = Path(os.environ.get("MTD_DATA_DIR", REPO / "data"))
    if not d.is_dir():
        raise FileNotFoundError(f"data directory not found: {d} (install with `pip install -e .` from a clone, or set MTD_DATA_DIR)")
    return d


def _folders() -> dict[str, Path]:
    return {f.name[len("dataset_"):]: f for f in sorted(data_dir().glob("*/dataset_*")) if (f / "description.json").exists()}


def list_datasets() -> list[str]:
    """Slugs of all datasets."""
    return list(_folders())


def _folder(name: str) -> Path:
    name = name[len("dataset_"):] if name.startswith("dataset_") else name
    f = _folders().get(name)
    if f is None:
        raise KeyError(f"unknown dataset '{name}'; see show_datasets()")
    return f


def info(name: str) -> dict:
    """Full description.json (download recipe, sources, target provenance, licence, ...)."""
    return json.loads((_folder(name) / "description.json").read_text())


def load(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (X, Y); Y columns are target_0..target_{d_y-1}, original names in info(name)['target_cols']."""
    f = _folder(name)
    return pd.read_parquet(f / "X.parquet"), pd.read_parquet(f / "Y.parquet")


def _stats(X: pd.DataFrame, Y: pd.DataFrame) -> dict:
    Xn = X.apply(pd.to_numeric, errors="coerce")
    num = Xn.notna().any(axis=0)
    yv = Y.to_numpy(float)
    sd = np.nanstd(yv, axis=0)
    with np.errstate(all="ignore"):
        c = np.corrcoef(np.where(np.isfinite(yv), yv, np.nanmean(yv, axis=0)), rowvar=False)
    off = np.abs(c[np.triu_indices(c.shape[0], 1)])
    return {
        "x_numeric_cols": int(num.sum()),
        "x_nan_frac": round(float(X.isna().to_numpy().mean()), 4),
        "y_nan_frac": round(float(np.isnan(yv).mean()), 4),
        "y_mean_abs_corr": round(float(np.nanmean(off)), 3),
        "y_max_abs_corr": round(float(np.nanmax(off)), 3),
        "y_std_min": float(np.nanmin(sd)),
        "y_std_max": float(np.nanmax(sd)),
    }


def show_datasets(stats: bool = True, family: str | None = None, print_table: bool = True) -> pd.DataFrame:
    """Overview of all datasets: name, family, licence, n, d_x, d_y and X/Y statistics.

    stats=True reads precomputed statistics (metadata/dataset_stats.csv and, if present, the d=2 conditional-dependence screen metadata/kci_screen_d2.csv) and computes any missing ones from the parquets.
    Returns the DataFrame (and prints it unless print_table=False).
    """
    cache = REPO / "metadata" / "dataset_stats.csv"
    cached = pd.read_csv(cache).set_index("slug").to_dict("index") if (stats and cache.exists()) else {}
    kci_file = REPO / "metadata" / "kci_screen_d2.csv"
    kci = pd.read_csv(kci_file).set_index("dataset") if (stats and kci_file.exists()) else None
    rows = []
    for slug, f in _folders().items():
        d = json.loads((f / "description.json").read_text())
        if family and d["task_family"] != family:
            continue
        r = {"name": slug, "title": d["name"], "family": d["task_family"],
             "license": (d.get("license_verified") or {}).get("license", d.get("license")),
             "n": d["n_observations"], "d_x": d["d_x"], "d_y": d["d_y"], "size_capped": d["size_capped"]}
        if stats:
            s = cached.get(slug) or _stats(pd.read_parquet(f / "X.parquet"), pd.read_parquet(f / "Y.parquet"))
            r.update(s)
            if kci is not None and slug in kci.index:
                k = kci.loc[slug]
                r["kci_d2"] = k["decision"]; r["kci_d2_p"] = k["kci_p"]; r["kci_d2_dcor"] = k["residual_dcor"]
        rows.append(r)
    df = pd.DataFrame(rows)
    if print_table:
        with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 250, "display.max_colwidth", 48):
            print(df.drop(columns=["title"], errors="ignore").to_string(index=False))
    return df
