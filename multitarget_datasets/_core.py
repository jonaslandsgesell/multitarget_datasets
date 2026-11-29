from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    d = Path(os.environ.get("MTD_DATA_DIR", REPO / "data"))
    if not d.is_dir():
        raise FileNotFoundError(f"data directory not found: {d} (install with `pip install -e .` from a clone, or set MTD_DATA_DIR)")
    return d


def cache_dir() -> Path:
    """Where recipe-only datasets are built locally (MTD_CACHE_DIR, default ~/.cache/multitarget_datasets)."""
    return Path(os.environ.get("MTD_CACHE_DIR", Path.home() / ".cache" / "multitarget_datasets"))


def _folders() -> dict[str, Path]:
    return {f.name[len("dataset_"):]: f for f in sorted(data_dir().glob("*/dataset_*")) if (f / "description.json").exists()}


DEPENDENCE_FLAG = "has_conditional_multitarget_dependence"


def list_datasets(conditionally_dependent: bool | None = None) -> list[str]:
    """Slugs of all datasets; conditionally_dependent=True/False keeps only those whose description.json flag
    `has_conditional_multitarget_dependence` (d=2 KCI screen, see kci_screen.py) has that value."""
    folders = _folders()
    if conditionally_dependent is None:
        return list(folders)
    return [s for s, f in folders.items()
            if bool(json.loads((f / "description.json").read_text(encoding="utf-8")).get(DEPENDENCE_FLAG)) == conditionally_dependent]


def _folder(name: str) -> Path:
    name = name[len("dataset_"):] if name.startswith("dataset_") else name
    f = _folders().get(name)
    if f is None:
        raise KeyError(f"unknown dataset '{name}'; see show_datasets()")
    return f


def info(name: str) -> dict:
    """Full description.json (download recipe, sources, target provenance, licence, ...)."""
    return json.loads((_folder(name) / "description.json").read_text())


def is_recipe_only(desc: dict) -> bool:
    """True if the licence does not allow us to ship the data: the folder has no parquets, load() builds them locally."""
    return desc.get("redistribution", "full") == "recipe_only"


def content_hash(df: pd.DataFrame) -> str:
    """Same hash as verification.checks.content_hash_X / content_hash_Y in description.json."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]


def xy_dir(folder: Path) -> Path | None:
    """Directory holding X.parquet / Y.parquet of a dataset folder: the folder itself, or the local cache
    for a recipe-only dataset that was built already. None if the data is not available yet."""
    if (folder / "X.parquet").exists():
        return folder
    c = cache_dir() / folder.name[len("dataset_"):]
    return c if (c / "X.parquet").exists() else None


def build(folder: Path, out_dir: Path | None = None) -> None:
    """Run the folder's load.py download_and_build() in an isolated interpreter.

    The parquets are written next to load.py, or into out_dir if given (only loaders of recipe-only datasets
    take that argument)."""
    args = [sys.executable, "-I", str(Path(__file__).with_name("_driver.py")), str(folder / "load.py")]
    if out_dir is not None and Path(out_dir).resolve() != folder.resolve():
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        args.append(str(out_dir))
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"building {folder.name} failed:\n{r.stderr.strip()}")


def read_xy(folder: Path, build_missing: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(X, Y) of a dataset folder; a recipe-only dataset is built from its source on first use."""
    d = xy_dir(folder)
    if d is None:
        desc = json.loads((folder / "description.json").read_text())
        if not (is_recipe_only(desc) and build_missing):
            raise FileNotFoundError(f"no X.parquet/Y.parquet for {folder.name}")
        d = cache_dir() / folder.name[len("dataset_"):]
        print(f"{folder.name}: recipe-only (the licence does not allow shipping the data); "
              f"building it from the source into {d} ...", file=sys.stderr)
        build(folder, d)
        checks = (desc.get("verification") or {}).get("checks", {})
        X, Y = pd.read_parquet(d / "X.parquet"), pd.read_parquet(d / "Y.parquet")
        if checks.get("content_hash_X") and (content_hash(X), content_hash(Y)) != (checks["content_hash_X"], checks["content_hash_Y"]):
            print(f"WARNING {folder.name}: rebuilt data differs from the verified build (the source may have changed; "
                  f"hashes are computed with pandas >= 3)", file=sys.stderr)
        return X, Y
    return pd.read_parquet(d / "X.parquet"), pd.read_parquet(d / "Y.parquet")


def load(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (X, Y); Y columns are target_0..target_{d_y-1}, original names in info(name)['target_cols'].

    Recipe-only datasets (info(name)['redistribution'] == 'recipe_only') are downloaded from the original
    source and built into cache_dir() on first use."""
    return read_xy(_folder(name))


def _row_aligned(name: str, kind: str) -> pd.DataFrame | None:
    folder = _folder(name)
    desc = info(name).get(kind)
    if not desc:
        return None
    d = xy_dir(folder) or folder
    p = d / desc.get("file", f"{kind}.parquet")
    if not p.exists():
        read_xy(folder)  # recipe-only: builds X, Y and the split / groups file into the cache
        p = (xy_dir(folder) or folder) / desc.get("file", f"{kind}.parquet")
    return pd.read_parquet(p)


def load_split(name: str) -> pd.DataFrame | None:
    """Fixed split prescribed by the data creators (row-aligned with load(name)), or None if the dataset has none.

    Column info(name)['split']['column'] holds the assignment (train / validation / test, or a fold number);
    info(name)['split'] gives the protocol and the source's quote."""
    return _row_aligned(name, "split")


def load_groups(name: str) -> pd.DataFrame | None:
    """Group labels for a grouped split (row-aligned with load(name)), or None if the dataset has none.

    Column info(name)['groups']['column'] is the group id (e.g. subject, site, article); rows of one group should
    not be split between training and test. info(name)['groups']['meaning'] says what a group is."""
    return _row_aligned(name, "groups")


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
    """Overview of all datasets: name, family, licence, redistribution, provenance tier, n, d_x, d_y and X/Y statistics.

    stats=True reads precomputed statistics (metadata/dataset_stats.csv and, if present, the d=2 conditional-dependence
    screen metadata/kci_screen_d2.csv) and computes missing ones from the parquets (never downloads recipe-only data).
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
             "redistribution": d.get("redistribution", "full"), "tier": d.get("provenance_tier"),
             "n": d["n_observations"], "d_x": d["d_x"], "d_y": d["d_y"], "size_capped": d["size_capped"],
             "cond_dep": d.get(DEPENDENCE_FLAG), "split": "split" in d, "groups": "groups" in d}
        if stats:
            s = cached.get(slug)
            if s is None and xy_dir(f) is not None:
                s = _stats(*read_xy(f, build_missing=False))
            r.update(s or {})
            if kci is not None and slug in kci.index:
                k = kci.loc[slug]
                r["kci_d2"] = k["decision"]; r["kci_d2_p"] = k["kci_p"]; r["kci_d2_dcor"] = k["residual_dcor"]
        rows.append(r)
    df = pd.DataFrame(rows)
    if print_table:
        with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 250, "display.max_colwidth", 48):
            print(df.drop(columns=["title"], errors="ignore").to_string(index=False))
    return df
