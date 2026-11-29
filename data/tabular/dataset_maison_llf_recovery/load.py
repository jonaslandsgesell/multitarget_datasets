"""MAISON-LLF wearable sensor recovery outcomes dataset.

Sources:
  Zenodo 17943110 (CC0 1.0):
    https://zenodo.org/api/records/17943110/files/maison-llf-features.csv/content
  Paper: Ray, Mishra, Abedi, Chu, Ahmad & Khan 2026, arXiv:2608.23531; data paper: Abedi, Chu & Khan 2025, Sci Data, doi:10.1038/s41597-025-05069-7

5 targets: SIS, OHS, OKS, TUG, ChairStand (clinical outcomes predicted from daily sensor features).
1008 participant-day instances, 46 sensor features, 5 clinical targets.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT

# Download URL
FEATURES_URL = "https://zenodo.org/api/records/17943110/files/maison-llf-features.csv/content"
FEATURES_SHA256 = "1887404c8645dc5ccce98e7dc7ed4460850526d1d7c5ce7933fa7a5876b4dcb7"

TARGET_COLS = ["sis", "ohs", "oks", "tug", "chairstand"]
ID_COLS = ["participant", "timestamp", "clinical-timestamp"]
SUBSCORE_PREFIXES = ["sis-", "ohs-", "oks-"]


def load():
    """Return (X, Y) from local parquet files."""
    import pandas as pd
    X = pd.read_parquet(DATA_DIR / "X.parquet")
    Y = pd.read_parquet(DATA_DIR / "Y.parquet")
    return X, Y


def download_and_build():
    """Re-download source CSV and rebuild X.parquet / Y.parquet."""
    import urllib.request
    import hashlib
    import pandas as pd

    dl_dir = REPO_ROOT / "downloads" / "maison_llf_recovery"
    dl_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dl_dir / "maison-llf-features.csv"

    # Download
    print("Downloading maison-llf-features.csv ...")
    with urllib.request.urlopen(FEATURES_URL) as resp:
        raw = resp.read()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != FEATURES_SHA256:
        raise ValueError(f"SHA256 mismatch: expected {FEATURES_SHA256}, got {actual}")
    csv_path.write_bytes(raw)

    # Parse
    df = pd.read_csv(csv_path)

    # Identify columns
    subscores = [c for c in df.columns if any(c.startswith(p) for p in SUBSCORE_PREFIXES)]
    feature_cols = [c for c in df.columns if c not in TARGET_COLS + ID_COLS + subscores]

    X = df[feature_cols].copy()
    Y = df[TARGET_COLS].copy().astype(float)

    # Convert TUG=0 to NaN (physically impossible; affects participant 9 only)
    Y.loc[Y["tug"] == 0, "tug"] = np.nan

    # Rename Y to target_0..target_4
    Y.columns = [f"target_{i}" for i in range(len(TARGET_COLS))]

    # groups: participant (18 x 56 days) and biweekly assessment window (4 per participant, 14 days each),
    # from the source id columns; no rows are dropped, so the source row order is kept
    window = df.groupby("participant")["clinical-timestamp"].rank(method="dense").astype(int)
    groups = pd.DataFrame({"participant": df["participant"].astype(int), "window": window,
                           "clinical_date": df["clinical-timestamp"].astype(str), "date": df["timestamp"].astype(str)})

    X.to_parquet(DATA_DIR / "X.parquet", index=False)
    Y.to_parquet(DATA_DIR / "Y.parquet", index=False)
    groups.to_parquet(DATA_DIR / "groups.parquet", index=False)  # row-aligned with X and Y
    print(f"Built X {X.shape} and Y {Y.shape}")
    return X, Y


def load_groups():
    """Columns participant, window (1-4, biweekly assessment window of the participant), clinical_date, date;
    same row order as X and Y."""
    import pandas as pd
    return pd.read_parquet(DATA_DIR / "groups.parquet")


if __name__ == "__main__":
    import sys
    if "--build" in sys.argv:
        download_and_build()
    X, Y = load()
    print(f"X: {X.shape}, Y: {Y.shape}")
