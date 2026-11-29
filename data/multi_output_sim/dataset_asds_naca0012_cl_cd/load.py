"""NACA0012 Airfoil - Lift and Drag coefficients from 18 shape parameters.

Source (CC BY 4.0, SU2 runs; Euler or RANS is not recorded):
  paulcon/as-data-sets GitHub:
    https://raw.githubusercontent.com/paulcon/as-data-sets/a463bb39f4b7602c697a0cb2d3465259a8ef8a50/aerospace_cfd/NACA0012_Airfoil/NACA0012.txt

1,756 SU2 runs, 1,755 after dropping the duplicated nominal run 945; 18 Hicks-Henne bump shape parameters (inputs);
2 aerodynamic force coefficients (outputs):
  Lift - lift coefficient (C_L)
  Drag - drag coefficient (C_D)

Paper: Lukaczyk et al. (2014) AIAA-2014-1171 "Active subspaces for shape
       optimization"; data from §5.3.1 of Constantine (2015) SIAM book.
"""
from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT

DATA_URL = "https://raw.githubusercontent.com/paulcon/as-data-sets/a463bb39f4b7602c697a0cb2d3465259a8ef8a50/aerospace_cfd/NACA0012_Airfoil/NACA0012.txt"

FEATURE_COLS = [f"x{i:02d}" for i in range(1, 19)]  # x01 .. x18
TARGET_COLS = ['Lift', 'Drag']
DROP_COLS = (['Run'] +
             [f"dlift{i:02d}" for i in range(1, 19)] +
             [f"ddrag{i:02d}" for i in range(1, 19)])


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

    dl_dir = REPO_ROOT / "downloads" / "asds_naca0012_cl_cd"
    dl_dir.mkdir(parents=True, exist_ok=True)
    dest = dl_dir / "NACA0012.txt"

    print("Downloading NACA0012.txt ...")
    with urllib.request.urlopen(DATA_URL) as resp:
        raw = resp.read()
    dest.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"  SHA256={sha}  size={len(raw)}")

    # Single header row: Run,x01,...,x18,Lift,Drag,dlift01,...,ddrag18
    df = pd.read_csv(dest, header=0)
    # drop rows whose inputs repeat an earlier row's inputs: run 945 = run 1 (nominal design), 1756 -> 1755
    df = df[~df.duplicated(subset=FEATURE_COLS, keep="first")].reset_index(drop=True)

    X = df[FEATURE_COLS].astype(float)
    Y = df[TARGET_COLS].astype(float)
    Y.columns = [f"target_{i}" for i in range(len(TARGET_COLS))]

    X.to_parquet(DATA_DIR / "X.parquet", index=False)
    Y.to_parquet(DATA_DIR / "Y.parquet", index=False)
    print(f"Built X {X.shape} and Y {Y.shape}")
    return X, Y


if __name__ == "__main__":
    X, Y = load()
    print(f"X: {X.shape}, Y: {Y.shape}")
