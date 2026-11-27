"""Rebuild X.parquet / Y.parquet of every dataset from its public source and compare with the committed copy.

    mtd-regenerate                 # all datasets (downloads into ./downloads/, git-ignored)
    mtd-regenerate --only uci_tetouan_power uci_gas_turbine_co_nox
    mtd-regenerate --write         # overwrite the committed parquets with the rebuilt ones (default: build in a temp dir, only compare)
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from ._core import REPO, _folders


def _h(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="dataset slugs (default: all)")
    ap.add_argument("--jobs", type=int, default=4, help="parallel rebuilds (slow hosts such as EcoSIS idle for minutes per export)")
    ap.add_argument("--write", action="store_true", help="overwrite committed parquets")
    a = ap.parse_args(argv)
    folders = _folders()
    slugs = a.only or list(folders)
    from concurrent.futures import ThreadPoolExecutor

    def run(s):
        f = folders[s]
        if not a.write:  # build in a scratch copy so committed files stay untouched
            root = Path(tempfile.mkdtemp())
            work = root / "data" / f.parent.name / f.name
            work.parent.mkdir(parents=True); shutil.copytree(f, work)
            (REPO / "downloads").mkdir(exist_ok=True); (root / "downloads").symlink_to(REPO / "downloads")  # shared download cache
        else:
            work = f
        r = subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("_driver.py")), str(work / "load.py")], capture_output=True, text=True)
        if r.returncode != 0:
            return s, "FAIL ", (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else str(r.returncode))
        if a.write:
            return s, "ok   ", ""
        same = _h(pd.read_parquet(work / "X.parquet")) == _h(pd.read_parquet(f / "X.parquet")) and \
               _h(pd.read_parquet(work / "Y.parquet")) == _h(pd.read_parquet(f / "Y.parquet"))
        return s, ("ok   " if same else "DIFF "), ""

    ok = bad = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for s, tag, msg in ex.map(run, slugs):
            ok += tag == "ok   "; bad += tag != "ok   "
            print(f"{tag} {s} {msg}".rstrip(), flush=True)
    print(f"{ok} reproduced, {bad} failed/different of {len(slugs)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
