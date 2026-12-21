"""Rebuild X.parquet / Y.parquet of every dataset from its public source and compare with the committed copy.

Datasets in dependent_datasets/ are included; their split.parquet / groups.parquet are compared as well.

    mtd-regenerate                 # all datasets (downloads into ./downloads/, git-ignored)
    mtd-regenerate --only uci_tetouan_power uci_gas_turbine_co_nox
    mtd-regenerate --write         # overwrite the committed parquets with the rebuilt ones (default: build in a temp dir, only compare)

Recipe-only datasets (no committed parquets, see README "Licences") are compared with the content hashes stored in
description.json (verification.checks.content_hash_X / _Y); with --write they are built into the local cache
(MTD_CACHE_DIR, default ~/.cache/multitarget_datasets), never into the repository.
"""
import argparse
import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ._core import REPO, _dependent_folders, _folders, build, cache_dir, content_hash, is_recipe_only


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="dataset slugs (default: all)")
    ap.add_argument("--jobs", type=int, default=4, help="parallel rebuilds (slow hosts idle for minutes per export)")
    ap.add_argument("--write", action="store_true", help="overwrite committed parquets")
    a = ap.parse_args(argv)
    folders = {**_folders(), **_dependent_folders()}
    slugs = a.only or list(folders)
    (REPO / "downloads").mkdir(exist_ok=True)

    def run(s):
        f = folders[s]
        desc = json.loads((f / "description.json").read_text())
        recipe = is_recipe_only(desc)
        if a.write:
            work, out = f, (cache_dir() / s if recipe else f)
        else:  # build in a scratch copy so committed files stay untouched
            root = Path(tempfile.mkdtemp())
            work = out = root / "data" / f.parent.name / f.name
            work.parent.mkdir(parents=True); shutil.copytree(f, work)
            (root / "downloads").symlink_to(REPO / "downloads")  # shared download cache
        try:
            build(work, out)
        except RuntimeError as exc:
            lines = str(exc).strip().splitlines()
            return s, "FAIL ", lines[-1] if lines else str(exc)
        if a.write:
            return s, "ok   ", ""
        side = [desc[k].get("file", f"{k}.parquet") for k in ("split", "groups") if desc.get(k)]
        got = tuple(content_hash(pd.read_parquet(out / n)) for n in ["X.parquet", "Y.parquet", *side])
        if recipe:
            checks = (desc.get("verification") or {}).get("checks", {})
            ref = (checks.get("content_hash_X"), checks.get("content_hash_Y"))
            got = got[:2]
        else:
            ref = tuple(content_hash(pd.read_parquet(f / n)) for n in ["X.parquet", "Y.parquet", *side])
        return s, ("ok   " if got == ref else "DIFF "), "(recipe-only: compared with the stored hashes)" if recipe else ""

    ok = bad = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for s, tag, msg in ex.map(run, slugs):
            ok += tag == "ok   "; bad += tag != "ok   "
            print(f"{tag} {s} {msg}".rstrip(), flush=True)
    print(f"{ok} reproduced, {bad} failed/different of {len(slugs)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
