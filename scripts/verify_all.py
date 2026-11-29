"""Run the acceptance verifier over every dataset and check that metadata/ lists exactly these datasets.
Usage: python scripts/verify_all.py"""
import csv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_dataset import verify, ROOT
bad = 0; n = 0
for f in sorted((ROOT / "data").glob("*/dataset_*")):
    ok, _, errors, warnings = verify(f); n += 1
    if not ok: bad += 1; print("FAIL", f.name, errors)
ids = {f.name for f in (ROOT / "data").glob("*/dataset_*")}
for name in ("licenses.csv", "redistribution_assessment.csv"):
    with open(ROOT / "metadata" / name, encoding="utf-8", newline="") as fh:
        rows = {r["dataset_id"] for r in csv.DictReader(fh)}
    if rows != ids:
        bad += 1; print("FAIL", name, "stale:", sorted(rows - ids), "missing:", sorted(ids - rows))
print(f"{n} datasets checked, {bad} failed")
sys.exit(1 if bad else 0)
