"""Run the acceptance verifier over every dataset. Usage: python scripts/verify_all.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_dataset import verify, ROOT
bad = 0; n = 0
for f in sorted((ROOT / "data").glob("*/dataset_*")):
    ok, _, errors, warnings = verify(f); n += 1
    if not ok: bad += 1; print("FAIL", f.name, errors)
print(f"{n} datasets checked, {bad} failed")
sys.exit(1 if bad else 0)
