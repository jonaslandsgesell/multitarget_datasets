# multitarget_datasets

125 real-world **multi-target regression datasets** (`dim(y) > 1`, tabular), each from a public no-login source,
with provenance, a verified licence statement and an automated check that the targets are native and non-deterministic.
Built for benchmarking multivariate / probabilistic multi-output regression.

## Install and use
```bash
git lfs install                      # once; parquet files are stored with Git LFS
git clone https://github.com/jonaslandsgesell/multitarget_datasets.git
cd multitarget_datasets
pip install -e .
```
```python
import multitarget_datasets as mtd
mtd.show_datasets()                  # name, family, licence, n, d_x, d_y + X/Y statistics (DataFrame)
mtd.show_datasets(family="tabular", print_table=False)
X, Y = mtd.load("uci_tetouan_power")  # pandas DataFrames; Y columns target_0..target_{d_y-1}
mtd.info("uci_tetouan_power")         # description.json: download recipe, source papers, target provenance, licence
```
Command line: `mtd-show [--family tabular] [--no-stats]`. `show_datasets()` also lists the result of the d=2 conditional-dependence screen below (`kci_d2`).

## Regenerate the data from the original sources (single command)
```bash
mtd-regenerate                       # rebuilds all 125 datasets from their public URLs and compares with the committed parquets
mtd-regenerate --only uci_tetouan_power   # a subset
mtd-regenerate --write               # overwrite the committed parquets with the rebuilt ones
```
Raw downloads go to `./downloads/` (git-ignored, not committed). The command prints `ok` per dataset when the
rebuilt X and Y are identical to the committed ones, and `DIFF`/`FAIL` otherwise (hosts change or disappear).
Each dataset folder also has a self-contained `load.py` with `download_and_build()`.

## Conditional-dependence screen (standalone KCI)
Do the targets stay dependent *after conditioning on X*? `multitarget_datasets/kci_screen.py` implements the model-free
screen of ScoringBench's `multivariate_screening` (kernel conditional-independence test KCI, block chain
`Y_j ⊥ Y_<j | X`, Bonferroni-combined; residual distance-correlation >= 0.20; scale ratio <= 500; quality gates for
ordinal targets, feature leakage and redundant targets; Holm recorded) **without any ScoringBench dependency**. It
reproduces that code's p-values and decisions exactly on the datasets compared.
```bash
pip install -e ".[screen]"        # adds causal-learn, scikit-learn
mtd-kci-screen                    # d=2 on all datasets -> metadata/kci_screen_d2.csv
mtd-kci-screen --target_dims 2 3 5 --workers 8 --only uci_tetouan_power
```
The screen uses the first `d` targets in column order (`target_0, ...`) on a fixed 20% curation split (<= 1000 rows).
Committed result at d=2 (`metadata/kci_screen_d2.csv`, 125 datasets): **48 (38%) conditionally dependent** (42 selected + 6 with scale
ratio > 500), 41 KCI not significant, 18 significant but residual dcor < 0.20, 18 rejected as non-continuous (ordinal/count-like)
targets. The standalone run gives the same decisions and p-values as ScoringBench's own screening script on all 125.

## Layout
```
data/<family>/dataset_<slug>/   X.parquet  Y.parquet  (Git LFS)   description.json   load.py   LICENSE.txt
multitarget_datasets/           the package (show_datasets, load, info, mtd-regenerate)
multitarget_datasets/kci_screen.py   standalone KCI conditional-dependence screen (mtd-kci-screen)
scripts/                        verify_dataset.py, verify_all.py, check_target_relations.py, build_index.py, compute_stats.py
index/                          INDEX.csv|md (host, found-via paper, original source, tier), target_relation_report.csv
metadata/                       licenses.csv, redistribution_assessment.csv, dataset_stats.csv, excluded_scoringbench.json
provenance/                     COLLECTION_PROTOCOL.md, audit.jsonl, ledger/, relation_check_drops.jsonl, license_drops.jsonl
```
Families: `tabular` 49, `multi_property` 43, `multi_output_sim` 32, `multi_horizon` 1.

## How datasets were accepted
Native targets declared by the data creators (tier A) or by a peer-reviewed benchmark paper (tier B); numeric regression
targets only; public download; >= 100 rows; sources <= 50 MB (larger ones stored as a 100k-row subsample, flagged
`size_capped`); max 3 datasets per source; no mirrors of datasets already in ScoringBench's OpenML manifests; no
feature promoted to a target. Every dataset passed `scripts/verify_dataset.py` (`python scripts/verify_all.py`), an
independent provenance audit (`provenance/audit.jsonl`), the reproducible target-relation check
(`python scripts/check_target_relations.py`: no target is a binning/monotone map/formula/closure of the others;
numbers in `index/target_relation_report.csv`) and a licence/redistribution review.

## Licences - read this
- **Code and docs: MIT** (`LICENSE`).
- **Each dataset keeps its original licence**: `data/<family>/dataset_<slug>/LICENSE.txt` holds the statement fetched from
  the source (URL, retrieval date, verbatim text). `metadata/licenses.csv` lists them.
- Redistribution review (`metadata/redistribution_assessment.csv`, not legal advice): datasets whose source grants no
  right to redistribute were removed (`provenance/license_drops.jsonl`). Kept: 95 permissive, 13 GPL (R-package data),
  4 share-alike (ODbL / CC BY-SA), **5 non-commercial only** (CC BY-NC / NC-SA), 6 where the source only labels the data
  open/public ("Public", "Other (Open)", "available for public use"), 2 from MIT repositories with separate data terms
  (CDC NCHS Data User Agreement; NYC TLC / EPA data). Read the `LICENSE.txt` before reuse, and cite the source papers in `description.json`.

## Known limitations
Some datasets are small (100-300 rows). Audits were done by automated agents quoting fetched source text; a few quotes are
paraphrases (see `provenance/audit.jsonl`). The relation check can miss relations hidden by noise and may flag
repeated-measure data conservatively.
