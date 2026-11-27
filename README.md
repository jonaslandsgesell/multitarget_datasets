# multitarget_datasets

161 real-world **multi-target regression datasets** (`dim(y) > 1`, tabular), each with
- **where it comes from**: download URL, sha256 of the source file, the papers, and the sentence of the source that
  declares the target columns (`description.json`),
- **its licence**: the source's own statement, copied word for word (`LICENSE.txt`),
- **how it was built**: a self-contained `load.py` that downloads the source and rebuilds the data exactly.

Built for benchmarking multivariate / probabilistic multi-output regression (e.g. Multivariate ScoringBench).

## Install and use
```bash
git lfs install                      # once; parquet files are stored with Git LFS
git clone https://github.com/jonaslandsgesell/multitarget_datasets.git
cd multitarget_datasets
pip install -e .
```
```python
import multitarget_datasets as mtd
mtd.show_datasets()                  # name, family, licence, redistribution, tier, n, d_x, d_y + X/Y statistics
mtd.show_datasets(family="tabular", print_table=False)
X, Y = mtd.load("uci_tetouan_power")  # pandas DataFrames; Y columns target_0..target_{d_y-1}
mtd.info("uci_tetouan_power")         # description.json: download recipe, source papers, target provenance, licence
```
Command line: `mtd-show [--family tabular] [--no-stats]`.

## What is in it
| family | datasets | | provenance tier | datasets | | data | datasets |
|---|---|---|---|---|---|---|---|
| `tabular` | 85 | | A (declared by the data creators) | 130 | | data shipped (parquet) | 158 |
| `multi_property` | 39 | | B (defined by a paper on this table) | 21 | | recipe-only | 3 |
| `multi_output_sim` | 36 | | C (weaker, see below) | 10 | | | |
| `multi_horizon` | 1 | | | | | | |

Families: `tabular` (observational / measured tables), `multi_property` (several chemical, material or biological
properties of one sample), `multi_output_sim` (outputs of simulators and engineering models), `multi_horizon`
(fixed multi-step forecast columns shipped by the source). The full list with source, host and tier is
[index/INDEX.md](index/INDEX.md).

## Where the data comes from
Every folder `data/<family>/dataset_<slug>/` holds:

| file | content |
|---|---|
| `description.json` | `source_id`, `download_recipe` (URLs, sha256, parse steps), `source_papers`, `target_provenance` (quote + location), `provenance_tier`, `license`, `notes` (dropped columns and why), verification results |
| `LICENSE.txt` | the source's licence statement, verbatim, with URL and retrieval date |
| `load.py` | `download_and_build()` rebuilds the parquets from the public source; `load()` reads them |
| `X.parquet`, `Y.parquet` | features (original names) and targets `target_0..` (original names in `target_cols`); Git LFS |

**Provenance tiers.** **A**: the data creators/uploaders declare these columns as the outputs. **B**: a paper
published or used this exact table with these targets. **C** (weaker): a paper models the same targets jointly on
other data, or the source names the columns as measured outcomes but a different main task. Details and examples:
[docs/collection_method.md](docs/collection_method.md).

The repository merges two independently built collections: 116 datasets collected paper-first and audited
(`provenance/`; 9 more were dropped because their source could not be rebuilt reliably, see
`provenance/reproducibility_drops.jsonl`), and 45 datasets imported from MT_ScoringBench_Datasets (marked `imported_from` in their
`description.json`; datasets in both collections are kept once, see `provenance/import_drops.jsonl`).

## Licences - read this
- **Code and docs: MIT** (`LICENSE`).
- **Each dataset keeps its original licence**: `data/<family>/dataset_<slug>/LICENSE.txt` holds the statement taken from
  the source (URL, retrieval date, verbatim text). `metadata/licenses.csv` lists them, `metadata/redistribution_assessment.csv`
  says why each dataset may be shipped (not legal advice).
- **Recipe-only datasets** (3): when the source grants no right to redistribute the data (no licence stated at the
  source, or terms of use that the provider can revoke), the folder has **no parquets**, only `description.json`, `load.py` and
  `LICENSE.txt`. `mtd.load(name)` then downloads the data from the original source and builds it into a local cache
  (`MTD_CACHE_DIR`, default `~/.cache/multitarget_datasets`) on first use, and checks it against the hashes of the verified
  build. They are marked `redistribution = recipe_only` in `show_datasets()`.
- Shipped data: 109 permissive (attribution / public domain), 14 GPL (R-package data), 6 share-alike (CC BY-SA / ODbL),
  **4 non-commercial only** (CC BY-NC / NC-SA), 12 where the source only labels the data open/public (e.g. OpenML "Public",
  "available for public use"), 8 from MIT repositories with separate data terms (e.g. the CDC NCHS Data User Agreement),
  3 NHANES tables (US public-domain data, NCHS Data User Agreement) and 2 US federal government works whose source
  page states no licence (BTS, Census; 17 U.S.C. 105).
  Read the `LICENSE.txt` before reuse, and cite the source papers in `description.json`.

## Adding a dataset
Copy `templates/dataset_template/` to `data/<family>/dataset_<slug>/`, fill in `load.py` (URLs, target columns,
reading), `description.json` and `LICENSE.txt`, and run `scripts/verify_dataset.py`. Step by step, with the admission
rules and the list of checks: **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Rebuild the data from the original sources
```bash
mtd-regenerate                       # rebuilds every dataset from its public URLs and compares with the committed data
mtd-regenerate --only uci_tetouan_power   # a subset
mtd-regenerate --jobs 8              # parallel rebuilds (default 4)
mtd-regenerate --write               # overwrite the committed parquets (recipe-only datasets: build into the cache)
```
Raw downloads go to `./downloads/` (git-ignored); loaders retry downloads that time out or fail with a server error. The command prints `ok` per dataset when the rebuilt X and Y are
identical to the committed ones (recipe-only: to the stored hashes), and `DIFF`/`FAIL` otherwise (hosts change or disappear).
The comparison uses `pandas.util.hash_pandas_object`, whose values changed with pandas 3: use pandas >= 3 (as the package requires).
A few loaders need extra packages, listed in `description.json` -> `requires` (`pip install -e ".[loaders]"` installs them).

## Conditional-dependence screen (standalone KCI)
Do the targets stay dependent *after conditioning on X*? `multitarget_datasets/kci_screen.py` implements the model-free
screen of ScoringBench's `multivariate_screening` (kernel conditional-independence test KCI, block chain
`Y_j ⊥ Y_<j | X`, Bonferroni-combined; residual distance-correlation >= 0.20; scale ratio <= 500; quality gates for
ordinal targets, feature leakage and redundant targets; Holm recorded) **without any ScoringBench dependency**.
```bash
pip install -e ".[screen]"        # adds causal-learn, scikit-learn
mtd-kci-screen                    # d=2 on all datasets -> metadata/kci_screen_d2.csv
mtd-kci-screen --target_dims 2 3 5 --workers 8 --only uci_tetouan_power
```
The screen uses the first `d` targets in column order (`target_0, ...`) on a fixed 20% curation split (<= 1000 rows).
Committed result at d=2 (`metadata/kci_screen_d2.csv`): **70 of 161 (43%) conditionally dependent** (64 selected + 6 with scale
ratio > 500), 47 KCI not significant, 20 significant but residual dcor < 0.20, 24 rejected as non-continuous
(ordinal/count-like) targets. On the original 116 datasets it gives the same decisions and p-values as ScoringBench's
own screening script.

## Layout
```
data/<family>/dataset_<slug>/   X.parquet  Y.parquet  (Git LFS; none for recipe-only)   description.json   load.py   LICENSE.txt
multitarget_datasets/           the package (show_datasets, load, info, mtd-regenerate, mtd-kci-screen)
scripts/                        verify_dataset.py, verify_all.py, check_target_relations.py, find_duplicates.py,
                                build_index.py, compute_stats.py
templates/dataset_template/     starting point for a new dataset (see CONTRIBUTING.md)
docs/collection_method.md       admission rules, provenance tiers, checks
index/                          INDEX.csv|md (host, found-via paper, original source, tier), target_relation_report.csv
metadata/                       licenses.csv, redistribution_assessment.csv, dataset_stats.csv, kci_screen_d2.csv
provenance/                     audit.jsonl, ledger/, relation_check_drops.jsonl, license_drops.jsonl,
                                reproducibility_drops.jsonl (original collection),
                                import_drops.jsonl (entries of MT_ScoringBench_Datasets not imported, and why)
```

## Known limitations
Some datasets are small (100-300 rows). Audits of the original collection were done by automated agents quoting
fetched source text; a few quotes are paraphrases (see `provenance/audit.jsonl`), and imported datasets were not
re-audited (`audit_status: imported_not_audited`; `target_provenance.verbatim` says whether the quote is verbatim).
The relation check can miss relations hidden by noise and may flag repeated-measure data conservatively. Several
sources contribute many datasets (e.g. 11 Mulan MTR sets, 9 tables from Dheur et al.'s benchmark repository).
