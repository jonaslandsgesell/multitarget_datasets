# multitarget_datasets

104 real-world **multi-target regression datasets** (`dim(y) > 1`, tabular, i.i.d.), each with
- **where it comes from**: download URL, sha256 of the source file, the papers, and the sentence of the source that
  declares the target columns (`description.json`),
- **its licence**: the source's own statement, copied word for word (`LICENSE.txt`),
- **how it was built**: a self-contained `load.py` that downloads the source and rebuilds the data exactly.

Built for benchmarking multivariate / probabilistic multi-output regression (e.g. Multivariate ScoringBench).
Datasets with non-i.i.d. structures (group labels or creator-prescribed splits) are kept separately in [`dependent_datasets/`](dependent_datasets/README.md).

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

| family | datasets | | provenance tier | datasets |
|---|---|---|---|---|
| `tabular` | 58 | | A (declared by the data creators) | 82 |
| `multi_property` | 16 | | B (defined by a paper on this table) | 22 |
| `multi_output_sim` | 29 | | C (weaker, see below) | 0 |
| `multi_horizon` | 1 | | | |

Families: `tabular` (observational / measured tables), `multi_property` (several chemical, material or biological
properties of one sample), `multi_output_sim` (outputs of simulators and engineering models), `multi_horizon`
(fixed multi-step forecast columns shipped by the source). The full list with source, host and tier is
[index/INDEX.md](index/INDEX.md). Experimental datasets with group structures or creator-prescribed splits are in
[dependent_datasets/README.md](dependent_datasets/README.md).

## Where the data comes from
Every folder `data/<family>/dataset_<slug>/` holds:

| file | content |
|---|---|
| `description.json` | `source_id`, `download_recipe` (URLs, sha256, parse steps), `source_papers`, `target_provenance` (quote + location), `provenance_tier`, `license`, `notes` (dropped columns and why), verification results |
| `LICENSE.txt` | the source's licence statement, verbatim, with URL and retrieval date |
| `load.py` | `download_and_build()` rebuilds the parquets from the public source; `load()` reads them |
| `X.parquet`, `Y.parquet` | features (original names) and targets `target_0..` (original names in `target_cols`); Git LFS |

**Layout of the parquets.** All parquets of a dataset are **row-aligned**: row *i* of `X.parquet` and `Y.parquet`
is the same observation (same row filter, same subsample; written together by `download_and_build()`, plain `RangeIndex`, no index or id column to join on).
- `X.parquet`: one column per feature, original source names (`feature_cols` in `description.json`); numeric, or
  `category` / string for categorical features (one datetime column: `DateTime` in `uci_tetouan_power`); missing
  values as NaN.
- `Y.parquet`: columns `target_0 .. target_{d_y-1}`, float64, in the order of `target_cols` (the original names); a
  target can be NaN where the source did not measure it (rows with all targets missing are dropped).
- `mtd.load(name)` returns these tables as `(X, Y)`.

**Provenance tiers.** **A**: the data creators/uploaders declare these columns as the outputs. **B**: a paper
published or used this exact table with these targets. **C** (weaker): a paper models the same targets jointly on
other data, or the source names the columns as measured outcomes but a different main task. Details and examples:
[docs/collection_method.md](docs/collection_method.md).

**Discrete targets.** `discrete_targets` in `description.json` lists every target with at most 30 distinct values,
plus single targets with more values on a coarse grid (e.g. `Sepal.Width` in `openml_iris_sepalwidth_petallength`: grid step 0.1; `lodging` in `agridat_australia_soybean_traits`: grid step 0.25)
(`n_unique`; `grid_step` = spacing of the values, `null` if they are not on a regular grid). Density-based scores such
as the NLL can be gamed on such targets (sharp peaks on the grid points) and become unstable; dequantize them
(add uniform noise of width `grid_step`) or score them with CRPS / energy score only.

The collection was assembled through a systematic literature search and benchmark review, followed by manual audits of every source (verifying target declarations in the original papers, reproducibility of download/build recipes, and license terms). Datasets with extreme feature counts (>1000 features) were removed, and datasets requiring grouped splits or creator-prescribed partitions are maintained separately in [`dependent_datasets/`](dependent_datasets/README.md): **104 clean, i.i.d. datasets** remain in `data/`. Datasets identified during auditing that require specialized group splits are documented in `provenance/dropped_needs_group_split.txt`.

## Licences - read this
- **Code and docs: MIT** (`LICENSE`).
- **Each dataset keeps its original licence**: `data/<family>/dataset_<slug>/LICENSE.txt` holds the statement taken from
  the source (URL, retrieval date, verbatim text). `metadata/licenses.csv` lists them, `metadata/redistribution_assessment.csv`
  says why each dataset may be shipped (not legal advice).
- **All datasets ship data directly as parquets** (Git LFS). None is restricted to non-commercial use.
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
mtd-regenerate --write               # overwrite the committed parquets
```
Raw downloads go to `./downloads/` (git-ignored); loaders retry downloads that time out or fail with a server error. The command prints `ok` per dataset when the rebuilt X and Y are
identical to the committed ones, and `DIFF`/`FAIL` otherwise (hosts change or disappear).
The comparison uses `pandas.util.hash_pandas_object`, whose values changed with pandas 3: use pandas >= 3 (as the package requires).
A few loaders need extra packages, listed in `description.json` -> `requires` (`pip install -e ".[loaders]"` installs them).

## Conditional-dependence screen (KCI) and the flag `has_conditional_multitarget_dependence`
Do the targets stay dependent *after conditioning on X*? `multitarget_datasets/kci_screen.py` runs a model-free screen
over **all targets** of a dataset (kernel conditional-independence test KCI, block chain `Y_j ⊥ Y_<j | X` for
j = 2..d_y, Bonferroni-combined; largest pairwise residual distance correlation >= 0.18; scale ratio <= 500; quality
gates for ordinal targets, feature leakage and redundant targets; Holm recorded). It needs no ScoringBench code; it is
the protocol (`kci_continuous_audited_v4`) of Multivariate ScoringBench, whose default `scoringbench` source reads the
flag below. (v3 screened only the first two targets and gated on their residual dcor.)
```bash
pip install -e ".[screen]"        # adds causal-learn, scikit-learn
mtd-kci-screen                    # all datasets in data/ -> metadata/kci_screen.csv + flag in every description.json
mtd-kci-screen --dependent        # dependent_datasets/ as its own family -> metadata/kci_screen_dependent.csv + flags
mtd-kci-screen --apply_csv metadata/kci_screen.csv   # only (re)write the flags from the committed result
mtd-kci-screen --workers 8 --only uci_tetouan_power   # ad-hoc; does not touch description.json
```
The screen uses a fixed curation split of the rows where all targets are present: max(20% of the rows, min(n, 200))
rows, capped at 1000. Datasets with n <= 200 are therefore screened on all their rows; below 200 rows a 20% split
leaves KCI too little power.

**The flag.** Every `description.json` carries the result:

- `has_conditional_multitarget_dependence`: `true` when the decision is `selected` or `scale_ratio`, i.e. the KCI test
  rejects conditional independence at alpha = 0.05, the residual distance correlation of at least one target pair is
  >= 0.18 and the targets are continuous. (`scale_ratio`: dependent, but the targets' standard deviations differ by
  more than 500x.)
- `kci_screen`: protocol, `target_dim` (= d_y), the target names, `decision`, `kci_p`, `holm_p`, `residual_dcor` (the
  largest pair), `scale_ratio`, `n_curation`, thresholds.

`mtd.list_datasets(conditionally_dependent=True)` lists the flagged datasets; `show_datasets()` shows the column `cond_dep`.

Committed result (`metadata/kci_screen.csv`): **64 of 104 (62%) conditionally dependent** (44 selected + 20 with
scale ratio > 500), 12 KCI not significant, 11 significant but residual dcor < 0.18, 16 rejected as non-continuous
(ordinal/count-like) targets, 1 rejected for target leakage. A new dataset gets its flag by rerunning `mtd-kci-screen`
(all datasets: Holm is over the family). `dependent_datasets/`, screened as its own family
(`metadata/kci_screen_dependent.csv`): 15 of 20 conditionally dependent.

## Layout
```
data/<family>/dataset_<slug>/   X.parquet  Y.parquet  (Git LFS)   description.json   load.py   LICENSE.txt
dependent_datasets/             experimental datasets with group structure or fixed splits (see dependent_datasets/README.md)
multitarget_datasets/           the package (show_datasets, load, info, mtd-regenerate, mtd-kci-screen)
scripts/                        verify_dataset.py, verify_all.py, check_target_relations.py, find_duplicates.py,
                                build_index.py, compute_stats.py
templates/dataset_template/     starting point for a new dataset (see CONTRIBUTING.md)
docs/collection_method.md       admission rules, provenance tiers, checks
index/                          INDEX.csv|md (host, found-via paper, original source, tier), target_relation_report.csv
metadata/                       licenses.csv, redistribution_assessment.csv, dataset_stats.csv, kci_screen.csv, kci_screen_dependent.csv
provenance/                     audit.jsonl, ledger/, relation_check_drops.jsonl, license_drops.jsonl,
                                reproducibility_drops.jsonl (original collection),
                                import_drops.jsonl (datasets not imported during review, and why)
```

## Known limitations
Some datasets are relatively small (100–300 rows). While every dataset, target declaration, and license was manually reviewed and audited against its primary sources, human errors or subtle misinterpretations of domain-specific tables remain possible (please report any discrepancies via an issue or pull request). The target-relation check can miss non-linear dependencies obscured by noise. Finally, several providers contribute multiple benchmark tables (e.g. 10 Mulan MTR datasets, 7 tables from Dheur et al.'s benchmark repository).
