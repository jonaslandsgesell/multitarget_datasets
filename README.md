# multitarget_datasets

127 real-world **multi-target regression datasets** (`dim(y) > 1`, tabular), each with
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
mtd.load_split("uci_gas_turbine_co_nox")   # creators' fixed split, row-aligned with load(); None if there is none
mtd.load_groups("knee_contact_force")      # group ids for a grouped split (here: subject); None if there is none
```
Command line: `mtd-show [--family tabular] [--no-stats]`.

## What is in it
| family | datasets | | provenance tier | datasets | | data | datasets |
|---|---|---|---|---|---|---|---|
| `tabular` | 65 | | A (declared by the data creators) | 103 | | data shipped (parquet) | 127 |
| `multi_property` | 29 | | B (defined by a paper on this table) | 24 | | recipe-only | 0 |
| `multi_output_sim` | 32 | | C (weaker, see below) | 0 | | | |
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
| `split.parquet` | only where the data creators prescribe a split (8 datasets: `uci_gas_turbine_co_nox`, `tomato_nir_taste_compounds`, `statlib_tecator_meat_nir`, `prospectr_nirsoil_chimiometrie2006`, `e3sm_elm_wetland_methane`, `uci_ujiindoorloc`, `nh3_h2_combustion_jsr`; CV folds: `uci_communities_crime_unnorm`): row-aligned column `split` (train / validation / test) or `fold`, described in the field `split` of `description.json` (protocol + quote of the source); Git LFS |
| `groups.parquet` | where rows cluster by a group taken from the source (16 datasets): row-aligned group-id column for a grouped split (e.g. GroupKFold), described in the field `groups` of `description.json` (column, n_groups, meaning, `basis`). `basis = source`: the source or a paper on this data splits by this group, with `quote` + `location` (8: `nh3_h2_combustion_jsr` condition, `gene_mastu_pedestal_linear` equilibrium, `nao_drifter_velocity` drifter, `maison_llf_recovery` participant, `milk_nir_transmittance_composition` cow, `austrian_nir_soil_spectral_library` site, `eucalyptus_f2_hybrid_gs` family, `ksu_wheat_enduse_quality_gs` breeding line). `basis = structure`: the group is real (a source column) but no source splits by it, `source_protocol` says what the source does instead (8: `knee_contact_force` subject, `aisi12l14_turning_roughness_descriptors` specimen, `nuclear_subsized_tensile` and `aluminum_alloy_textmined_tensile` article, `avonet_bird_morphology` and `kothari_leaf_litter_chemistry` taxon, `uci_beijing_multisite_air_quality` and `ucph_sugar_process_fluorescence` week); Git LFS |

**Layout of the parquets.** All parquets of a dataset are **row-aligned**: row *i* of `X.parquet`, `Y.parquet`,
`split.parquet` and `groups.parquet` is the same observation (same row filter, same subsample; written together by
`download_and_build()`, plain `RangeIndex`, no index or id column to join on). Join them by position, e.g.
`pd.concat([X, Y, groups], axis=1)`.
- `X.parquet`: one column per feature, original source names (`feature_cols` in `description.json`); numeric, or
  `category` / string for categorical features (one datetime column: `DateTime` in `uci_tetouan_power`); missing
  values as NaN.
- `Y.parquet`: columns `target_0 .. target_{d_y-1}`, float64, in the order of `target_cols` (the original names); a
  target can be NaN where the source did not measure it (rows with all targets missing are dropped).
- `split.parquet`: the column named in `description.json` -> `split.column` (`split` with values `train` /
  `validation` / `test`, or `fold` with the creators' CV fold number), plus optional source columns that define it
  (e.g. `year`, `file`, `set`).
- `groups.parquet`: the column named in `description.json` -> `groups.column` holds one id per group (int or string;
  never NaN); rows with the same id must stay on the same side of a split. Further columns are optional coarser or finer groupings or time
  stamps from the source (e.g. `set` = week in `milk_nir_transmittance_composition`, `male` / `female` parents in
  `eucalyptus_f2_hybrid_gs`), explained in `groups.meaning`. A group column may also be a feature (then it is in X as well).
- `mtd.load(name)`, `mtd.load_split(name)` and `mtd.load_groups(name)` return these tables in this aligned order
  (`None` if the dataset has no split / groups).

**Provenance tiers.** **A**: the data creators/uploaders declare these columns as the outputs. **B**: a paper
published or used this exact table with these targets. **C** (weaker): a paper models the same targets jointly on
other data, or the source names the columns as measured outcomes but a different main task. Details and examples:
[docs/collection_method.md](docs/collection_method.md).

**Discrete targets.** `discrete_targets` in `description.json` lists every target with at most 30 distinct values,
plus single targets with more values on a coarse grid (CO in `uci_beijing_multisite_air_quality`: 99 % multiples of 100; SSC in `tomato_nir_taste_compounds`: 97 % multiples of 0.05)
(`n_unique`; `grid_step` = spacing of the values, `null` if they are not on a regular grid). Density-based scores such
as the NLL can be gamed on such targets (sharp peaks on the grid points) and become unstable; dequantize them
(add uniform noise of width `grid_step`) or score them with CRPS / energy score only.

The repository merges two independently built collections: 116 datasets collected paper-first and audited
(`provenance/`; 9 more were dropped because their source could not be rebuilt reliably, see
`provenance/reproducibility_drops.jsonl`), and 45 datasets imported from MT_ScoringBench_Datasets (marked `imported_from` in their
`description.json`; datasets in both collections are kept once, see `provenance/import_drops.jsonl`). A manual review of every
source (November 2026) then dropped 38 of these 161 datasets and added 4 (MEPS panels 19-21, QM8): 127 remain. Dropped datasets
that need a grouped split are listed in `provenance/dropped_needs_group_split.txt`.

## Licences - read this
- **Code and docs: MIT** (`LICENSE`).
- **Each dataset keeps its original licence**: `data/<family>/dataset_<slug>/LICENSE.txt` holds the statement taken from
  the source (URL, retrieval date, verbatim text). `metadata/licenses.csv` lists them, `metadata/redistribution_assessment.csv`
  says why each dataset may be shipped (not legal advice).
- **Recipe-only datasets** (currently none): when the source grants no right to redistribute the data (no licence stated at the
  source, or terms of use that the provider can revoke), the folder has **no parquets**, only `description.json`, `load.py` and
  `LICENSE.txt`. `mtd.load(name)` then downloads the data from the original source and builds it into a local cache
  (`MTD_CACHE_DIR`, default `~/.cache/multitarget_datasets`) on first use, and checks it against the hashes of the verified
  build. They are marked `redistribution = recipe_only` in `show_datasets()`.
- Shipped data: 88 permissive (attribution / public domain), 11 GPL (R-package data), 5 share-alike (CC BY-SA / ODbL),
  12 where the source only labels the data open/public (e.g. OpenML "Public", "available for public use"), 6 from MIT
  repositories with separate data terms (e.g. the CDC NCHS Data User Agreement), 3 MEPS tables (AHRQ, MEPS Data Use Agreement),
  1 refined NHANES table (CC BY 4.0, NCHS Data User Agreement for the underlying data) and 1 US Army survey released for
  public use (ANSUR II). **None is restricted to non-commercial use.**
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

## Conditional-dependence screen (KCI) and the flag `has_conditional_multitarget_dependence`
Do the targets stay dependent *after conditioning on X*? `multitarget_datasets/kci_screen.py` runs a model-free screen
(kernel conditional-independence test KCI, block chain `Y_j ⊥ Y_<j | X`, Bonferroni-combined; residual
distance-correlation >= 0.20; scale ratio <= 500; quality gates for ordinal targets, feature leakage and redundant
targets; Holm recorded). It needs no ScoringBench code; it is the protocol (`kci_continuous_audited_v3`) of
Multivariate ScoringBench, whose default `scoringbench` source reads the flag below.
```bash
pip install -e ".[screen]"        # adds causal-learn, scikit-learn
mtd-kci-screen                    # d=2 on all datasets -> metadata/kci_screen_d2.csv + flag in every description.json
mtd-kci-screen --apply_csv metadata/kci_screen_d2.csv   # only (re)write the flags from the committed result
mtd-kci-screen --target_dims 2 3 5 --workers 8 --only uci_tetouan_power   # ad-hoc; does not touch description.json
```
The screen uses the first `d` targets in column order (`target_0, ...`) on a fixed 20% curation split (<= 1000 rows).

**The flag.** Every `description.json` carries the d=2 result:
- `has_conditional_multitarget_dependence`: `true` when the decision is `selected` or `scale_ratio`, i.e. the KCI test
  rejects conditional independence at alpha = 0.05, the residual distance correlation is >= 0.20 and the targets are
  continuous. (`scale_ratio`: dependent, but the two targets' standard deviations differ by more than 500x.)
- `kci_screen`: protocol, `target_dim`, the two target names, `decision`, `kci_p`, `holm_p`, `residual_dcor`,
  `scale_ratio`, `n_curation`, thresholds.

`mtd.list_datasets(conditionally_dependent=True)` lists the flagged datasets; `show_datasets()` shows the column `cond_dep`.

Committed result at d=2 (`metadata/kci_screen_d2.csv`): **54 of 127 (43%) conditionally dependent** (49 selected + 5 with scale
ratio > 500), 37 KCI not significant, 20 significant but residual dcor < 0.20, 16 rejected as non-continuous
(ordinal/count-like) targets. On the original 116 datasets it gives the same decisions and p-values as ScoringBench's
former screening script. A new dataset gets its flag by rerunning `mtd-kci-screen` (all datasets: Holm is over the family).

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
sources contribute many datasets (e.g. 10 Mulan MTR sets, 7 tables from Dheur et al.'s benchmark repository).
