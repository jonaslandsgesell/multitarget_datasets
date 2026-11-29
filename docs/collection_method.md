# How the datasets were collected and accepted

This repository merges two collections that were built independently with the same goal, real multi-target
regression data with targets that a source declares:

| part | datasets | how it was built | where the details are |
|---|---|---|---|
| original collection | 116 | paper-first search by automated agents ("miners"), each dataset checked by `scripts/verify_dataset.py`, an independent provenance audit and a licence review | `provenance/audit.jsonl`, `provenance/ledger/`, `provenance/agent_protocol_original.md`; 9 datasets whose source could not be rebuilt reliably were removed later (`provenance/reproducibility_drops.jsonl`) |
| imported from MT_ScoringBench_Datasets | 45 | curated list of datasets for Multivariate ScoringBench, targets declared by the uploader or by a cited paper; converted to this layout and checked by the same scripts | `imported_from` and `audit_status: imported_not_audited` in each `description.json` |

Of the 68 entries of MT_ScoringBench_Datasets, 16 were already here (the original collection's version is kept),
3 hosted on Kaggle (login required) were not imported, and 4 failed the checks below (1 target leakage in
`verify_dataset.py`, 3 deterministic relations between targets in `check_target_relations.py`); each decision is listed
in `provenance/import_drops.jsonl`.

## Admission rules

1. **Targets come from a source, never from us.** The target columns must be named as outputs / targets /
   responses by the data creators or uploaders, or by a paper. We never promote a feature to a target. How strong
   that source is, is recorded as the provenance tier (below).
2. **Regression.** At least two numeric targets with at least 3 distinct values each (10+ recommended); no
   one-hot blocks, no binary or class-like codes.
3. **Public download.** A direct URL or an anonymous API (UCI, OpenML, Zenodo, figshare, GitHub raw, CDC, ...).
4. **Tabular.** Rows x features; images, signals and graphs only when the source ships a feature table.
5. **At least 100 rows.** Tables with more than 100 000 rows are stored as a random subsample of 100 000 rows
   (`numpy.random.default_rng(0)`, sorted), flagged `size_capped`, with the full size in `n_observations`.
6. **Distinct.** One dataset per source table: train/test splits, subsets and normalised copies count once.
   `verify_dataset.py` rejects content duplicates (same target statistics as another folder).
7. **Reproducible.** `load.py` must rebuild the data from the source (`mtd-regenerate` prints `ok`); sources that
   cannot be downloaded reliably are dropped (`provenance/reproducibility_drops.jsonl`).
8. **Licence checked.** The licence statement is copied verbatim from the source into `LICENSE.txt`. If it does not
   allow redistribution, the dataset is kept as a **recipe** only (see README, "Licences").

## Provenance tiers (`provenance_tier`)

| tier | meaning | example |
|---|---|---|
| **A** | the data creators / uploaders declare exactly these columns as the outputs (data descriptor, README, UCI role "Target", OpenML `default_target_attribute`, challenge definition) | UCI 514: "There are two outputs (i.e. next-day maximum and minimum air temperatures) in this data." |
| **B** | a later paper published or used this exact table as a multi-target task and defined these targets | Feldman et al. (2023) define (F7, F9) as the response of the protein table |
| **C** | weaker: a paper models the same target set jointly on *other* data, or the source lists the columns as measured outcomes but states a different main task | NHANES blood pressure: systolic/diastolic modelled jointly on a Chinese cohort |

No tier C dataset is left after the manual review (they came from the import; the original collection accepted only A and B). If new ones come in, leave them out with
`show_datasets()` -> `df[df.tier != "C"]` if your use needs the stricter standard. `target_provenance.quote`
is verbatim when `target_provenance.verbatim` is true; otherwise it summarises the cited source.

## Checks every dataset passes

| check | script | what it tests |
|---|---|---|
| acceptance | `scripts/verify_dataset.py` (all: `scripts/verify_all.py`) | required fields, shapes, `target_0..` columns, numeric targets, >= 3 distinct values, full rank of Y, no two targets with abs(corr) > 0.999, no target copied into X (abs(corr) > 0.9999), provenance fields, `LICENSE.txt`, no content duplicate |
| duplicates | `scripts/find_duplicates.py` | no two datasets share the same data: identical columns, targets with the same distribution (deciles within 1% of the std: subsamples, copies with rows removed), or targets whose values are contained in a column of another dataset (filtered copies, same data with other targets); every pair it reports is decided by hand |
| target relations | `scripts/check_target_relations.py` | no target is a binning / monotone map / formula of other targets (numbers in `index/target_relation_report.csv`) |
| reproducibility | `mtd-regenerate` | `load.py` rebuilds exactly the committed parquets (recipe-only: the stored hashes) from the public source |
| conditional dependence | `mtd-kci-screen` | do the targets stay dependent given X (`metadata/kci_screen_d2.csv`, flag `has_conditional_multitarget_dependence` + `kci_screen` in `description.json`) - informative, not an admission rule; Multivariate ScoringBench uses only flagged datasets |

