# Collection method: Admission rules, provenance and checks

This document outlines the admission criteria, provenance standards, and automated quality gates enforced for datasets in `multitarget_datasets`.

## Admission rules

1. **Targets come from a source, never from us.** Target columns must be explicitly defined as outputs/targets/responses by the original data creators, uploaders, or in an associated peer-reviewed paper. We never promote arbitrary features to targets.
2. **Regression.** At least two numeric targets with continuous or many-valued distributions; no classification labels, one-hot encodings, or binary codes.
3. **Public download.** Direct public download link or anonymous API (UCI, OpenML, Zenodo, figshare, GitHub, CDC, etc.).
4. **Tabular format.** Structured observations $\times$ features; raw images, audio, or signals are included only when accompanied by pre-extracted tabular feature matrices.
5. **Sample size.** At least 100 observations. Tables exceeding 100,000 rows are stored as reproducible sorted random subsamples of 100,000 rows (flagged `size_capped` in metadata).
6. **Distinctness.** Only one entry per original table: duplicate releases, trivial subsets, or normalized variations are rejected.
7. **Reproducibility.** Each dataset includes a standalone `load.py` script verifying that the committed parquet files can be rebuilt from the original source URLs.
8. **Licence verification.** The original license statement is transcribed verbatim into `LICENSE.txt`. All shipped datasets grant open redistribution rights (no non-commercial-only restrictions).

## Provenance tiers (`provenance_tier`)

Each dataset is tagged with a provenance tier reflecting how the target variables were declared:

| Tier | Definition | Example |
|---|---|---|
| **A** | Primary creators/uploaders explicitly declare these columns as targets/outputs (e.g. data paper, official documentation, UCI role "Target", OpenML default target attribute). | UCI 514: *"There are two outputs (i.e. next-day maximum and minimum air temperatures) in this data."* |
| **B** | A subsequent peer-reviewed study uses this exact table for multi-target regression and establishes these target columns. | Feldman et al. (2023) define *(F7, F9)* as joint response variables. |

*(All datasets currently shipped in `data/` belong to Tier A or B; no Tier C datasets are included).*

## Quality checks

Every dataset in the repository must pass an automated verification pipeline:

| Check | Tool / Script | Purpose |
|---|---|---|
| **Acceptance** | `scripts/verify_dataset.py` (all: `scripts/verify_all.py`) | Schema validation, target counts ($d_y \ge 2$), non-degenerate target distributions, rank verification of $Y$, collinearity checks ($\mathrm{corr} < 0.999$), feature-target leakage checks, and metadata integrity. |
| **Duplicates** | `scripts/find_duplicates.py` | Detects redundant or subset tables across the collection (distributional and decile checks). |
| **Target Relations** | `scripts/check_target_relations.py` | Flags deterministic functional maps, formulas, or trivial relationships between targets. |
| **Reproducibility** | `mtd-regenerate` | Verifies that `load.py` rebuilds the exact local parquet data from original source URLs. |
| **Conditional Dependence** | `mtd-kci-screen` | Tests whether targets remain dependent after conditioning on inputs $X$ (Kernel Conditional Independence test). |
