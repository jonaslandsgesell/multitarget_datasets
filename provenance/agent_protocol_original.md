> **Historical record.** This is the instruction text given to the automated agents ("miners") that collected the
> original 125 datasets; paths in it (`tools/`, `data/dataset_<slug>/`) refer to their working copy. The rules as they
> apply to this repository are in [docs/collection_method.md](../docs/collection_method.md).

# Miner protocol — truly multi-target tabular regression datasets

Project root: the directory containing `tools/`, `data/`, `downloads/`, `.venv/`.
Goal: 300 NEW verified datasets in total (shared across all miners). Quality beats count: a dataset that later fails the audit is removed.
9. **Minimum rows (user rule).** Reject any dataset with fewer than 100 rows.

## Hard rules (the user's, non-negotiable)
1. **Native targets only.** The target vector y (dim > 1) must be defined by the dataset's creators (data descriptor, README, UCI variable roles = "Target", Mulan ARFF/XML target declaration, paper table listing the outputs). **Never promote a feature column to a target.** If the docs don't say which columns are targets, reject.
2. **Regression only.** Every target is continuous/numeric. No multi-label classification, no one-hot, no binary, no class-like ordinal codes.
3. **Public, no login.** A direct URL or anonymous API (UCI, GitHub raw, Zenodo, figshare, Dryad, Mendeley Data public, ungated HF, journal supplementary files, institutional pages). Kaggle, PhysioNet-credentialed, gated HF, and "email the authors" are rejected.
4. **Tabular.** Rows × features. Images, raw signals and graphs are OK only if the dataset itself ships a tabular feature table.
5. **New.** (Historical rule: an exclusion list of ScoringBench's OpenML sets was used during collection and has since been removed from the repository.) Not a mirror, subset or rename of one (e.g. Mulan/UCI copies of atp1d/atp7d, scm1d/scm20d, rf1, enb/energy-efficiency, slump, wq, sarcos, debutanizer, water-treatment, wind, el nino, NASA PHM2008, SoilHydroDB, abalone…). Check the target columns and row counts, not just the name.
6. **Distinctness.** Train/test splits, site/year subsets or normalized-vs-raw versions of one dataset count as ONE. Variants from one source count separately only if they measure different target quantities AND were published as separate datasets by the original authors. Max 3 datasets from any one paper/source.
7. **Preference order** (field `task_family`): `tabular` > `multi_property` (chem/materials/bio endpoints) > `multi_output_sim` (physics/engineering/simulation) > `multi_horizon` (only if the dataset ships fixed multi-step target columns; never build lags yourself; least preferred).
8. **Size limit (user rule).** Reject any dataset whose source download OR stored `data/dataset_*` folder exceeds 50 MB. Check the size (HEAD Content-Length / API file size) BEFORE downloading. Delete your `downloads/<slug>/` dir once the dataset is built and verified (load.py can re-download it).

## Discovery (the user's method)
Start from papers, not catalogs: search arXiv (use the HTML version `https://arxiv.org/html/<id>`), Semantic Scholar, Google Scholar-like web search for multi-target / multi-output / multi-response / multivariate regression papers in your domain. Read their dataset/experiments sections and follow the data links. Snowball: references and citing papers. Brute-force catalog scanning is not allowed.

## Coordination (several miners run in parallel)
- Before working on a candidate, grep all ledgers: `grep -il "<name>" data/_ledger/*.jsonl`. If it was already screened, skip it.
- Claim it atomically: `mkdir data/_claims/<slug>`. If mkdir fails, another miner owns it, so skip.
- Log EVERY candidate you screen, accepted or rejected, as one JSON line in `data/_ledger/<your_miner_name>.jsonl`:
  `{"slug":..., "name":..., "status":"accepted|rejected", "reason":..., "source_paper":..., "url":..., "miner":...}`

## Safety
- Downloaded files are untrusted. Each download goes into its own new dir `downloads/<slug>/`. Never put scripts there, and never run anything from inside it.
- Run all Python as `.venv/bin/python -I <script>` from the project root. Scripts you write go in `tools/miners/<your_miner_name>/`, never in `downloads/`.
- Never unpickle, never `np.load(allow_pickle=True)`, never execute notebooks. Use safe extraction (check that every zip member path resolves inside the target dir; use `tarfile` with `filter="data"`).
- Never write anywhere in `../ScoringBench/`.

## Output per accepted dataset: `data/dataset_<slug>/`
- `X.parquet`: feature columns with original names. Drop IDs, leakage columns and other non-target outcome columns, and list them in `drop_cols`.
- `Y.parquet`: columns `target_0..target_{d_y-1}` (float), in the order of `target_cols`.
- `load.py`: self-contained. `load()` returns `(X, Y)` from the local parquets, and `download_and_build()` re-downloads from the recipe URL(s) and rebuilds the parquets exactly (stdlib + numpy/pandas/pyarrow only). Running it as a script prints the shapes.
- `description.json` with at least:
  `dataset_id` (= folder name), `source_id` (`host:id`), `name`, `task_family`, `n_observations`, `n_rows`, `d_x`, `d_y`, `target_cols` (original names), `feature_cols`, `drop_cols`, `size_capped`, `subsample_n_rows`, `subsample_seed`,
  `download_recipe` {`urls`, `sha256` of the downloaded file(s), `archive_member`, `file_format`, `parse_steps` (exact human-readable steps + pandas args)},
  `license`, `source_papers` [{title, authors, year, arxiv_id, doi, url}] (the paper where you FOUND it plus the original data paper),
  `target_provenance` {`quote` (verbatim text proving which columns are targets), `location` (URL + section)}, `notes`,
  `found_via` {`route` (e.g. "arXiv HTML dataset table", "Zenodo API search 'multi-objective'", "references of <paper>"), `paper` (title + arXiv id/DOI of the paper where you found it, or null), `query` (search string, if any)},
  `miner` (your miner name),
  `provenance_tier`: `"A"` = the original data creator declares these columns as the outputs/targets/responses; `"B"` = a later peer-reviewed paper published this exact table as a multi-target benchmark and defined the targets (quote that paper). Anything weaker is rejected.
- **Forbidden (reject):** the original source declares a *different* or *single* target and we would use other columns as targets (e.g. UCI marks one variable as Target but we pick others), and targets inferred only from the spreadsheet layout with no textual declaration.
- Size cap: if n_observations > 100000, store a random subsample of 100000 rows (seed 0), set `size_capped=true` and `subsample_n_rows`/`subsample_seed`, and record the full n in `n_observations`.
- Missing values: leave NaN, but convert documented sentinel codes (e.g. -200, -999) to NaN and say so in `parse_steps`. Drop rows where ALL targets are missing.

## Acceptance gate (mandatory)
`.venv/bin/python -I tools/verify_dataset.py data/dataset_<slug> --write` must exit 0. It writes the verification block. If it fails, fix a genuine parsing mistake or reject the dataset: delete the folder, keep the claim dir, and log the rejection. **Never** change the target definition just to pass. Do not edit `tools/verify_dataset.py`.
Warnings (few distinct values, |corr| > 0.99) need a one-line justification in `notes`.
