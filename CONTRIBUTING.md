# Adding a dataset

A dataset is one folder `data/<family>/dataset_<slug>/` with five files:

```
load.py           downloads the source and builds the parquets (self-contained, ~100 lines, mostly fixed)
description.json  where the data comes from, which columns are targets and why, licence, build recipe
LICENSE.txt       the source's licence statement, copied word for word
X.parquet         features (original column names)            -- not committed for recipe-only datasets
Y.parquet         targets as target_0..target_{d-1} (float)    -- not committed for recipe-only datasets
```
Optional, written by the same `download_and_build()` and **row-aligned** with X and Y (same row filter and subsample):
`split.parquet` when the source prescribes a split (field `split` in description.json: file, column, protocol, quote,
location; `load_split()` in load.py), `groups.parquet` when rows cluster by a group that is a column of the source
(subject, site, family, article, ...; field `groups`: file, column, basis, n_groups, meaning; `load_groups()` in load.py).
`basis: source` only if the source or a paper on this data splits by that group (add `quote` verbatim + `location`);
otherwise `basis: structure` with `source_protocol` (what the source does instead). Do not invent groups (e.g. spatial
blocks) that are not in the source; describe such structure in `notes`. Examples: `dataset_uci_gas_turbine_co_nox`
(split), `dataset_nh3_h2_combustion_jsr` (split and groups). Layout: README, "Layout of the parquets".

## Before you start: does the dataset qualify?

- [ ] **The targets are declared by a source**, not chosen by you: the data's creators/uploaders call these columns
      the outputs/targets (tier A), or a paper uses exactly this table with exactly these targets (tier B), or a
      paper models the same targets jointly on other data (tier C). Write down the sentence that says so.
- [ ] At least **2 numeric targets** (continuous or many-valued; no classes, no one-hot) and at least **100 rows**.
- [ ] A **public download** link (no login).
- [ ] A **licence** you can quote. If it does not allow redistribution, the dataset can still come in as a
      recipe (`"redistribution": "recipe_only"`), and then no parquets are committed.
- [ ] It is **not already here**: `python -c "import multitarget_datasets as m; m.show_datasets()"`, and
      `scripts/verify_dataset.py` rejects content duplicates.

The full rules: [docs/collection_method.md](docs/collection_method.md).

## Steps

```bash
pip install -e .                                   # once, from the repository root
cp -r templates/dataset_template data/<family>/dataset_<slug>
```

`<family>` is `tabular`, `multi_property` (chemical / material / biological properties of one sample),
`multi_output_sim` (simulators, engineering models) or `multi_horizon` (fixed multi-step forecast columns
shipped by the source). `<slug>` is lower case with underscores, e.g. `uci_gas_turbine_co_nox`.

1. **`load.py`**: edit only the block marked `EDIT`: `URLS` and `NAMES`, `TARGET_COLS` (names as in the source),
   `FEATURE_COLS` / `DROP_COLS`, `REDISTRIBUTION`, and `read()` / `prepare()`. Build it:

   ```bash
   python data/<family>/dataset_<slug>/load.py --build
   ```

   It downloads into `downloads/<slug>/` (git-ignored), writes `X.parquet` / `Y.parquet` and prints the build info
   (`_build_info.json`: number of rows, feature columns, sha256 of the downloads), which goes into `description.json`.
   For a recipe-only dataset, build into the cache instead, so no parquet lands in the repository:
   `python -c "import multitarget_datasets as m; m.load('<slug>')"`.

2. **`description.json`**: fill in every field of the template. The important ones:
   - `target_provenance.quote`: the sentence that declares the targets, word for word, and `location` (URL + section);
     set `"verbatim": false` if you can only summarise it.
   - `provenance_tier`: A, B or C (see above).
   - `source_papers`: the original data paper (and the paper that pointed you to the data).
   - `download_recipe.parse_steps`: every step of `read()` / `prepare()` in words.
   - `drop_cols` and `notes`: why each column was dropped (identifiers, leakage, functions of the targets).

3. **`LICENSE.txt`**: copy the licence statement from the source page (or its API / LICENSE file) word for word.

4. **Check** (from the repository root):

   ```bash
   python -I scripts/verify_dataset.py data/<family>/dataset_<slug> --write   # must print "passed": true
   python scripts/check_target_relations.py                                    # your dataset must not be DROP
   python scripts/find_duplicates.py                                           # no pair with your dataset (or explain it)
   mtd-kci-screen --workers 8                                                  # flag has_conditional_multitarget_dependence
   python scripts/build_index.py && python scripts/compute_stats.py            # index/ and metadata/
   mtd-regenerate --only <slug>                                                # must print "ok"
   ```

   Add a line to `metadata/licenses.csv` and `metadata/redistribution_assessment.csv`.

5. **Open a pull request.** The parquets are stored with Git LFS (`git lfs install` once); keep a folder below 50 MB.

## Checks run by `verify_dataset.py`

| result | meaning |
|---|---|
| `description.json missing field ...` | a required field is missing |
| `missing X.parquet / LICENSE.txt / load.py` | a file is missing (recipe-only: no parquets, but load.py and LICENSE.txt) |
| `d_y=1 (must be > 1)` | fewer than two targets |
| `JSON (n_rows,d_x,d_y) != data` | description.json does not match the parquets (rerun with `--write` after fixing) |
| `target_i: only k distinct values` | binary or constant target; < 10 values gives a warning |
| `Y rank < d_y` / `two targets near-identical` | a target is a linear copy of others |
| `target(s) duplicated in X` | a target (or a copy of it) is among the features |
| `target_provenance needs 'quote' and 'location'` | the target declaration is missing |
| `content duplicate of ...` | the same data is already in the repository |
