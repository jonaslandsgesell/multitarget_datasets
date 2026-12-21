---
name: add-dataset
description: Add a new multi-target regression dataset to multitarget_datasets (data/ or dependent_datasets/): qualify it, write load.py from the template, description.json, LICENSE.txt, build the parquets, run every check, regenerate, KCI screen, update metadata and the indexes. TRIGGER when asked to add, import or include a dataset in this repository, e.g. "add the X dataset", "include <github/zenodo/uci link> here".
---

# Add a dataset to multitarget_datasets

CONTRIBUTING.md holds the rules and the step list; docs/collection_method.md holds the admission rules. Read both
first. This skill adds what they leave out: where each file goes, how dependent datasets differ, and the traps.

## 0. Set up

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -e ".[screen]" openpyxl scipy   # pandas >= 3 is required
```

Do not install the full `[loaders]` extra unless a loader needs it: `h5py` and `rdkit` often fail to build.
Every dataset in the repo is already built, so you need those packages only to regenerate the datasets that use them.

## 1. Qualify the dataset and choose the folder

Stop and tell the user if any of these fails:

- **Targets are declared by a source.** Find the sentence that names the output columns (README, data paper, UCI
  "Target" role). You must be able to quote it word for word. Never pick targets yourself.
- **Licence allows redistribution** and is not non-commercial. Check the source's LICENSE file and the GitHub API
  (`curl -s https://api.github.com/repos/<owner>/<repo>/license`). Share-alike (CC BY-SA) is fine.
- **At least 2 numeric targets and at least 100 rows.** It must not already be in the repo (`mtd-show`).

Choose the folder:

| rows are... | folder |
|---|---|
| i.i.d. observations | `data/<family>/dataset_<slug>/` |
| time steps of runs, repeated measurements of one subject, or the source prescribes a split | `dependent_datasets/<family>/dataset_<slug>/` with `split.parquet` and/or `groups.parquet` |

`<family>` is `tabular` (measured), `multi_property`, `multi_output_sim` (simulators) or `multi_horizon`.
Measured physical systems (engines, plants) are `tabular`. One source with several distinct tables (for example
two engines measured under different conditions) gives one dataset per table. Never pool them.

## 2. load.py

Copy `templates/dataset_template/load.py` and edit only the `EDIT` block and the module docstring.

- **Pin the source.** For GitHub use `raw.githubusercontent.com/<owner>/<repo>/<commit sha>/<path>`, never a branch.
  Check that the pinned URL gives the same bytes as your copy (`shasum -a 256`).
- **Headerless files:** name the columns from the source's documentation, verbatim, typos included. Say so in
  the notes.
- **Drop** ids, row numbers and leakage columns in `DROP_COLS`, and give the reason for each in the notes.
- **Excel:** `pd.read_excel(..., sheet_name=...)` needs `openpyxl`. Add `"requires": ["openpyxl"]` to
  description.json.
- **Dependent datasets:** `read()` also records the side columns per row (split label, group id, time step). Write
  them as `split.parquet` / `groups.parquet` in `download_and_build()`, after the row filter and the size-cap
  subsample, so they stay row-aligned with X and Y. Write them to `out`, not `HERE`, so `mtd-regenerate` can build
  into a temp copy. See `dependent_datasets/tabular/dataset_bosch_gengine1_transient/load.py`.
- More than 100,000 rows: the template subsamples to 100,000 (seed 0, sorted). Keep a time-step column in
  groups.parquet, so users can restore the order within a run.

Build with `python data/<family>/dataset_<slug>/load.py --build`. This writes the parquets and `_build_info.json`
(git-ignored): row count, columns and sha256 of the downloads.

## 3. description.json and LICENSE.txt

- Fill every field of `templates/dataset_template/description.json` from `_build_info.json`. When you add several
  similar datasets, generate the files with a short script instead of editing JSON by hand.
- `target_provenance.quote`: the source's sentence, verbatim (markdown included). `provenance_tier` is "A" when the
  creators declare the outputs.
- Dependent datasets also need `split` (`file`, `column`, `protocol`, `quote`, `location`) and/or `groups`
  (`file`, `column`, `basis`, `n_groups`, `meaning`, `quote`, `location`). Copy the shape from an existing
  dependent dataset.
- Do not invent citations, DOIs or URLs. Set a field to `null` when you cannot verify it.
- `LICENSE.txt`: use the template header (dataset, licence page, retrieval date, licence, VERIFIED), then the
  source's statement verbatim. If the source has only a LICENSE file, copy that whole file below the header.
  Record the attribution and share-alike duties the source states.

## 4. Checks (all from the repository root)

```bash
python -I scripts/verify_dataset.py <folder> --write   # "passed": true; writes verification + content hashes
python scripts/check_target_relations.py               # your dataset must be OK, not DROP
python scripts/find_duplicates.py                      # no pair with your dataset
mtd-regenerate --only <slug>                           # must print "ok" (covers dependent datasets too)
python -c "import multitarget_datasets as m; print(m.load('<slug>')[1].shape, m.load_split('<slug>'), m.load_groups('<slug>'))"
```

Before you drop a target as redundant, check it numerically. A variance and a standard deviation that are each
standardized are not functions of each other if their row-wise rank correlation is well below 1.

## 5. KCI screen (flag `has_conditional_multitarget_dependence`)

The screen tests all targets of each dataset on max(20%, min(n, 200)) curation rows (capped at 1000) and gates on
the largest pairwise residual dcor. A dataset with an ordinal or discrete target is rejected as `noncontinuous_target`.

- **data/**: rerun the whole screen, `mtd-kci-screen --workers 8`. Holm is over the whole family, so `--only` is not
  enough, and `--only` does not write the flags. This rewrites `metadata/kci_screen.csv` and every
  description.json flag. Compare the old CSV with the new one and report every change of decision to the user: the
  residual model (HistGradientBoosting) is not reproducible across sklearn versions, so residual dcor and decisions
  of existing datasets can drift (`biogen_adme_clearance_efflux` flipped in Dec 2026 with unchanged data). Do not
  edit `kci_screen.py` while a screen runs: its spawned workers re-import it.
- **dependent_datasets/**: `mtd-kci-screen --dependent --workers 8` screens that family alone. It writes
  `metadata/kci_screen_dependent.csv` and the flags in dependent_datasets/*/description.json.

## 6. Metadata and docs

```bash
python -I scripts/build_index.py && python scripts/compute_stats.py
```

`compute_stats.py` rewrites every row, and a different numpy version changes the last float digits of other
datasets. Keep only your new rows: `git checkout` the file and append them.

- data/ only: add one line each to `metadata/licenses.csv` and `metadata/redistribution_assessment.csv` (copy the
  wording of an existing row with the same licence). These files list no dependent datasets.
  Append the lines as bytes and keep the file's line endings. Rewriting the file in text mode changes every line.
- data/: update the counts in README.md (datasets total, family table, tier table, KCI result line).
- dependent_datasets/: add a row to the table in `dependent_datasets/README.md` and update its dataset count.
- Commit the parquets with Git LFS (`git lfs ls-files` must list them). Keep a folder below 50 MB.
