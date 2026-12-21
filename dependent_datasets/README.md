# Experimental: Dependent and Grouped Multi-Target Datasets

This directory contains **20 experimental multi-target regression datasets** with structured dependencies across observations (non-i.i.d. rows) or fixed train/validation/test splits defined by the original data creators or source literature.

These datasets are separated from the main i.i.d. collection in `data/` and should **not** be processed with standard random row-level cross-validation or unconstrained train/test splits. Naive random splits on grouped or sequential data cause substantial data leakage (e.g. measuring test performance on trials or days from the same subject, cow, buoy, or article that was present in the training set).

---

## Overview of Dependent Datasets

| Dataset Slug | Family | n | d_x | d_y | Dependence Type | Column | Basis / Structure |
|---|---|---|---|---|---|---|---|
| `e3sm_elm_wetland_methane` | `multi_output_sim` | 240 | 19 | 5 | Fixed Split | `split` | Creators' split (train: 190, test: 50) |
| `gene_mastu_pedestal_linear` | `multi_output_sim` | 7,434 | 11 | 4 | Grouped | `sample_id` | 115 equilibrium groups (basis: source) |
| `nh3_h2_combustion_jsr` | `multi_output_sim` | 45,000 | 5 | 4 | Split + Groups | `split`, `condition_id` | 15,000 conditions (source), interpolation & extrapolation splits |
| `aluminum_alloy_textmined_tensile` | `multi_property` | 1,278 | 5 | 3 | Grouped | `doi` | 349 source journal articles (basis: structure) |
| `milk_nir_transmittance_composition` | `multi_property` | 1,224 | 258 | 3 | Grouped | `cow` | 41 individual cows (basis: source) |
| `nuclear_subsized_tensile` | `multi_property` | 305 | 50 | 4 | Grouped | `reference_id` | 20 source literature articles (basis: structure) |
| `prospectr_nirsoil_chimiometrie2006` | `multi_property` | 825 | 700 | 3 | Fixed Split | `split` | Chimiométrie 2006 challenge (train: 618, test: 207) |
| `statlib_tecator_meat_nir` | `multi_property` | 215 | 100 | 3 | Fixed Split | `split` | Original Tecator C/M/T sets (train: 129, val: 43, test: 43) |
| `tomato_nir_taste_compounds` | `multi_property` | 650 | 179 | 6 | Fixed Split | `split` | Calibration/validation sets across 5 varieties (488 / 162) |
| `aisi12l14_turning_roughness_descriptors` | `tabular` | 2,448 | 6 | 6 | Grouped | `specimen_id` | 68 machining specimens (36 readings each; basis: structure) |
| `bosch_gengine1_transient` | `tabular` | 100,000 | 5 | 8 | Split + Groups | `split`, `measurement` | 33 engine runs (10 Hz time series); creators' split (20 train / 13 test runs) |
| `bosch_gengine2_transient` | `tabular` | 100,000 | 4 | 5 | Split + Groups | `split`, `measurement` | 22 engine runs (10 Hz time series); creators' split (16 train / 6 test runs) |
| `avonet_bird_morphology` | `tabular` | 11,009 | 37 | 3 | Grouped | `family` | 243 taxonomic bird families (basis: structure) |
| `knee_contact_force` | `tabular` | 2,914 | 9 | 4 | Grouped | `subject` | 166 human walking subjects (basis: structure) |
| `maison_llf_recovery` | `tabular` | 1,008 | 46 | 5 | Grouped | `participant` | 18 clinical participants (56 days each; basis: source) |
| `nao_drifter_velocity` | `tabular` | 414,697 | 9 | 2 | Grouped | `drifter` | 2,594 ocean drifter buoys (basis: source) |
| `uci_beijing_multisite_air_quality` | `tabular` | 383,980 | 23 | 6 | Grouped (Time) | `week` | 209 weekly 7-day blocks across 12 stations (basis: structure) |
| `uci_communities_crime_unnorm` | `tabular` | 2,215 | 125 | 8 | Fixed Split | `fold` | Official UCI 10 non-random cross-validation folds |
| `uci_gas_turbine_co_nox` | `tabular` | 36,733 | 9 | 2 | Fixed Split | `split` | Temporal split (2011-2012 train, 2013 val, 2014-2015 test) |
| `uci_ujiindoorloc` | `tabular` | 21,048 | 366 | 2 | Fixed Split | `split` | Official train (19,937) and validation/test (1,111) sets |

---

## File Structure and Layout

Each dataset folder in `dependent_datasets/<family>/dataset_<slug>/` contains:

```
dependent_datasets/<family>/dataset_<slug>/
├── description.json      # Dataset metadata, source papers, split/groups configuration
├── LICENSE.txt           # Verbatim license statement from the source
├── load.py               # Rebuilds the dataset from source URLs or reads local parquets
├── X.parquet             # Input features (RangeIndex, row-aligned)
├── Y.parquet             # Target columns (target_0..target_{d_y-1}, RangeIndex, row-aligned)
├── split.parquet         # (Optional) Fixed split assignments (RangeIndex, row-aligned)
└── groups.parquet        # (Optional) Group identifiers for grouped splitting (RangeIndex, row-aligned)
```

### Row Alignment
All parquets of a dataset are **strictly row-aligned**: row $i$ in `X.parquet`, `Y.parquet`, `split.parquet`, and `groups.parquet` corresponds to the exact same observation. They can be joined directly by position without index keys:

```python
import pandas as pd

X = pd.read_parquet("X.parquet")
Y = pd.read_parquet("Y.parquet")
groups = pd.read_parquet("groups.parquet")  # or split.parquet
df = pd.concat([X, Y, groups], axis=1)
```

---

## Description of `split.parquet`

Where data creators prescribe a specific train/validation/test split or non-random cross-validation folds (10 datasets), the directory provides a `split.parquet` table.

- **`split` column:** Holds categorical string labels:
  - `train`: Calibration or training set.
  - `validation`: Intermediate validation or hyperparameter tuning set.
  - `test`: Held-out evaluation set.
- **`fold` column:** For datasets prescribing cross-validation folds (such as `uci_communities_crime_unnorm`), this integer column (1..10) specifies the non-random fold assignments.
- **Auxiliary columns:** Source columns defining the partition, such as the source filename (`file` in `e3sm_elm_wetland_methane` or `uci_ujiindoorloc`), set code (`set` in `statlib_tecator_meat_nir`), or additional extrapolation roles (`H2_extrapolation_role` and `pressure_extrapolation_role` in `nh3_h2_combustion_jsr`).
- **Metadata field:** In `description.json`, the `split` dictionary documents `column`, `values`, `protocol`, and verbatim quotations from the original authors.

---

## Description of `groups.parquet`

Where observations cluster by natural entities (13 datasets), `groups.parquet` provides group identifiers to enforce grouped cross-validation (e.g. `sklearn.model_selection.GroupKFold` or `LeaveOneGroupOut`).

- **`groups.column`:** The primary group id column (integer or string; never `NaN`). Rows sharing the same group ID must remain together in either train or test to prevent data leakage.
- **`basis = "source"`:** The original dataset paper or source protocol explicitly performed cross-validation or testing grouped by this variable (e.g. grouped by cow, drifter buoy, participant, or reactor condition).
- **`basis = "structure"`:** The grouping represents a natural structure present in the source table (e.g. specimen ID, research article DOI, bird taxonomic family, temporal week block), but the source study either evaluated on random splits or used an unstructured approach.
- **Auxiliary columns:** Multi-level or hierarchical groupings from the source (e.g. `order` and `species` in `avonet_bird_morphology`, `axial_region` and `location_id` in `aisi12l14_turning_roughness_descriptors`, or `window` in `maison_llf_recovery`).
- **Metadata field:** In `description.json`, the `groups` dictionary documents `column`, `n_groups`, `meaning`, `basis`, and supporting quotes/citations.

---

## Python Usage

You can load these datasets either directly using `pandas` or via the `multitarget_datasets` library:

### Using `multitarget_datasets`
```python
import multitarget_datasets as mtd

# List experimental dependent datasets
dep_slugs = mtd.list_dependent_datasets()
print(f"Experimental dependent datasets: {len(dep_slugs)}")

# Load features, targets, and group labels
X, Y = mtd.load("knee_contact_force")
groups = mtd.load_groups("knee_contact_force")
print(X.shape, Y.shape, groups["subject"].nunique())

# Load a dataset with fixed splits
X_gas, Y_gas = mtd.load("uci_gas_turbine_co_nox")
split_gas = mtd.load_split("uci_gas_turbine_co_nox")
print(split_gas["split"].value_counts())
```

### Using standard pandas
```python
from pathlib import Path
import pandas as pd

base = Path("dependent_datasets/tabular/dataset_knee_contact_force")
X = pd.read_parquet(base / "X.parquet")
Y = pd.read_parquet(base / "Y.parquet")
groups = pd.read_parquet(base / "groups.parquet")
```
