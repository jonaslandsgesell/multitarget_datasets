"""multitarget_datasets: curated multi-target regression datasets.

    import multitarget_datasets as mtd
    mtd.show_datasets()                 # table: name, family, licence, n, d_x, d_y, statistics
    X, Y = mtd.load("uci_tetouan_power")

Data lives in <repo>/data/<family>/dataset_<slug>/ (use `pip install -e .` from a clone,
or set MTD_DATA_DIR to a data directory). Experimental dependent datasets live in
<repo>/dependent_datasets/<family>/dataset_<slug>/.
"""
from ._core import show_datasets, load, load_split, load_groups, info, data_dir, dependent_data_dir, list_datasets, list_dependent_datasets

__all__ = ["show_datasets", "load", "load_split", "load_groups", "info", "data_dir", "dependent_data_dir", "list_datasets", "list_dependent_datasets"]
