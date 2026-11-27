"""multitarget_datasets: curated multi-target regression datasets.

    import multitarget_datasets as mtd
    mtd.show_datasets()                 # table: name, family, licence, n, d_x, d_y, statistics
    X, Y = mtd.load("uci_tetouan_power")

Data lives in <repo>/data/<family>/dataset_<slug>/ (use `pip install -e .` from a clone,
or set MTD_DATA_DIR to a data directory).
"""
from ._core import show_datasets, load, info, data_dir, list_datasets

__all__ = ["show_datasets", "load", "info", "data_dir", "list_datasets"]
