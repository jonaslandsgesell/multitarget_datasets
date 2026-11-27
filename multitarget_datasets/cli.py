import argparse
from ._core import show_datasets


def main():
    p = argparse.ArgumentParser(description="List the datasets with licence and X/Y statistics")
    p.add_argument("--family"); p.add_argument("--no-stats", action="store_true")
    a = p.parse_args()
    show_datasets(stats=not a.no_stats, family=a.family)
