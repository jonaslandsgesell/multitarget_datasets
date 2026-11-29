"""Build index/INDEX.csv and index/INDEX.md from every data/<family>/dataset_*/description.json.

Records for each dataset where it came from:
  - found_via:   paper / search route through which the miner discovered it
  - original:    the original data paper (first source paper that is not the discovery paper)
  - host:        the hosting service of the download URL (zenodo, mendeley, uci, github, ...)
  - url:         first download URL
plus n, d_x, d_y, task_family, licence, redistribution (full / recipe_only), verification status, provenance tier,
audit status and, for imported datasets, the collection they came from.

Usage: python -I scripts/build_index.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
HOSTS = {
    "zenodo.org": "zenodo", "data.mendeley.com": "mendeley", "archive.ics.uci.edu": "uci",
    "github.com": "github", "raw.githubusercontent.com": "github", "figshare.com": "figshare",
    "ndownloader.figshare.com": "figshare", "datadryad.org": "dryad", "cran.r-project.org": "cran",
    "archive.materialscloud.org": "materialscloud", "www.openml.org": "openml", "api.openml.org": "openml",
    "huggingface.co": "huggingface", "quantum-machine.org": "quantum-machine.org",
}


def host_of(url: str) -> str:
    h = urlparse(url).netloc.lower()
    for k, v in HOSTS.items():
        if h == k or h.endswith("." + k):
            return v
    return h or "unknown"


def paper_str(p: dict) -> str:
    if not isinstance(p, dict):
        return str(p)
    ident = p.get("arxiv_id") and f"arXiv:{p['arxiv_id']}" or p.get("doi") and f"doi:{p['doi']}" or p.get("url") or ""
    title = (p.get("title") or "").strip()
    return f"{title} [{ident}]".strip() if ident else title


def main() -> None:
    rows = []
    for folder in sorted((ROOT / "data").glob("*/dataset_*")):
        f = folder / "description.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        urls = (d.get("download_recipe") or {}).get("urls") or []
        url = urls[0] if urls else ""
        papers = d.get("source_papers") or []
        found_via = d.get("found_via") or ""
        if isinstance(found_via, dict):
            found_via = paper_str(found_via)
        if not found_via and papers:
            found_via = paper_str(papers[0])
        original = paper_str(papers[-1]) if papers else ""
        ver = d.get("verification") or {}
        rows.append({
            "dataset_id": d.get("dataset_id"),
            "name": d.get("name"),
            "task_family": d.get("task_family"),
            "n_observations": d.get("n_observations"),
            "n_rows": d.get("n_rows"),
            "d_x": d.get("d_x"),
            "d_y": d.get("d_y"),
            "host": host_of(url),
            "source_id": d.get("source_id"),
            "url": url,
            "found_via": found_via,
            "original_source": original,
            "license": d.get("license"),
            "redistribution": d.get("redistribution", "full"),
            "provenance_tier": d.get("provenance_tier", ""),
            "audit_status": d.get("audit_status", ""),
            "verified": ver.get("passed"),
            "has_conditional_multitarget_dependence": d.get("has_conditional_multitarget_dependence"),
            "miner": d.get("miner", ""),
            "imported_from": (d.get("imported_from") or {}).get("repository", ""),
        })
    out_csv = ROOT / "index" / "INDEX.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md = ["# Multi-target regression datasets — index", "",
          f"{len(rows)} datasets. Columns: where it was found (paper/search route), original source, download host.", "",
          "| dataset | family | n | d_x | d_y | host | found via | original source | tier | data | audit | cond. dep. (d=2) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| [{r['dataset_id']}](../data/{r['task_family']}/{r['dataset_id']}/description.json) | {r['task_family']} | {r['n_observations']} | "
                  f"{r['d_x']} | {r['d_y']} | [{r['host']}]({r['url']}) | {str(r['found_via'])[:120]} | "
                  f"{str(r['original_source'])[:120]} | {r['provenance_tier']} | {'recipe' if r['redistribution'] == 'recipe_only' else 'parquet'} | {r['audit_status']} | "
                  f"{ {True: 'yes', False: 'no'}.get(r['has_conditional_multitarget_dependence'], '-') } |")
    (ROOT / "index" / "INDEX.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out_csv} and INDEX.md with {len(rows)} rows")


if __name__ == "__main__":
    main()
