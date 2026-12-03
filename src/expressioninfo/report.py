"""Per-gene result summaries shared by run_retrieval.py and annotate_results.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import biotype_group
from .info import ce_lower_bound


def breakdown(g: pd.DataFrame, col: str, n_bins: int = 5, categorical: bool = False) -> list[dict]:
    """Observed result per quantile bin of a numeric gene property, or per category (categorical=True)."""
    b = g[col] if categorical else pd.qcut(g[col], n_bins, duplicates="drop")
    rows = []
    for k, s in g.groupby(b, observed=True):
        rows.append({"bin": str(k), "n_genes": len(s), "top1": float((s["rank"] == 0).mean()),
                     "top10": float((s["rank"] < 10).mean()), "median_rank": float(s["rank"].median()),
                     "bits_ce": ce_lower_bound(s["log2_q_true"], s["n_candidates"])})
    return sorted(rows, key=lambda r: -r["n_genes"]) if categorical else rows


def by_biotype(g: pd.DataFrame) -> list[dict]:
    """Breakdown by coarse biotype (protein_coding, lncRNA, pseudogene, other); needs a `biotype` column."""
    return breakdown(g.assign(biotype_group=biotype_group(g["biotype"])), "biotype_group", categorical=True)


def top_confusions(g: pd.DataFrame, n: int = 50) -> list[dict]:
    """The n missed genes (rank > 0) whose wrong top match is most similar (by sim_top if present, else by how far
    the true gene fell): candidates for paralog / gene-family confusions."""
    miss = g[g["rank"] > 0]
    key = "sim_top" if "sim_top" in miss else "rank"
    miss = miss.sort_values(key, ascending=(key == "rank"))
    cols = [c for c in ("gene", "symbol", "top_match", "top_match_symbol", "rank", "sim_true", "sim_top", "bits")
            if c in miss]
    out = miss.head(n)[cols].to_dict("records")
    return [{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()} for r in out]
