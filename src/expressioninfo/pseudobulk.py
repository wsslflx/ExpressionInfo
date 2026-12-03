"""
Pseudobulk operations shared by the atlas builders and the pair preparation.

A pseudobulk AnnData (samples x genes) as written by scripts/build_pseudobulk.py or scripts/build_hpa.py carries
  layers["counts"]     summed raw counts of the sample's cells (or clusters)
  obs["n_cells"]       number of cells pooled
and optionally layers["frac_expr"] (detection rate per gene). From the counts, every expression value can be
recomputed on any gene universe, so two atlases are normalised the same way:
  pooled log1p(CP10k) = log1p(1e4 * counts / sum of counts over the kept genes)
which is the log of a MEAN (the HPA convention), unlike the per-cell mean of logs in X of the Census build.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd


def pooled_log_cp10k(counts: np.ndarray, libsize: np.ndarray | None = None) -> np.ndarray:
    """log1p(1e4 * counts / libsize) per row; libsize defaults to the row sums."""
    counts = np.asarray(counts, dtype=np.float64)
    lib = counts.sum(1) if libsize is None else np.asarray(libsize, dtype=np.float64)
    lib = np.where(lib > 0, lib, 1.0)
    return np.log1p(1e4 * counts / lib[:, None]).astype(np.float32)


def renormalize(a: ad.AnnData, genes: pd.Index | None = None) -> ad.AnnData:
    """Restrict to `genes` (in that order) and set X = pooled log1p(CP10k) over exactly those genes, so the library
    size is the same gene universe in every atlas."""
    if genes is not None:
        a = a[:, genes]
    a = a.copy()
    a.X = pooled_log_cp10k(a.layers["counts"])
    return a


def aggregate(a: ad.AnnData, group: pd.Series, donors: pd.DataFrame | None = None) -> ad.AnnData:
    """Pool samples that share a group label: counts and n_cells are summed, frac_expr and ncpm are averaged weighted
    by the cells used, and (if a donor table with columns sample, donor, n_cells is given) n_donors is recounted as the number
    of distinct donors in the group, not a sum that would count a donor twice. X is left to renormalize()."""
    group = pd.Series(group, index=a.obs_names).astype(str)
    labels = pd.Index(sorted(group.unique()))
    ind = pd.get_dummies(group).reindex(columns=labels, fill_value=False).to_numpy(dtype=np.float64).T   # groups x samples
    counts = ind @ np.asarray(a.layers["counts"], dtype=np.float64)
    n_cells = ind @ a.obs["n_cells"].to_numpy(dtype=np.float64)
    obs = pd.DataFrame({"n_cells": n_cells, "n_samples_pooled": ind.sum(1).astype(int)}, index=labels)
    for col in ("cell_type", "cl_id", "tissue"):
        if col in a.obs:
            obs[col] = [";".join(sorted(set(a.obs.loc[group == g, col].astype(str)))) for g in labels]
    if donors is not None:
        d = donors[donors["sample"].isin(a.obs_names)].assign(group=lambda x: x["sample"].map(group))
        obs["n_donors"] = d.groupby("group")["donor"].nunique().reindex(labels).fillna(0).astype(int)
    out = ad.AnnData(X=np.zeros_like(counts, dtype=np.float32), obs=obs, var=a.var.copy())
    out.layers["counts"] = counts.astype(np.float32)
    w = ind * a.obs["n_cells"].to_numpy(dtype=np.float64)[None, :]
    for layer in ("frac_expr", "ncpm"):                       # per-cell averages: pool weighted by cells
        if layer in a.layers:
            out.layers[layer] = ((w @ np.asarray(a.layers[layer], dtype=np.float64))
                                 / np.where(n_cells > 0, n_cells, 1.0)[:, None]).astype(np.float32)
    return out
