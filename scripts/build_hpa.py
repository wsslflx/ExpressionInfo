#!/usr/bin/env python3
"""
Pseudobulk samples from the Human Protein Atlas single cell type section, as the HPA side of HPA vs Census.

HPA ships one profile per cluster (tissue x Leiden cluster; 36 datasets, one study per tissue) with the cluster's
summed read counts and HPA's own normalisation (nCPM: CPM over protein-coding genes, then TMM). Clusters HPA itself
uses in aggregation are pooled into samples = HPA cell type x tissue, named "<CL id>|<tissue>" exactly as the Census
side (scripts/build_pseudobulk.py --hpa-maps), with the hand-curated maps in config/ (see expressioninfo/hpa.py).

Every sample carries
  layers["counts"]   summed read counts of its clusters (= of its cells: HPA's read counts are sums, not means)
  layers["ncpm"]     HPA's nCPM averaged over the clusters, weighted by cells (HPA's own normalisation)
  X                  pooled log1p(CP10k) over the HPA genes; scripts/prepare_pair.py recomputes it on the shared genes
  obs["n_cells"], obs["n_clusters"], obs["hpa_cell_types"], obs["hpa_tissues"]
HPA provides no per-cell detection rate and no donor IDs, so there is no frac_expr layer and no donor filter.

Writes data/processed/pseudobulk__hpa__all.h5ad (+ __meta.json). Downloads ~200 MB from proteinatlas.org on first use.

    python scripts/build_hpa.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from expressioninfo.data import DATA_PROCESSED  # noqa: E402
from expressioninfo.hpa import hpa_clusters, hpa_file  # noqa: E402
from expressioninfo.pseudobulk import pooled_log_cp10k  # noqa: E402


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def read_cluster_matrix(path: Path, clusters: pd.DataFrame, chunksize: int = 2_000_000):
    """Long table (gene, tissue, cluster, read count, nCPM) -> clusters x genes matrices, for the given clusters only."""
    key = pd.Index(clusters["Tissue"] + "/" + clusters["Cluster"])
    genes, names, counts_parts, ncpm_parts = {}, {}, [], []
    for ch in pd.read_csv(path, sep="\t", chunksize=chunksize,
                          usecols=["Gene", "Gene name", "Tissue", "Cluster", "Read count", "nCPM"]):
        k = ch["Tissue"] + "/" + ch["Cluster"]
        ch = ch[k.isin(key)].assign(row=key.get_indexer(k[k.isin(key)]))
        for g, n in ch.drop_duplicates("Gene")[["Gene", "Gene name"]].itertuples(index=False):
            if g not in genes:
                genes[g] = len(genes); names[g] = n
        col = ch["Gene"].map(genes).to_numpy()
        counts_parts.append((ch["row"].to_numpy(), col, ch["Read count"].to_numpy(dtype=np.float64)))
        ncpm_parts.append(ch["nCPM"].to_numpy(dtype=np.float64))
        log(f"  read {len(genes):,} genes so far")
    R, C = len(key), len(genes)
    counts, ncpm = np.zeros((R, C)), np.zeros((R, C))
    for (r, c, v), w in zip(counts_parts, ncpm_parts):
        counts[r, c] = v; ncpm[r, c] = w
    gene_index = pd.Index(list(genes), name="feature_id")
    return counts, ncpm, gene_index, pd.Series(names).reindex(gene_index).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="hpa")
    ap.add_argument("--out-dir", default=str(DATA_PROCESSED))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    clusters = hpa_clusters().reset_index(drop=True)
    log(f"HPA clusters: {len(clusters):,} included and mapped, {clusters['sample'].nunique()} samples "
        f"({clusters['cl_id'].nunique()} cell types x {clusters['sample_tissue'].nunique()} tissues)")
    path = hpa_file("cluster_expression")
    log(f"reading {path.name}")
    counts, ncpm, genes, gene_names = read_cluster_matrix(path, clusters)

    samples = pd.Index(sorted(clusters["sample"].unique()))
    ind = pd.get_dummies(clusters["sample"]).reindex(columns=samples, fill_value=False).to_numpy(dtype=np.float64).T
    cells = clusters["Cell count"].to_numpy(dtype=np.float64)
    s_counts = ind @ counts
    s_cells = ind @ cells
    s_ncpm = ((ind * cells[None, :]) @ ncpm) / s_cells[:, None]
    g = clusters.groupby("sample")
    obs = pd.DataFrame({
        "n_cells": s_cells.astype(int), "n_clusters": g.size().reindex(samples).to_numpy(),
        "cl_id": g["cl_id"].first().reindex(samples).to_numpy(),
        "tissue": g["sample_tissue"].first().reindex(samples).to_numpy(),
        "hpa_cell_types": g["Cell type"].agg(lambda x: ";".join(sorted(set(x)))).reindex(samples).to_numpy(),
        "hpa_tissues": g["Tissue"].agg(lambda x: ";".join(sorted(set(x)))).reindex(samples).to_numpy(),
        "annotation_reliability": g["Annotation reliability"].agg(lambda x: ";".join(sorted(set(x)))).reindex(samples).to_numpy(),
    }, index=samples)
    obs["cell_type"] = obs["hpa_cell_types"]
    a = ad.AnnData(X=pooled_log_cp10k(s_counts), obs=obs,
                   var=pd.DataFrame({"feature_name": gene_names}, index=genes))
    a.layers["counts"] = s_counts.astype(np.float32)
    a.layers["ncpm"] = s_ncpm.astype(np.float32)
    a.write_h5ad(out / f"pseudobulk__{args.name}__all.h5ad", compression="gzip")
    meta = {"name": args.name, "source": str(path), "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_samples": len(samples), "n_genes": len(genes), "n_clusters": len(clusters), "n_cells": int(cells.sum())}
    (out / f"pseudobulk__{args.name}__meta.json").write_text(json.dumps(meta, indent=2))
    log(f"wrote {len(samples)} samples x {len(genes):,} genes to {out}")


if __name__ == "__main__":
    main()
