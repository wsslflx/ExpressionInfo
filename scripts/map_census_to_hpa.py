#!/usr/bin/env python3
"""
Map CELLxGENE Census tissue and cell type terms onto HPA samples (cell type x tissue), for build_pseudobulk.py.

Inputs: config/hpa_cell_types.tsv, config/hpa_tissues.tsv (hand-curated), the HPA cluster metadata, the Cell Ontology
and UBERON (downloaded to data/raw/ on first use), and the list of tissue and cell type terms in the Census release
(its small summary table; no cells are read). See src/expressioninfo/hpa.py for the matching rules.

Writes data/processed/:
  hpa_map__tissues.tsv      Census fine tissue term -> sample tissue
  hpa_map__cell_types.tsv   (sample tissue, Census cell type term) -> HPA CL term
  hpa_map__samples.tsv      the HPA samples (cluster counts, cells, HPA labels) the maps can reach

    python scripts/map_census_to_hpa.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from expressioninfo.data import DATA_PROCESSED  # noqa: E402
from expressioninfo.hpa import census_cell_type_map, census_tissue_map, hpa_clusters  # noqa: E402
from expressioninfo.ontology import label, load_obo  # noqa: E402


def census_terms(version: str, organism: str) -> pd.DataFrame:
    import cellxgene_census
    with cellxgene_census.open_soma(census_version=version) as census:
        s = census["census_info"]["summary_cell_counts"].read().concat().to_pandas()
    s = s[s["organism"].astype(str).str.lower().str.replace(" ", "_") == organism]
    return s[s["category"].isin(["tissue", "cell_type"])][["category", "ontology_term_id", "label", "unique_cell_count"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--census-version", default="2025-11-08")
    ap.add_argument("--organism", default="homo_sapiens")
    ap.add_argument("--out-dir", default=str(DATA_PROCESSED))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    clusters = hpa_clusters()
    terms = census_terms(args.census_version, args.organism)
    cl, uberon = load_obo("cl"), load_obo("uberon")
    tissues = terms[terms["category"] == "tissue"]
    cell_types = terms[terms["category"] == "cell_type"]

    tmap = census_tissue_map(uberon, tissues["ontology_term_id"])
    tmap = tmap.merge(tissues.rename(columns={"ontology_term_id": "tissue_ontology_term_id", "label": "tissue",
                                              "unique_cell_count": "census_cells_all"})[
        ["tissue_ontology_term_id", "tissue", "census_cells_all"]], on="tissue_ontology_term_id")
    ctmap = census_cell_type_map(cl, cell_types["ontology_term_id"], clusters)
    ctmap = ctmap.merge(cell_types.rename(columns={"ontology_term_id": "cell_type_ontology_term_id", "label": "cell_type"})[
        ["cell_type_ontology_term_id", "cell_type"]], on="cell_type_ontology_term_id")
    ctmap["hpa_cl_label"] = [label(cl, t) or "" for t in ctmap["cl_id"]]

    samples = (clusters.groupby(["sample", "cl_id", "sample_tissue"])
               .agg(hpa_cell_types=("Cell type", lambda x: ";".join(sorted(set(x)))),
                    hpa_tissues=("Tissue", lambda x: ";".join(sorted(set(x)))),
                    n_clusters=("Cluster", "size"), n_cells=("Cell count", "sum")).reset_index())
    reach = ctmap[ctmap["status"] == "mapped"].groupby(["sample_tissue", "cl_id"]).size().rename("n_census_terms")
    samples = samples.join(reach, on=["sample_tissue", "cl_id"])
    samples["n_census_terms"] = samples["n_census_terms"].fillna(0).astype(int)
    samples["census_tissue_terms"] = samples["sample_tissue"].map(
        tmap[tmap["status"] == "mapped"].groupby("sample_tissue").size()).fillna(0).astype(int)

    tmap.to_csv(out / "hpa_map__tissues.tsv", sep="\t", index=False)
    ctmap.to_csv(out / "hpa_map__cell_types.tsv", sep="\t", index=False)
    samples.to_csv(out / "hpa_map__samples.tsv", sep="\t", index=False)

    print(f"tissue terms: {tmap['status'].value_counts().to_dict()}")
    amb = tmap[tmap["status"] == "ambiguous"]
    if len(amb):
        print("  ambiguous (left out): " + "; ".join(f"{r.tissue} [{r.candidates}]" for r in amb.itertuples()))
    print(f"cell type terms x tissues: {ctmap['status'].value_counts().to_dict()}")
    ok = samples[(samples["n_census_terms"] > 0) & (samples["census_tissue_terms"] > 0)]
    print(f"HPA samples: {len(samples)}, reachable from Census terms: {len(ok)} "
          f"({ok['cl_id'].nunique()} cell types, {ok['sample_tissue'].nunique()} tissues)")
    miss = samples[samples["census_tissue_terms"] == 0]["sample_tissue"].unique()
    if len(miss):
        print(f"  tissues without any Census tissue term: {', '.join(sorted(miss))}")
    print(f"wrote maps to {out}")


if __name__ == "__main__":
    main()
