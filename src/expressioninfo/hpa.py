"""
Human Protein Atlas (HPA) single cell type data, and the mapping of HPA samples onto CELLxGENE Census cells.

Sample = HPA cell type (as a Cell Ontology term) x tissue, named "<CL id>|<sample tissue>", e.g.
"CL:0000182|liver". Two hand-curated tables in config/ define it:
  hpa_cell_types.tsv   HPA cell type -> CL id (empty = not mapped, dropped). HPA types sharing a CL id are pooled.
  hpa_tissues.tsv      HPA tissue -> sample tissue (HPA tissues sharing one are pooled) and UBERON id(s)
A Census cell joins sample "<CL>|<tissue>" when
  - its fine tissue term is, or is part of / a kind of, the tissue's UBERON term(s), most specific tissue first
    (retina before eye), and
  - its cell type term is, or is a kind of, an HPA cell type term PRESENT IN THAT TISSUE, most specific first.
Restricting the candidate cell types per tissue resolves most ontology ambiguities (a "colonocyte" in colon cannot
be an HPA enterocyte, because HPA has no enterocytes in colon). Terms that still match two unrelated targets are
left out, so no cell is counted twice.
"""
from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from .data import DATA_RAW, ROOT
from .ontology import map_to_targets

CONFIG = ROOT / "config"
HPA_DIR = DATA_RAW / "hpa"
HPA_URLS = {"clusters": "https://www.proteinatlas.org/download/tsv/rna_single_cell_clusters.tsv.zip",
            "cluster_expression": "https://www.proteinatlas.org/download/tsv/rna_single_cell_cluster.tsv.zip"}


def hpa_file(kind: str, directory: Path = HPA_DIR) -> Path:
    """Path of an HPA download (zip), fetched on first use. pandas reads the single-file zips directly."""
    path = Path(directory) / Path(HPA_URLS[kind]).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(HPA_URLS[kind], path)
    return path


def read_cell_type_map(path: Path = CONFIG / "hpa_cell_types.tsv") -> pd.DataFrame:
    m = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    return m[m["cl_id"] != ""]


def read_tissue_map(path: Path = CONFIG / "hpa_tissues.tsv") -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str).fillna("")


def hpa_clusters(clusters_path: Path | None = None, ct_map: pd.DataFrame | None = None,
                 tissue_map: pd.DataFrame | None = None) -> pd.DataFrame:
    """HPA cluster metadata, restricted to clusters HPA itself uses in aggregation and to mapped cell types and tissues,
    with the sample each cluster belongs to."""
    c = pd.read_csv(clusters_path or hpa_file("clusters"), sep="\t")
    ct_map = read_cell_type_map() if ct_map is None else ct_map
    tissue_map = read_tissue_map() if tissue_map is None else tissue_map
    c = c[c["Included in aggregation"] == "yes"]
    c = c.merge(ct_map[["hpa_cell_type", "cl_id"]], left_on="Cell type", right_on="hpa_cell_type")
    c = c.merge(tissue_map[["hpa_tissue", "sample_tissue"]], left_on="Tissue", right_on="hpa_tissue")
    return c.assign(sample=c["cl_id"] + "|" + c["sample_tissue"]).drop(columns=["hpa_cell_type", "hpa_tissue"])


def census_tissue_map(uberon, census_tissues: pd.Series, tissue_map: pd.DataFrame | None = None) -> pd.DataFrame:
    """Census fine tissue term -> sample tissue, via is_a / part_of ancestors (most specific match wins)."""
    tissue_map = read_tissue_map() if tissue_map is None else tissue_map
    target_tissue = {u: r["sample_tissue"] for _, r in tissue_map.iterrows() for u in r["uberon_ids"].split(";") if u}
    m = map_to_targets(uberon, pd.unique(census_tissues), target_tissue, relations=("is_a", "part_of"))
    return pd.DataFrame([{"tissue_ontology_term_id": t, "sample_tissue": target_tissue.get(v["target"], ""),
                          "status": v["status"], "candidates": ";".join(v["candidates"])} for t, v in m.items()])


def census_cell_type_map(cl, census_cell_types: pd.Series, clusters: pd.DataFrame) -> pd.DataFrame:
    """(sample tissue, Census CL term) -> HPA CL term, matching only against the HPA cell types of that tissue."""
    rows = []
    terms = pd.unique(census_cell_types)
    for tissue, targets in clusters.groupby("sample_tissue")["cl_id"]:
        m = map_to_targets(cl, terms, set(targets), relations=("is_a",))
        rows += [{"sample_tissue": tissue, "cell_type_ontology_term_id": t, "cl_id": v["target"] or "",
                  "status": v["status"], "candidates": ";".join(v["candidates"])} for t, v in m.items()]
    return pd.DataFrame(rows)
