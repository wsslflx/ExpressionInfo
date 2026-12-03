"""Synthetic checks for the HPA vs Census pipeline: ontology matching, pooling, sample assignment, pair preparation."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from expressioninfo.ontology import map_to_targets  # noqa: E402
from expressioninfo.pseudobulk import aggregate, pooled_log_cp10k  # noqa: E402


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def toy_ontology() -> nx.MultiDiGraph:
    """cell <- immune <- {T, macrophage}; T <- CD4; cell <- neuron <- {GABA, amacrine}; GABAamacrine is_a both."""
    g = nx.MultiDiGraph()
    for child, parent in [("immune", "cell"), ("T", "immune"), ("CD4", "T"), ("mac", "immune"), ("neuron", "cell"),
                          ("GABA", "neuron"), ("amacrine", "neuron"), ("GABAamacrine", "GABA"), ("GABAamacrine", "amacrine")]:
        g.add_edge(child, parent, key="is_a")
    g.add_edge("organ_part", "organ", key="part_of")
    return g


def test_most_specific_target_wins():
    m = map_to_targets(toy_ontology(), ["CD4", "T", "immune", "mac"], {"T", "immune"})
    assert m["CD4"]["target"] == "T" and m["CD4"]["status"] == "mapped"
    assert m["T"]["target"] == "T"
    assert m["mac"]["target"] == "immune"          # only the broader target matches
    assert m["immune"]["target"] == "immune"


def test_unrelated_targets_are_ambiguous_and_coarser_terms_unmapped():
    g = toy_ontology()
    m = map_to_targets(g, ["GABAamacrine", "cell"], {"GABA", "amacrine"})
    assert m["GABAamacrine"]["status"] == "ambiguous" and m["GABAamacrine"]["target"] is None
    assert m["cell"]["status"] == "unmapped"       # never mapped DOWN to a more specific target
    # restricting candidates (as done per tissue) resolves the ambiguity
    assert map_to_targets(g, ["GABAamacrine"], {"amacrine"})["GABAamacrine"]["target"] == "amacrine"


def test_relations_are_respected():
    g = toy_ontology()
    assert map_to_targets(g, ["organ_part"], {"organ"})["organ_part"]["status"] == "unmapped"
    assert map_to_targets(g, ["organ_part"], {"organ"}, relations=("is_a", "part_of"))["organ_part"]["target"] == "organ"


def test_pooled_log_cp10k_is_log_of_mean():
    counts = np.array([[1.0, 3.0], [0.0, 0.0]])
    x = pooled_log_cp10k(counts)
    assert np.allclose(x[0], np.log1p([2500.0, 7500.0])) and np.allclose(x[1], 0.0)


def test_aggregate_sums_counts_weights_fractions_and_recounts_donors():
    a = ad.AnnData(X=np.zeros((3, 2), dtype=np.float32),
                   obs=pd.DataFrame({"n_cells": [10, 30, 5]}, index=["T|lung", "T|liver", "B|lung"]),
                   var=pd.DataFrame(index=["g1", "g2"]))
    a.layers["counts"] = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    a.layers["frac_expr"] = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    donors = pd.DataFrame({"sample": ["T|lung", "T|lung", "T|liver", "B|lung"],
                           "donor": ["d1", "d2", "d1", "d3"], "n_cells": [5, 5, 30, 5]})
    out = aggregate(a, pd.Series(["T", "T", "B"], index=a.obs_names), donors)
    assert list(out.obs_names) == ["B", "T"]
    assert np.allclose(out.layers["counts"][1], [4, 6]) and out.obs.loc["T", "n_cells"] == 40
    assert np.allclose(out.layers["frac_expr"][1], [10 / 40, 30 / 40])
    assert out.obs.loc["T", "n_donors"] == 2      # d1 appears in both tissues: counted once


def test_census_cells_get_hpa_samples_and_excluded_collections_are_dropped(tmp_path):
    bp = load_script("build_pseudobulk")
    pd.DataFrame({"tissue_ontology_term_id": ["U:lung", "U:retina", "U:eye"], "sample_tissue": ["lung", "retina", "eye"],
                  "status": ["mapped"] * 3}).to_csv(tmp_path / "hpa_map__tissues.tsv", sep="\t", index=False)
    pd.DataFrame({"sample_tissue": ["lung", "lung", "retina"], "cell_type_ontology_term_id": ["CL:cd4", "CL:t", "CL:rod"],
                  "cl_id": ["CL:t", "CL:t", "CL:rod"], "hpa_cl_label": ["T cell", "T cell", "rod"],
                  "status": ["mapped"] * 3}).to_csv(tmp_path / "hpa_map__cell_types.tsv", sep="\t", index=False)
    pd.DataFrame({"collection_id": ["c_bad"]}).to_csv(tmp_path / "excl.tsv", sep="\t", index=False)
    n = 12
    obs = pd.DataFrame({
        "soma_joinid": np.arange(n), "dataset_id": ["d1"] * 6 + ["d2"] * 6, "donor_id": [f"p{i % 3}" for i in range(n)],
        "cell_type_ontology_term_id": ["CL:cd4", "CL:t", "CL:rod", "CL:b"] * 3, "cell_type": ["cd4", "t", "rod", "b"] * 3,
        "tissue_ontology_term_id": ["U:lung", "U:lung", "U:retina", "U:lung"] * 3, "tissue": ["lung", "lung", "retina", "lung"] * 3,
        "collection_id": ["c_ok"] * 8 + ["c_bad"] * 4, "raw_sum": 100.0})
    obs, info = bp.exclude_collections(obs, str(tmp_path / "excl.tsv"))
    assert (obs["collection_id"] == "c_ok").all() and info["excluded_cells_per_collection"] == {"c_bad": 4}
    obs = bp.assign_hpa_samples(obs, str(tmp_path))
    assert set(obs["sample"]) == {"CL:t|lung", "CL:rod|retina"}           # B cells (unmapped type) dropped
    assert (obs["cell_type"].isin(["cd4", "t"]) == (obs["sample"] == "CL:t|lung")).all()
    args = SimpleNamespace(tissue_level="general", split="none", min_cells=1, min_donors=1, max_cells_per_dataset=500,
                           max_cells_per_sample=2000, hpa_maps=str(tmp_path))
    cells, samples, split = bp.select_cells(obs, args, np.random.default_rng(0))
    assert set(cells["half"]) == {"all"} and split["collections_all"] == ["c_ok"]
    assert samples.set_index("sample").loc["CL:t|lung", "n_cells_used"] == 4
    assert samples.set_index("sample").loc["CL:t|lung", "census_cell_types"] == "cd4;t"


def test_hpa_cluster_matrix_reads_only_given_clusters(tmp_path):
    bh = load_script("build_hpa")
    rows = [("G1", "a", "lung", "c-0", 10, 5.0), ("G2", "b", "lung", "c-0", 0, 0.0), ("G1", "a", "lung", "c-1", 7, 2.0),
            ("G1", "a", "liver", "c-0", 99, 9.0)]
    pd.DataFrame(rows, columns=["Gene", "Gene name", "Tissue", "Cluster", "Read count", "nCPM"]).to_csv(
        tmp_path / "x.tsv", sep="\t", index=False)
    clusters = pd.DataFrame({"Tissue": ["lung", "lung"], "Cluster": ["c-1", "c-0"]})
    counts, ncpm, genes, names = bh.read_cluster_matrix(tmp_path / "x.tsv", clusters, chunksize=2)
    assert list(genes) == ["G1", "G2"] and list(names) == ["a", "b"]
    assert np.allclose(counts, [[7, 0], [10, 0]]) and np.allclose(ncpm, [[2, 0], [5, 0]])


def write_measurement(path, samples, genes, counts, n_cells, frac=None):
    a = ad.AnnData(X=pooled_log_cp10k(counts), obs=pd.DataFrame({"n_cells": n_cells}, index=samples),
                   var=pd.DataFrame(index=genes))
    a.layers["counts"] = counts.astype(np.float32)
    if frac is not None:
        a.layers["frac_expr"] = frac.astype(np.float32)
    a.write_h5ad(path)


def test_prepare_pair_shares_samples_genes_and_normalisation(tmp_path):
    rng = np.random.default_rng(0)
    write_measurement(tmp_path / "pseudobulk__h__all.h5ad", ["CL:1|lung", "CL:1|liver", "CL:2|lung", "CL:9|lung"],
                      ["G1", "G2", "G3"], rng.integers(0, 50, (4, 3)).astype(float), [100, 100, 100, 100])
    write_measurement(tmp_path / "pseudobulk__c__all.h5ad", ["CL:1|lung", "CL:1|liver", "CL:2|lung"],
                      ["G1.5", "G2.1", "G3.2", "G4.1"], rng.integers(1, 50, (3, 4)).astype(float), [80, 80, 60],
                      frac=rng.random((3, 4)))
    pd.DataFrame({"sample": ["CL:1|lung", "CL:1|lung", "CL:1|liver", "CL:2|lung", "CL:2|lung"], "half": "all",
                  "donor": ["a", "b", "a", "c", "d"], "n_cells": [40, 40, 80, 30, 30]}).to_parquet(tmp_path / "pseudobulk__c__donors.parquet")
    run = lambda *extra: subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_pair.py"),
                                         "--a", str(tmp_path / "pseudobulk__h__all.h5ad"), "--b", str(tmp_path / "pseudobulk__c__all.h5ad"),
                                         "--out-dir", str(tmp_path), "--min-cells", "50", "--min-donors", "1", *extra],
                                        check=True, capture_output=True, text=True)
    run("--name", "ct_tissue")
    A = ad.read_h5ad(tmp_path / "pseudobulk__ct_tissue__A.h5ad")
    B = ad.read_h5ad(tmp_path / "pseudobulk__ct_tissue__B.h5ad")
    assert list(A.obs_names) == list(B.obs_names) == ["CL:1|liver", "CL:1|lung", "CL:2|lung"]   # CL:9 only in A
    assert list(A.var_names) == list(B.var_names) == ["G1", "G2", "G3"]                # G4 only in B; versions stripped
    for M in (A, B):
        assert np.allclose(M.X, pooled_log_cp10k(M.layers["counts"]), atol=1e-5)     # renormalised on the 3 genes
    assert set(np.unique(A.layers["frac_expr"])) <= {0.0, 1.0}                         # HPA: nonzero indicator

    run("--name", "ct", "--level", "celltype", "--min-donors", "2")
    A = ad.read_h5ad(tmp_path / "pseudobulk__ct__A.h5ad")
    B = ad.read_h5ad(tmp_path / "pseudobulk__ct__B.h5ad")
    assert list(A.obs_names) == list(B.obs_names) == ["CL:1", "CL:2"]                 # lung + liver pooled
    assert A.obs.loc["CL:1", "n_cells"] == 200 and B.obs.loc["CL:1", "n_cells"] == 160
    assert B.obs.loc["CL:1", "n_donors"] == 2                                         # donor a in both tissues, once

    with pytest.raises(subprocess.CalledProcessError):                                # CL:2 has 2 donors, CL:1 too:
        run("--name", "x", "--level", "celltype", "--min-donors", "3")                # with 3 none is left


@pytest.mark.parametrize("path", ["config/hpa_cell_types.tsv", "config/hpa_tissues.tsv", "config/census_collections_in_hpa.tsv"])
def test_config_tables_are_well_formed(path):
    t = pd.read_csv(ROOT / path, sep="\t", dtype=str).fillna("")
    assert len(t) and not t.iloc[:, 0].duplicated().any()
    if "cl_id" in t:
        assert t["cl_id"].str.fullmatch(r"(CL:\d{7})?").all()
    if "uberon_ids" in t:
        assert t["uberon_ids"].str.fullmatch(r"UBERON:\d{7}(;UBERON:\d{7})*").all()
