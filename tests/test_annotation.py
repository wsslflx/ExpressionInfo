"""Gene annotation, biotype breakdown and the in-place upgrade of old results."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from expressioninfo.data import annotate, biotype_group  # noqa: E402
from expressioninfo.info import ce_lower_bound  # noqa: E402
from expressioninfo.report import by_biotype, top_confusions  # noqa: E402

ANN = pd.DataFrame({"symbol": ["TP53", "MALAT1", "RPL41P1", "MIR21"],
                    "biotype": ["protein_coding", "lncRNA", "processed_pseudogene", "miRNA"], "length": [1, 2, 3, 4]},
                   index=["ENSG1", "ENSG2", "ENSG3", "ENSG4"])


def per_gene() -> pd.DataFrame:
    return pd.DataFrame({"gene": ["ENSG1", "ENSG2", "ENSG3", "ENSG4", "ENSG9"],
                         "true_match": ["ENSG1", "ENSG2", "ENSG3", "ENSG4", "ENSG9"],
                         "top_match": ["ENSG1", "ENSG1", "ENSG3.2", "ENSG2", "ENSG1"],
                         "rank": [0.0, 3.0, 0.0, 12.0, 1.0], "log2_q_true": [-0.1, -4.0, -0.5, -9.0, -2.0],
                         "n_candidates": 1000, "sim_true": [0.9, 0.5, 0.8, 0.1, 0.6], "bits": [9.9, 6.0, 9.5, 1.0, 8.0]})


def test_annotate_fills_symbols_biotypes_and_leaves_unknown_empty():
    g = annotate(per_gene(), ANN)
    assert list(g["symbol"]) == ["TP53", "MALAT1", "RPL41P1", "MIR21", ""]
    assert g.loc[2, "top_match_symbol"] == "RPL41P1"                  # version suffix stripped
    assert list(g["top_match_biotype"][:2]) == ["protein_coding", "protein_coding"]


def test_biotype_groups_and_breakdown():
    assert list(biotype_group(ANN["biotype"])) == ["protein_coding", "lncRNA", "pseudogene", "other"]
    g = annotate(per_gene(), ANN)
    rows = {r["bin"]: r for r in by_biotype(g)}
    assert rows["other"]["n_genes"] == 2                               # miRNA + unannotated
    assert rows["protein_coding"]["bits_ce"] == pytest.approx(ce_lower_bound([-0.1], 1000))
    assert rows["other"]["top1"] == 0.0


def test_top_confusions_lists_misses_only():
    g = annotate(per_gene(), ANN).assign(sim_top=[0.9, 0.7, 0.8, 0.95, 0.65])
    conf = top_confusions(g, n=2)
    assert [c["symbol"] for c in conf] == ["MIR21", "MALAT1"]          # misses, most similar wrong match first
    assert all(c["rank"] > 0 for c in conf)


def test_upgrade_old_results_in_place_is_idempotent(tmp_path):
    spec = importlib.util.spec_from_file_location("annotate_results", ROOT / "scripts" / "annotate_results.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    old = {"observed": {"tau": 0.02, "bits_ce": 7.0},
           "expression_matched": {"tau": 0.03, "technical_only_within_bins": {"tau": 0.3}},
           "technical_only": {"tau": 0.1}, "by_tau": [{"bin": "(0.9, 1.0]"}]}
    j = tmp_path / "rq1__x__spearman.json"
    j.write_text(json.dumps(old))
    per_gene().to_parquet(tmp_path / "rq1__x__spearman__genes.parquet", index=False)

    assert mod.upgrade(j, ANN, dry_run=True) and json.loads(j.read_text()) == old       # dry run changes nothing
    changes = mod.upgrade(j, ANN, dry_run=False)
    assert len(changes) == 4
    d = json.loads(j.read_text())
    assert d["observed"]["temperature"] == 0.02 and "tau" not in d["observed"]
    assert d["expression_matched"]["technical_only_within_bins"]["temperature"] == 0.3
    assert d["by_tau"] == old["by_tau"]                                                   # tissue tau untouched
    assert {r["bin"] for r in d["by_biotype"]} == {"protein_coding", "lncRNA", "pseudogene", "other"}
    assert "symbol" in pd.read_parquet(tmp_path / "rq1__x__spearman__genes.parquet")
    assert mod.upgrade(j, ANN, dry_run=False) == []                                     # second run: no-op
