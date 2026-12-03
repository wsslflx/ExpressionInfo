#!/usr/bin/env python3
"""
Pseudobulk samples from CELLxGENE Census: RQ1 within-Census (two halves) and the Census side of cross-atlas pairs.

Default (within Census): the Census collections (a collection = one publication, usually one set of donors) are split
at random into two halves, A and B. In each half, cells are pooled into samples = cell type x tissue. Only samples
that pass the minimum cell and donor counts in BOTH halves are written, so A and B cover the same samples and a
gene's pattern in A and in B come from disjoint collections.

Every sample is summarised as
  X                    mean log1p(CP10k) per gene   (CP10k from the cell's raw counts and its raw_sum)
  layers["frac_expr"]  fraction of the sample's cells in which the gene was detected (raw count > 0)
  layers["counts"]     summed raw counts, from which any other normalisation can be recomputed
  obs["n_cells"]       cells pooled (after subsampling)

Cross-atlas (HPA) mode, --hpa-maps: samples are HPA cell type x tissue ("<CL id>|<tissue>") instead, using the maps
written by scripts/map_census_to_hpa.py; cells outside the maps are dropped. Use with --split none (one measurement,
all collections) and --exclude-collections config/census_collections_in_hpa.tsv, so that no study is on both sides.

Cells: primary data only (no duplicates across datasets), healthy tissue (disease = normal), 10x assays by default
(other chemistries change the expression profile), cell type and tissue must be ontology terms; optionally no
prenatal donors (--exclude-prenatal). To keep the run tractable, at most --max-cells-per-dataset cells are taken per
sample and dataset, and at most --max-cells-per-sample per sample and half; a mean over a few thousand cells is stable.

Writes to data/processed/:
  pseudobulk__<name>__<half>.h5ad  (half = A and B, or "all" with --split none)
  pseudobulk__<name>__donors.parquet  (cells per sample, half and donor: to recount donors after pooling samples)
  pseudobulk__<name>__meta.json

Run it where the Census can be streamed quickly (the server); a full human run reads millions of cells.
Smoke test (minutes):
    python scripts/build_pseudobulk.py --name smoke --tissue lung --max-cells-per-sample 200
Full run:
    python scripts/build_pseudobulk.py --name census_ct_tissue
Census side of HPA vs Census (after scripts/map_census_to_hpa.py):
    python scripts/build_pseudobulk.py --name census_hpa --hpa-maps data/processed --split none --exclude-prenatal \\
        --exclude-collections config/census_collections_in_hpa.tsv --min-cells 20 --min-donors 1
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
import scipy.sparse as sp
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from expressioninfo.data import DATA_PROCESSED  # noqa: E402

NORMAL = "PATO:0000461"
PRENATAL = r"post-fertilization|Carnegie|embryo|fetal|gestation"   # HsapDv stage labels before birth


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def tissue_columns(args) -> tuple[str, str]:
    return (("tissue_general_ontology_term_id", "tissue_general") if args.tissue_level == "general"
            else ("tissue_ontology_term_id", "tissue"))


def halves(args) -> list[str]:
    return ["A", "B"] if args.split == "collection" else ["all"]


def filter_chunk(df: pd.DataFrame, args) -> pd.DataFrame:
    """Per-chunk cell filters: ontology-mapped cell type and tissue, assay, non-empty cell, optionally no prenatal
    donors. Categoricals become plain strings only AFTER filtering, which keeps memory low."""
    tissue_col, _ = tissue_columns(args)
    keep = (df["cell_type_ontology_term_id"].astype(str).str.startswith("CL:")
            & df[tissue_col].astype(str).str.startswith("UBERON:") & (df["raw_sum"] > 0))
    if args.assay_contains:
        keep &= df["assay"].astype(str).str.contains(args.assay_contains, case=False, regex=False)
    if args.exclude_prenatal:
        keep &= ~df["development_stage"].astype(str).str.contains(PRENATAL, case=False, regex=True)
    df = df[keep]
    return df.assign(**{c: df[c].astype(str) for c in df.columns if isinstance(df[c].dtype, pd.CategoricalDtype)})


def expected_cells(census, args) -> int | None:
    """Number of cells the metadata query should return, from Census' own summary table, for the progress bar:
    primary healthy cells of the organism (with --tissue: all primary cells of that tissue, an upper bound)."""
    try:
        sc = census["census_info"]["summary_cell_counts"].read().concat().to_pandas()
        sc = sc[sc["organism"].astype(str).str.lower().str.replace(" ", "_") == args.organism]
        if args.tissue:
            row = sc[(sc["category"] == "tissue_general") & (sc["label"] == args.tissue)]
        else:
            row = sc[(sc["category"] == "disease") & (sc["ontology_term_id"] == NORMAL)]
        return int(row["unique_cell_count"].iloc[0]) if len(row) else None
    except Exception:
        return None


def read_metadata(census, exp, args) -> pd.DataFrame:
    """Stream the cell metadata in chunks with a progress bar, filtering each chunk as it arrives."""
    tissue_col, tissue_lab = tissue_columns(args)
    cols = ["soma_joinid", "dataset_id", "donor_id", "assay", "cell_type_ontology_term_id", "cell_type",
            tissue_col, tissue_lab, "raw_sum"]
    if args.hpa_maps and "tissue_ontology_term_id" not in cols:
        cols += ["tissue_ontology_term_id", "tissue"]           # HPA maps work on the fine tissue term
    if args.exclude_prenatal:
        cols.append("development_stage")
    flt = f"is_primary_data == True and disease_ontology_term_id == '{NORMAL}'"
    if args.tissue:
        flt += f" and tissue_general == '{args.tissue}'"
    total = expected_cells(census, args)
    bar = tqdm(total=total, unit="cell", unit_scale=True, desc="reading metadata", mininterval=5, smoothing=0.1)
    parts, n_read = [], 0
    for tbl in exp.obs.read(value_filter=flt, column_names=cols):
        n_read += tbl.num_rows
        parts.append(filter_chunk(tbl.to_pandas(), args))
        bar.update(tbl.num_rows)
        bar.set_postfix_str(f"{sum(len(p) for p in parts):,} kept", refresh=False)
    bar.close()
    obs = pd.concat(parts, ignore_index=True)
    log(f"cells after filters: {len(obs):,} of {n_read:,} healthy primary cells")
    return obs


def exclude_collections(obs: pd.DataFrame, path: str) -> tuple[pd.DataFrame, dict]:
    """Drop every cell of the listed collections (a TSV with a collection_id column)."""
    excl = set(pd.read_csv(path, sep="\t", dtype=str)["collection_id"])
    drop = obs["collection_id"].isin(excl)
    per = obs.loc[drop, "collection_id"].value_counts().to_dict()
    log(f"excluded {int(drop.sum()):,} cells from {len(per)} of {len(excl)} listed collections ({path})")
    return obs[~drop], {"excluded_collections": sorted(excl), "excluded_cells_per_collection": per}


def assign_hpa_samples(obs: pd.DataFrame, maps_dir: str) -> pd.DataFrame:
    """Sample = HPA CL term | sample tissue, from the maps of scripts/map_census_to_hpa.py; unmapped cells dropped."""
    d = Path(maps_dir)
    tm = pd.read_csv(d / "hpa_map__tissues.tsv", sep="\t", dtype=str).fillna("")
    cm = pd.read_csv(d / "hpa_map__cell_types.tsv", sep="\t", dtype=str).fillna("")
    tm, cm = tm[tm["status"] == "mapped"], cm[cm["status"] == "mapped"]
    obs = obs.assign(sample_tissue=obs["tissue_ontology_term_id"].map(dict(zip(tm["tissue_ontology_term_id"], tm["sample_tissue"]))))
    n0 = len(obs)
    obs = obs.dropna(subset=["sample_tissue"])
    n1 = len(obs)
    obs = obs.merge(cm[["sample_tissue", "cell_type_ontology_term_id", "cl_id", "hpa_cl_label"]],
                    on=["sample_tissue", "cell_type_ontology_term_id"], how="inner")
    log(f"HPA maps: {n1:,} of {n0:,} cells in a mapped tissue, {len(obs):,} also of a mapped cell type")
    return obs.assign(sample=obs["cl_id"] + "|" + obs["sample_tissue"],
                      sample_cell_type=obs["hpa_cl_label"], sample_tissue_label=obs["sample_tissue"])


def select_cells(obs: pd.DataFrame, args, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Assign halves by collection, define samples, subsample. Returns (cells, samples, split info)."""
    tissue_col, tissue_lab = tissue_columns(args)
    obs = obs.copy()
    hs = halves(args)

    # halves by collection: all datasets of one publication go to the same half
    colls = np.array(sorted(obs["collection_id"].unique()))
    rng.shuffle(colls)
    if args.split == "collection":
        half_of = {c: ("A" if i < len(colls) // 2 else "B") for i, c in enumerate(colls)}
    else:
        half_of = {c: "all" for c in colls}
    obs["half"] = obs["collection_id"].map(half_of)
    if "sample" not in obs:                                   # default: exact cell type term x tissue term
        obs["sample"] = obs["cell_type_ontology_term_id"] + "|" + obs[tissue_col]
        obs["sample_cell_type"], obs["sample_tissue_label"] = obs["cell_type"], obs[tissue_lab]
    obs["donor"] = obs["dataset_id"].astype(str) + "/" + obs["donor_id"].astype(str)

    stats = (obs.groupby(["sample", "half"], observed=True)
             .agg(n_cells_total=("soma_joinid", "size"), n_donors=("donor", "nunique"), n_datasets=("dataset_id", "nunique"),
                  n_collections=("collection_id", "nunique"))
             .reset_index())
    ok = stats[(stats["n_cells_total"] >= args.min_cells) & (stats["n_donors"] >= args.min_donors)]
    n_halves = ok.groupby("sample")["half"].nunique()
    samples_ok = n_halves[n_halves == len(hs)].index
    log(f"samples: {stats['sample'].nunique():,} in total, {len(samples_ok):,} pass >= {args.min_cells} cells and "
        f">= {args.min_donors} donors" + (" in BOTH halves" if len(hs) == 2 else ""))
    obs = obs[obs["sample"].isin(samples_ok)]

    # subsample: per sample x half x dataset, then per sample x half
    obs = (obs.sample(frac=1.0, random_state=int(rng.integers(2**31)))
           .groupby(["sample", "half", "dataset_id"], observed=True).head(args.max_cells_per_dataset)
           .groupby(["sample", "half"], observed=True).head(args.max_cells_per_sample))
    used = obs.groupby(["sample", "half"], observed=True).size().rename("n_cells_used").reset_index()
    samples = stats[stats["sample"].isin(samples_ok)].merge(used, on=["sample", "half"])
    labels = (obs.drop_duplicates("sample").set_index("sample")[["sample_cell_type", "sample_tissue_label"]]
              .rename(columns={"sample_cell_type": "cell_type", "sample_tissue_label": "tissue"}))
    samples = samples.join(labels, on="sample")
    if args.hpa_maps:   # which Census cell type terms went into each HPA sample
        samples = samples.join(obs.groupby("sample")["cell_type"].agg(lambda x: ";".join(sorted(set(x))))
                               .rename("census_cell_types"), on="sample")
        samples["cl_id"] = samples["sample"].str.split("|").str[0]
    split = {"split": args.split, "n_collections": len(colls),
             **{f"collections_{h}": sorted(c for c, x in half_of.items() if x == h) for h in hs}}
    log(f"cells to read: {len(obs):,}")
    return obs, samples, split


def accumulate(exp, cells: pd.DataFrame, var: pd.DataFrame, group_keys: list[tuple[str, str]]):
    """Stream the raw counts of the selected cells and sum log1p(CP10k), detections and raw counts per
    (sample, half) x gene."""
    import tiledbsoma as soma

    gidx = {k: i for i, k in enumerate(group_keys)}
    cells = cells.sort_values("soma_joinid")
    coords = cells["soma_joinid"].to_numpy()
    cell_group = np.array([gidx[(s, h)] for s, h in zip(cells["sample"], cells["half"])])
    libsize = cells["raw_sum"].to_numpy(dtype=np.float64)
    var_pos = np.full(int(var["soma_joinid"].max()) + 1, -1, dtype=np.int64)
    var_pos[var["soma_joinid"].to_numpy()] = np.arange(len(var))
    G, V = len(group_keys), len(var)
    sums = np.zeros((G, V), dtype=np.float64)
    hits = np.zeros((G, V), dtype=np.float32)
    counts = np.zeros((G, V), dtype=np.float64)
    seen = np.zeros(len(coords), dtype=bool)   # every selected cell has raw_sum > 0, so each one appears at least once
    n_entries = 0
    bar = tqdm(total=len(coords), unit="cell", unit_scale=True, desc="reading counts", mininterval=5, smoothing=0.1)
    with exp.axis_query(measurement_name="RNA", obs_query=soma.AxisQuery(coords=(coords,))) as q:
        for tbl in q.X("raw").tables():
            o = tbl["soma_dim_0"].to_numpy()
            v = var_pos[tbl["soma_dim_1"].to_numpy()]
            x = tbl["soma_data"].to_numpy().astype(np.float64)
            pos = np.searchsorted(coords, o)
            g = cell_group[pos]
            val = np.log1p(x / libsize[pos] * 1e4)
            for arr, data in ((sums, val), (hits, (x > 0).astype(np.float32)), (counts, x)):
                m = sp.coo_matrix((data, (g, v)), shape=(G, V)).tocsr()
                m.sum_duplicates()
                rows = np.repeat(np.arange(G), np.diff(m.indptr))
                arr[rows, m.indices] += m.data          # no duplicate (row, col) pairs left, so += is exact
            n_entries += len(x)
            new = np.unique(pos[~seen[pos]])         # cells seen for the first time in this chunk
            seen[new] = True
            bar.update(len(new))
            bar.set_postfix_str(f"{n_entries:,} non-zero counts", refresh=False)
    bar.close()
    if not seen.all():
        log(f"WARNING: {int((~seen).sum()):,} selected cells returned no counts")
    return sums, hits, counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="output name, e.g. census_ct_tissue")
    ap.add_argument("--organism", default="homo_sapiens", choices=["homo_sapiens", "mus_musculus"])
    ap.add_argument("--census-version", default="2025-11-08", help="pinned for reproducibility; 'stable' = latest")
    ap.add_argument("--tissue-level", default="general", choices=["general", "fine"],
                    help="tissue_general (coarse organ, more overlap between halves) or the fine tissue term")
    ap.add_argument("--tissue", default=None, help="restrict to one tissue_general label (smoke tests), e.g. lung")
    ap.add_argument("--assay-contains", default="10x", help="keep assays whose name contains this ('' = all)")
    ap.add_argument("--split", default="collection", choices=["collection", "none"],
                    help="collection: halves A/B by collection; none: one measurement from all collections")
    ap.add_argument("--exclude-collections", default=None, help="TSV with a collection_id column: drop these collections")
    ap.add_argument("--exclude-prenatal", action="store_true", help="drop cells of embryonic / fetal donors")
    ap.add_argument("--hpa-maps", default=None, help="directory with hpa_map__*.tsv: samples = HPA cell type x tissue")
    ap.add_argument("--min-cells", type=int, default=50, help="per sample and half")
    ap.add_argument("--min-donors", type=int, default=2, help="per sample and half")
    ap.add_argument("--max-cells-per-dataset", type=int, default=500)
    ap.add_argument("--max-cells-per-sample", type=int, default=2000, help="per sample and half")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(DATA_PROCESSED))
    args = ap.parse_args()

    import cellxgene_census

    rng = np.random.default_rng(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    extra = {}
    with cellxgene_census.open_soma(census_version=args.census_version) as census:
        summary = census["census_info"]["summary"].read().concat().to_pandas()
        build = dict(zip(summary["label"], summary["value"].astype(str)))
        datasets = census["census_info"]["datasets"].read(column_names=["dataset_id", "collection_id"]).concat().to_pandas()
        exp = census["census_data"][args.organism]
        log(f"reading cell metadata ({args.organism}, Census {build.get('census_build_date', args.census_version)})")
        obs = read_metadata(census, exp, args)
        obs = obs.merge(datasets, on="dataset_id", how="left")
        if obs["collection_id"].isna().any():
            raise SystemExit("some datasets have no collection_id in census_info/datasets")
        if args.exclude_collections:
            obs, extra = exclude_collections(obs, args.exclude_collections)
        if args.hpa_maps:
            obs = assign_hpa_samples(obs, args.hpa_maps)
        cells, samples, split = select_cells(obs, args, rng)
        if cells.empty:
            raise SystemExit("no sample passes the filters; relax --min-cells / --min-donors")
        var = exp.ms["RNA"].var.read(column_names=["soma_joinid", "feature_id", "feature_name", "feature_type"]).concat().to_pandas()
        keys = [(s, h) for h in halves(args) for s in sorted(samples["sample"].unique())]
        sums, hits, counts = accumulate(exp, cells, var, keys)

    n_used = samples.set_index(["sample", "half"])["n_cells_used"]
    var_df = pd.DataFrame({"feature_name": var["feature_name"].to_numpy(), "feature_type": var["feature_type"].to_numpy()}, index=pd.Index(var["feature_id"].to_numpy(), name="feature_id"))
    for half in halves(args):
        rows = [i for i, (s, h) in enumerate(keys) if h == half]
        names = [keys[i][0] for i in rows]
        n = np.array([n_used[(s, half)] for s in names], dtype=np.float64)[:, None]
        obs_df = samples[samples["half"] == half].set_index("sample").loc[names].drop(columns="half")
        obs_df["n_cells"] = obs_df["n_cells_used"]
        a = ad.AnnData(X=(sums[rows] / n).astype(np.float32), obs=obs_df, var=var_df.copy())
        a.layers["frac_expr"] = (hits[rows] / n).astype(np.float32)
        a.layers["counts"] = counts[rows].astype(np.float32)
        a.write_h5ad(out / f"pseudobulk__{args.name}__{half}.h5ad", compression="gzip")
    (cells.groupby(["sample", "half", "donor"], observed=True).size().rename("n_cells").reset_index()
     .to_parquet(out / f"pseudobulk__{args.name}__donors.parquet", index=False))
    meta = {"name": args.name, "args": vars(args), "census_build": build, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_samples": len(keys) // len(halves(args)), "n_genes": len(var), "n_cells_read": len(cells),
            "cells_per_half": cells["half"].value_counts().to_dict(), **split, **extra}
    (out / f"pseudobulk__{args.name}__meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"wrote {meta['n_samples']} samples x {len(var):,} genes per half ({', '.join(halves(args))}) to {out}")


if __name__ == "__main__":
    main()
