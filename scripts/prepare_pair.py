#!/usr/bin/env python3
"""
Put two pseudobulk measurements from different atlases on a common footing, for scripts/run_retrieval.py.

  1. samples: optionally pool to cell type level (--level celltype: one sample per CL term, summed over tissues),
     then keep samples present in both with >= --min-cells cells in each and >= --min-donors donors in measurements
     that have a donor table (HPA has no donor IDs);
  2. genes: the genes both measure (Ensembl IDs; HPA = protein-coding only);
  3. expression: X = pooled log1p(CP10k) recomputed from the summed counts over exactly these genes in BOTH, so the
     two atlases use the same normalisation (log of the mean, HPA's convention) and the same gene universe.
     --a-expr ncpm uses HPA's own nCPM for A instead (CP10k = nCPM / 100), as a sensitivity check;
  4. frac_expr: kept where measured (Census: share of cells with a count); where it is missing (HPA) it becomes 1 if
     the pooled count is > 0, else 0. Run run_retrieval.py with --tech-detection nonzero, so the technical baseline
     uses the same definition on both sides.

Writes data/processed/pseudobulk__<name>__A.h5ad, __B.h5ad and __meta.json, which run_retrieval.py reads as usual.

    python scripts/prepare_pair.py --a data/processed/pseudobulk__hpa__all.h5ad \\
        --b data/processed/pseudobulk__census_hpa__all.h5ad --name hpa_vs_census_ct_tissue
    python scripts/prepare_pair.py ... --level celltype --name hpa_vs_census_ct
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
from expressioninfo.data import DATA_PROCESSED, read_measurement  # noqa: E402
from expressioninfo.pseudobulk import aggregate, pooled_log_cp10k  # noqa: E402


def donors_table(path: str) -> pd.DataFrame | None:
    """The __donors.parquet written next to a Census pseudobulk (None if absent, e.g. HPA)."""
    p = Path(path)
    stem, _, half = p.stem.rpartition("__")
    d = p.with_name(f"{stem}__donors.parquet")
    if not d.exists():
        return None
    t = pd.read_parquet(d)
    return t[t["half"] == half] if "half" in t else t


def to_level(a: ad.AnnData, donors: pd.DataFrame | None, level: str) -> tuple[ad.AnnData, pd.DataFrame | None]:
    if level == "celltype_tissue":
        if donors is not None:
            a.obs["n_donors"] = donors.groupby("sample")["donor"].nunique().reindex(a.obs_names).fillna(0).astype(int)
        return a, donors
    group = pd.Series(a.obs_names.str.split("|").str[0], index=a.obs_names)
    return aggregate(a, group, donors), donors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="measurement A (e.g. HPA)")
    ap.add_argument("--b", required=True, help="measurement B (e.g. Census, --split none)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--level", default="celltype_tissue", choices=["celltype_tissue", "celltype"])
    ap.add_argument("--min-cells", type=int, default=50, help="per sample, in each measurement")
    ap.add_argument("--min-donors", type=int, default=2, help="per sample, where donors are known")
    ap.add_argument("--a-expr", default="pooled", choices=["pooled", "ncpm"])
    ap.add_argument("--out-dir", default=str(DATA_PROCESSED))
    args = ap.parse_args()
    out = Path(args.out_dir)

    sides = {}
    for key, path in (("A", args.a), ("B", args.b)):
        a = read_measurement(path)
        a, donors = to_level(a, donors_table(path), args.level)
        ok = a.obs["n_cells"] >= args.min_cells
        if "n_donors" in a.obs:
            ok &= a.obs["n_donors"] >= args.min_donors
        print(f"{key}: {a.n_obs} samples at {args.level} level, {int(ok.sum())} pass the cell/donor minimum ({path})")
        sides[key] = a[ok.to_numpy()].copy()

    samples = sides["A"].obs_names.intersection(sides["B"].obs_names).sort_values()
    genes = sides["A"].var_names.intersection(sides["B"].var_names).sort_values()
    if len(samples) < 2:
        raise SystemExit("fewer than 2 shared samples")
    print(f"shared: {len(samples)} samples, {len(genes):,} genes "
          f"(A only: {sides['A'].n_obs - len(samples)} samples, B only: {sides['B'].n_obs - len(samples)} samples)")

    report = {"name": args.name, "args": vars(args), "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "n_samples": len(samples), "n_genes": len(genes)}
    for key, a in sides.items():
        a = a[samples, genes].copy()
        counts = np.asarray(a.layers["counts"], dtype=np.float64)
        if key == "A" and args.a_expr == "ncpm":
            a.X = np.log1p(np.asarray(a.layers["ncpm"], dtype=np.float64) / 100).astype(np.float32)
        else:
            a.X = pooled_log_cp10k(counts)
        if "frac_expr" not in a.layers:
            a.layers["frac_expr"] = (counts > 0).astype(np.float32)
            report[f"frac_expr_{key}"] = "nonzero indicator (no per-cell detection in source)"
        else:
            report[f"frac_expr_{key}"] = "share of cells with a count"
        report[f"cells_{key}"] = int(a.obs["n_cells"].sum())
        a.write_h5ad(out / f"pseudobulk__{args.name}__{key}.h5ad", compression="gzip")
    (out / f"pseudobulk__{args.name}__meta.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out}/pseudobulk__{args.name}__{{A,B}}.h5ad; next:\n"
          f"  python scripts/run_retrieval.py --a {out}/pseudobulk__{args.name}__A.h5ad "
          f"--b {out}/pseudobulk__{args.name}__B.h5ad --name {args.name} --tech-detection nonzero")


if __name__ == "__main__":
    main()
