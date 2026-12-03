#!/usr/bin/env python3
"""
Bits vs number of samples: the identity bound recomputed on random subsets of the samples (see
src/expressioninfo/curves.py). Makes experiments with different numbers of samples comparable (Census A vs B: 675
samples, HPA vs Census: a few hundred, organ level: tens) and shows whether the information saturates.

Inputs and gene/calibration choices are those of run_retrieval.py (same --seed -> same calibration genes, so the
k = all point reproduces run_retrieval's observed bits up to the faster temperature fit, --max-cal-rows).

Writes results/curve__<name>__<metric>.parquet (one row per k x rep) and .json (arguments, saturation fit).

    python scripts/run_sample_curve.py --a data/processed/pseudobulk__census_ct_tissue__A.h5ad \\
        --b data/processed/pseudobulk__census_ct_tissue__B.h5ad --name census_ct_tissue_pc --biotype protein_coding
    python scripts/run_sample_curve.py ... --scheme group:tissue --name census_ct_tissue_by_tissue
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from expressioninfo.curves import fit_saturation, sample_curve, subsets  # noqa: E402
from expressioninfo.data import RESULTS, align, gene_annotation, gene_properties, gene_universe, read_measurement  # noqa: E402
from expressioninfo.retrieve import METRICS  # noqa: E402


def parse_ks(text: str) -> list[int | None]:
    return [None if t.strip() == "all" else int(t) for t in text.split(",") if t.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--metric", action="append", choices=METRICS, help="repeatable; default: spearman")
    ap.add_argument("--ks", default="2,5,10,20,50,100,200,400,all", help="numbers of samples (or groups); 'all' = every one")
    ap.add_argument("--n-rep", type=int, default=5, help="random subsets per k (k = all: one)")
    ap.add_argument("--scheme", default="random", help="random, or group:<obs column> (e.g. group:tissue) to add whole groups")
    ap.add_argument("--genes", default=None, help="optional file with one Ensembl ID per line: restrict the gene universe")
    ap.add_argument("--biotype", default=None, choices=["protein_coding", "lncRNA", "pseudogene", "other"],
                    help="restrict the gene universe to one biotype group (Census gene table)")
    ap.add_argument("--matched", action="store_true", help="also expression-matched bits at every point (2x time)")
    ap.add_argument("--min-frac", type=float, default=0.05)
    ap.add_argument("--cal-frac", type=float, default=0.2)
    ap.add_argument("--max-cal-rows", type=int, default=1000, help="calibration genes used to fit the temperature (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--census-version", default="2025-11-08")
    ap.add_argument("--out-dir", default=str(RESULTS))
    args = ap.parse_args()
    metrics = args.metric or ["spearman"]
    if 0 < args.max_cal_rows < 500:   # below ~200 the temperature fit can collapse (synthetic: -0.9 bits at 100)
        raise SystemExit("--max-cal-rows below 500 makes the temperature fit unreliable; use >= 500 or 0 (= all)")

    try:
        ann = gene_annotation(args.census_version)
    except Exception as e:
        if args.biotype:
            raise SystemExit(f"--biotype needs the gene annotation: {e}")
        print(f"WARNING: no gene annotation ({e}); no per-biotype bits")
        ann = None
    universe = pd.Index([l.strip().split(".")[0] for l in open(args.genes) if l.strip()]) if args.genes else None
    if args.biotype:
        bt = gene_universe(ann, args.biotype)
        universe = bt if universe is None else universe.intersection(bt)

    A, B = read_measurement(args.a), read_measurement(args.b)
    pair = align(A, B, min_frac=args.min_frac, genes=universe)
    print(json.dumps(pair.report, indent=2))
    n = len(pair.genes)
    rng = np.random.default_rng(args.seed)
    cal_mask = rng.random(n) < args.cal_frac                   # same draw as run_retrieval.py for the same seed
    bins = None
    if args.matched:
        props = gene_properties(pair, args.min_frac)
        bins = pd.qcut(props["mean_expr"].rank(method="first"), 10, labels=False).to_numpy()
    obs = A.obs.loc[pair.samples] if args.scheme != "random" else None
    subs = subsets(pair.samples, parse_ks(args.ks), args.n_rep, np.random.default_rng(args.seed + 1), args.scheme, obs)
    print(f"{n:,} genes, {len(pair.samples)} samples, {len(subs)} subsets per metric ({args.scheme})")

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    report = lambda i, t, r: print(f"  [{i}/{t}] k={r['k']} rep={r['rep']} ({r['n_samples']} samples): "
                                   f"bits CE {r['bits_ce']:.3f}, top-1 {r['top1']:.3f}", flush=True)
    for metric in metrics:
        print(f"\n[{metric}]")
        curve = sample_curve(pair, cal_mask, subs, metric, ann=ann, bins=bins,
                             max_cal_rows=args.max_cal_rows or None, progress=report)
        curve.insert(0, "name", args.name); curve["scheme"] = args.scheme
        curve.to_parquet(out / f"curve__{args.name}__{metric}.parquet", index=False)
        fits = {y: fit_saturation(curve, y) for y in curve.columns if y.startswith("bits_ce")}
        means = curve.groupby("k")[[c for c in curve.columns if c.startswith("bits_ce") or c == "top1"]].mean()
        meta = {"name": args.name, "metric": metric, "args": vars(args), "align": pair.report, "n_genes": n,
                "n_samples": len(pair.samples), "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "saturation": fits, "means_by_k": means.reset_index().to_dict("records")}
        (out / f"curve__{args.name}__{metric}.json").write_text(json.dumps(meta, indent=2, default=float))
        f = fits.get("bits_ce")
        if f and not f["saturating"]:
            print(f"[{metric}] no saturation within k <= {f['k_max_measured']}: asymptote not identified")
        elif f:
            print(f"[{metric}] saturation fit: B_inf {f['b_inf']:.2f} bits (95% {f['b_inf_ci95'][0]:.2f}-{f['b_inf_ci95'][1]:.2f}), "
                  f"half of it at k = {f['k_half']:.0f}")
    print(f"\nwrote results to {out}")


if __name__ == "__main__":
    main()
