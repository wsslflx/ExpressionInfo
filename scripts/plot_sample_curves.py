#!/usr/bin/env python3
"""
Plot bits vs number of samples for one or more experiments (curve__*.parquet from run_sample_curve.py), and print
the bits of every experiment at common k (interpolated in log k), the number to compare across experiments.

    python scripts/plot_sample_curves.py results/curve__census_ct_tissue_pc__spearman.parquet \\
        results/curve__hpa_vs_census__celltype_tissue__spearman.parquet --label census_vs_hpa
    python scripts/plot_sample_curves.py results/curve__*.parquet --label all --by-biotype

Writes results/figures/curves__<label>.png (and .csv with the common-k table).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from expressioninfo.curves import at_k  # noqa: E402
from expressioninfo.data import RESULTS  # noqa: E402

# categorical slots in fixed order (dataviz reference palette, light mode); never cycled
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COMMON_K = [2, 5, 10, 20, 50, 100, 200, 400, 675]


def style(ax, title):
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]))
    ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(True, which="major", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def draw(ax, curves: dict[str, pd.DataFrame], y: str, xcol: str):
    ceilings = sorted({round(float(c["max_bits"].max()), 2) for c in curves.values() if "max_bits" in c})
    for cap in ceilings:                                       # log2 N: no curve can pass it
        ax.axhline(cap, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(f"max {cap:.1f} bits (log2 N)", (0, cap), xycoords=("axes fraction", "data"), xytext=(4, 3),
                    textcoords="offset points", fontsize=8, color=INK2)
    for i, (name, c) in enumerate(curves.items()):
        if y not in c:
            continue
        col = SERIES[i]
        g = c.groupby(xcol)[y].agg(["mean", "min", "max"])
        ax.fill_between(g.index, g["min"], g["max"], color=col, alpha=0.15, linewidth=0)
        ax.plot(g.index, g["mean"], color=col, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
        if len(curves) <= 4:                                   # direct label at the line end, in text ink
            ax.annotate(f"{g['mean'].iloc[-1]:.1f}", (g.index[-1], g["mean"].iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("curves", nargs="+", help="curve__<name>__<metric>.parquet files")
    ap.add_argument("--label", required=True)
    ap.add_argument("--by-biotype", action="store_true", help="extra panels: protein-coding and lncRNA bits")
    ap.add_argument("--x", default="k", choices=["k", "n_samples"], help="x axis: k (samples or groups) or samples")
    ap.add_argument("--out-dir", default=str(RESULTS / "figures"))
    args = ap.parse_args()
    if len(args.curves) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} curves per figure; split them into several figures")

    curves = {}
    for p in args.curves:
        c = pd.read_parquet(p)
        curves[f"{c['name'].iloc[0]} ({c['metric'].iloc[0]}{'' if c['scheme'].iloc[0] == 'random' else ', ' + c['scheme'].iloc[0]})"] = c
    panels = [("bits_ce", "all genes")]
    if args.by_biotype:
        panels += [("bits_ce__protein_coding", "protein-coding genes"), ("bits_ce__lncRNA", "lncRNA genes")]

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), sharey=True, squeeze=False)
    for ax, (y, title) in zip(axes[0], panels):
        style(ax, f"Identity bits (CE bound), {title}")
        draw(ax, curves, y, args.x)
        ax.set_xlabel("samples" if args.x == "n_samples" else "k (samples, or groups for group schemes)", color=INK2)
    axes[0][0].set_ylabel("bits", color=INK2)
    if len(curves) >= 2:
        axes[0][0].legend(frameon=False, fontsize=8, loc="center left")
    fig.tight_layout()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"curves__{args.label}.png", dpi=200, facecolor="white")

    table = pd.DataFrame({name: at_k(c, COMMON_K) for name, c in curves.items()}).T
    table.columns = [f"k={k}" for k in COMMON_K]
    table = table.dropna(axis=1, how="all")
    table.to_csv(out / f"curves__{args.label}.csv")
    print("bits (CE) at common k, interpolated in log k (NaN = outside the measured range):")
    print(table.round(2).to_string())
    print(f"\nwrote {out}/curves__{args.label}.png and .csv")


if __name__ == "__main__":
    main()
