#!/usr/bin/env python3
"""
Upgrade results written before gene annotation existed, in place and idempotently (no re-run needed):

  results/rq1__<name>__<metric>__genes.parquet   + symbol, biotype, top_match_symbol, top_match_biotype
  results/rq1__<name>__<metric>.json             "tau" (softmax temperature) -> "temperature" in every summary,
                                                 + by_biotype, + top_confusions (from the per-gene table)

The tissue-specificity "tau" (gene property, by_tau) is left as it is. Files that are already up to date are not
touched. Use --dry-run to only report what would change.

    python scripts/annotate_results.py                 # all rq1__* results in results/
    python scripts/annotate_results.py --dry-run --pattern "rq1__census_ct_tissue__*"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from expressioninfo.data import RESULTS, annotate, gene_annotation  # noqa: E402
from expressioninfo.report import by_biotype, top_confusions  # noqa: E402

SUMMARIES = ("observed", "expression_matched", "technical_only")


def rename_temperature(d: dict) -> int:
    """Rename "tau" -> "temperature" in the retrieval summaries (and the nested technical_only_within_bins)."""
    n = 0
    for key in SUMMARIES:
        for s in (d.get(key), (d.get(key) or {}).get("technical_only_within_bins")):
            if isinstance(s, dict) and "tau" in s:
                s["temperature"] = s.pop("tau"); n += 1
    return n


def upgrade(json_path: Path, ann: pd.DataFrame, dry_run: bool) -> list[str]:
    changes = []
    pq = json_path.with_name(json_path.stem + "__genes.parquet")
    g = pd.read_parquet(pq) if pq.exists() else None
    if g is not None and "symbol" not in g:
        g = annotate(g, ann)
        changes.append(f"{pq.name}: + symbol/biotype columns ({(g['symbol'] != '').mean():.1%} of genes annotated)")
        if not dry_run:
            g.to_parquet(pq, index=False)

    d = json.loads(json_path.read_text())
    n = rename_temperature(d)
    if n:
        changes.append(f"{json_path.name}: tau -> temperature in {n} summaries")
    if g is not None and "by_biotype" not in d:
        d["by_biotype"] = by_biotype(g); changes.append(f"{json_path.name}: + by_biotype")
    if g is not None and "top_confusions" not in d:
        d["top_confusions"] = top_confusions(g); changes.append(f"{json_path.name}: + top_confusions")
    if changes and not dry_run:
        json_path.write_text(json.dumps(d, indent=2, default=float))
    return changes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--pattern", default="rq1__*", help="glob for result JSONs (without .json)")
    ap.add_argument("--census-version", default="2025-11-08")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.results_dir).glob(args.pattern + ".json"))
    if not files:
        raise SystemExit(f"no {args.pattern}.json in {args.results_dir}")
    ann = gene_annotation(args.census_version)
    for f in files:
        changes = upgrade(f, ann, args.dry_run)
        print(f"{f.name}: " + ("up to date" if not changes else ("would change" if args.dry_run else "updated")))
        for c in changes:
            print(f"  {c}")


if __name__ == "__main__":
    main()
