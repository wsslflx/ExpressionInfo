# ExpressionInfo

How many bits does a gene's expression pattern across anatomical sites carry about **which gene it is** (identity,
RQ1) and about **what it does** (GO function, RQ2)?

Information is measured from blinded prediction on held-out genes, against a permutation null, as two lower bounds:

- **Fano**: from top-1 accuracy alone; simple but loose.
- **Cross-entropy**: I(G; X) >= log2 N - E[-log2 q(true gene | x)], with q a softmax over similarities whose
  temperature is fitted on separate calibration genes. Uses the full ranking, usually much tighter.

## Setup

```bash
conda env create -f environment.yml
conda activate ExpressionInfo
pytest            # synthetic checks: identical measurements give ~log2 N bits, independent ones ~0
```

## RQ1, step 1: two halves of CELLxGENE Census

```bash
# smoke test (one tissue, a few minutes)
python scripts/build_pseudobulk.py --name smoke_lung --tissue lung --max-cells-per-sample 200 --max-cells-per-dataset 100
python scripts/run_retrieval.py --a data/processed/pseudobulk__smoke_lung__A.h5ad \
                                --b data/processed/pseudobulk__smoke_lung__B.h5ad --name smoke_lung --n-perm 5

# full run (server: streams millions of cells)
python scripts/build_pseudobulk.py --name census_ct_tissue
python scripts/run_retrieval.py --a data/processed/pseudobulk__census_ct_tissue__A.h5ad \
                                --b data/processed/pseudobulk__census_ct_tissue__B.h5ad --name census_ct_tissue
```

`build_pseudobulk.py` splits Census **collections** (publications) at random into halves A and B, pools healthy,
primary, 10x cells into samples = cell type x tissue, and keeps samples with enough cells and donors in both halves.

`run_retrieval.py` reports, per similarity metric (Spearman, Pearson, cosine):

| result | question |
|---|---|
| observed | how many bits identify the gene across the two halves |
| permutation null | what the bounds give with no information (should be ~0) |
| expression-matched | bits left when a gene only competes against genes of the same expression decile |
| technical only | bits from overall mean expression and detection rate alone (the technical floor) |
| by breadth / tau / expression | which genes carry their identity |
| by biotype | protein-coding vs lncRNA vs pseudogene |
| top confusions | missed genes and the gene they were mistaken for (input for the paralog step) |

The per-gene table (`results/rq1__<name>__<metric>__genes.parquet`) has symbol and biotype for each gene and its top
match (Census gene table). In the JSON, `temperature` is the fitted softmax temperature; `tau` / `by_tau` always mean
tissue specificity. Results written before this existed are upgraded in place with `python scripts/annotate_results.py`.

## RQ1, step 2: HPA single cell type vs CELLxGENE Census

Two different atlases measure the same cell type x tissue samples. HPA re-processed 36 published datasets (one per
tissue) with one pipeline. 9 of these studies are also in Census (Tabula Sapiens, Siletti brain, Lake kidney, ...;
see `config/census_collections_in_hpa.tsv`), so they are **removed from Census** and no study is on both sides.

```bash
# 1. Census terms -> HPA samples (ontology matching; small downloads, no cells read; seconds)
python scripts/map_census_to_hpa.py
# 2. HPA pseudobulk (downloads ~200 MB from proteinatlas.org)
python scripts/build_hpa.py
# 3. Census pseudobulk on the HPA samples, overlapping collections excluded, adults and children only (server)
python scripts/build_pseudobulk.py --name census_hpa --hpa-maps data/processed --split none --exclude-prenatal \
    --exclude-collections config/census_collections_in_hpa.tsv --min-cells 20 --min-donors 1
# 4. common samples, genes (protein-coding) and normalisation; then retrieval as in step 1
for level in celltype_tissue celltype; do
  python scripts/prepare_pair.py --a data/processed/pseudobulk__hpa__all.h5ad \
      --b data/processed/pseudobulk__census_hpa__all.h5ad --level $level --name hpa_vs_census__$level
  python scripts/run_retrieval.py --a data/processed/pseudobulk__hpa_vs_census__${level}__A.h5ad \
      --b data/processed/pseudobulk__hpa_vs_census__${level}__B.h5ad --name hpa_vs_census__$level --tech-detection nonzero
done
```

Design:

| choice | why |
|---|---|
| samples = HPA cell type x tissue, as CL term x tissue (`config/hpa_cell_types.tsv`, `config/hpa_tissues.tsv`, hand-curated) | HPA names are not ontology terms. HPA types sharing a CL term are pooled (e.g. early + late spermatids) |
| Census cell -> sample: most specific matching HPA type **present in that tissue** (CL `is_a`), tissue via UBERON `is_a`/`part_of` | a Census "CD4 T cell" counts for HPA "t-cells"; restricting to the tissue's HPA types resolves most ambiguities; still-ambiguous terms are dropped, so no cell counts twice; coarser Census labels ("endothelial cell") are not pushed down |
| expression = pooled log1p(CP10k) from summed counts, over the shared genes, in both atlases | HPA only provides cluster sums (a log of the mean); Census X is a mean of logs. Same gene universe = same library size definition. `--a-expr ncpm` uses HPA's own TMM-normalised nCPM instead |
| two levels: `celltype_tissue` and `celltype` (summed over tissues) | the tissue level is closer to step 1; the cell type level is HPA's own main product and has more cells per sample |
| min cells/donors applied after pooling, donors recounted from the donor table | HPA has no donor IDs: the donor minimum applies to Census only |
| `--exclude-prenatal` | HPA is adult tissue; Census contains fetal atlases |
| `--tech-detection nonzero` | HPA has no per-cell detection rate, so the technical baseline uses the share of samples with expression > 0 in both atlases |

Not matchable: pituitary gland and epididymis (no Census tissue), and HPA types without a CL term (blank `cl_id`).
For a within-Census reference on exactly these samples and genes, build with `--split collection` instead of
`--split none` (name e.g. `census_hpa_ab`) and run `prepare_pair.py` on its `__A` and `__B` files.

## Comparing experiments: bits vs number of samples

Bits grow with the number of samples a pattern spans (Census A vs B: 675; HPA vs Census: a few hundred; organs:
tens), so raw numbers from different experiments are not comparable. `run_sample_curve.py` recomputes the bound on
random subsets of k samples (genes, calibration genes and candidates N fixed, so log2 N is the same at every k);
`plot_sample_curves.py` overlays experiments and prints bits at common k, the number to compare.

```bash
python scripts/run_sample_curve.py --a data/processed/pseudobulk__census_ct_tissue__A.h5ad \
    --b data/processed/pseudobulk__census_ct_tissue__B.h5ad --name census_ct_tissue_pc --biotype protein_coding
python scripts/run_sample_curve.py ... --scheme group:tissue --name census_ct_tissue_by_tissue   # whole tissues
python scripts/plot_sample_curves.py results/curve__census_ct_tissue_pc__spearman.parquet \
    results/curve__hpa_vs_census__celltype_tissue__spearman.parquet --label census_vs_hpa --by-biotype
```

- Defaults: Spearman, k = 2, 5, 10, 20, 50, 100, 200, 400, all, 5 random subsets per k (~45 retrievals, est. ~1 h on
  the server). The temperature is fitted on 1,000 calibration genes (`--max-cal-rows`, minimum 500: on synthetic data
  this matches the full fit to < 0.001 bits, while 100 genes lost 0.9 bits).
- `--biotype protein_coding` or `--genes` puts experiments on the same gene universe (HPA is protein-coding only).
- The saturation fit (bits = B_inf k / (k + k_half), capped at log2 N) is only reported as `saturating: true` when
  half-saturation lies inside the measured range; otherwise the asymptote is not identified and is flagged.
- Check: the k = all point should reproduce `run_retrieval.py`'s observed bits for the same pair and seed.

## Layout

```
src/expressioninfo/   data.py (I/O, alignment, gene properties)  retrieve.py (codes, retrieval)  info.py (bounds)
                      pseudobulk.py (pooling, normalisation)  ontology.py (CL/UBERON matching)  hpa.py (HPA mapping)
                      report.py (breakdowns)  curves.py (bits vs number of samples)
scripts/              build_pseudobulk.py  build_hpa.py  map_census_to_hpa.py  prepare_pair.py  run_retrieval.py
                      annotate_results.py  run_sample_curve.py  plot_sample_curves.py
config/               hand-curated HPA -> CL / UBERON maps, Census collections that overlap HPA
tests/                synthetic checks
data/raw, data/processed, results/   (gitignored)
```

## Next steps (RQ1)

1. ~~HPA single-cell types vs CELLxGENE~~ (step 2 above; to run on the server).
2. Organ level: Bgee vs CELLxGENE aggregated to UBERON organs.
3. Human vs mouse, 1:1 orthologs only.
4. Paralog analysis of the confused gene pairs (feeds RQ3).
