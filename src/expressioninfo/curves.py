"""
Bits as a function of the number of samples: subsample the sample columns of an aligned pair and recompute the bound.

Everything except the sample columns stays fixed (genes, calibration genes, expression bins), so every point has the
same candidates N and max_bits and differs only in how much pattern each gene has. A gene that is flat within a
subset gets a zero code, ties with every candidate and contributes 0 bits, which is the right answer for no pattern.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import AlignedPair, annotate
from .report import by_biotype
from .retrieve import retrieve, summarize, transform


def subsets(samples: pd.Index, ks, n_rep: int, rng: np.random.Generator, scheme: str = "random",
            obs: pd.DataFrame | None = None) -> list[dict]:
    """Sample subsets for the curve: one dict (k, rep, n_samples, idx) per point.
    scheme "random": k samples at random; "group:<column>": k whole groups (e.g. tissues) at random, where `obs`
    (indexed by sample) holds the column. k = None or above the maximum means all, which is evaluated once."""
    S = len(samples)
    if scheme == "random":
        units = [np.array([i]) for i in range(S)]
    elif scheme.startswith("group:"):
        col = scheme.split(":", 1)[1]
        if obs is None or col not in obs:
            raise ValueError(f"scheme {scheme}: no column {col!r} in the sample table")
        lab = obs.loc[samples, col].astype(str).to_numpy()
        units = [np.flatnonzero(lab == g) for g in sorted(set(lab))]
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    U = len(units)
    ks = sorted({U if (k is None or k >= U) else int(k) for k in ks if k is None or k >= 1})
    out = []
    for k in ks:
        for rep in range(1 if k == U else n_rep):
            pick = rng.choice(U, k, replace=False)
            idx = np.sort(np.concatenate([units[u] for u in pick]))
            out.append({"k": k, "rep": rep, "n_samples": len(idx), "idx": idx})
    return out


def sample_curve(pair: AlignedPair, cal_mask: np.ndarray, subs: list[dict], metric: str,
                 ann: pd.DataFrame | None = None, bins: np.ndarray | None = None, max_cal_rows: int | None = 1000,
                 progress=None) -> pd.DataFrame:
    """One row per subset: k, rep, n_samples and the retrieval summary (bits_ce, top1, ...); with `ann`, bits per
    biotype group (bits_ce__protein_coding, ...); with `bins`, the expression-matched bits (bits_ce_matched)."""
    rows = []
    for i, sub in enumerate(subs):
        ca = transform(pair.a[:, sub["idx"]], metric)[0]
        cb = transform(pair.b[:, sub["idx"]], metric)[0]
        res = retrieve(ca, cb, pair.genes, cal_mask, max_cal_rows=max_cal_rows)
        row = {"metric": metric, "k": sub["k"], "rep": sub["rep"], "n_samples": sub["n_samples"], **summarize(res)}
        if ann is not None:
            for r in by_biotype(annotate(res.per_gene, ann)):
                row[f"bits_ce__{r['bin']}"] = r["bits_ce"]
                row[f"n_genes__{r['bin']}"] = r["n_genes"]
        if bins is not None:
            row["bits_ce_matched"] = summarize(retrieve(ca, cb, pair.genes, cal_mask, bins=bins,
                                                        max_cal_rows=max_cal_rows))["bits_ce"]
        rows.append(row)
        if progress:
            progress(i + 1, len(subs), row)
    return pd.DataFrame(rows)


def _saturating(k, b_inf, k_half):
    return b_inf * k / (k + k_half)


def fit_saturation(curve: pd.DataFrame, y: str = "bits_ce", k_min: int = 5, n_boot: int = 200,
                   seed: int = 0) -> dict | None:
    """Fit bits(k) = B_inf * k / (k + k_half) to the per-k means (k >= k_min), with a bootstrap over reps within each
    k. Descriptive only: B_inf extrapolates beyond the largest k measured."""
    from scipy.optimize import curve_fit

    c = curve[(curve["k"] >= k_min) & curve[y].notna()]
    if c["k"].nunique() < 3:
        return None

    # bits can never exceed log2 N (all candidates; the same N at every k), so the asymptote is capped there
    ceiling = float(curve["max_bits"].max()) if "max_bits" in curve else np.inf

    def fit(df):
        m = df.groupby("k")[y].mean()
        p0 = (min(max(m.max(), 1e-3) * 1.2, ceiling * 0.999), float(np.median(m.index)))
        p, _ = curve_fit(_saturating, m.index.to_numpy(float), m.to_numpy(float),
                         p0=p0, bounds=([0, 1e-6], [ceiling, np.inf]), maxfev=10_000)
        return p

    try:
        b_inf, k_half = fit(c)
    except RuntimeError:
        return None
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in c.groupby("k").indices.values()])
        df = c.iloc[idx]
        try:
            boot.append(fit(df))
        except RuntimeError:
            pass
    boot = np.array(boot) if boot else np.full((1, 2), np.nan)
    k_max = int(curve["k"].max())
    # half-saturation beyond the measured range, or the asymptote pinned at the ceiling: the data do not show
    # saturation and B_inf is not identified (any value up to the ceiling fits)
    saturating = bool(k_half < k_max and b_inf < 0.99 * ceiling)
    return {"y": y, "b_inf": float(b_inf), "k_half": float(k_half), "saturating": saturating, "ceiling": ceiling,
            "b_inf_ci95": np.nanquantile(boot[:, 0], [0.025, 0.975]).tolist(),
            "k_half_ci95": np.nanquantile(boot[:, 1], [0.025, 0.975]).tolist(),
            "k_max_measured": k_max,
            "note": ("descriptive; B_inf extrapolates beyond k_max_measured" if saturating else
                     "no saturation within the measured range: B_inf and k_half are not identified, do not report")}


def at_k(curve: pd.DataFrame, ks, y: str = "bits_ce") -> pd.Series:
    """Mean of y at the given k, linearly interpolated in log k (NaN outside the measured range)."""
    m = curve.groupby("k")[y].mean()
    x = np.log(m.index.to_numpy(float))
    return pd.Series([float(np.interp(np.log(k), x, m.to_numpy())) if m.index.min() <= k <= m.index.max() else np.nan
                      for k in ks], index=list(ks), name=y)
