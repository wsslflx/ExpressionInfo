"""Synthetic checks for bits-vs-samples curves."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from expressioninfo.curves import _saturating, at_k, fit_saturation, sample_curve, subsets  # noqa: E402
from expressioninfo.data import AlignedPair  # noqa: E402
from expressioninfo.retrieve import fit_temperature, retrieve, summarize, transform  # noqa: E402


def pair(noise: float, n_genes=500, n_samples=60, seed=0, independent=False) -> AlignedPair:
    rng = np.random.default_rng(seed)
    base = rng.gamma(1.0, 1.0, (n_genes, n_samples))
    a = base + noise * rng.standard_normal(base.shape)
    b = (rng.gamma(1.0, 1.0, base.shape) if independent else base) + noise * rng.standard_normal(base.shape)
    f = np.ones_like(a, dtype=np.float32)
    return AlignedPair(genes=pd.Index([f"g{i}" for i in range(n_genes)]), samples=pd.Index([f"s{i}" for i in range(n_samples)]),
                       a=a.astype(np.float32), b=b.astype(np.float32), frac_a=f, frac_b=f)


def test_subsets_random_and_group():
    samples = pd.Index([f"s{i}" for i in range(10)])
    subs = subsets(samples, [2, 5, None, 50], n_rep=3, rng=np.random.default_rng(0))
    assert [s["k"] for s in subs] == [2, 2, 2, 5, 5, 5, 10]                      # "all" and k > S collapse, once
    assert all(len(set(s["idx"])) == s["k"] == s["n_samples"] for s in subs)
    again = subsets(samples, [2, 5, None], n_rep=3, rng=np.random.default_rng(0))
    assert all((x["idx"] == y["idx"]).all() for x, y in zip(subs, again))       # reproducible

    obs = pd.DataFrame({"tissue": list("aabbbccdde")}, index=samples)
    g = subsets(samples, [2, None], n_rep=4, rng=np.random.default_rng(1), scheme="group:tissue", obs=obs)
    for s in g:
        tissues = set(obs["tissue"].iloc[s["idx"]])
        assert len(tissues) == s["k"]
        assert s["n_samples"] == obs["tissue"].isin(tissues).sum()               # whole groups only
    assert g[-1]["k"] == 5 and g[-1]["n_samples"] == 10
    with pytest.raises(ValueError):
        subsets(samples, [2], 1, np.random.default_rng(0), scheme="group:donor", obs=obs)


def test_curve_rises_with_k_and_reaches_max_without_noise():
    p = pair(noise=0.0)
    cal = np.random.default_rng(1).random(len(p.genes)) < 0.2
    subs = subsets(p.samples, [2, 5, 20, None], n_rep=3, rng=np.random.default_rng(2))
    c = sample_curve(p, cal, subs, "spearman", max_cal_rows=50)
    m = c.groupby("k")["bits_ce"].mean()
    assert m.is_monotonic_increasing
    assert 0 < m.loc[2] < m.loc[20]
    assert m.loc[60] == pytest.approx(np.log2(len(p.genes)), abs=0.1)


def test_curve_is_zero_without_information():
    p = pair(noise=0.0, independent=True)
    cal = np.random.default_rng(1).random(len(p.genes)) < 0.2
    c = sample_curve(p, cal, subsets(p.samples, [5, None], 2, np.random.default_rng(0)), "spearman", max_cal_rows=50)
    assert (c["bits_ce"].abs() < 0.15).all()


def test_fast_temperature_fit_matches_full_fit():
    p = pair(noise=0.5, n_genes=2000)
    ca, cb = transform(p.a, "spearman")[0], transform(p.b, "spearman")[0]
    cal = np.random.default_rng(1).random(len(p.genes)) < 0.3
    full, fast = fit_temperature(ca, cb, np.arange(len(p.genes)), np.flatnonzero(cal)), \
        fit_temperature(ca, cb, np.arange(len(p.genes)), np.flatnonzero(cal), max_cal_rows=400)
    assert fast == pytest.approx(full, rel=0.15)          # the CE is flat near its minimum: T itself is loose,
    b_full = summarize(retrieve(ca, cb, p.genes, cal))["bits_ce"]                  # the bits are not
    b_fast = summarize(retrieve(ca, cb, p.genes, cal, max_cal_rows=400))["bits_ce"]
    assert b_fast == pytest.approx(b_full, abs=0.02)


def test_saturation_fit_and_interpolation():
    ks = np.array([2, 5, 10, 20, 50, 100, 200, 400])
    curve = pd.DataFrame({"k": np.repeat(ks, 3), "bits_ce": np.repeat(_saturating(ks, 9.0, 40.0), 3)})
    f = fit_saturation(curve)
    assert f["b_inf"] == pytest.approx(9.0, rel=1e-3) and f["k_half"] == pytest.approx(40.0, rel=1e-3)
    s = at_k(curve, [10, 30, 1000])
    assert s.loc[10] == pytest.approx(_saturating(10, 9, 40)) and np.isnan(s.loc[1000])
    assert _saturating(20, 9, 40) < s.loc[30] < _saturating(50, 9, 40)
    assert fit_saturation(curve[curve["k"] < 10]) is None                         # too few points

    capped = curve.assign(max_bits=8.0)                                            # ceiling below the true asymptote
    f = fit_saturation(capped)
    assert f["b_inf"] <= 8.0 and not f["saturating"]
    linear = pd.DataFrame({"k": np.repeat(ks, 2), "bits_ce": np.repeat(0.004 * ks, 2), "max_bits": 12.0})
    assert not fit_saturation(linear)["saturating"]                                # still rising linearly


def test_scripts_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.gamma(1.0, 1.0, (40, 300))
    obs = pd.DataFrame({"tissue": [f"t{i % 8}" for i in range(40)]}, index=[f"s{i}" for i in range(40)])
    for key in "AB":
        a = ad.AnnData(X=(base + 0.3 * rng.standard_normal(base.shape)).clip(0).astype(np.float32), obs=obs,
                       var=pd.DataFrame(index=[f"ENSG{i:011d}" for i in range(300)]))
        a.layers["frac_expr"] = np.ones_like(a.X)
        a.write_h5ad(tmp_path / f"{key}.h5ad")
    run = [sys.executable, str(ROOT / "scripts" / "run_sample_curve.py"), "--a", str(tmp_path / "A.h5ad"),
           "--b", str(tmp_path / "B.h5ad"), "--ks", "2,5,10,all", "--n-rep", "2", "--out-dir", str(tmp_path),
           "--max-cal-rows", "0"]
    subprocess.run(run + ["--name", "syn"], check=True, capture_output=True, text=True)
    subprocess.run(run + ["--name", "syn_t", "--scheme", "group:tissue"], check=True, capture_output=True, text=True)
    c = pd.read_parquet(tmp_path / "curve__syn__spearman.parquet")
    assert c.groupby("k").size().to_dict() == {2: 2, 5: 2, 10: 2, 40: 1}
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "plot_sample_curves.py"),
                          str(tmp_path / "curve__syn__spearman.parquet"), str(tmp_path / "curve__syn_t__spearman.parquet"),
                          "--label", "t", "--out-dir", str(tmp_path / "fig")], check=True, capture_output=True, text=True)
    assert (tmp_path / "fig" / "curves__t.png").stat().st_size > 10_000
    assert "k=5" in res.stdout
