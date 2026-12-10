import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sp

import gidx
from gidx import stats
from make_run import make_run


def pair_names(table):
    return list(zip(table["gene_a"], table["gene_b"]))


def graph_columns(arrays, threshold=0.7):
    up = arrays["adj"][arrays["ii"], arrays["jj"]]
    return np.flatnonzero((up >= threshold) & (up > 0))


def test_bh_adjust_known_values_and_missing():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(stats.bh_adjust(p), [0.02, 0.04, 0.04, 0.02])
    with_missing = stats.bh_adjust(np.array([0.01, np.nan, 0.04, 0.03, 0.005]))
    assert np.isnan(with_missing[1])
    np.testing.assert_allclose(with_missing[[0, 2, 3, 4]], [0.02, 0.04, 0.04, 0.02])
    assert stats.bh_adjust(np.array([])).size == 0


def test_bh_adjust_matches_scipy():
    if not hasattr(sp, "false_discovery_control"):
        pytest.skip("scipy.stats.false_discovery_control needs scipy 1.11")
    p = np.random.default_rng(3).uniform(size=500) ** 3
    np.testing.assert_allclose(stats.bh_adjust(p), sp.false_discovery_control(p, method="bh"))


@pytest.mark.parametrize("max_bytes", [1, 5000, 2 ** 29])
def test_stream_moments_equal_numpy_for_any_block_size(max_bytes):
    rng = np.random.default_rng(1)
    x = rng.normal(5.0, 2.0, (50, 200)).astype(np.float32)
    rows = np.array([40, 3, 7, 21, 22, 49, 0, 13])
    columns = np.array([5, 199, 0, 77, 78])
    for cols in (None, columns):
        n, mean, m2 = stats.stream_moments(x, rows, cols, max_bytes)
        part = x[np.sort(rows)].astype(np.float64)
        part = part if cols is None else part[:, cols]
        assert n == rows.size
        np.testing.assert_allclose(mean, part.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(m2, ((part - part.mean(axis=0)) ** 2).sum(axis=0), rtol=1e-9, atol=1e-12)


def test_stream_moments_are_stable_with_a_large_offset():
    rng = np.random.default_rng(2)
    x = (1.0e4 + rng.normal(0, 1e-2, (400, 10))).astype(np.float64)
    n, mean, m2 = stats.stream_moments(x, np.arange(400), None, max_bytes=1)
    np.testing.assert_allclose(m2 / (n - 1), x.var(axis=0, ddof=1), rtol=1e-6)


def test_welch_equals_scipy_ttest():
    rng = np.random.default_rng(5)
    a = rng.normal(0.3, 1.0, (14, 60))
    b = rng.normal(0.0, 2.5, (9, 60))
    n_a, mean_a, m2_a = stats.stream_moments(a, np.arange(14))
    n_b, mean_b, m2_b = stats.stream_moments(b, np.arange(9))
    delta, t, df, log_p = stats.welch(n_a, mean_a, m2_a, n_b, mean_b, m2_b)
    reference = sp.ttest_ind(a, b, equal_var=False, axis=0)
    np.testing.assert_allclose(delta, a.mean(axis=0) - b.mean(axis=0))
    np.testing.assert_allclose(t, reference.statistic, rtol=1e-10)
    np.testing.assert_allclose(df, reference.df, rtol=1e-10)
    np.testing.assert_allclose(np.exp(log_p), reference.pvalue, rtol=1e-8)


def test_log_p_matches_scipy_where_scipy_works_and_the_tail_formula_agrees():
    t = np.array([0.3, 2.0, 5.0, 12.0, 40.0])
    df = np.array([3.0, 11.0, 40.0, 118.0, 1000.0])
    exact = sp.t.logsf(t, df) + np.log(2.0)
    assert np.isfinite(exact).all() and (exact > -690).all()
    np.testing.assert_allclose(stats.log_two_sided_p(t, df), exact, rtol=1e-12)
    far = stats._log_p_tail(t[2:], df[2:])                                     # the continued fraction on the same values
    np.testing.assert_allclose(far, exact[2:], rtol=1e-9)
    assert (stats.log_two_sided_p(np.array([-5.0]), np.array([10.0])) == stats.log_two_sided_p(np.array([5.0]), np.array([10.0]))).all()
    assert stats.log_two_sided_p(np.array([0.0]), np.array([10.0]))[0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("t,df", [(10591.3, 118.2), (40.0, 1e6), (60.0, 1500.0), (300.0, 1000.0), (1e5, 2.3), (45.0, 1007.0)])
def test_log_p_is_exact_beyond_the_float_range(t, df):
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    x = mp.mpf(df) / (mp.mpf(df) + mp.mpf(t) ** 2)
    reference = float(mp.log(mp.betainc(mp.mpf(df) / 2, mp.mpf(1) / 2, 0, x, regularized=True)))
    assert stats.log_two_sided_p(np.array([t]), np.array([df]))[0] == pytest.approx(reference, rel=1e-9)


def test_welch_flat_columns_and_tiny_p_values():
    rng = np.random.default_rng(9)
    a = np.column_stack([np.full(60, 0.5), 100 + 0.1 * rng.normal(size=60)])
    b = np.column_stack([np.full(60, 0.5), -100 + 0.1 * rng.normal(size=60)])
    n_a, mean_a, m2_a = stats.stream_moments(a, np.arange(60))
    n_b, mean_b, m2_b = stats.stream_moments(b, np.arange(60))
    delta, t, df, log_p = stats.welch(n_a, mean_a, m2_a, n_b, mean_b, m2_b)
    assert np.isnan(t[0]) and log_p[0] == 0.0 and delta[0] == 0.0           # no variation: nothing to test
    assert np.isfinite(t[1]) and np.isfinite(log_p[1]) and log_p[1] < -700   # the p-value itself underflows
    assert np.exp(log_p[1]) == 0.0
    with pytest.raises(ValueError, match="at least 2"):
        stats.welch(1, mean_a, m2_a, n_b, mean_b, m2_b)


def test_compare_groups_finds_the_planted_pairs(model, arrays):
    table = model.compare_groups("Breast", "Lung")
    names = arrays["genes"]
    in_graph = lambda pairs: {(names[a], names[b]) for k, (a, b) in enumerate(pairs) if k < 3}
    expected = in_graph(arrays["signal"]["Breast"]) | in_graph(arrays["signal"]["Lung"])
    assert set(pair_names(table.head(6))) == expected
    assert (table["fdr"].head(6) < 1e-6).all()
    breast = [p for p in pair_names(table.head(6)) if p in in_graph(arrays["signal"]["Breast"])]
    assert (table.set_index(["gene_a", "gene_b"]).loc[breast, "delta"] > 2.0).all()
    assert list(table.columns) == ["gene_a", "gene_b", "mean_a", "mean_b", "delta", "t", "df", "p", "fdr",
                                   "neg_log10_p", "prior_score"]
    assert table.attrs["tested"] == graph_columns(arrays).size == len(table)
    assert (table.attrs["n_a"], table.attrs["n_b"]) == (14, 12)
    assert (table.attrs["group_a"], table.attrs["group_b"]) == ("Breast", "Lung")
    assert table["neg_log10_p"].is_monotonic_decreasing
    assert ((table["prior_score"] >= 0.7) & (table["prior_score"] > 0)).all()


def test_compare_groups_equals_scipy_on_every_tested_pair(model, arrays):
    table = model.compare_groups("Breast", "Colon")
    cols = graph_columns(arrays)
    x = arrays["x"]
    rows_a, rows_b = np.flatnonzero(arrays["labels"] == "Breast"), np.flatnonzero(arrays["labels"] == "Colon")
    flat = arrays["column"](*arrays["flat"])
    keep = cols[cols != flat]
    reference = sp.ttest_ind(x[rows_a][:, keep].astype(np.float64), x[rows_b][:, keep].astype(np.float64),
                             equal_var=False, axis=0)
    ii, jj = arrays["ii"][keep], arrays["jj"][keep]
    names = arrays["genes"]
    index = pd.MultiIndex.from_arrays([[names[a] for a in ii], [names[b] for b in jj]])
    ref = pd.DataFrame({"t": reference.statistic, "p": reference.pvalue, "df": reference.df}, index=index)
    got = table.set_index(["gene_a", "gene_b"]).loc[index]
    np.testing.assert_allclose(got["t"], ref["t"], rtol=1e-6)
    np.testing.assert_allclose(got["df"], ref["df"], rtol=1e-6)
    np.testing.assert_allclose(got["p"], ref["p"], rtol=1e-5, atol=1e-300)
    np.testing.assert_allclose(got["delta"], x[rows_a][:, keep].mean(axis=0) - x[rows_b][:, keep].mean(axis=0), atol=1e-6)


def test_compare_groups_handles_the_pair_that_never_varies(model, arrays):
    table = model.compare_groups("Breast", "Lung")
    names = arrays["genes"]
    a, b = arrays["flat"]
    row = table[(table["gene_a"] == names[a]) & (table["gene_b"] == names[b])].iloc[0]
    assert np.isnan(row["t"]) and row["p"] == 1.0 and row["fdr"] == 1.0 and row["delta"] == 0.0


def test_filters_keep_the_fdr_of_the_whole_set(model):
    full = model.compare_groups("Breast", "Lung")
    top = model.compare_groups("Breast", "Lung", top=3)
    assert pair_names(top) == pair_names(full.head(3))
    np.testing.assert_allclose(top["fdr"], full["fdr"].head(3))
    kept = model.compare_groups("Breast", "Lung", fdr_max=0.05)
    assert len(kept) and (kept["fdr"] <= 0.05).all() and len(kept) == int((full["fdr"] <= 0.05).sum())
    big = model.compare_groups("Breast", "Lung", min_abs_delta=1.0)
    assert (big["delta"].abs() >= 1.0).all() and len(big) == int((full["delta"].abs() >= 1.0).sum())
    both = model.compare_groups("Breast", "Lung", fdr_max=0.05, min_abs_delta=1.0, top=2)
    assert len(both) == 2 and both.attrs["tested"] == full.attrs["tested"]
    assert len(model.compare_groups("Breast", "Lung", fdr_max=0.0)) == 0
    with pytest.raises(ValueError, match="negative"):
        model.compare_groups("Breast", "Lung", fdr_max=-1)
    with pytest.raises(ValueError, match="top"):
        model.compare_groups("Breast", "Lung", top=0)


def test_all_pairs_need_a_filter_and_find_the_pairs_outside_the_graph(model, arrays):
    with pytest.raises(ValueError, match="top=, fdr_max= or min_abs_delta="):
        model.compare_groups("Breast", "Lung", pairs="all")
    table = model.compare_groups("Breast", "Lung", pairs="all", fdr_max=0.001)
    assert table.attrs["tested"] == 630
    names = arrays["genes"]
    every = {(names[a], names[b]) for name in ("Breast", "Lung") for a, b in arrays["signal"][name]}
    assert every <= set(pair_names(table))                                  # the fourth pair of each group is not in the graph
    assert len(table) < 20


def test_prior_threshold_options(model, arrays, tmp_path):
    loose = model.compare_groups("Breast", "Lung", min_prior=0.0)
    up = arrays["adj"][arrays["ii"], arrays["jj"]]
    assert loose.attrs["tested"] == int((up > 0).sum())
    strict = model.compare_groups("Breast", "Lung", min_prior=0.93)
    assert strict.attrs["tested"] == int((up >= 0.93).sum())
    with pytest.raises(ValueError, match="no pair of the prior"):
        model.compare_groups("Breast", "Lung", min_prior=1.5)
    with pytest.raises(ValueError, match="pairs is"):
        model.compare_groups("Breast", "Lung", pairs="some")

    folder = tmp_path / "noconfig"
    make_run(str(folder), write_config=False)
    unknown = gidx.gid_model(folder)
    with pytest.raises(ValueError, match="min_prior="):
        unknown.compare_groups("Breast", "Lung")
    assert unknown.compare_groups("Breast", "Lung", min_prior=0.7).attrs["tested"] == graph_columns(arrays).size


def test_explicit_pairs(model, arrays):
    wanted = [("GENE00", "GENE01"), ("GENE09", "GENE08"), ("GENE00", "GENE01"), ("GENE05", "GENE20")]
    table = model.compare_groups("Breast", "Lung", pairs=wanted)
    assert table.attrs["tested"] == 3 and len(table) == 3                       # the repeated pair counts once
    assert set(pair_names(table)) == {("GENE00", "GENE01"), ("GENE08", "GENE09"), ("GENE05", "GENE20")}
    same = model.compare_groups("Breast", "Lung", pairs=pd.DataFrame(wanted, columns=["a", "b"]))
    pd.testing.assert_frame_equal(table, same, check_exact=False)
    scores = model.get_edge_scores([("GENE00", "GENE01")])
    rows = np.flatnonzero(arrays["labels"] == "Breast")
    assert table.set_index(["gene_a", "gene_b"]).loc[("GENE00", "GENE01"), "mean_a"] == pytest.approx(
        scores.iloc[rows, 0].mean(), rel=1e-5)
    with pytest.raises(KeyError):
        model.compare_groups("Breast", "Lung", pairs=[("GENE00", "NOPE")])
    with pytest.raises(ValueError, match="different genes"):
        model.compare_groups("Breast", "Lung", pairs=[("GENE00", "GENE00")])
    with pytest.raises(ValueError, match="at least one"):
        model.compare_groups("Breast", "Lung", pairs=[])


def test_kinds_of_sets_and_errors(model, arrays):
    labels = arrays["labels"]
    by_group_list = model.compare_groups(["Breast", "Lung"], "Blood")
    assert by_group_list.attrs["n_a"] == 26 and by_group_list.attrs["group_a"] == "Breast+Lung"
    by_samples = model.compare_groups([f"S{k:03d}" for k in range(0, 14)], "Lung")
    assert by_samples.attrs["n_a"] == 14
    rest = model.compare_groups("Lung", ~(model.groups == "Lung"))
    assert rest.attrs["n_b"] == 32 and rest.attrs["group_b"] == "32 samples"
    with pytest.raises(ValueError, match="both sets"):
        model.compare_groups("Breast", ["Breast", "Lung"])
    with pytest.raises(ValueError, match="at least 2"):
        model.compare_groups(["S000"], "Lung")
    with pytest.raises(KeyError):
        model.compare_groups("Liver", "Lung")


def test_a_difference_in_the_mix_of_groups_is_flagged(model, arrays):
    rows = np.arange(44)
    first = [f"S{k:03d}" for k in list(range(0, 10)) + [14, 15]]               # mostly Breast
    second = [f"S{k:03d}" for k in list(range(10, 14)) + list(range(16, 26))]   # mostly Lung
    with pytest.warns(UserWarning, match="mix of groups"):
        table = model.compare_groups(first, second)
    assert table.attrs["composition_distance"] > 0.25
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.compare_groups("Breast", "Lung")                                   # whole groups: by design
        model.compare_groups("Lung", ~(model.groups == "Lung"))                  # one group against the rest
        even = [f"S{k:03d}" for k in rows[rows % 2 == 0]]
        odd = [f"S{k:03d}" for k in rows[rows % 2 == 1]]
        close = model.compare_groups(even, odd)                                  # same mix, partial groups
    assert close.attrs["composition_distance"] < 0.1


def test_block_size_does_not_change_the_result(model):
    default = model.compare_groups("Breast", "Lung")
    small = stats.compare_groups(model, "Breast", "Lung", max_bytes=1)
    pd.testing.assert_frame_equal(default, small, check_exact=False, rtol=1e-9, atol=1e-12)
    assert stats.compare_groups(model, "Breast", "Lung").equals(default)


def test_method_and_function_give_the_same_table(model):
    pd.testing.assert_frame_equal(model.compare_groups("Lung", "Colon", top=5), stats.compare_groups(model, "Lung", "Colon", top=5))


def reference_similarity(arrays, groups=None, top_pct=5.0, min_sample_variance=None):
    x = arrays["x"].astype(np.float64)
    labels = arrays["labels"]
    names = sorted(set(labels)) if groups is None else list(groups)
    means = np.vstack([x[labels == n].mean(axis=0) for n in names])
    if min_sample_variance is None:
        var = means.var(axis=0)
        kept = np.flatnonzero(var >= np.percentile(var, 100 - top_pct))
    else:
        kept = np.flatnonzero(x.var(axis=0) >= min_sample_variance)
    m = means[:, kept]
    z = (m - m.mean(axis=0)) / (m.std(axis=0) + 1e-8)
    corr, _ = sp.spearmanr(z, axis=1)
    return pd.DataFrame(corr, index=names, columns=names), kept.size


def test_group_similarity_equals_the_reference_recipe(model, arrays):
    table = model.group_similarity()
    reference, used = reference_similarity(arrays)
    assert table.attrs["pairs_used"] == used and used > 5
    pd.testing.assert_frame_equal(table, reference, atol=1e-4)
    assert list(table.index) == list(table.columns) == model.group_names
    np.testing.assert_allclose(np.diag(table), 1.0)
    np.testing.assert_allclose(table.to_numpy(), table.to_numpy().T)
    assert table.to_numpy().min() >= -1.0 - 1e-12 and table.to_numpy().max() <= 1.0 + 1e-12


def test_group_similarity_from_the_sample_networks_gives_the_same(tmp_path, model):
    folder = tmp_path / "nogroups"
    make_run(str(folder), write_groups=False)
    streamed = gidx.gid_model(folder)
    assert not streamed.has_group_networks()
    pd.testing.assert_frame_equal(streamed.group_similarity(), model.group_similarity(), atol=1e-6)
    pd.testing.assert_frame_equal(streamed.group_similarity(min_sample_variance=1.0),
                                  model.group_similarity(min_sample_variance=1.0), atol=1e-6)


def test_group_similarity_with_a_variance_cut_off_and_a_subset(model, arrays):
    table = model.group_similarity(min_sample_variance=1.0)
    reference, used = reference_similarity(arrays, min_sample_variance=1.0)
    assert table.attrs["pairs_used"] == used and 5 < used < 630
    pd.testing.assert_frame_equal(table, reference, atol=1e-4)

    subset = model.group_similarity(groups=["Lung", "Breast", "Blood"], top_pct=10)
    reference, _ = reference_similarity(arrays, groups=["Lung", "Breast", "Blood"], top_pct=10)
    assert list(subset.index) == ["Lung", "Breast", "Blood"]
    pd.testing.assert_frame_equal(subset, reference, atol=1e-4)


def test_group_similarity_errors(model):
    with pytest.raises(ValueError, match="at least 3"):
        model.group_similarity(groups=["Lung", "Breast"])
    with pytest.raises(KeyError, match="Liver"):
        model.group_similarity(groups=["Lung", "Breast", "Liver"])
    with pytest.raises(ValueError, match="twice"):
        model.group_similarity(groups=["Lung", "Breast", "Lung"])
    with pytest.raises(ValueError, match="percentage"):
        model.group_similarity(top_pct=0)
    with pytest.raises(ValueError, match="percentage"):
        model.group_similarity(top_pct=101)
    with pytest.raises(ValueError, match="variance of at least"):
        model.group_similarity(min_sample_variance=1e6)


def test_group_edge_means_equal_the_means_of_the_samples(model, arrays):
    columns = np.array([0, 7, 100, 629])
    means = stats.group_edge_means(model, model.group_names, columns)
    expected = np.vstack([arrays["x"][arrays["labels"] == g][:, columns].astype(np.float64).mean(axis=0)
                          for g in model.group_names])
    np.testing.assert_allclose(means, expected, atol=1e-6)
    assert means.dtype == np.float32


def test_pair_variance_and_scaled_pairs(model, arrays):
    x = arrays["x"].astype(np.float64)
    np.testing.assert_allclose(stats.pair_variance(model), x.var(axis=0), rtol=1e-9, atol=1e-12)
    scaled, columns = stats.scaled_pairs(model, top_pct=10)
    variance = x.var(axis=0)
    np.testing.assert_array_equal(columns, np.flatnonzero(variance >= np.percentile(variance, 90)))
    kept = x[:, columns]
    np.testing.assert_allclose(scaled, (kept - kept.mean(axis=0)) / kept.std(axis=0), atol=1e-9)
    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(scaled.std(axis=0), 1.0, atol=1e-9)
    assert scaled.shape == (44, columns.size) and scaled.dtype == np.float64
    with pytest.raises(ValueError, match="percentage"):
        stats.scaled_pairs(model, top_pct=0)
    with pytest.raises(ValueError, match="percentage"):
        stats.scaled_pairs(model, top_pct=150)
