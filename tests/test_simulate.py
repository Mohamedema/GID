"""The simulator: the sizes the user asks for, fixed features, partial coverage, the discrete omic, the prior, the seed."""
import shlex

import numpy as np
import pandas as pd
import pytest

from gid import cli
from gid.inputs import build_input
from gid.simulate import MAX_ON_SHARE, group_sizes, omic_names, simulate

SIZES = [(150, 5, 200, 5), (40, 2, 20, 2), (90, 7, 60, 4), (300, 3, 500, 8), (60, 4, 35, 3)]


def layers_of(sim):
    """How many omics each sample is measured in, counted from the tables."""
    return sum(pd.Series(1, index=t.index).reindex(sim.samples.index).fillna(0) for t in sim.layers.values())


@pytest.mark.parametrize("n_samples, n_omics, n_features, n_groups", SIZES)
def test_the_sizes_are_those_asked_for(n_samples, n_omics, n_features, n_groups):
    sim = simulate(n_samples, n_omics, n_features, n_groups)
    assert len(sim.samples) == n_samples and sim.groups.nunique() == n_groups
    assert (sim.groups.value_counts() >= 3).all()
    assert list(sim.layers) == omic_names(n_omics)
    assert len(sim.features) == n_features
    for table in sim.layers.values():                        # the same features, in the same order, in every omic
        assert list(table.columns) == sim.features
    counts = layers_of(sim)
    assert (counts >= 2).all() and (counts == sim.samples["n_omics"]).all()
    assert set(sim.prior["gene_a"]) | set(sim.prior["gene_b"]) == set(sim.features)


def test_the_names_of_the_omics():
    assert omic_names(2) == ["mrna", "protein"]
    assert omic_names(5) == ["mrna", "protein", "crispr", "methylation", "cnv"]
    assert omic_names(7)[5:] == ["omic6", "omic7"]


def test_partial_coverage():
    complete = simulate(60, 4, 30, partial=0)
    assert all(len(t) == 60 for t in complete.layers.values()) and (complete.samples["n_omics"] == 4).all()
    sim = simulate(100, 5, 30, partial=0.3)
    assert int((sim.samples["n_omics"] < 5).sum()) == 30
    assert sim.samples["n_omics"].min() == 2 and sim.samples["n_omics"].max() == 5
    assert simulate(100, 5, 30, partial=1.0).samples["n_omics"].lt(5).all()
    two = simulate(60, 2, 30, partial=0.5)               # a sample measured in one of two omics would be dropped by GID
    assert (two.samples["n_omics"] == 2).all()


def test_the_discrete_omic_holds_calls_from_minus_two_to_two():
    sim = simulate(80, 5, 40)
    assert sim.discrete == ["cnv"]
    calls = sim.layers["cnv"]
    assert set(np.unique(calls.to_numpy())) <= {-2, -1, 0, 1, 2} and not calls.isna().any().any()
    assert calls.to_numpy().dtype.kind == "i"
    assert simulate(80, 4, 40).discrete == []
    assert not any(t.dtypes.eq(int).any() for n, t in simulate(80, 4, 40).layers.items())


def test_missing_values():
    sim = simulate(200, 4, 100, missing=0.1, partial=0)
    for table in sim.layers.values():
        assert 0.08 < table.isna().mean().mean() < 0.12
    assert not any(t.isna().any().any() for t in simulate(60, 4, 30, missing=0).layers.values())


def test_the_seed_gives_the_same_data_and_another_seed_other_data():
    a, b, c = simulate(60, 4, 30, seed=7), simulate(60, 4, 30, seed=7), simulate(60, 4, 30, seed=8)
    for name in a.layers:
        pd.testing.assert_frame_equal(a.layers[name], b.layers[name])
    pd.testing.assert_frame_equal(a.samples, b.samples)
    pd.testing.assert_frame_equal(a.prior, b.prior)
    pd.testing.assert_series_equal(a.truth.modules, b.truth.modules)
    assert not a.layers["mrna"].equals(c.layers["mrna"])
    assert simulate(60, 4, 30, seed=None).samples.shape == (60, 2)


def eta_squared(table, groups):
    """Share of the variance of every feature that lies between the groups."""
    x = table.sub(table.mean())
    g = groups.reindex(x.index)
    between = sum(len(rows) * x.loc[rows.index].mean() ** 2 for _, rows in g.groupby(g))
    return float((between / (x ** 2).sum()).mean())


def test_the_groups_differ_as_much_as_the_signal_says():
    strong, weak, none = (simulate(150, 3, 100, signal=s, partial=0) for s in (1.0, 0.3, 0.0))
    e = [eta_squared(s.layers["mrna"], s.groups) for s in (strong, weak, none)]
    assert e[0] > 0.2 and e[0] > e[1] > e[2]
    assert e[2] < 0.1                                     # only the chance differences between five groups


def test_the_genes_of_a_module_move_together():
    sim = simulate(150, 3, 100, signal=0, partial=0)
    corr = sim.layers["mrna"].corr().abs().to_numpy()
    pairs = sim.truth.module_pairs()
    i, j = np.triu_indices(len(sim.features), 1)
    inside = pairs["module"].to_numpy() >= 0
    assert corr[i, j][inside].mean() > 2 * corr[i, j][~inside].mean()


def test_module_genes_are_positively_associated():
    sim = simulate(150, 4, 100, partial=0)
    for name in ("mrna", "protein"):
        corr = sim.layers[name].corr().to_numpy()
        i, j = np.triu_indices(100, 1)
        inside = sim.truth.module_pairs()["module"].to_numpy() >= 0
        assert (corr[i, j][inside] > 0).mean() > 0.95


def test_the_truth_names_the_pairs_that_should_differ():
    sim = simulate(150, 3, 200, n_groups=5)
    truth = sim.truth
    a, b = "Group A", "Group E"
    pairs = truth.differential_pairs(a, b)
    assert len(pairs) == 200 * 199 // 2
    assert pairs["differential"].any()

    def module_on(gene, group):
        module = truth.modules[gene]
        return bool(module >= 0 and truth.on.loc[module, group])

    for _, row in pairs.sample(400, random_state=1).iterrows():
        in_a = module_on(row["gene_a"], a) and module_on(row["gene_b"], a)
        in_b = module_on(row["gene_a"], b) and module_on(row["gene_b"], b)
        assert row["differential"] == (in_a != in_b)
        assert row["expected_sign"] == (1 if in_a and not in_b else -1 if in_b and not in_a else 0)
    assert (pairs["expected_sign"] != 0).equals(pairs["differential"])
    # two modules that are on in the same group differ too, so some planted pairs are not inside one module
    assert (pairs.loc[pairs["module"] < 0, "differential"]).any()
    assert len(truth.module_pairs(sim.features[:10])) == 45
    with pytest.raises(KeyError, match="unknown group"):
        truth.differential_pairs("Group A", "nope")


@pytest.mark.parametrize("n_samples, n_omics, n_features, n_groups", SIZES)
def test_a_module_is_on_in_a_minority_of_the_samples(n_samples, n_omics, n_features, n_groups):
    sim = simulate(n_samples, n_omics, n_features, n_groups)
    share = sim.groups.value_counts(normalize=True).reindex(sim.truth.on.columns)
    on_share = sim.truth.on.mul(share, axis=1).sum(axis=1)
    assert sim.truth.on.any(axis=1).all()
    assert (on_share < MAX_ON_SHARE).all()


def test_a_study_with_no_small_group_still_has_modules_that_are_on():
    sim = simulate(6, 2, 20, n_groups=2)                  # two groups of three: no group holds less than 40%
    assert (sim.truth.on.sum(axis=1) == 1).all()


def test_the_prior_network():
    sim = simulate(60, 3, 80)
    prior = sim.prior
    assert list(prior.columns) == ["gene_a", "gene_b", "score"]
    assert prior["score"].between(0, 1).all() and (prior["gene_a"] < prior["gene_b"]).all()
    assert not prior.duplicated(["gene_a", "gene_b"]).any()
    pairs = sim.truth.module_pairs().set_index(["gene_a", "gene_b"])["module"]
    inside = pairs.reindex(pd.MultiIndex.from_frame(prior[["gene_a", "gene_b"]])).to_numpy() >= 0
    assert inside.mean() > 0.3                            # most prior edges are inside modules, some are not
    assert not inside.all()
    assert prior.loc[inside, "score"].mean() > prior.loc[~inside, "score"].mean()


def test_group_sizes_are_unequal_and_add_up():
    for n, k in [(150, 5), (15, 5), (31, 4), (1000, 28)]:
        sizes = group_sizes(n, k)
        assert sizes.sum() == n and sizes.min() >= 3 and sizes[0] >= sizes[-1]


@pytest.mark.parametrize("arguments, text", [
    (dict(n_omics=1), "n_omics must be a whole number of at least 2"),
    (dict(n_features=19), "n_features must be a whole number of at least 20"),
    (dict(n_groups=1), "n_groups must be a whole number of at least 2"),
    (dict(n_samples=14), "n_samples must be at least 3 per group"),
    (dict(n_samples=150.5), "n_samples must be a whole number"),
    (dict(n_samples=True), "n_samples must be a whole number"),
    (dict(partial=1.5), "partial must be a number at least 0 and at most 1"),
    (dict(missing=0.6), "missing must be a number at least 0 and below 0.5"),
    (dict(signal=-1), "signal must be a number at least 0"),
    (dict(noise=0), "noise must be a number above 0"),
])
def test_wrong_choices_are_explained(arguments, text):
    with pytest.raises(ValueError, match=text):
        simulate(**arguments)


def test_the_tables_are_read_by_gid_and_agree_with_the_truth(tmp_path):
    sim = simulate(120, 5, 60, n_groups=4)
    files = sim.save(tmp_path / "sim")
    assert set(files["layers"]) == set(sim.layers) and (tmp_path / "sim" / "truth" / "modules.csv").exists()
    data, report = build_input(files["layers"], prior=files["prior"], groups=files["samples"], group_column="group",
                               discrete=sim.discrete, low_variance=0)
    assert data.n_genes == 60 and data.n_samples == 120 and data.layers == list(sim.layers)
    planted = {int(k): int(v) for k, v in sim.samples["n_omics"].value_counts().items()}
    assert report.summary["samples_by_n_layers"] == planted      # the coverage that the tool finds is the planted one
    assert (data.meta["tissue"].to_numpy() == sim.groups.reindex(data.meta.index).to_numpy()).all()
    from_memory, _ = build_input(sim.layers, prior=sim.prior, groups=sim.samples, group_column="group",
                                 discrete=sim.discrete, low_variance=0)
    assert np.allclose(from_memory.values, data.values, equal_nan=True) and (from_memory.mask == data.mask).all()
    # a layer that a sample does not have is filled in and masked, a layer that it has is not
    sample = sim.samples.index[sim.samples["n_omics"] < 5][0]
    row = list(data.meta.index).index(sample)
    for name in sim.layers:
        k = data.layers.index(name)
        assert data.mask[row, k].all() == (sample not in sim.layers[name].index)


def test_the_command_line(tmp_path, capsys):
    out = tmp_path / "sim"
    assert cli.main(["simulate", "--n-samples", "45", "--n-omics", "3", "--n-features", "30", "--n-groups", "3",
                     "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "45 samples, 3 omics, 30 features in each omic" in printed
    check = [line for line in printed.splitlines() if line.startswith("  gid check ")][0]
    run = [line for line in printed.splitlines() if line.startswith("  gid run ")][0]
    assert "--low-variance 0" in check and "--out " in run and "--epochs 200" in run
    assert cli.main(shlex.split(check)[1:]) == 0          # the printed command is a working command
    report = capsys.readouterr().out
    assert "30 are in all 3 layers" in report and "45 kept of 45" in report
    assert cli.main(["simulate", "--n-samples", "5", "--out", str(tmp_path / "bad")]) == 2
    assert "n_samples must be at least 3 per group" in capsys.readouterr().err
