import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import gidx
from gidx import plot


def test_group_colours_are_stable_and_distinct():
    assert plot.group_colours(["b", "a"]) == plot.group_colours(["a", "b"])
    many = plot.group_colours([f"g{k:02d}" for k in range(50)])
    assert len(set(many.values())) == 50
    assert len(plot.group_colours([f"g{k:02d}" for k in range(60)])) == 60               # more groups than colours repeat them


def test_every_plot_draws_into_the_axes_it_is_given(model):
    table = model.compare_groups("Breast", "Lung")
    calls = [lambda ax: plot.training_loss(model, ax=ax),
             lambda ax: plot.data_overview(model, ax=ax),
             lambda ax: plot.embeddings(model, ax=ax),
             lambda ax: plot.group_similarity(model, ax=ax),
             lambda ax: plot.network_heatmap(model, ["GENE00", "GENE01", "GENE02"], ax=ax),
             lambda ax: plot.edge_by_group(model, ("GENE08", "GENE09"), ax=ax),
             lambda ax: plot.neighbours(model, "GENE08", ax=ax),
             lambda ax: plot.volcano(table, ax=ax)]
    for call in calls:
        _, ax = plt.subplots()
        assert call(ax) is ax
    assert isinstance(plot.training_loss(model), plt.Axes)                                # a new figure when no axes is given


def test_training_loss(model):
    ax = plot.training_loss(model)
    assert ax.get_xlabel() == "epoch" and ax.get_ylabel() == "loss" and ax.get_yscale() == "linear"
    x, y = ax.lines[0].get_data()
    assert len(x) == 20 and y[0] > y[-1]
    assert all(float(t).is_integer() for t in ax.get_xticks())                      # whole epochs on the axis
    assert plot.training_loss(model, log=True).get_yscale() == "log"


def test_data_overview(model):
    ax = plot.data_overview(model)
    image = np.asarray(ax.images[0].get_array())
    assert image.shape == (44, 3)
    assert int((image == 0).sum()) == 7                                      # seven samples without protein
    assert [t.get_text() for t in ax.get_xticklabels()] == ["mrna", "protein", "cnv"]
    assert sorted(t.get_text() for t in ax.get_yticklabels()) == model.group_names
    assert ax.get_ylabel() == "44 samples"


def test_pca_coordinates_are_principal_components():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 6)) @ rng.normal(size=(6, 6))
    scores, share = plot.pca_coordinates(x, components=6)
    centred = x - x.mean(axis=0)
    np.testing.assert_allclose(scores.T @ scores, np.diag(np.diag(scores.T @ scores)), atol=1e-8)   # uncorrelated
    np.testing.assert_allclose(np.var(scores, axis=0, ddof=1), np.linalg.eigvalsh(np.cov(centred.T))[::-1], rtol=1e-8)
    assert share.sum() == pytest.approx(1.0) and (np.diff(share) <= 1e-12).all()


def test_pca_of_many_features_equals_pca_by_svd():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(25, 300)) @ np.diag(np.linspace(3, 0.1, 300))
    wide, share_wide = plot.pca_coordinates(x, components=3)               # more features than samples: Gram matrix
    centred = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    for k in range(3):                                                      # the sign of a component is arbitrary
        reference = u[:, k] * s[k]
        assert np.allclose(wide[:, k], reference, atol=1e-8) or np.allclose(wide[:, k], -reference, atol=1e-8)
    np.testing.assert_allclose(share_wide, (s ** 2 / (s ** 2).sum())[:3], atol=1e-10)


def test_embeddings_pca_colours_and_legend(model):
    ax = plot.embeddings(model)
    assert ax.get_xlabel().startswith("PC1 (") and ax.get_ylabel().startswith("PC2 (")
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == model.group_names
    assert sum(len(c.get_offsets()) for c in ax.collections) == 44
    colours = plot.group_colours(model.group_names)
    first = {c.get_label(): tuple(c.get_facecolor()[0][:3]) for c in ax.collections}
    for name, rgb in first.items():
        np.testing.assert_allclose(rgb, colours[name][:3], atol=1e-6)


def test_embeddings_colour_options(model, arrays):
    model.meta["batch"] = np.where(np.arange(44) % 2 == 0, "one", "two")
    assert sorted(t.get_text() for t in plot.embeddings(model, color="batch").get_legend().get_texts()) == ["one", "two"]
    model.meta["age"] = np.linspace(20, 80, 44)
    continuous = plot.embeddings(model, color="age")
    assert len(continuous.figure.axes) == 2 and continuous.get_legend() is None             # a colour bar, no legend
    from_series = plot.embeddings(model, color=pd.Series(np.arange(44) % 3, index=model.samples))
    assert len(from_series.get_legend().get_texts()) == 3
    from_array = plot.embeddings(model, color=np.linspace(0, 1, 44))
    assert len(from_array.figure.axes) == 2
    with pytest.raises(KeyError, match="nope"):
        plot.embeddings(model, color="nope")
    with pytest.raises(ValueError, match="one value per sample"):
        plot.embeddings(model, color=[1, 2, 3])
    with pytest.raises(ValueError, match="pca"):
        plot.embeddings(model, method="tsne")


def test_embeddings_of_the_sample_networks(model, arrays):
    from gidx import stats
    ax = plot.embeddings(model, space="networks", top_pct=10)
    assert ax.get_xlabel().startswith("PC1 (") and sum(len(c.get_offsets()) for c in ax.collections) == 44
    scaled, _ = stats.scaled_pairs(model, top_pct=10)
    scores, _ = plot.pca_coordinates(scaled)
    plotted = np.vstack([c.get_offsets() for c in ax.collections])
    order = np.concatenate([np.flatnonzero(arrays["labels"] == g) for g in sorted(set(arrays["labels"]))])
    np.testing.assert_allclose(plotted, scores[order], atol=1e-8)                           # drawn group by group
    with pytest.raises(ValueError, match="space"):
        plot.embeddings(model, space="genes")


def test_embeddings_umap(model):
    pytest.importorskip("umap")
    ax = plot.embeddings(model, method="umap")
    assert ax.get_xlabel() == "UMAP1" and sum(len(c.get_offsets()) for c in ax.collections) == 44
    nets = plot.embeddings(model, method="umap", space="networks", top_pct=10)
    assert sum(len(c.get_offsets()) for c in nets.collections) == 44


def test_group_similarity_plot(model):
    ax = plot.group_similarity(model)
    image = np.asarray(ax.images[0].get_array())
    assert image.shape == (4, 4)
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert sorted(labels) == model.group_names and [t.get_text() for t in ax.get_yticklabels()] == labels
    assert len([t for t in ax.texts]) == 16                                                 # annotated: few groups
    plain = plot.group_similarity(model, cluster=False, annotate=False)
    assert [t.get_text() for t in plain.get_xticklabels()] == model.group_names and not plain.texts
    table = model.group_similarity(top_pct=10)
    given = plot.group_similarity(model, similarity=table, cluster=False)
    np.testing.assert_allclose(np.asarray(given.images[0].get_array()), table.to_numpy())
    options = plot.group_similarity(model, cluster=False, top_pct=10)
    np.testing.assert_allclose(np.asarray(options.images[0].get_array()), table.to_numpy())


def test_network_heatmap(model, arrays):
    genes = ["GENE08", "GENE09", "GENE10", "GENE11"]
    ax = plot.network_heatmap(model, genes, group="Lung", cluster=False)
    np.testing.assert_allclose(np.asarray(ax.images[0].get_array()),
                               model.get_group_network("Lung").loc[genes, genes].to_numpy())
    assert ax.get_title() == "Lung"
    assert plot.network_heatmap(model, genes).get_title() == "population"
    assert plot.network_heatmap(model, genes, sample="S020").get_title() == "sample S020"
    clustered = plot.network_heatmap(model, genes)
    assert sorted(t.get_text() for t in clustered.get_xticklabels()) == genes
    with pytest.raises(ValueError, match="at least two"):
        plot.network_heatmap(model, ["GENE08"])
    with pytest.raises(ValueError, match="not both"):
        plot.network_heatmap(model, genes, group="Lung", sample="S020")
    with pytest.raises(KeyError, match="NOPE"):
        plot.network_heatmap(model, ["GENE08", "NOPE"])


def test_edge_by_group(model):
    ax = plot.edge_by_group(model, ("GENE08", "GENE09"))
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels[0] == "Lung" and sorted(labels) == model.group_names                      # the signal of Lung comes first
    assert ax.get_ylabel() == "GENE08--GENE09 score"
    subset = plot.edge_by_group(model, ("GENE08", "GENE09"), groups=["Blood", "Lung"])
    assert len(subset.get_xticklabels()) == 2
    with pytest.raises(KeyError, match="Liver"):
        plot.edge_by_group(model, ("GENE08", "GENE09"), groups=["Liver"])


def test_neighbours_plot(model):
    ax = plot.neighbours(model, "GENE08", group="Lung", top=6)
    assert len(ax.patches) == 6 and ax.get_title() == "GENE08, Lung"
    height = dict(zip((t.get_text() for t in ax.get_yticklabels()), ax.get_yticks()))
    assert height["GENE09"] == max(height.values())                                         # the best neighbour is on top
    notes = {round(t.xy[1]): t.get_text() for t in ax.texts}
    assert len(notes) == 6 and all(text.startswith("prior ") for text in notes.values())
    table = model.get_neighbours("GENE08", group="Lung", top=6)
    assert notes[int(height["GENE09"])] == f"prior {table['prior_score'][0]:.2f}"
    assert plot.neighbours(model, "GENE08", top=3).get_title() == "GENE08, population"
    assert plot.neighbours(model, "GENE08", sample="S020", top=3).get_title() == "GENE08, sample S020"


def test_volcano(model):
    table = model.compare_groups("Breast", "Lung")
    ax = plot.volcano(table, fdr=0.05, min_abs_delta=1.0, label_top=3)
    assert "Breast - Lung" in ax.get_xlabel() and ax.get_ylabel() == "-log10 p"
    sizes = [len(c.get_offsets()) for c in ax.collections]
    hit = int(((table["fdr"] <= 0.05) & (table["delta"].abs() >= 1.0)).sum())
    assert sizes == [len(table) - hit, hit]
    assert len(ax.texts) == 3
    with pytest.raises(ValueError, match="compare_groups"):
        plot.volcano(table[["delta", "p"]])
