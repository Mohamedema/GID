import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex, to_rgb
from matplotlib.text import Text

import gidx
from gidx import plot


def test_group_colours_are_stable_and_distinct():
    assert plot.group_colours(["b", "a"]) == plot.group_colours(["a", "b"])
    twelve = plot.group_colours([f"g{k:02d}" for k in range(12)])
    assert list(twelve.values()) == [to_hex(c) for c in plot.PALETTE]
    many = plot.group_colours([f"g{k:02d}" for k in range(50)])
    assert len(set(many.values())) == 50
    sixty = plot.group_colours([f"g{k:02d}" for k in range(60)])
    assert len(set(sixty.values())) == 60
    assert len(plot.group_colours([f"g{k:02d}" for k in range(70)])) == 70               # more groups than colours repeat them


def test_mm_and_the_style_settings():
    assert plot.mm(25.4) == 1.0
    with plt.rc_context():
        plot.set_style()
        assert plt.rcParams["font.size"] == 7 and plt.rcParams["axes.spines.top"] is False
        assert plt.rcParams["pdf.fonttype"] == 42 and plt.rcParams["figure.constrained_layout.use"] is True


def test_the_plots_draw_their_own_figure_in_the_style_whatever_the_current_settings(model):
    with plt.rc_context({"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 12, "figure.dpi": 72}):
        ax = plot.training_loss(model)
        colourbar = plot.group_similarity(model).figure.axes[1]
    width, height = ax.figure.get_size_inches()
    assert (width, height) == pytest.approx((60 / 25.4, 45 / 25.4))
    assert ax.xaxis.label.get_fontsize() == 7 and ax.xaxis.get_major_ticks()[0].label1.get_fontsize() == 6
    assert colourbar.yaxis.get_major_ticks()[0].label2.get_fontsize() == 6
    assert not ax.spines["top"].get_visible() and ax.figure.get_layout_engine() is not None


def test_axes_given_by_the_caller_keep_the_callers_settings(model):
    with plt.rc_context({"axes.labelsize": 12}):
        _, ax = plt.subplots()
        plot.training_loss(model, ax=ax)
    assert ax.xaxis.label.get_fontsize() == 12


def test_panel_labels():
    _, axes = plt.subplots(1, 3)
    plot.panel_labels(axes)
    assert [a.get_title(loc="left") for a in axes] == ["a", "b", "c"]
    assert axes[0].title.get_fontweight() == "bold" or axes[0]._left_title.get_fontweight() == "bold"
    plot.panel_labels(axes[1], first="e")
    assert axes[1].get_title(loc="left") == "e"


def test_every_plot_draws_into_the_axes_it_is_given(model):
    table = model.compare_groups("Breast", "Lung")
    calls = [lambda ax: plot.training_loss(model, ax=ax),
             lambda ax: plot.data_overview(model, ax=ax),
             lambda ax: plot.embeddings(model, ax=ax),
             lambda ax: plot.group_similarity(model, ax=ax),
             lambda ax: plot.network_heatmap(model, ["GENE00", "GENE01", "GENE02"], ax=ax),
             lambda ax: plot.edge_by_group(model, ("GENE08", "GENE09"), ax=ax),
             lambda ax: plot.neighbours(model, "GENE08", ax=ax),
             lambda ax: plot.volcano(table, ax=ax),
             lambda ax: plot.edge_heatmap(model, table.head(8), ax=ax)]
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
        np.testing.assert_allclose(rgb, to_rgb(colours[name]), atol=1e-6)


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
    assert ax.get_ylabel() == "GENE08-GENE09 score"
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
    assert "Breast - Lung" in ax.get_xlabel() and ax.get_ylabel() == r"$-\log_{10}$ p"
    sizes = [len(c.get_offsets()) for c in ax.collections]
    hit = int(((table["fdr"] <= 0.05) & (table["delta"].abs() >= 1.0)).sum())
    assert sizes == [len(table) - hit, hit]
    assert len(ax.texts) == 3
    named = plot.volcano(table, label_top=8)
    named.figure.canvas.draw()
    boxes = [Text.get_window_extent(t) for t in named.texts]                                # the names, not their lines
    assert len(boxes) == 8 and not any(a.overlaps(b) for k, a in enumerate(boxes) for b in boxes[:k])
    assert len(plot.volcano(table).texts) == 0
    with pytest.raises(ValueError, match="compare_groups"):
        plot.volcano(table[["delta", "p"]])


def test_group_similarity_and_network_heatmap_use_the_heatmap_colours(model):
    similarity = plot.group_similarity(model).images[0]
    assert similarity.get_cmap().name == plot.HEATMAP and similarity.get_clim() == (-1.0, 1.0)
    network = plot.network_heatmap(model, ["GENE08", "GENE09", "GENE10", "GENE11"], group="Lung").images[0]
    low, high = network.get_clim()
    assert network.get_cmap().name == plot.HEATMAP and low == -high and high > 0


def test_edge_heatmap(model):
    table = model.compare_groups("Breast", "Lung")
    ax = plot.edge_heatmap(model, table.head(10))
    image = ax.images[0]
    shown = np.asarray(image.get_array())
    assert shown.shape == (10, 44) and image.get_clim() == (-2.0, 2.0) and image.get_cmap().name == plot.HEATMAP
    np.testing.assert_allclose(shown.mean(axis=1), 0.0, atol=1e-5)                          # a z score of every pair
    np.testing.assert_allclose(shown.std(axis=1, ddof=1), 1.0, atol=1e-5)
    assert [t.get_text() for t in ax.get_xticklabels()] == model.group_names
    assert ax.figure.axes[1].get_ylabel() == "Z score"
    edges = np.cumsum([0] + [int(model.get_group_sizes()[g]) for g in model.group_names])
    peak = [int(np.argmax([row[edges[k]:edges[k + 1]].mean() for k in range(4)])) for row in shown]
    assert peak == sorted(peak)                                                              # on the diagonal, group by group
    assert len(ax.patches) == 4 and len({tuple(p.get_facecolor()) for p in ax.patches}) == 4


def test_edge_heatmap_options(model):
    pairs = [("GENE08", "GENE09"), ("GENE10", "GENE11"), ("GENE12", "GENE13")]
    ax = plot.edge_heatmap(model, pairs, groups=["Lung", "Blood"], limit=3)
    assert np.asarray(ax.images[0].get_array()).shape == (3, 22)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Lung", "Blood"]
    assert ax.images[0].get_clim() == (-3.0, 3.0)
    assert sorted(t.get_text() for t in ax.get_yticklabels()) == ["GENE08-GENE09", "GENE10-GENE11", "GENE12-GENE13"]
    with pytest.raises(KeyError, match="Liver"):
        plot.edge_heatmap(model, pairs, groups=["Liver"])
