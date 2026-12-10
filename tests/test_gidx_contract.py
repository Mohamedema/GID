"""gidx reads what gid writes: a real run opened with gidx agrees with the gid modules that made and analyse it."""
import numpy as np
import pandas as pd
import pytest

from gid import GID, infer, mutations, resolution
from gid.data import EdgeMatrix, load_omics
from gid.embedding import edge_variance, filtered_scaled, sample_umap
from tests.user_tables import user_tables

gidx = pytest.importorskip("gidx")

MODEL = dict(hidden_dim=16, latent_dim=8, graph_threshold=0.5)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tables = user_tables(seed=4)
    out = tmp_path_factory.mktemp("contract") / "run"
    model = GID(out=out, verbose=False)
    model.set_data({k: tables[k] for k in ("mrna", "protein", "cnv")}, groups=tables["groups"], discrete=["cnv"],
                   low_variance=0.1)
    model.set_prior(edges=tables["prior"])
    model.set_model_options(**MODEL)
    model.set_train_options(epochs=2, batch_size=8, device="cpu")
    model.run()
    return out


@pytest.fixture(scope="module")
def parts(run):
    data = load_omics(run / "data")
    return data, EdgeMatrix(str(run / "sample_networks.npy"), data.n_genes)


def test_the_description_is_what_the_input_held(run, parts):
    data, _ = parts
    m = gidx.gid_model(run)
    assert m.genes == data.genes and m.samples == [str(s) for s in data.meta.index]
    assert m.layers == data.layers and m.discrete == tuple(data.discrete)
    assert m.groups.tolist() == data.meta["tissue"].astype(str).tolist()
    assert m.graph_threshold == MODEL["graph_threshold"]
    overview = m.get_data_overview()
    np.testing.assert_array_equal(overview.to_numpy(), ~data.mask.all(axis=2))
    assert 0 < (~overview.to_numpy()).sum()                         # the tables leave samples out of some layers
    np.testing.assert_array_equal(m.get_adjacency().to_numpy(), np.load(run / "data" / "adjacency.npy"))


def test_networks_embeddings_and_loss(run, parts):
    data, store = parts
    m = gidx.gid_model(run)
    np.testing.assert_array_equal(m.get_population_network().to_numpy(), np.load(run / "population_network.npy"))
    for row in (0, data.n_samples - 1):
        np.testing.assert_array_equal(m.get_sample_network(m.samples[row]).to_numpy(), store.square(row))
    names, networks = infer.tissue_networks(store, data.meta["tissue"].to_numpy())
    for k, name in enumerate(names):
        np.testing.assert_array_equal(m.get_group_network(name).to_numpy(), networks[k])
    assert m.group_names == names
    np.testing.assert_array_equal(m.get_embeddings().to_numpy(), np.load(run / "sample_embeddings.npy"))
    loss = m.get_training_loss()
    assert len(loss) == 2 and loss.index.tolist() == [1, 2]
    assert m.manifest["n_samples"] == data.n_samples


def test_edge_scores_and_edges_are_the_stored_values(run, parts):
    data, store = parts
    m = gidx.gid_model(run)
    ii, jj = np.array([0, 3, 7, 3]), np.array([5, 9, 12, 20])
    table = m.get_edge_scores(list(zip((m.genes[i] for i in ii), (m.genes[j] for j in jj))))
    np.testing.assert_array_equal(table.to_numpy(), store.pairs(ii, jj, np.arange(data.n_samples)))
    edges = m.get_edges(sample=m.samples[3], top=5)
    np.testing.assert_allclose(edges["score"], np.sort(np.asarray(store.x[3]))[::-1][:5])


def test_compare_groups_is_the_welch_test_of_the_mutation_analysis(run, parts):
    data, store = parts
    m = gidx.gid_model(run)
    labels = data.meta["tissue"].to_numpy()
    rows_a, rows_b = np.flatnonzero(labels == "Lung"), np.flatnonzero(labels == "Breast")
    x = np.asarray(store.x, dtype=np.float64)
    a, b = x[rows_a], x[rows_b]
    delta, p = mutations.two_sample_welch(a.mean(axis=0), a.var(axis=0, ddof=1), len(rows_a),
                                          b.mean(axis=0), b.var(axis=0, ddof=1), len(rows_b))
    fdr = mutations.bh_adjust(p)
    table = m.compare_groups("Lung", "Breast", pairs="all", top=store.n_edges)
    assert table.attrs["tested"] == store.n_edges
    ii, jj = np.triu_indices(data.n_genes, 1)
    column = {(m.genes[i], m.genes[j]): k for k, (i, j) in enumerate(zip(ii, jj))}
    columns = np.array([column[(g, h)] for g, h in zip(table["gene_a"], table["gene_b"])])
    np.testing.assert_allclose(table["delta"], delta[columns], atol=1e-9)
    np.testing.assert_allclose(table["p"], np.maximum(p[columns], 1e-300), rtol=1e-6, atol=1e-300)
    np.testing.assert_allclose(table["fdr"], fdr[columns], rtol=1e-6, atol=1e-300)


def test_group_similarity_is_the_tissue_similarity_of_the_paper(run, parts):
    data, store = parts
    m = gidx.gid_model(run)
    variance = np.sort(edge_variance(store.x))
    cut = 0.5 * (variance[len(variance) // 2] + variance[len(variance) // 2 + 1])      # a threshold between two edges
    kept = resolution.retained_edges(store, cut)
    tissues = data.meta["tissue"].astype(str).to_numpy()
    names, means = resolution.tissue_means(np.asarray(store.x[:, kept], dtype=np.float64), tissues)
    reference = resolution.tissue_similarity(means, names)
    table = m.group_similarity(min_sample_variance=cut)
    assert table.attrs["pairs_used"] == kept.size
    pd.testing.assert_frame_equal(table, reference, atol=1e-4)


def test_the_downstream_package_does_not_need_the_run_to_be_loaded_by_gid(run, tmp_path):
    """A run copied without model.pt (which only gid reads) opens and analyses the same."""
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(run, copy, ignore=shutil.ignore_patterns("model.pt"))
    m = gidx.gid_model(copy)
    assert len(m.compare_groups("Lung", "Breast", top=3)) == 3


def test_the_sample_network_matrix_and_umap_are_those_of_gid_embedding(run, parts):
    from gidx import plot, stats
    _, store = parts
    m = gidx.gid_model(run)
    scaled, _ = stats.scaled_pairs(m, top_pct=20.0)
    np.testing.assert_allclose(scaled, filtered_scaled(store.x, top_pct=20.0), atol=1e-9)
    pytest.importorskip("umap")
    ax = plot.embeddings(m, method="umap", space="networks", top_pct=20.0, seed=7)
    drawn = np.vstack([c.get_offsets() for c in ax.collections])
    order = np.concatenate([np.flatnonzero(m.groups.to_numpy() == g) for g in m.group_names])
    np.testing.assert_allclose(drawn, sample_umap(scaled, seed=7)[order], atol=1e-6)
