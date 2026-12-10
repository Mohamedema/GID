import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import gidx
from make_run import GROUPS, LAYERS, SIZES, THRESHOLD, make_run

SRC = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")


def test_description(model, arrays):
    assert model.n_samples == sum(SIZES) == 44
    assert model.n_genes == 36
    assert model.n_pairs == 36 * 35 // 2
    assert model.layers == list(LAYERS)
    assert model.discrete == ("cnv",)
    assert model.group_names == sorted(GROUPS)
    assert model.n_groups == 4
    assert model.graph_threshold == THRESHOLD
    assert model.has_sample_networks() and model.has_group_networks()
    assert model.genes == arrays["genes"] and model.samples == arrays["samples"]
    assert "44 samples" in repr(model) and "36 genes" in repr(model)
    assert model.get_group_sizes().to_dict() == dict(zip(GROUPS, SIZES))


def test_data_overview(model, arrays):
    table = model.get_data_overview()
    assert table.shape == (44, 3) and list(table.columns) == list(LAYERS)
    no_protein = [arrays["samples"][i] for i in range(0, 44, 7)]
    assert not table.loc[no_protein, "protein"].any()
    assert table["protein"].sum() == 44 - len(no_protein)
    assert table["mrna"].all() and table["cnv"].all()


def test_training_loss_and_embeddings(model, arrays):
    loss = model.get_training_loss()
    assert len(loss) == 20 and loss.index[0] == 1 and loss.index[-1] == 20 and loss.is_monotonic_decreasing
    emb = model.get_embeddings()
    assert emb.shape == (44, 8) and list(emb.index) == arrays["samples"] and emb.columns[0] == "dim1"
    np.testing.assert_allclose(emb.to_numpy(), arrays["embeddings"])


def test_context_manager(run):
    with gidx.gid_model(run[0]) as m:
        m.edge_matrix()
        assert m._cache
    assert not m._cache


def test_networks(model, arrays):
    pop = model.get_population_network()
    assert pop.shape == (36, 36) and list(pop.index) == arrays["genes"] and list(pop.columns) == arrays["genes"]
    np.testing.assert_allclose(pop.to_numpy(), arrays["population"])

    lung = model.get_group_network("Lung")
    np.testing.assert_allclose(lung.to_numpy(), arrays["nets"][arrays["group_names"].index("Lung")])
    assert (np.diag(lung) == 1).all() and np.allclose(lung, lung.T)

    ii, jj = arrays["ii"], arrays["jj"]
    sample = model.get_sample_network("S005")
    np.testing.assert_array_equal(sample.to_numpy()[ii, jj], arrays["x"][5])
    np.testing.assert_array_equal(sample.to_numpy().T, sample.to_numpy())
    assert (np.diag(sample) == 1).all()

    adj = model.get_adjacency()
    np.testing.assert_array_equal(adj.to_numpy(), arrays["adj"])

    with pytest.raises(KeyError, match="Liver"):
        model.get_group_network("Liver")
    with pytest.raises(KeyError, match="nope"):
        model.get_sample_network("nope")


def test_edge_matrix_is_read_only_and_matches(model, arrays):
    x = model.edge_matrix()
    assert x.shape == (44, 630) and x.dtype == np.float32
    np.testing.assert_array_equal(np.asarray(x), arrays["x"])
    with pytest.raises((ValueError, TypeError)):
        x[0, 0] = 1.0
    ii, jj = model.edge_pairs()
    np.testing.assert_array_equal(ii, arrays["ii"])
    np.testing.assert_array_equal(jj, arrays["jj"])


def test_get_edges_population(model, arrays):
    edges = model.get_edges(top=10)
    assert list(edges.columns) == ["gene_a", "gene_b", "score", "prior_score"]
    assert len(edges) == 10 and edges["score"].is_monotonic_decreasing
    ii, jj = arrays["ii"], arrays["jj"]
    np.testing.assert_allclose(edges["score"], np.sort(arrays["population"][ii, jj])[::-1][:10])
    position = {g: k for k, g in enumerate(arrays["genes"])}
    for row in edges.itertuples():
        a, b = position[row.gene_a], position[row.gene_b]
        assert a < b
        assert row.score == pytest.approx(arrays["population"][a, b])
        assert row.prior_score == pytest.approx(arrays["adj"][a, b])


def test_get_edges_group_sample_and_filters(model, arrays):
    names = arrays["genes"]
    lung = model.get_edges(group="Lung", top=4)
    expected = {(names[a], names[b]) for a, b in arrays["signal"]["Lung"]}
    assert set(zip(lung["gene_a"], lung["gene_b"])) == expected

    row = arrays["x"][20]
    sample = model.get_edges(sample="S020", top=7)
    np.testing.assert_allclose(sample["score"], np.sort(row)[::-1][:7])

    upper = arrays["nets"][arrays["group_names"].index("Lung")][arrays["ii"], arrays["jj"]]
    above = model.get_edges(group="Lung", min_score=2.0)
    assert len(above) == int((upper >= 2.0).sum()) and (above["score"] >= 2.0).all()

    inside = model.get_edges(genes=["GENE00", "GENE01", "GENE02"])
    assert len(inside) == 3
    assert set(inside["gene_a"]) | set(inside["gene_b"]) <= {"GENE00", "GENE01", "GENE02"}

    combined = model.get_edges(group="Breast", genes=names[:6], min_score=1.0, top=2)
    assert len(combined) <= 2 and (combined["score"] >= 1.0).all()
    assert len(model.get_edges(min_score=100.0)) == 0

    with pytest.raises(ValueError, match="not both"):
        model.get_edges(group="Lung", sample="S020")
    with pytest.raises(ValueError, match="top"):
        model.get_edges(top=0)
    with pytest.raises(KeyError, match="NOPE"):
        model.get_edges(genes=["NOPE"])


def test_get_neighbours(model, arrays):
    population = arrays["population"]
    near = model.get_neighbours("GENE05", top=5)
    row = population[5].copy()
    row[5] = -np.inf
    np.testing.assert_allclose(near["score"], np.sort(row)[::-1][:5])
    assert "GENE05" not in set(near["gene"])
    assert list(near.columns) == ["gene", "score", "prior_score"]

    lung = model.get_neighbours("GENE08", group="Lung", top=3)
    assert lung["gene"][0] == "GENE09"
    assert lung["score"][0] == pytest.approx(arrays["nets"][arrays["group_names"].index("Lung")][8, 9])
    assert lung["prior_score"][0] == pytest.approx(arrays["adj"][8, 9])

    sample = model.get_neighbours("GENE30", sample="S020", top=3)
    matrix = model.get_sample_network("S020").loc["GENE30"].drop("GENE30").sort_values(ascending=False)
    np.testing.assert_allclose(sample["score"], matrix.to_numpy()[:3])
    assert list(sample["gene"]) == list(matrix.index[:3])

    with pytest.raises(KeyError):
        model.get_neighbours("NOPE")
    with pytest.raises(ValueError, match="not both"):
        model.get_neighbours("GENE05", group="Lung", sample="S001")
    with pytest.raises(ValueError, match="top"):
        model.get_neighbours("GENE05", top=0)


def test_get_edge_scores(model, arrays):
    pairs = [("GENE08", "GENE09"), ("GENE12", "GENE03"), ("GENE00", "GENE35")]
    table = model.get_edge_scores(pairs)
    assert table.shape == (44, 3) and list(table.columns) == ["GENE08--GENE09", "GENE12--GENE03", "GENE00--GENE35"]
    assert list(table.index) == arrays["samples"]
    position = {g: k for k, g in enumerate(arrays["genes"])}
    for k, (a, b) in enumerate(pairs):
        lo, hi = sorted((position[a], position[b]))
        np.testing.assert_array_equal(table.iloc[:, k].to_numpy(), arrays["x"][:, arrays["column"](lo, hi)])

    reversed_pair = model.get_edge_scores([("GENE09", "GENE08")])
    np.testing.assert_array_equal(reversed_pair.iloc[:, 0], table.iloc[:, 0])
    frame = pd.DataFrame({"gene_a": ["GENE08"], "gene_b": ["GENE09"], "score": [1.0]})
    np.testing.assert_array_equal(model.get_edge_scores(frame).iloc[:, 0], table.iloc[:, 0])
    repeated = model.get_edge_scores([pairs[0], pairs[1], pairs[0]])
    np.testing.assert_array_equal(repeated.iloc[:, 0], repeated.iloc[:, 2])
    grouped = model.get_edge_scores(pairs, with_group=True)
    assert list(grouped["group"]) == list(arrays["labels"]) and grouped.shape == (44, 4)

    with pytest.raises(ValueError, match="at least one"):
        model.get_edge_scores([])
    with pytest.raises(ValueError, match="different genes"):
        model.get_edge_scores([("GENE01", "GENE01")])
    with pytest.raises(KeyError, match="NOPE"):
        model.get_edge_scores([("GENE01", "NOPE")])


def test_samples_of(model, arrays):
    labels = arrays["labels"]
    assert list(model.samples_of("Lung")) == list(np.flatnonzero(labels == "Lung"))
    assert len(model.samples_of(["Lung", "Blood"])) == 22
    assert list(model.samples_of(["S003", "S001"])) == [1, 3]
    assert len(model.samples_of(model.groups == "Colon")) == 8
    with pytest.raises(KeyError, match="Liver"):
        model.samples_of("Liver")
    with pytest.raises(ValueError, match="no samples"):
        model.samples_of([])
    with pytest.raises(ValueError, match="mix"):
        model.samples_of(["Lung", "S001"])
    with pytest.raises(KeyError, match="indexed"):
        model.samples_of(pd.Series([True, False], index=["x", "y"]))


def test_open_errors(tmp_path, run):
    with pytest.raises(FileNotFoundError, match="not a folder"):
        gidx.gid_model(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="data="):
        gidx.gid_model(empty)
    with pytest.raises(FileNotFoundError, match="not a folder"):
        gidx.gid_model(run[0], data=tmp_path / "nope")


def test_wrong_input_folder_is_caught(tmp_path, run):
    other = tmp_path / "other"
    make_run(str(other), n_genes=40)
    with pytest.raises(ValueError, match="is data= the input of this run"):
        gidx.gid_model(run[0], data=other / "data")


def test_separate_data_folder_and_data_in_the_run_folder(tmp_path):
    folder = tmp_path / "run"
    arrays = make_run(str(folder))
    moved = tmp_path / "elsewhere"
    shutil.move(str(folder / "data"), str(moved))
    separate = gidx.gid_model(folder, data=moved)
    assert separate.genes == arrays["genes"]
    with pytest.raises(FileNotFoundError, match="data="):
        gidx.gid_model(folder)
    for name in os.listdir(moved):                                   # the layout of the step modules: one folder
        shutil.copy(moved / name, folder / name)
    together = gidx.gid_model(folder)
    assert together.samples == arrays["samples"]


def test_run_without_sample_or_group_networks(tmp_path):
    only_groups = tmp_path / "a"
    make_run(str(only_groups), write_networks=False)
    m = gidx.gid_model(only_groups)
    assert not m.has_sample_networks() and m.has_group_networks()
    assert len(m.get_edges(group="Lung", top=3)) == 3
    with pytest.raises(FileNotFoundError, match="sample networks"):
        m.edge_matrix()
    with pytest.raises(FileNotFoundError, match="sample networks"):
        m.get_edges(sample="S001")

    only_samples = tmp_path / "b"
    make_run(str(only_samples), write_groups=False)
    n = gidx.gid_model(only_samples)
    assert n.has_sample_networks() and not n.has_group_networks()
    assert len(n.get_edges(sample="S001", top=3)) == 3
    with pytest.raises(FileNotFoundError, match="group networks"):
        n.get_group_network("Lung")
    assert len(n.get_edges(top=3)) == 3                                # the population network is always there


def test_group_names_with_commas_quotes_and_NA(tmp_path):
    names = ("Lung, NSC", 'He said "x"', "NA", "Colon")
    folder = tmp_path / "odd"
    arrays = make_run(str(folder), groups=names)
    m = gidx.gid_model(folder)
    assert m.group_names == sorted(names)
    assert m.get_group_sizes().to_dict() == dict(zip(names, SIZES))
    for name in names:
        np.testing.assert_allclose(m.get_group_network(name).to_numpy(),
                                   arrays["nets"][arrays["group_names"].index(name)])
    assert len(m.samples_of("NA")) == 10
    assert not (m.groups == "unlabelled").any()


def test_sample_ids_are_kept_as_written(tmp_path):
    folder = tmp_path / "ids"
    make_run(str(folder))
    path = folder / "data" / "samples.csv"
    table = pd.read_csv(path, index_col=0, dtype=str)
    table.index = [f"{k:04d}" for k in range(len(table))]
    table["age"] = np.arange(len(table), dtype=float)
    table.loc[table.index[3], "age"] = np.nan
    table.to_csv(path)
    m = gidx.gid_model(folder)
    assert m.samples[:3] == ["0000", "0001", "0002"]
    assert m.meta["age"].dtype.kind == "f" and np.isnan(m.meta["age"].iloc[3])
    assert len(m.get_sample_network("0007")) == 36


def test_group_labels_that_look_like_numbers_stay_text(tmp_path):
    folder = tmp_path / "numbers"
    make_run(str(folder), groups=("1", "2", "3", "4"))
    path = folder / "data" / "samples.csv"
    table = pd.read_csv(path, index_col=0, dtype=str)
    table.loc[table.index[0], "tissue"] = np.nan
    table.to_csv(path)
    m = gidx.gid_model(folder)
    assert m.group_names == ["1", "2", "3", "4", "unlabelled"]                # not "1.0"
    assert len(m.samples_of("2")) == 12 and len(m.get_group_network("2")) == 36
    with pytest.raises(KeyError, match="no network for the group 'unlabelled'"):    # the run was made before the label was removed
        m.group_similarity()
    assert m.group_similarity(groups=["1", "2", "3"]).shape == (3, 3)


def test_missing_group_column_and_missing_labels(tmp_path):
    folder = tmp_path / "nolabel"
    make_run(str(folder))
    path = folder / "data" / "samples.csv"
    table = pd.read_csv(path, index_col=0, dtype=str)
    table.loc[table.index[0], "tissue"] = np.nan
    table.to_csv(path)
    assert gidx.gid_model(folder).groups.iloc[0] == "unlabelled"
    table.drop(columns="tissue").to_csv(path)
    plain = gidx.gid_model(folder)
    assert set(plain.groups) == {"all samples"} and plain.n_groups == 1


def test_layers_file_formats(tmp_path):
    folder = tmp_path / "layers"
    make_run(str(folder))
    path = folder / "data" / "layers.json"
    path.write_text(json.dumps({"layers": list(LAYERS), "discrete": []}))
    assert gidx.gid_model(folder).discrete == ()
    path.write_text(json.dumps({"layers": list(LAYERS), "discrete": ["protein", "cnv"]}))
    assert gidx.gid_model(folder).discrete == ("protein", "cnv")
    path.write_text(json.dumps(["mrna", "protein", "cnv"]))
    assert gidx.gid_model(folder).discrete == ("cnv",)
    path.unlink()
    m = gidx.gid_model(folder)
    assert m.layers is None and list(m.get_data_overview().columns) == [0, 1, 2]


def test_graph_threshold_from_run_json_or_unknown(tmp_path):
    folder = tmp_path / "cfg"
    make_run(str(folder), write_config=False)
    assert gidx.gid_model(folder).graph_threshold is None
    (folder / "run.json").write_text(json.dumps({"config": {"graph_threshold": 0.3}}))
    assert gidx.gid_model(folder).graph_threshold == 0.3


def test_duplicate_ids_are_refused(tmp_path):
    folder = tmp_path / "dup"
    make_run(str(folder))
    genes = folder / "data" / "genes.txt"
    lines = genes.read_text().splitlines()
    lines[1] = lines[0]
    genes.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="duplicated"):
        gidx.gid_model(folder)


def test_import_needs_no_torch_and_no_plotting_library():
    code = ("import sys, gidx, gidx.stats, gidx.export\n"
            "assert 'torch' not in sys.modules and 'sklearn' not in sys.modules, 'heavy import'\n"
            "assert 'matplotlib' not in sys.modules, 'plot imported too early'\n"
            "import gidx.plot\n"
            "assert 'torch' not in sys.modules\n"
            "print(gidx.plot.__name__)")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": SRC, "MPLBACKEND": "Agg"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "gidx.plot"


def test_plot_is_reachable_as_an_attribute():
    assert gidx.plot.embeddings is not None
    with pytest.raises(AttributeError):
        gidx.nothing_here


def test_version_matches_the_project_file():
    tomllib = pytest.importorskip("tomllib")                        # Python 3.11 and later
    path = os.path.join(os.path.dirname(SRC), "pyproject.toml")
    if not os.path.exists(path):
        pytest.skip("the tests run away from the source tree")
    with open(path, "rb") as fh:
        assert tomllib.load(fh)["project"]["version"] == gidx.__version__
