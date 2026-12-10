import pandas as pd
import pytest

import gidx
from gidx import export
from make_run import make_run


def test_cytoscape_tables(model):
    edges, nodes = export.cytoscape_tables(model, group="Lung", top=10)
    assert list(edges.columns) == ["Source", "Target", "Edge_Weight", "Prior_Score", "In_Prior_Graph", "Network"]
    assert len(edges) == 10 and (edges["Network"] == "group Lung").all()
    assert edges["Edge_Weight"].is_monotonic_decreasing
    assert list(nodes.columns) == ["Node", "Degree", "Mean_Edge_Weight", "Network"]
    assert nodes["Degree"].sum() == 2 * len(edges)
    gene = nodes["Node"].iloc[0]
    mine = edges[(edges["Source"] == gene) | (edges["Target"] == gene)]
    row = nodes.set_index("Node").loc[gene]
    assert row["Degree"] == len(mine) and row["Mean_Edge_Weight"] == pytest.approx(mine["Edge_Weight"].mean(), abs=1e-5)
    known = (edges["Prior_Score"] >= 0.7) & (edges["Prior_Score"] > 0)
    assert (edges["In_Prior_Graph"] == known.astype(int)).all()
    assert set(nodes["Node"]) == set(edges["Source"]) | set(edges["Target"])


def test_network_labels(model):
    assert export.cytoscape_tables(model, top=3)[0]["Network"].iloc[0] == "population"
    assert export.cytoscape_tables(model, sample="S020", top=3)[0]["Network"].iloc[0] == "sample S020"
    with pytest.raises(ValueError, match="not both"):
        export.cytoscape_tables(model, group="Lung", sample="S020")


def test_filters_reach_the_edges(model):
    edges, _ = export.cytoscape_tables(model, group="Breast", top=None, min_score=2.0, genes=["GENE00", "GENE01", "GENE02", "GENE03"])
    assert len(edges) >= 2 and (edges["Edge_Weight"] >= 2.0).all()
    assert set(edges["Source"]) | set(edges["Target"]) <= {"GENE00", "GENE01", "GENE02", "GENE03"}


def test_the_prior_graph_column_needs_the_threshold(tmp_path):
    folder = tmp_path / "unknown"
    make_run(str(folder), write_config=False)
    edges, _ = export.cytoscape_tables(gidx.gid_model(folder), group="Lung", top=5)
    assert "In_Prior_Graph" not in edges.columns


def test_to_cytoscape_writes_two_files(model, tmp_path):
    edges_path, nodes_path = export.to_cytoscape(model, tmp_path / "deep" / "folder" / "lung", group="Lung", top=8)
    assert edges_path.endswith("lung_edges.csv") and nodes_path.endswith("lung_nodes.csv")
    edges, nodes = export.cytoscape_tables(model, group="Lung", top=8)
    pd.testing.assert_frame_equal(pd.read_csv(edges_path), edges, check_exact=False, check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_csv(nodes_path), nodes, check_exact=False, check_dtype=False)


def test_to_cytoscape_in_the_working_folder(model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = export.to_cytoscape(model, "here", top=3)
    assert all((tmp_path / p).exists() for p in paths)


def test_to_edge_list(model, tmp_path):
    table = export.to_edge_list(model, tmp_path / "out" / "pairs.csv", group="Lung", top=5)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "out" / "pairs.csv"), table, check_exact=False, check_dtype=False)
    export.to_edge_list(model, tmp_path / "pairs.tsv", sample="S020", top=5)
    assert pd.read_csv(tmp_path / "pairs.tsv", sep="\t").shape == (5, 4)
