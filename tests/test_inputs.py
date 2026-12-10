import json

import numpy as np
import pandas as pd
import pytest

from gid.inputs import build_input, clean_names, read_edges, read_table
from gid.preprocess import drop_low_variance, string_scores
from tests.synthetic import write_raw
from tests.user_tables import (CNV, GENES, MRNA, SAMPLES, expected_genes, expected_samples, measured_samples,
                               user_tables)


@pytest.fixture(scope="module")
def tables():
    return user_tables()


def build(tables, **kw):
    layers = kw.pop("layers", {k: tables[k] for k in ("mrna", "protein", "cnv")})
    kw.setdefault("prior", tables["prior"])
    kw.setdefault("low_variance", 0)
    return build_input(layers, **kw)


def test_genes_are_those_of_every_layer_and_the_prior(tables):
    data, report = build(tables, discrete=["cnv"])
    assert data.genes == expected_genes()
    assert report.summary["n_genes"] == len(expected_genes())
    assert data.adj.shape == (len(data.genes), len(data.genes))


def test_samples_need_at_least_two_layers(tables):
    data, report = build(tables, discrete=["cnv"])
    assert list(data.meta.index) == expected_samples(2)
    assert report.summary["n_samples_dropped"] == len(SAMPLES) - len(expected_samples(2))
    data3, _ = build(tables, discrete=["cnv"], min_layers=3)
    assert list(data3.meta.index) == expected_samples(3)
    data1, _ = build(tables, discrete=["cnv"], min_layers=1)
    assert list(data1.meta.index) == expected_samples(1)


def test_a_missing_layer_is_masked_and_every_entry_follows_the_rules(tables):
    """Independent computation of values and mask: min-max over the layer, mean over the kept samples for the gaps."""
    data, _ = build(tables, discrete=["cnv"])
    order = ["mrna", "protein", "cnv"]
    assert data.layers == order and data.discrete == ("cnv",)
    for k, name in enumerate(order):
        full = tables[name].reindex(columns=data.genes)
        if name != "cnv":
            lo, hi = full.min(), full.max()
            full = (full - lo) / (hi - lo).where(hi > lo, 1.0)
        kept = full.reindex(index=data.meta.index)
        mean = kept.mean()
        for s, sid in enumerate(data.meta.index):
            for g, gene in enumerate(data.genes):
                value = kept.loc[sid, gene]
                if np.isnan(value):
                    assert data.mask[s, k, g], (name, sid, gene)
                    assert np.isclose(data.values[s, k, g], mean[gene]), (name, sid, gene)
                else:
                    assert not data.mask[s, k, g], (name, sid, gene)
                    assert np.isclose(data.values[s, k, g], value), (name, sid, gene)
    # a sample without a layer has the whole layer masked
    for s, sid in enumerate(data.meta.index):
        for k, name in enumerate(order):
            if sid not in measured_samples(name):
                assert data.mask[s, k].all()


def test_samples_without_a_layer_get_the_same_vector(tables):
    data, _ = build(tables, discrete=["cnv"])
    k = data.layers.index("protein")
    absent = [s for s, sid in enumerate(data.meta.index) if sid not in measured_samples("protein")]
    assert len(absent) >= 2
    assert np.allclose(data.values[absent[0], k], data.values[absent[1], k])


def test_low_variance_features_are_dropped_before_the_genes_are_intersected(tables):
    data, _ = build(tables, discrete=["cnv"], low_variance=0.25)
    for name in ("mrna", "protein", "cnv"):
        kept = set(drop_low_variance(tables[name], 0.25).columns)
        assert set(data.genes) <= kept, name
    assert set(data.genes) < set(expected_genes())


def test_one_layer_only(tables):
    data, report = build(tables, layers={"mrna": tables["mrna"]})
    assert data.layers == ["mrna"] and data.values.shape[1] == 1
    assert report.summary["min_layers"] == 1
    assert data.n_samples == len(measured_samples("mrna"))


def test_discrete_layer_is_last_and_unscaled(tables):
    layers = {"cnv": tables["cnv"], "mrna": tables["mrna"], "protein": tables["protein"]}
    data, report = build(tables, layers=layers, discrete=["cnv"])
    assert data.layers == ["mrna", "protein", "cnv"]
    assert report.summary["levels"] == [-2.0, -1.0, 0.0, 1.0, 2.0]
    seen = data.values[:, 2, :][~data.mask[:, 2, :]]
    assert set(np.unique(seen)) <= {-2.0, -1.0, 0.0, 1.0, 2.0}


def test_levels_follow_the_calls(tables):
    cnv = tables["cnv"].clip(-1, 1)
    _, report = build(tables, layers={"mrna": tables["mrna"], "cnv": cnv}, discrete=["cnv"])
    assert report.summary["levels"] == [-1.0, 0.0, 1.0]


def test_a_continuous_layer_cannot_be_discrete(tables):
    with pytest.raises(ValueError, match="whole numbers"):
        build(tables, discrete=["mrna"])
    with pytest.raises(ValueError, match="not among the levels"):
        build(tables, discrete=["cnv"], levels=[-1, 0, 1])
    with pytest.raises(ValueError, match="not among the layers"):
        build(tables, discrete=["methylation"])


def test_the_report_suggests_discrete_for_integer_calls(tables):
    _, report = build(tables)
    assert any("discrete=['cnv']" in n for n in report.notes)
    _, report = build(tables, discrete=["cnv"])
    assert not any("discrete=" in n for n in report.notes)


def test_genes_in_rows_are_recognised(tables):
    straight, _ = build(tables, discrete=["cnv"])
    flipped = {k: tables[k].T for k in ("mrna", "protein", "cnv")}
    data, report = build(tables, layers=flipped, discrete=["cnv"])
    assert data.genes == straight.genes and list(data.meta.index) == list(straight.meta.index)
    assert np.allclose(data.values, straight.values)
    assert report.layers.loc["mrna", "orientation"] == "samples in columns"


def test_a_wrong_orientation_is_reported(tables):
    with pytest.raises(ValueError, match="looks transposed"):
        build(tables, layers={"mrna": tables["mrna"].T}, orientation="samples_in_rows")
    with pytest.raises(ValueError, match="orientation must be"):
        build(tables, orientation="rows")


def test_depmap_names_and_duplicates(tables):
    mrna = tables["mrna"].copy()
    mrna.columns = [f"{g} ({i})" for i, g in enumerate(mrna.columns)]
    mrna["GENE001"] = 5.0                      # a duplicate of the cleaned 'GENE001 (1)'
    data, report = build(tables, layers={"mrna": mrna, "protein": tables["protein"]})
    assert "GENE005" in data.genes and not any("(" in g for g in data.genes)
    assert report.layers.loc["mrna", "duplicate_features_removed"] == 1
    assert clean_names([" TP53 (7157) ", np.nan, "A1BG"]) == ["TP53", "", "A1BG"]


def test_ids_that_are_not_gene_symbols_stop_early(tables):
    ens = tables["mrna"].copy()
    ens.columns = [f"ENSG{i:011d}" for i in range(ens.shape[1])]
    with pytest.raises(ValueError, match="gene symbols"):
        build(tables, layers={"mrna": ens, "protein": tables["protein"]})


def test_text_tables_are_refused(tables):
    text = pd.DataFrame({g: ["a", "b", "c"] for g in GENES[:5]}, index=SAMPLES[:3])
    with pytest.raises(ValueError, match="not numbers"):
        build(tables, layers={"mrna": text, "protein": tables["protein"]})


def test_files_are_read_whatever_the_separator(tmp_path, tables):
    tables["mrna"].to_csv(tmp_path / "a.csv")
    tables["mrna"].to_csv(tmp_path / "b.tsv", sep="\t")
    tables["mrna"].to_csv(tmp_path / "c.txt")                    # commas in a .txt
    tables["mrna"].to_csv(tmp_path / "d.csv.gz")
    tables["mrna"].to_excel(tmp_path / "e.xlsx")
    tables["mrna"].to_csv(tmp_path / "f.dat", sep=";")
    for name in ("a.csv", "b.tsv", "c.txt", "d.csv.gz", "e.xlsx", "f.dat"):
        t = read_table(tmp_path / name)
        assert t.shape == tables["mrna"].shape, name
        assert np.allclose(t.to_numpy(), tables["mrna"].to_numpy(), equal_nan=True), name


def test_a_gene_listed_in_one_column_of_the_prior_is_still_in_the_prior(tables):
    edges = tables["prior"]
    only_second = set(edges["gene_b"]) - set(edges["gene_a"])
    only_first = set(edges["gene_a"]) - set(edges["gene_b"])
    assert only_second and only_first                          # the table lists every pair once
    data, _ = build(tables, discrete=["cnv"])
    assert (only_second | only_first) & set(expected_genes()) <= set(data.genes)


def test_adjacency_is_scaled_symmetric_and_has_no_diagonal(tables):
    data, _ = build(tables, discrete=["cnv"])
    a = data.adj
    assert np.allclose(a, a.T) and np.allclose(np.diag(a), 0)
    assert a.min() >= 0 and a.max() == 1.0
    edges = tables["prior"]
    inside = edges[edges.gene_a.isin(data.genes) & edges.gene_b.isin(data.genes)]
    lo, hi = inside.score.min(), inside.score.max()
    pos = {g: i for i, g in enumerate(data.genes)}
    row = inside.iloc[3]
    assert np.isclose(a[pos[row.gene_a], pos[row.gene_b]], (row.score - lo) / (hi - lo))


def test_string_files_as_prior(tmp_path):
    info = write_raw(tmp_path)
    genes = info["string_known"]
    rng = np.random.default_rng(3)
    layers = {n: pd.DataFrame(rng.normal(size=(20, len(genes))), index=[f"X{i}" for i in range(20)], columns=genes)
              for n in ("a", "b")}
    links, names = tmp_path / "9606.protein.links.v12.0.txt", tmp_path / "9606.protein.info.v12.0.txt"
    data, report = build_input(layers, string_links=links, string_info=names, low_variance=0)
    assert data.genes == sorted(genes)
    assert np.allclose(data.adj, string_scores(links, names, data.genes))
    assert report.summary["prior"] == "STRING"


def test_prior_is_required_and_needs_columns(tables):
    with pytest.raises(ValueError, match="give the prior network"):
        build_input({"mrna": tables["mrna"]})
    with pytest.raises(ValueError, match="score"):
        read_edges(pd.DataFrame({"gene_a": ["A"], "gene_b": ["B"]}))


def test_a_prior_without_edges_between_the_genes(tables):
    lonely = pd.DataFrame({"gene_a": ["GENE005", "GENE006"], "gene_b": ["GENE006", "GENE007"], "score": [0.5, 0.5]})
    with pytest.raises(ValueError, match="no edge with a different score"):
        build(tables, prior=lonely, discrete=["cnv"])


def test_group_labels(tables, tmp_path):
    data, _ = build(tables, discrete=["cnv"])
    assert set(data.meta["tissue"]) == {"all samples"}
    data, report = build(tables, discrete=["cnv"], groups=tables["groups"])
    assert list(data.meta["tissue"]) == [tables["groups"][s] for s in data.meta.index]
    assert report.summary["n_groups"] == 3
    table = pd.DataFrame({"subtype": tables["groups"], "age": range(len(SAMPLES))})
    table.to_csv(tmp_path / "meta.csv")
    data, _ = build(tables, discrete=["cnv"], groups=str(tmp_path / "meta.csv"), group_column="subtype")
    assert list(data.meta["tissue"]) == [tables["groups"][s] for s in data.meta.index]
    assert "age" in data.meta.columns
    with pytest.raises(ValueError, match="group_column"):
        build(tables, discrete=["cnv"], groups=table)
    with pytest.raises(ValueError, match="no column"):
        build(tables, discrete=["cnv"], groups=table, group_column="tissue")


def test_samples_without_a_label_are_called_unlabelled(tables):
    partial = tables["groups"].drop(["S010", "S011"])
    data, report = build(tables, discrete=["cnv"], groups=partial)
    assert (data.meta.loc[["S010", "S011"], "tissue"] == "unlabelled").all()
    assert any("no group label" in w for w in report.warnings)


def test_no_shared_gene(tables):
    other = tables["protein"].copy()
    other.columns = [f"OTHER{i}" for i in range(other.shape[1])]
    prior = tables["prior"].copy()
    extra = pd.DataFrame({"gene_a": [c for c in other.columns[:5]], "gene_b": [c for c in other.columns[5:10]], "score": 0.5})
    with pytest.raises(ValueError, match="no gene is shared"):
        build_input({"mrna": tables["mrna"], "protein": other}, prior=pd.concat([prior, extra]), low_variance=0)


def test_no_sample_in_enough_layers(tables):
    a = tables["mrna"].iloc[:10]
    b = tables["protein"].iloc[-10:]
    with pytest.raises(ValueError, match="no sample is measured"):
        build_input({"mrna": a, "protein": b}, prior=tables["prior"], low_variance=0)


def test_argument_checks(tables):
    with pytest.raises(ValueError, match="at least one layer"):
        build_input({}, prior=tables["prior"])
    with pytest.raises(ValueError, match="min_layers"):
        build(tables, min_layers=4)
    with pytest.raises(ValueError, match="low_variance"):
        build(tables, low_variance=1.2)


def test_report_tables_agree_with_the_data(tables):
    data, report = build(tables, discrete=["cnv"], groups=tables["groups"])
    s, layers = report.summary, report.layers
    assert sum(s["samples_by_n_layers"].values()) == data.n_samples
    for name in ("mrna", "protein", "cnv"):
        assert layers.loc[name, "samples_measured"] + layers.loc[name, "samples_imputed"] == data.n_samples
        assert layers.loc[name, "samples_measured"] == len(measured_samples(name) & set(data.meta.index))
    kept = report.samples[report.samples["kept"]]
    assert list(kept.index) == list(data.meta.index)
    assert (kept[["mrna", "protein", "cnv"]].sum(axis=1) == kept["n_layers"]).all()
    genes = report.genes
    assert genes[genes["kept"]].index.tolist() == data.genes
    assert "absent from protein" in genes.loc["GENE000", "reason"]
    assert genes.loc["GENE052", "reason"] == "not in the prior"
    assert genes.loc["GENE058", "reason"] == "absent from mrna; absent from cnv; not in the prior"
    # the layer that cuts the gene set most: the protein layer starts at gene 4
    assert layers.loc["protein", "genes_if_left_out"] > s["n_genes"]
    text = report.text()
    assert "kept, imputed" in text and "protein" in text and str(data.n_genes) in text


def test_sample_ids_written_differently_are_flagged(tables):
    lower = tables["protein"].copy()
    lower.index = [i.lower().replace("s", "x") for i in lower.index]
    with pytest.raises(ValueError, match="no sample is measured|too few"):
        build_input({"mrna": tables["mrna"], "protein": lower}, prior=tables["prior"], low_variance=0)
    half = tables["protein"].copy()
    half.index = [i if k % 2 == 0 else i.lower() for k, i in enumerate(half.index)]
    _, report = build_input({"mrna": tables["mrna"], "protein": half}, prior=tables["prior"], low_variance=0)
    assert any("written the same way" in w for w in report.warnings)


def test_report_is_saved(tables, tmp_path):
    _, report = build(tables, discrete=["cnv"], groups=tables["groups"])
    report.save(tmp_path / "rep")
    for name in ("layers.csv", "samples.csv", "genes.csv", "summary.json", "report.txt"):
        assert (tmp_path / "rep" / name).exists(), name
    summary = json.loads((tmp_path / "rep" / "summary.json").read_text())
    assert summary["n_genes"] == len(expected_genes())
    assert pd.read_csv(tmp_path / "rep" / "genes.csv", index_col=0).shape[0] > len(expected_genes())
