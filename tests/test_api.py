"""GID on user tables: the entry point, the command line, and the discrete-layer handling it relies on."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from gid import GID, cli, infer, train
from gid.data import OmicsData, default_discrete, load_omics
from gid.train import n_continuous_columns, node_features, scale_layers
from tests.user_tables import SAMPLES, user_tables

MODEL = dict(hidden_dim=16, latent_dim=8, graph_threshold=0.5)
SMALL = {**MODEL, "batch_size": 8}


@pytest.fixture(scope="module")
def tables():
    return user_tables(seed=4)


def make_model(tables, out, verbose=False, epochs=2, **extra):
    model = GID(out=out, verbose=verbose)
    model.set_data({k: tables[k] for k in ("mrna", "protein", "cnv")}, groups=tables["groups"], discrete=["cnv"],
                   low_variance=0.1, **extra)
    model.set_prior(edges=tables["prior"])
    model.set_model_options(**MODEL)
    model.set_train_options(epochs=epochs, batch_size=8, device="cpu")
    return model


@pytest.fixture(scope="module")
def finished(tables, tmp_path_factory):
    out = tmp_path_factory.mktemp("gid") / "run"
    model = make_model(tables, out)
    model.run()
    return model, out


def test_run_writes_everything_the_other_modules_read(finished):
    model, out = finished
    for name in ("model.pt", "training_loss.csv", "population_network.npy", "sample_networks.npy", "tissue_networks.npy",
                 "tissue_names.txt", "sample_embeddings.npy", "config.json", "run.json", "data/values.npy",
                 "data/mask.npy", "data/adjacency.npy", "data/genes.txt", "data/samples.csv", "data/layers.json",
                 "input_report/report.txt"):
        assert (out / name).exists(), name
    data = load_omics(out / "data")
    n, g = data.n_samples, data.n_genes
    assert np.load(out / "sample_networks.npy", mmap_mode="r").shape == (n, g * (g - 1) // 2)
    assert np.load(out / "population_network.npy").shape == (g, g)
    assert np.load(out / "sample_embeddings.npy").shape == (n, SMALL["latent_dim"])
    assert np.load(out / "tissue_networks.npy").shape == (3, g, g)
    assert (out / "tissue_names.txt").read_text().split() == ["Breast", "Lung", "Skin"]
    manifest = json.loads((out / "run.json").read_text())
    assert manifest["n_samples"] == n and manifest["layers"] == ["mrna", "protein", "cnv"]
    assert manifest["config"]["hidden_dim"] == 16 and manifest["input"]["n_genes"] == g


def test_the_entry_point_gives_the_same_networks_as_the_step_modules(finished, tmp_path, monkeypatch):
    """GID(...).run() is a wrapper: train and infer on its data folder with its config give the same networks."""
    model, out = finished
    steps = tmp_path / "steps"
    for module, args in ((train, ["--data", out / "data", "--out", steps, "--config", out / "config.json"]),
                         (infer, ["--data", out / "data", "--model", steps / "model.pt", "--out", steps])):
        monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
        module.main()
    # processors and thread counts round differently, which moves a network by about 0.1 percent of its largest value;
    # another option moves it by 20 percent or more
    for name in ("population_network.npy", "sample_networks.npy", "tissue_networks.npy"):
        a, b = np.load(out / name), np.load(steps / name)
        assert np.abs(a - b).max() < 0.05 * np.abs(a).max(), name


def test_the_discrete_layer_is_scored_with_its_own_levels(tables, tmp_path):
    cnv = tables["cnv"].clip(-1, 1)
    model = GID(out=tmp_path / "r", verbose=False)
    model.set_data({"mrna": tables["mrna"], "cnv": cnv}, discrete=["cnv"], low_variance=0.1).set_prior(edges=tables["prior"])
    model.set_model_options(**MODEL).set_train_options(epochs=1, batch_size=8, device="cpu")
    model.check()
    assert model.cfg.cnv_levels == (-1.0, 0.0, 1.0)
    model.run()
    assert json.loads((tmp_path / "r" / "config.json").read_text())["cnv_levels"] == [-1.0, 0.0, 1.0]


def test_resume_skips_training_of_the_same_data_and_options(tables, finished, capsys):
    model, out = finished
    again = make_model(tables, out, verbose=True)
    again.run()
    assert "training is skipped" in capsys.readouterr().out
    assert again.history == model.history
    other = make_model(tables, out, verbose=True, epochs=3)
    other.train()
    assert "trained again" in capsys.readouterr().out
    assert len(other.history) == 3


def test_options_are_checked(tables, tmp_path):
    model = GID(out=tmp_path / "x", verbose=False)
    with pytest.raises(TypeError, match="unknown option"):
        model.set_model_options(layers=3)
    with pytest.raises(TypeError, match="unknown option"):
        model.set_train_options(device="cpu", epoch=3)
    with pytest.raises(RuntimeError, match="set_data"):
        model.check()
    model.set_data({"mrna": tables["mrna"]})
    with pytest.raises(RuntimeError, match="set_prior"):
        model.check()
    model.set_model_options(hidden_dim=None)                  # None leaves the default
    assert model.cfg.hidden_dim == 400 and model.cfg.latent_dim == 190 and model.cfg.epochs == 1000


def test_the_defaults_are_those_of_the_paper():
    cfg = GID().cfg
    assert (cfg.hidden_dim, cfg.latent_dim, cfg.batch_size, cfg.epochs, cfg.seed, cfg.graph_threshold) == \
        (400, 190, 32, 1000, 42, 0.7)
    assert cfg.lr == 0.0006562883581637201 and cfg.dropout == 0.1518412589191374


def test_not_enough_disk_stops_before_training(tables, tmp_path, monkeypatch):
    import gid.api
    monkeypatch.setattr(gid.api, "_free_space", lambda path: 10)
    model = make_model(tables, tmp_path / "full")
    with pytest.raises(RuntimeError, match="GiB"):
        model.run()


def test_group_networks_can_be_skipped(tables, tmp_path):
    out = tmp_path / "nogroups"
    make_model(tables, out, epochs=1).run(group_networks=False)
    assert not (out / "tissue_networks.npy").exists() and (out / "sample_networks.npy").exists()


def test_a_quiet_model_prints_nothing(tables, tmp_path, capsys):
    make_model(tables, tmp_path / "quiet", epochs=1).run()
    assert capsys.readouterr().out == ""


def test_no_prior_edge_at_the_threshold(tables, tmp_path):
    model = make_model(tables, tmp_path / "hi")
    model.set_model_options(graph_threshold=1.5)
    with pytest.raises(RuntimeError, match="graph_threshold"):
        model.run()


def test_legacy_data_keep_their_discrete_layer_and_file_format(tmp_path):
    values = np.zeros((4, 5, 3))
    meta = pd.DataFrame({"tissue": list("aabb")}, index=list("wxyz"))
    data = OmicsData(values, values.astype(bool), ["A", "B", "C"], meta, np.zeros((3, 3)))
    assert data.discrete == ("cnv",) == default_discrete(data.layers)
    data.save(tmp_path / "legacy")
    assert json.loads((tmp_path / "legacy" / "layers.json").read_text()) == data.layers      # still the plain list
    assert load_omics(tmp_path / "legacy").discrete == ("cnv",)


def test_other_discrete_layers_are_saved_and_loaded(tmp_path):
    values = np.zeros((4, 3, 3))
    meta = pd.DataFrame({"tissue": list("aabb")}, index=list("wxyz"))
    data = OmicsData(values, values.astype(bool), ["A", "B", "C"], meta, np.zeros((3, 3)), ["rna", "prot", "gistic"], ["gistic"])
    data.save(tmp_path / "d")
    back = load_omics(tmp_path / "d")
    assert back.layers == ["rna", "prot", "gistic"] and back.discrete == ("gistic",)
    assert back.select_layers(["rna", "gistic"]).discrete == ("gistic",)
    assert back.select_layers(["rna", "prot"]).discrete == ()
    with pytest.raises(ValueError, match="not among"):
        OmicsData(values, values.astype(bool), ["A", "B", "C"], meta, np.zeros((3, 3)), ["a", "b", "c"], ["z"])


def test_scaling_and_column_counts_follow_the_discrete_list():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(10, 3, 4)) * 5 + 2
    by_name = scale_layers(x, ["rna", "prot", "gistic"], discrete=("gistic",))
    assert np.allclose(by_name[:, 2], x[:, 2])
    assert np.allclose(by_name[:, :2].mean(axis=0), 0, atol=1e-9)
    assert np.allclose(scale_layers(x, ["mrna", "protein", "cnv"])[:, 2], x[:, 2])           # default: 'cnv'
    assert n_continuous_columns(["rna", "prot", "gistic"], 10, ("gistic",)) == 20
    assert n_continuous_columns(["mrna", "cnv"], 10) == 10
    assert n_continuous_columns(["cnv"], 10) == 0 and n_continuous_columns(["mrna"], 10) == 10
    with pytest.raises(ValueError, match="must come last"):
        n_continuous_columns(["gistic", "rna"], 10, ("gistic",))
    feats, miss = node_features(x, np.zeros_like(x, dtype=bool), ["rna", "prot", "gistic"], ("gistic",))
    assert feats.shape == (4, 30) and miss.shape == (4, 30)


def write_files(tables, folder):
    tables["mrna"].to_csv(folder / "mrna.csv")
    tables["protein"].T.to_csv(folder / "protein.tsv", sep="\t")
    tables["cnv"].to_csv(folder / "cnv.csv")
    tables["prior"].to_csv(folder / "prior.tsv", sep="\t", index=False)
    pd.DataFrame({"tissue": tables["groups"]}).to_csv(folder / "samples.csv")


def args_for(folder):
    return ["--layer", f"mrna={folder / 'mrna.csv'}", "--layer", f"protein={folder / 'protein.tsv'}",
            "--layer", f"cnv={folder / 'cnv.csv'}", "--discrete", "cnv", "--prior", str(folder / "prior.tsv"),
            "--groups", str(folder / "samples.csv"), "--group-column", "tissue", "--low-variance", "0.1"]


def test_command_line_check_run_and_info(tables, tmp_path, capsys):
    write_files(tables, tmp_path)
    assert cli.main(["check", *args_for(tmp_path), "--out", str(tmp_path / "chk")]) == 0
    out = capsys.readouterr().out
    assert "GID input check" in out and "kept, imputed" in out
    assert (tmp_path / "chk" / "input_report" / "report.txt").exists()

    run = tmp_path / "run"
    assert cli.main(["run", *args_for(tmp_path), "--out", str(run), "--hidden-dim", "16", "--latent-dim", "8",
                     "--batch-size", "8", "--graph-threshold", "0.5", "--epochs", "2", "--device", "cpu"]) == 0
    capsys.readouterr()
    assert (run / "sample_networks.npy").exists() and (run / "run.json").exists()

    assert cli.main(["info", str(run)]) == 0
    info = capsys.readouterr().out
    assert "layers: mrna, protein, cnv" in info and "hidden_dim=16" in info


def test_command_line_config_file(tables, tmp_path, capsys):
    write_files(tables, tmp_path)
    (tmp_path / "small.json").write_text(json.dumps({**SMALL, "epochs": 1, "seed": 7}))
    run = tmp_path / "run_config"
    assert cli.main(["run", *args_for(tmp_path), "--out", str(run), "--config", str(tmp_path / "small.json"),
                     "--device", "cpu"]) == 0
    config = json.loads((run / "config.json").read_text())
    assert config["hidden_dim"] == 16 and config["seed"] == 7 and config["epochs"] == 1
    (tmp_path / "bad.json").write_text(json.dumps({"hidden": 3}))
    assert cli.main(["run", *args_for(tmp_path), "--out", str(tmp_path / "x"), "--config", str(tmp_path / "bad.json")]) == 2


def test_command_line_errors_are_one_line(tables, tmp_path, capsys):
    write_files(tables, tmp_path)
    assert cli.main(["check", "--prior", str(tmp_path / "prior.tsv")]) == 2
    assert "gid: error: give at least one --layer" in capsys.readouterr().err
    assert cli.main(["check", "--layer", "mrna", "--prior", str(tmp_path / "prior.tsv")]) == 2
    assert "NAME=FILE" in capsys.readouterr().err
    assert cli.main(["check", "--layer", f"mrna={tmp_path / 'mrna.csv'}", "--layer", f"mrna={tmp_path / 'mrna.csv'}",
                     "--prior", str(tmp_path / "prior.tsv")]) == 2
    assert "given twice" in capsys.readouterr().err
    assert cli.main(["check", "--layer", f"mrna={tmp_path / 'nothing.csv'}", "--prior", str(tmp_path / "prior.tsv")]) == 2
    assert cli.main(["check", "--layer", f"mrna={tmp_path / 'mrna.csv'}"]) == 2
    assert "give the prior network" in capsys.readouterr().err
    assert cli.main(["info", str(tmp_path)]) == 2
