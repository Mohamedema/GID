"""GID on your own data: from omic tables to sample specific association networks."""
import json
import os
import shutil
import time
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import __version__
from .inputs import LOW_VARIANCE, build_input
from .train import Config

MODEL_OPTIONS = ("hidden_dim", "latent_dim", "dropout", "graph_threshold")
TRAIN_OPTIONS = ("epochs", "batch_size", "lr", "weight_decay", "seed")
GIB = 1024 ** 3


def _free_space(path):
    path = os.path.abspath(path)
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    return shutil.disk_usage(path).free


def _physical_memory():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def sample_network_bytes(n_samples, n_genes):
    """Size of sample_networks.npy: the upper triangle of every sample's network as 32 bit floats."""
    return int(n_samples) * (int(n_genes) * (int(n_genes) - 1) // 2) * 4


class GID:
    """Entry point of the model, in the order of MOFA's: set_data, set_prior, options, check, run."""

    def __init__(self, out=None, verbose=True):
        self.out = out
        self.verbose = verbose
        self.cfg = Config()
        self.device = "auto"
        self.data = None
        self.report = None
        self.history = None
        self.model = None
        self.timings = {}
        self._data_args = None
        self._prior_args = None
        self._tensors = None

    def _say(self, *args):
        if self.verbose:
            print(*args, flush=True)

    def set_data(self, layers, groups=None, group_column=None, discrete=(), orientation="auto", min_layers=None,
                 low_variance=LOW_VARIANCE, levels=None):
        """The omic tables, one per layer. See gid.inputs.build_input for the meaning of the arguments."""
        self._data_args = dict(layers=dict(layers), groups=groups, group_column=group_column, discrete=discrete,
                               orientation=orientation, min_layers=min_layers, low_variance=low_variance, levels=levels)
        self.data = self.report = None
        return self

    def set_prior(self, edges=None, string_links=None, string_info=None):
        """The prior network: an edge list (gene_a, gene_b, score) or the two STRING files."""
        self._prior_args = dict(prior=edges, string_links=string_links, string_info=string_info)
        self.data = self.report = None
        return self

    def set_model_options(self, **options):
        """hidden_dim, latent_dim, dropout, graph_threshold. The defaults are those of the paper (Table 1)."""
        self._update(options, MODEL_OPTIONS)
        return self

    def set_train_options(self, device=None, **options):
        """epochs, batch_size, lr, weight_decay, seed and device ('auto', 'cpu' or 'cuda'). Defaults: Table 1."""
        self._update(options, TRAIN_OPTIONS)
        if device is not None:
            self.device = device
        return self

    def _update(self, options, allowed):
        for key, value in options.items():
            if key not in allowed:
                raise TypeError(f"unknown option {key!r}; choose from {', '.join(allowed)}")
            if value is not None:
                setattr(self.cfg, key, type(getattr(self.cfg, key))(value))

    def check(self):
        """Read the tables, keep what the model can use and return the InputReport (also printed)."""
        if self._data_args is None:
            raise RuntimeError("call set_data first")
        if self._prior_args is None:
            raise RuntimeError("call set_prior first")
        self.data, self.report = build_input(**self._data_args, **self._prior_args)
        if self.data.discrete:
            self.cfg.cnv_levels = tuple(self.report.summary["levels"])
        self._say(self.report.text())
        return self.report

    def _resolve_device(self):
        import torch
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def _folder(self, out=None):
        out = out or self.out
        if out is None:
            raise RuntimeError("give the output folder: GID(out=...) or run(out=...)")
        self.out = out
        os.makedirs(out, exist_ok=True)
        return out

    def build(self, out=None):
        """Check the input if that has not been done and write it to <out>/data."""
        out = self._folder(out)
        if self.data is None:
            self.check()
        n, g = self.data.n_samples, self.data.n_genes
        need = sample_network_bytes(n, g)
        free = _free_space(out)
        if need > 0.95 * free:
            raise RuntimeError(f"the sample networks need {need / GIB:.1f} GiB ({n:,} samples x {g:,} genes) but only "
                               f"{free / GIB:.1f} GiB are free in {out}; use fewer genes (a larger low_variance) or "
                               "another disk")
        self._say(f"sample networks: {need / GIB:.2f} GiB on disk ({n:,} samples x {g:,} genes)")
        self.data.save(os.path.join(out, "data"))
        self.report.save(os.path.join(out, "input_report"))
        return self.data

    def _graph_and_features(self):
        """Node features, mask, graph and the number of continuous columns; computed once per data and threshold."""
        key = (id(self.data), self.cfg.graph_threshold)
        if self._tensors is not None and self._tensors[0] == key:
            return self._tensors[1]
        from .graph import build_graph, graph_summary
        from .train import n_continuous_columns, node_features
        feats, miss = node_features(self.data.values, self.data.mask, self.data.layers, self.data.discrete)
        edge_index, edge_weight = build_graph(self.data.adj, self.cfg.graph_threshold)
        info = graph_summary(self.data.adj, self.cfg.graph_threshold)
        n_cont = n_continuous_columns(self.data.layers, self.data.n_samples, self.data.discrete)
        self._say(f"graph: {info['pairs_kept']:,} of {info['pairs']:,} gene pairs have a prior score of at least "
                  f"{self.cfg.graph_threshold:g} (density {info['density']:.4f})")
        if info["pairs_kept"] == 0:
            raise RuntimeError(f"no gene pair has a prior score of at least {self.cfg.graph_threshold:g}: lower "
                               "graph_threshold with set_model_options")
        self._tensors = (key, (feats, miss, edge_index, edge_weight, n_cont))
        return self._tensors[1]

    def train(self, out=None, resume=True):
        """Train the autoencoder. With resume, a model.pt of the same data in the folder is loaded instead."""
        from .train import fit, load_model, save_model
        out = self._folder(out)
        if self.data is None or not os.path.exists(os.path.join(out, "data", "values.npy")):
            self.build(out)
        device = self._resolve_device()
        feats, miss, edge_index, edge_weight, n_cont = self._graph_and_features()
        path = os.path.join(out, "model.pt")
        if resume and os.path.exists(path):
            model, cfg, ck = load_model(path, device=device)
            if ck["layers"] == self.data.layers and ck["n_samples"] == self.data.n_samples \
                    and asdict(cfg) == asdict(self.cfg):
                self._say(f"model.pt of the same data and options found in {out}: training is skipped")
                self.model, self.history = model, ck["history"]
                return self.model
            self._say("model.pt in the folder belongs to other data or options: the model is trained again")
        self._say(f"training on {device}: {self.cfg.epochs} epochs, {self.data.n_genes:,} genes, "
                  f"{len(self.data.layers)} layers x {self.data.n_samples:,} samples")
        t0 = time.time()
        sink = None if self.verbose else open(os.devnull, "w")
        try:
            with redirect_stdout(sink) if sink else nullcontext():
                self.model, self.history = fit(feats, miss, edge_index, edge_weight, n_cont, self.cfg, device=device)
        finally:
            if sink:
                sink.close()
        self.timings["train_seconds"] = round(time.time() - t0, 1)
        save_model(path, self.model, self.cfg, self.history, self.data.layers, self.data.n_samples)
        with open(os.path.join(out, "training_loss.csv"), "w") as fh:
            fh.write("epoch,loss\n")
            fh.writelines(f"{i + 1},{v:.6f}\n" for i, v in enumerate(self.history))
        with open(os.path.join(out, "config.json"), "w") as fh:
            json.dump({**asdict(self.cfg), "cnv_levels": list(self.cfg.cnv_levels)}, fh, indent=2)
        return self.model

    def infer(self, out=None, group_networks=True):
        """Population, sample and group networks and the pooled sample embeddings, written to the folder."""
        from .data import EdgeMatrix
        from .infer import population_network, sample_networks, tissue_networks
        from .pooling import pooled_embeddings
        out = self._folder(out)
        if self.model is None:
            self.train(out)
        device = self._resolve_device()
        model = self.model.to(device)
        feats, _, edge_index, edge_weight, _ = self._graph_and_features()
        feats, edge_index, edge_weight = feats.to(device), edge_index.to(device), edge_weight.to(device)
        t0 = time.time()
        _, pop = population_network(model, feats, edge_index, edge_weight)
        np.save(os.path.join(out, "population_network.npy"), pop.astype(np.float32))
        emb = pooled_embeddings(model, feats, edge_index, edge_weight, len(self.data.layers))
        np.save(os.path.join(out, "sample_embeddings.npy"), emb.astype(np.float32))
        store = EdgeMatrix.create(os.path.join(out, "sample_networks.npy"), self.data.n_samples, self.data.n_genes)
        sink = None if self.verbose else open(os.devnull, "w")
        try:
            with redirect_stdout(sink) if sink else nullcontext():
                sample_networks(model, feats, edge_index, edge_weight, self.data.n_samples, len(self.data.layers), store)
        finally:
            if sink:
                sink.close()
        if group_networks:
            groups = self.data.meta["tissue"].to_numpy()
            n_groups, g = len(set(groups)), self.data.n_genes
            need = n_groups * g * g * 4
            memory = _physical_memory()
            if memory and need > 0.5 * memory:
                self._say(f"WARNING: the {n_groups} group networks need {need / GIB:.1f} GiB of memory; "
                          "use infer(group_networks=False) to skip them")
            names, nets = tissue_networks(store, groups)
            np.save(os.path.join(out, "tissue_networks.npy"), nets)
            pd.Series(names).to_csv(os.path.join(out, "tissue_names.txt"), index=False, header=False)
        self.timings["infer_seconds"] = round(time.time() - t0, 1)
        return out

    def run(self, out=None, resume=True, group_networks=True):
        """Check the input, train the model, infer the networks and write the manifest (run.json)."""
        out = self._folder(out)
        self.build(out)
        self.train(out, resume=resume)
        self.infer(out, group_networks=group_networks)
        self.write_manifest(out)
        self._say(f"done: {out}")
        return out

    def write_manifest(self, out=None):
        import torch
        out = self._folder(out)
        manifest = dict(
            gid_version=__version__, torch_version=torch.__version__, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            device=self._resolve_device(), n_samples=self.data.n_samples, n_genes=self.data.n_genes,
            layers=self.data.layers, discrete=list(self.data.discrete), groups=sorted(set(self.data.meta["tissue"])),
            config={**asdict(self.cfg), "cnv_levels": list(self.cfg.cnv_levels)}, timings=self.timings,
            input=self.report.summary if self.report else None,
            files=sorted({f for f in os.listdir(out) if not f.startswith(".")} | {"run.json"}))
        with open(os.path.join(out, "run.json"), "w") as fh:
            json.dump(manifest, fh, indent=2, default=float)
        return manifest
