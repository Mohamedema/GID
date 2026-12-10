"""The results of a GID run as one object. The sample networks stay on disk and are read as needed."""
import json
import os

import numpy as np
import pandas as pd

GROUP_LABEL = "tissue"          # the column of samples.csv that holds the group of each sample
UNLABELLED = "unlabelled"


def upper_index(n_genes):
    """Gene pairs (i < j) in the order of the columns of sample_networks.npy."""
    return np.triu_indices(n_genes, 1)


def edge_column(i, j, n_genes):
    """Column of the pair (i, j), i < j, in the upper-triangle layout of sample_networks.npy."""
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    return i * n_genes - i * (i + 1) // 2 + (j - i - 1)


def _lines(path):
    with open(path) as fh:
        return [line.strip() for line in fh if line.strip()]


def _names(path):
    """One name per line, as written by pandas (a name with a comma or a quote is quoted in the file)."""
    table = pd.read_csv(path, header=None, dtype=str, keep_default_na=False, skip_blank_lines=True)
    return table[0].tolist()


def _read_samples(path):
    """The sample table with the ids exactly as written (not turned into numbers), empty cells missing, other text kept."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    ids = table.iloc[:, 0].astype(str).to_numpy()
    table = table.iloc[:, 1:].copy()
    table.index = pd.Index(ids)
    for name in table.columns:
        column = table[name].where(table[name] != "", np.nan)
        if name == GROUP_LABEL:                                  # group labels stay text, also when they look like numbers
            table[name] = column
            continue
        try:
            table[name] = pd.to_numeric(column)
        except (ValueError, TypeError):
            table[name] = column
    return table


def _require(path, what):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: {what}")
    return path


def _find_data(path, data):
    if data is not None:
        data = os.fspath(data)
        if not os.path.isdir(data):
            raise FileNotFoundError(f"{data} is not a folder: give the folder written by gid.preprocess (or 'gid run')")
        return data
    for candidate in (os.path.join(path, "data"), path):
        if os.path.exists(os.path.join(candidate, "genes.txt")):
            return candidate
    raise FileNotFoundError(f"no input found in {path} or {os.path.join(path, 'data')}: runs of the separate steps keep "
                            "the input elsewhere, pass it as data=<folder written by gid.preprocess>")


class GIDModel:
    """A finished GID run: ``gidx.gid_model(folder)``."""

    def __init__(self, path, data=None):
        self.path = os.fspath(path)
        if not os.path.isdir(self.path):
            raise FileNotFoundError(f"{self.path} is not a folder: give the folder written by 'gid run'")
        self.data_path = _find_data(self.path, data)
        self.genes = _lines(_require(os.path.join(self.data_path, "genes.txt"), "the gene list of the input"))
        self.meta = _read_samples(_require(os.path.join(self.data_path, "samples.csv"), "the sample table of the input"))
        if GROUP_LABEL not in self.meta.columns:
            self.meta[GROUP_LABEL] = "all samples"
        self.meta[GROUP_LABEL] = self.meta[GROUP_LABEL].fillna(UNLABELLED).astype(str)
        self.samples = list(self.meta.index)
        if len(set(self.genes)) != len(self.genes):
            raise ValueError("the gene list holds duplicated names")
        if len(set(self.samples)) != len(self.samples):
            raise ValueError("the sample table holds duplicated sample ids")
        self.layers, self.discrete = self._read_layers()
        self.manifest = self._read_json("run.json")
        self.config = self._read_json("config.json") or (self.manifest or {}).get("config") or {}
        self._pos = {g: k for k, g in enumerate(self.genes)}
        self._sample_pos = {s: k for k, s in enumerate(self.samples)}
        self._cache = {}
        n_edges = self.n_genes * (self.n_genes - 1) // 2
        networks = os.path.join(self.path, "sample_networks.npy")
        if os.path.exists(networks):
            shape = np.load(networks, mmap_mode="r").shape
            if shape != (self.n_samples, n_edges):
                raise ValueError(f"sample_networks.npy has the shape {shape} but the input holds {self.n_samples} samples "
                                 f"and {self.n_genes} genes ({n_edges} pairs): is data= the input of this run?")

    def _read_json(self, name):
        path = os.path.join(self.path, name)
        if not os.path.exists(path):
            return None
        with open(path) as fh:
            return json.load(fh)

    def _read_layers(self):
        path = os.path.join(self.data_path, "layers.json")
        if not os.path.exists(path):
            return None, ()
        with open(path) as fh:
            content = json.load(fh)
        if isinstance(content, dict):
            return list(content["layers"]), tuple(content.get("discrete") or ())
        layers = list(content)
        return layers, tuple(n for n in layers if n == "cnv")

    @property
    def n_genes(self):
        return len(self.genes)

    @property
    def n_samples(self):
        return len(self.samples)

    @property
    def n_pairs(self):
        return self.n_genes * (self.n_genes - 1) // 2

    @property
    def groups(self):
        """Group label of every sample (a Series indexed by sample id)."""
        return self.meta[GROUP_LABEL]

    @property
    def group_names(self):
        return sorted(set(self.groups))

    @property
    def n_groups(self):
        return len(self.group_names)

    @property
    def graph_threshold(self):
        """Score of the prior network above which a pair was an edge of the graph the model was trained on (None if unknown)."""
        value = self.config.get("graph_threshold")
        return None if value is None else float(value)

    def has_sample_networks(self):
        return os.path.exists(os.path.join(self.path, "sample_networks.npy"))

    def has_group_networks(self):
        return (os.path.exists(os.path.join(self.path, "tissue_networks.npy"))
                and os.path.exists(os.path.join(self.path, "tissue_names.txt")))

    def __repr__(self):
        layers = f", {len(self.layers)} layers ({', '.join(self.layers)})" if self.layers else ""
        return (f"GID model {self.path}: {self.n_samples:,} samples, {self.n_genes:,} genes{layers}, "
                f"{self.n_groups} groups")

    def get_group_sizes(self):
        return self.groups.value_counts().sort_index()

    def get_data_overview(self):
        """Samples x layers table, True where the layer was measured (False: imputed and masked in the loss)."""
        mask = np.load(_require(os.path.join(self.data_path, "mask.npy"), "the mask of the input"), mmap_mode="r")
        measured = ~np.asarray(mask).all(axis=2)
        columns = self.layers if self.layers else list(range(measured.shape[1]))
        return pd.DataFrame(measured, index=self.samples, columns=columns)

    def get_training_loss(self):
        path = _require(os.path.join(self.path, "training_loss.csv"), "the loss curve written by training")
        table = pd.read_csv(path)
        return pd.Series(table["loss"].to_numpy(), index=table["epoch"].to_numpy(), name="loss")

    def get_embeddings(self):
        """Pooled sample embeddings (samples x latent dimensions)."""
        emb = np.load(_require(os.path.join(self.path, "sample_embeddings.npy"),
                               "the pooled embeddings (written by 'gid run'; for the steps use gid.pooling)"))
        if emb.shape[0] != self.n_samples:
            raise ValueError(f"sample_embeddings.npy holds {emb.shape[0]} samples but the input holds {self.n_samples}")
        return pd.DataFrame(emb, index=self.samples, columns=[f"dim{k + 1}" for k in range(emb.shape[1])])

    def _genes_array(self):
        if "genes" not in self._cache:
            self._cache["genes"] = np.asarray(self.genes, dtype=object)
        return self._cache["genes"]

    def edge_pairs(self):
        """Gene positions (i, j), i < j, of the columns of the sample network matrix (two int32 arrays)."""
        if "pairs" not in self._cache:
            ii, jj = upper_index(self.n_genes)
            self._cache["pairs"] = (ii.astype(np.int32), jj.astype(np.int32))
        return self._cache["pairs"]

    def edge_matrix(self):
        """Samples x pairs matrix of the sample networks (float32, read from disk as needed, read only)."""
        if "x" not in self._cache:
            path = _require(os.path.join(self.path, "sample_networks.npy"),
                            "the sample networks (infer was not run, or the run was cut)")
            self._cache["x"] = np.load(path, mmap_mode="r")
        return self._cache["x"]

    def _population(self):
        if "population" not in self._cache:
            self._cache["population"] = np.load(
                _require(os.path.join(self.path, "population_network.npy"), "the population network"))
        return self._cache["population"]

    def _group_networks(self):
        if "groups" not in self._cache:
            nets = np.load(_require(os.path.join(self.path, "tissue_networks.npy"),
                                    "the group networks (run with group networks, not --no-group-networks)"), mmap_mode="r")
            names = _names(_require(os.path.join(self.path, "tissue_names.txt"), "the names of the group networks"))
            if nets.shape[0] != len(names):
                raise ValueError(f"tissue_networks.npy holds {nets.shape[0]} networks but tissue_names.txt {len(names)} names")
            self._cache["groups"] = (names, nets)
        return self._cache["groups"]

    def _adjacency(self):
        if "adj" not in self._cache:
            self._cache["adj"] = np.load(_require(os.path.join(self.data_path, "adjacency.npy"), "the prior network"))
        return self._cache["adj"]

    def get_adjacency(self):
        """The prior network among the genes of the model, scaled to [0, 1] (genes x genes)."""
        return self._frame(self._adjacency())

    def _frame(self, matrix):
        return pd.DataFrame(np.array(matrix), index=self.genes, columns=self.genes)

    def get_population_network(self):
        """Cosine similarity of the gene embeddings, all samples together (genes x genes)."""
        return self._frame(self._population())

    def get_group_network(self, group):
        """Mean of the sample networks of a group (genes x genes, diagonal 1)."""
        names, nets = self._group_networks()
        if group not in names:
            raise KeyError(f"no group {group!r}; the groups are {names}")
        return self._frame(nets[names.index(group)])

    def get_sample_network(self, sample):
        """Network of one sample (genes x genes, diagonal 1)."""
        row = self._sample_row(sample)
        m = np.eye(self.n_genes, dtype=np.float32)
        ii, jj = self.edge_pairs()
        v = np.asarray(self.edge_matrix()[row])
        m[ii, jj] = v
        m[jj, ii] = v
        return self._frame(m)

    def _sample_row(self, sample):
        try:
            return self._sample_pos[str(sample)]
        except KeyError:
            raise KeyError(f"no sample {sample!r}; the first samples are {self.samples[:3]}") from None

    def _gene_index(self, genes):
        missing = [g for g in genes if g not in self._pos]
        if missing:
            raise KeyError(f"genes not in the model: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        return np.array([self._pos[g] for g in genes], dtype=np.int64)

    @staticmethod
    def _one_network(group, sample):
        if group is not None and sample is not None:
            raise ValueError("give a group or a sample, not both (neither means the population network)")

    def _group_index(self, group):
        names, nets = self._group_networks()
        if group not in names:
            raise KeyError(f"no group {group!r}; the groups are {names}")
        return nets, names.index(group)

    def _upper_vector(self, group=None, sample=None):
        """Scores of all pairs i < j, in the column order, for the population, a group or a sample."""
        self._one_network(group, sample)
        ii, jj = self.edge_pairs()
        if sample is not None:
            return np.asarray(self.edge_matrix()[self._sample_row(sample)], dtype=np.float32)
        if group is not None:
            nets, k = self._group_index(group)
            return np.asarray(nets[k])[ii, jj]
        return self._population()[ii, jj]

    def get_edges(self, group=None, sample=None, top=None, min_score=None, genes=None):
        """Gene pairs of one network (the population network unless group or sample is given) with their score and
        prior score, best first. top, min_score and genes restrict the pairs."""
        if top is not None and top < 1:
            raise ValueError("top must be at least 1")
        scores = self._upper_vector(group, sample)
        ii, jj = self.edge_pairs()
        keep = np.ones(scores.shape[0], dtype=bool)
        if genes is not None:
            inside = np.zeros(self.n_genes, dtype=bool)
            inside[self._gene_index(list(genes))] = True
            keep &= inside[ii] & inside[jj]
        if min_score is not None:
            keep &= scores >= min_score
        chosen = np.flatnonzero(keep)
        if top is not None and chosen.size > top:
            chosen = chosen[np.argpartition(-scores[chosen], top - 1)[:top]]
        chosen = chosen[np.argsort(-scores[chosen], kind="stable")]
        adj = self._adjacency()
        names = self._genes_array()
        return pd.DataFrame({"gene_a": names[ii[chosen]], "gene_b": names[jj[chosen]], "score": scores[chosen],
                             "prior_score": adj[ii[chosen], jj[chosen]]}).reset_index(drop=True)

    def get_neighbours(self, gene, group=None, sample=None, top=20):
        """The genes most associated with a gene in one network, with the prior score of each pair."""
        self._one_network(group, sample)
        if top < 1:
            raise ValueError("top must be at least 1")
        i = int(self._gene_index([gene])[0])
        others = np.delete(np.arange(self.n_genes), i)
        if sample is not None:
            cols = edge_column(np.minimum(i, others), np.maximum(i, others), self.n_genes)
            scores = np.asarray(self.edge_matrix()[self._sample_row(sample)])[cols]
        elif group is not None:
            nets, k = self._group_index(group)
            scores = np.asarray(nets[k])[i, others]
        else:
            scores = self._population()[i, others]
        adj = self._adjacency()
        order = np.argsort(-scores, kind="stable")[:top]
        return pd.DataFrame({"gene": self._genes_array()[others[order]], "score": scores[order],
                             "prior_score": adj[i, others[order]]}).reset_index(drop=True)

    def get_edge_scores(self, pairs, with_group=False):
        """Score of gene pairs in every sample: a table of samples x pairs (columns 'A--B'). pairs is a list of (gene,
        gene) or a table with the genes in its first two columns."""
        if isinstance(pairs, pd.DataFrame):
            pairs = list(pairs.iloc[:, :2].itertuples(index=False, name=None))
        pairs = [tuple(p) for p in pairs]
        if not pairs:
            raise ValueError("give at least one pair of genes")
        a = self._gene_index([p[0] for p in pairs])
        b = self._gene_index([p[1] for p in pairs])
        if (a == b).any():
            raise ValueError("a pair needs two different genes")
        cols = edge_column(np.minimum(a, b), np.maximum(a, b), self.n_genes)
        order = np.argsort(cols, kind="stable")
        x = self.edge_matrix()
        out = np.empty((self.n_samples, len(cols)), dtype=np.float32)
        out[:, order] = np.asarray(x[:, cols[order]])
        table = pd.DataFrame(out, index=self.samples, columns=[f"{p[0]}--{p[1]}" for p in pairs])
        if with_group:
            table.insert(0, "group", self.groups.to_numpy())
        return table

    def samples_of(self, spec):
        """Row numbers of the samples named by spec: a group, a list of groups, a list of sample ids or a boolean
        Series. A name that is both a group and a sample id means the group."""
        if isinstance(spec, pd.Series) and spec.dtype == bool:
            if not set(spec.index) <= set(self.samples):
                raise KeyError("the boolean Series must be indexed by sample id")
            return np.array(sorted(self._sample_pos[s] for s in spec.index[spec]), dtype=np.int64)
        items = [spec] if isinstance(spec, str) else list(spec)
        if not items:
            raise ValueError("no samples were given")
        names = self.group_names
        if all(i in names for i in items):
            return np.flatnonzero(self.groups.isin(items).to_numpy())
        if all(str(i) in self._sample_pos for i in items):
            return np.array(sorted(self._sample_pos[str(i)] for i in items), dtype=np.int64)
        unknown = [i for i in items if i not in names and str(i) not in self._sample_pos]
        if unknown:
            raise KeyError(f"{unknown[:5]} are neither groups nor samples; the groups are {names[:10]}")
        raise ValueError("give groups or sample ids, not a mix of both")

    def compare_groups(self, a, b, **options):
        """Welch test of every pair of a set of gene pairs between two sets of samples; see gidx.stats.compare_groups."""
        from . import stats
        return stats.compare_groups(self, a, b, **options)

    def group_similarity(self, **options):
        """Spearman correlation between the groups; see gidx.stats.group_similarity."""
        from . import stats
        return stats.group_similarity(self, **options)

    def close(self):
        self._cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def gid_model(path, data=None):
    """Open the folder written by ``gid run`` (``data=`` is the input folder when the steps were run one by one)."""
    return GIDModel(path, data=data)
