"""Simulated multi omics data: you choose the number of samples, of omics and of features, and every omic has the same
features."""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import LAYERS

DISCRETE_LAYER = "cnv"
LAYER_NOISE = (0.8, 1.0, 1.2, 1.1, 1.0)
MIN_FEATURES, MIN_PER_GROUP = 20, 3
LEVEL_ON, LEVEL_OFF = 1.6, -0.3
PRIOR_INSIDE, PRIOR_OUTSIDE = 0.5, 3.0
LINEAGE = 0.3
MAX_ON_SHARE = 0.4                              # the groups where a module is on hold less than this share of the samples


def omic_names(n_omics):
    """mrna, protein, crispr, methylation, cnv, omic6, omic7, ..."""
    return [LAYERS[k] if k < len(LAYERS) else f"omic{k + 1}" for k in range(n_omics)]


def group_names(n_groups):
    return [chr(65 + k) if k < 26 else str(k + 1) for k in range(n_groups)]


def _integer(value, name, low):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
        raise ValueError(f"{name} must be a whole number of at least {low}, not {value!r}")
    return int(value)


def _number(value, name, low, high=None, low_open=False, high_open=True):
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and np.isfinite(value)
    ok = ok and (value > low if low_open else value >= low)
    ok = ok and (high is None or (value < high if high_open else value <= high))
    if not ok:
        text = f"above {low}" if low_open else f"at least {low}"
        if high is not None:
            text += f" and {'below' if high_open else 'at most'} {high}"
        raise ValueError(f"{name} must be a number {text}, not {value!r}")
    return float(value)


def group_sizes(n_samples, n_groups):
    """Unequal group sizes, like the tissues of a cell line panel: the first group is twice as large as the last."""
    weights = np.linspace(2.0, 1.0, n_groups)
    sizes = np.maximum(MIN_PER_GROUP, np.floor(n_samples * weights / weights.sum()).astype(int))
    while sizes.sum() > n_samples:
        sizes[np.argmax(sizes)] -= 1
    while sizes.sum() < n_samples:
        sizes[np.argmin(sizes)] += 1
    return sizes


@dataclass
class Truth:
    """What was planted: the module of every feature and the groups in which each module is switched on."""
    modules: pd.Series
    on: pd.DataFrame

    def module_pairs(self, genes=None):
        """Every pair of the genes in the order of numpy.triu_indices, with the module that both genes share (-1 when
        they share none)."""
        genes = list(self.modules.index if genes is None else genes)
        module = self.modules.reindex(genes).fillna(-1).to_numpy().astype(int)
        i, j = np.triu_indices(len(genes), 1)
        names = np.asarray(genes, dtype=object)
        shared = np.where((module[i] >= 0) & (module[i] == module[j]), module[i], -1)
        return pd.DataFrame({"gene_a": names[i], "gene_b": names[j], "module": shared})

    def differential_pairs(self, group_a, group_b, genes=None):
        """module_pairs with 'differential' (the pair should differ between the two groups) and 'expected_sign' (1 for
        a higher score in group_a, -1 for a higher score in group_b, 0 for no difference)."""
        for g in (group_a, group_b):
            if g not in self.on.columns:
                raise KeyError(f"unknown group {g!r}; the groups are {list(self.on.columns)}")
        genes = list(self.modules.index if genes is None else genes)
        pairs = self.module_pairs(genes)
        module = self.modules.reindex(genes).fillna(-1).to_numpy().astype(int)
        i, j = np.triu_indices(len(genes), 1)

        def both_on(group):
            on = self.on[group].to_numpy()
            gene_on = np.where(module >= 0, on[np.clip(module, 0, None)], False)
            return gene_on[i] & gene_on[j]

        in_a, in_b = both_on(group_a), both_on(group_b)
        pairs["differential"] = in_a != in_b
        pairs["expected_sign"] = np.where(in_a & ~in_b, 1, np.where(in_b & ~in_a, -1, 0))
        return pairs


@dataclass
class Simulation:
    layers: dict
    samples: pd.DataFrame
    prior: pd.DataFrame
    truth: Truth
    discrete: list
    params: dict

    GROUP_COLUMN = "group"

    @property
    def groups(self):
        return self.samples[self.GROUP_COLUMN]

    @property
    def features(self):
        return list(next(iter(self.layers.values())).columns)

    def __str__(self):
        p = self.params
        sizes = self.groups.value_counts().reindex([f"Group {g}" for g in group_names(p["n_groups"])])
        counts = self.samples["n_omics"].value_counts()
        full = int(counts.get(p["n_omics"], 0))
        n_modules = int(self.truth.modules.max()) + 1
        size = int((self.truth.modules >= 0).sum() // n_modules)
        omics = ", ".join(f"{n} (discrete calls)" if n in self.discrete else n for n in self.layers)
        rows = [f"Simulation: {p['n_samples']} samples, {p['n_omics']} omics, {p['n_features']} features in each omic, "
                f"{p['n_groups']} groups (seed {p['seed']})",
                f"omics     {omics}",
                "groups    " + ", ".join(f"{g} ({n})" for g, n in sizes.items()),
                f"measured  {full} samples in all {p['n_omics']} omics, {p['n_samples'] - full} samples in only some of them",
                f"missing   {p['missing']:.0%} of the values of every continuous omic",
                f"planted   {n_modules} modules of {size} features, each switched on in one or two groups; "
                f"{len(self.prior):,} prior edges"]
        return "\n".join(rows)

    def __repr__(self):
        p = self.params
        return f"Simulation({p['n_samples']} samples, {p['n_omics']} omics, {p['n_features']} features)"

    def save(self, folder):
        """Write one table per omic, samples.csv, prior.tsv and truth/; returns the paths in a dict."""
        os.makedirs(folder, exist_ok=True)
        files = {"layers": {}, "samples": os.path.join(folder, "samples.csv"), "prior": os.path.join(folder, "prior.tsv"),
                 "truth": os.path.join(folder, "truth")}
        for name, table in self.layers.items():
            files["layers"][name] = os.path.join(folder, f"{name}.csv")
            table.rename_axis("sample_id").to_csv(files["layers"][name])
        self.samples.rename_axis("sample_id").to_csv(files["samples"])
        self.prior.to_csv(files["prior"], sep="\t", index=False)
        os.makedirs(files["truth"], exist_ok=True)
        self.truth.modules.rename("module").rename_axis("feature").to_csv(os.path.join(files["truth"], "modules.csv"))
        self.truth.on.rename_axis("module").to_csv(os.path.join(files["truth"], "modules_on.csv"))
        return files

    def command_line(self, files, low_variance=None):
        """The arguments of 'gid check' and 'gid run' for the files written by save()."""
        parts = [f"--layer {name}={path}" for name, path in files["layers"].items()]
        if self.discrete:
            parts.append("--discrete " + " ".join(self.discrete))
        parts.append(f"--groups {files['samples']} --group-column {self.GROUP_COLUMN} --prior {files['prior']}")
        if low_variance is not None:
            parts.append(f"--low-variance {low_variance:g}")
        return " ".join(parts)


def simulate(n_samples=150, n_omics=5, n_features=200, n_groups=5, signal=1.0, noise=1.0, partial=0.2, missing=0.02,
             seed=42):
    """Multi omics data with a planted structure: the same arguments and seed give the same data."""
    n_samples, n_omics = _integer(n_samples, "n_samples", 2), _integer(n_omics, "n_omics", 2)
    n_features, n_groups = _integer(n_features, "n_features", MIN_FEATURES), _integer(n_groups, "n_groups", 2)
    signal, noise = _number(signal, "signal", 0), _number(noise, "noise", 0, low_open=True)
    partial, missing = _number(partial, "partial", 0, 1, high_open=False), _number(missing, "missing", 0, 0.5)
    if n_samples < MIN_PER_GROUP * n_groups:
        raise ValueError(f"n_samples must be at least {MIN_PER_GROUP} per group ({MIN_PER_GROUP * n_groups} for "
                         f"{n_groups} groups), not {n_samples}")
    rng = np.random.default_rng(seed)
    n, f, k = n_samples, n_features, n_omics
    omics = omic_names(k)

    features = [f"GENE{i + 1:0{max(3, len(str(f)))}d}" for i in range(f)]
    sample_ids = np.array([f"S{i + 1:0{max(3, len(str(n)))}d}" for i in range(n)])
    labels = [f"Group {g}" for g in group_names(n_groups)]
    group_of = rng.permutation(np.repeat(np.arange(n_groups), group_sizes(n, n_groups)))   # sample order is not by group

    n_modules = max(2, round(f / 25))
    size = max(5, round(0.5 * f / n_modules))
    module = np.full(f, -1)
    module[rng.permutation(f)[:n_modules * size]] = np.repeat(np.arange(n_modules), size)
    member = module >= 0
    share = np.bincount(group_of, minlength=n_groups) / n
    small = np.flatnonzero(share < MAX_ON_SHARE)
    if small.size == 0:                                                             # tiny study: use the smallest group
        small = np.array([np.argmin(share)])
    on = np.zeros((n_modules, n_groups), dtype=bool)
    for m in range(n_modules):
        on[m, small[m % small.size]] = True
        wanted, extra = rng.random() < 0.5, rng.integers(n_groups)                  # both are always drawn
        if wanted and not on[m, extra] and share[on[m]].sum() + share[extra] < MAX_ON_SHARE:
            on[m, extra] = True
    activity = np.where(on, LEVEL_ON * signal, LEVEL_OFF * signal)
    z = activity[:, group_of].T + rng.normal(0, 0.8, size=(n, n_modules))           # sample x module
    z_gene = z[:, np.clip(module, 0, None)]                                         # sample x feature (unused where no module)
    lineage = rng.normal(0, 1, size=(n_groups, f))

    values = {}
    for idx, name in enumerate(omics):
        if name == DISCRETE_LAYER:
            latent = np.where(member, 0.45, 0.0) * z_gene + 0.12 * signal * lineage[group_of] \
                     + rng.normal(0, 0.7 * noise, size=(n, f))
            values[name] = (np.clip(np.round(latent), -2, 2) + 0.0).astype(int)
            continue
        load = np.where(member, rng.uniform(0.7, 1.3, f), 0.0)
        spread = rng.uniform(0.6, 1.2, f) * LAYER_NOISE[idx % len(LAYER_NOISE)] * noise
        x = z_gene * load + LINEAGE * signal * lineage[group_of] + rng.normal(size=(n, f)) * spread
        x = rng.uniform(2, 8, f) + rng.uniform(0.5, 1.5, f) * x
        values[name] = np.where(rng.random((n, f)) < missing, np.nan, x)

    measured = np.ones((n, k), dtype=bool)
    if k > 2 and partial > 0:
        for s in rng.choice(n, int(round(partial * n)), replace=False):
            keep = rng.choice(k, rng.integers(2, k), replace=False)
            measured[s] = False
            measured[s, keep] = True
    layers = {name: pd.DataFrame(values[name][measured[:, idx]], index=sample_ids[measured[:, idx]], columns=features)
              for idx, name in enumerate(omics)}
    samples = pd.DataFrame({Simulation.GROUP_COLUMN: np.asarray(labels)[group_of], "n_omics": measured.sum(axis=1)},
                           index=pd.Index(sample_ids, name="sample_id"))

    i, j = np.triu_indices(f, 1)
    inside = (module[i] >= 0) & (module[i] == module[j])
    keep = rng.random(i.size) < np.where(inside, PRIOR_INSIDE, min(0.02, PRIOR_OUTSIDE / f))
    u = rng.random(int(keep.sum()))
    edges = {(a, b): s for a, b, s in zip(i[keep], j[keep], np.where(inside[keep], 0.55 + 0.45 * u, 0.1 + 0.8 * u))}
    degree = np.bincount(np.concatenate([i[keep], j[keep]]), minlength=f)
    for a in np.flatnonzero(degree == 0):
        b = int(rng.choice(np.delete(np.arange(f), a)))
        edges.setdefault((min(a, b), max(a, b)), float(0.1 + 0.8 * rng.random()))
    prior = pd.DataFrame([(features[a], features[b], round(float(s), 4)) for (a, b), s in sorted(edges.items())],
                         columns=["gene_a", "gene_b", "score"])

    truth = Truth(modules=pd.Series(module, index=features, name="module"),
                  on=pd.DataFrame(on, columns=labels, index=pd.RangeIndex(n_modules, name="module")))
    params = dict(n_samples=n, n_omics=k, n_features=f, n_groups=n_groups, signal=signal, noise=noise, partial=partial,
                  missing=missing, seed=seed)
    return Simulation(layers=layers, samples=samples, prior=prior, truth=truth,
                      discrete=[DISCRETE_LAYER] if DISCRETE_LAYER in omics else [], params=params)
