"""A small GID run folder written with numpy only, in the layout of ``gid run``, with a known structure.

genes GENE00..: every group raises four pairs of its own genes by 3 (three of them are in the prior graph)
samples S000..: four groups; every 7th sample has no protein layer
the pair (n_genes - 6, n_genes - 5) is in the graph and has the same score in every sample
"""
import json
import os

import numpy as np
import pandas as pd

GROUPS = ("Breast", "Lung", "Blood", "Colon")
SIZES = (14, 12, 10, 8)
LAYERS = ("mrna", "protein", "cnv")
THRESHOLD = 0.7


def make_run(folder, sizes=SIZES, groups=GROUPS, n_genes=36, seed=0, layers=LAYERS, write_groups=True,
             write_config=True, write_networks=True, group_names_text=None):
    """Write the folder and return a dict with the arrays that went into it."""
    rng = np.random.default_rng(seed)
    n = int(sum(sizes))
    genes = [f"GENE{k:02d}" for k in range(n_genes)]
    samples = [f"S{k:03d}" for k in range(n)]
    labels = np.repeat(np.asarray(groups, dtype=object), sizes)
    ii, jj = np.triu_indices(n_genes, 1)
    n_edges = ii.size

    # prior network: symmetric, zero diagonal, about 40% of the pairs without evidence
    adj = np.triu(rng.uniform(0, 1, (n_genes, n_genes)), 1)
    adj[rng.uniform(size=adj.shape) < 0.4] = 0
    adj = np.triu(adj, 1)
    # signal pairs: group g raises four pairs of its own genes (8g .. 8g+4), three in the graph and one outside it
    assert 8 * (len(groups) - 1) + 4 < n_genes - 6, "too many groups for this number of genes"
    signal = {}
    for g, name in enumerate(groups):
        pairs = [(8 * g + k, 8 * g + k + 1) for k in range(4)]
        signal[name] = pairs
        for k, (a, b) in enumerate(pairs):
            adj[a, b] = 0.9 if k < 3 else 0.1
    flat = (n_genes - 6, n_genes - 5)                                    # a pair in the graph that never varies
    adj[flat] = 0.95
    adj = (adj + adj.T).astype(np.float32)

    column = lambda a, b: a * n_genes - a * (a + 1) // 2 + (b - a - 1)
    x = rng.normal(0.2, 0.6, (n, n_edges)).astype(np.float32)
    for name, pairs in signal.items():
        rows = np.flatnonzero(labels == name)
        for a, b in pairs:
            x[rows, column(a, b)] += 3.0
    x[:, column(*flat)] = 0.5

    mask = np.zeros((n, len(layers), n_genes), dtype=bool)
    mask[np.arange(0, n, 7), 1, :] = True                                # no protein layer in every 7th sample
    values = rng.normal(size=(n, len(layers), n_genes))

    names = list(dict.fromkeys(labels.tolist())) if group_names_text is None else group_names_text
    sorted_names = sorted(set(labels.tolist()))
    nets = np.zeros((len(sorted_names), n_genes, n_genes), dtype=np.float32)
    for t, name in enumerate(sorted_names):
        mean = x[labels == name].astype(np.float64).mean(axis=0)
        nets[t][ii, jj] = mean
        nets[t][jj, ii] = mean
        nets[t][np.arange(n_genes), np.arange(n_genes)] = 1.0
    population = rng.uniform(-0.2, 1.0, (n_genes, n_genes)).astype(np.float32)
    population = 0.5 * (population + population.T)
    centres = rng.normal(0, 2.0, (len(sorted_names), 8))
    embeddings = (centres[[sorted_names.index(l) for l in labels]] + rng.normal(0, 0.5, (n, 8))).astype(np.float32)

    os.makedirs(os.path.join(folder, "data"), exist_ok=True)
    data = os.path.join(folder, "data")
    np.save(os.path.join(data, "values.npy"), values)
    np.save(os.path.join(data, "mask.npy"), mask)
    np.save(os.path.join(data, "adjacency.npy"), adj)
    with open(os.path.join(data, "genes.txt"), "w") as fh:
        fh.write("\n".join(genes) + "\n")
    pd.DataFrame({"tissue": labels}, index=pd.Index(samples)).to_csv(os.path.join(data, "samples.csv"))
    with open(os.path.join(data, "layers.json"), "w") as fh:
        json.dump(list(layers), fh)
    with open(os.path.join(folder, "training_loss.csv"), "w") as fh:
        fh.write("epoch,loss\n")
        fh.writelines(f"{e + 1},{3.0 / (e + 1) + 0.1:.6f}\n" for e in range(20))
    np.save(os.path.join(folder, "population_network.npy"), population)
    np.save(os.path.join(folder, "sample_embeddings.npy"), embeddings)
    if write_networks:
        np.save(os.path.join(folder, "sample_networks.npy"), x)
    if write_groups:
        np.save(os.path.join(folder, "tissue_networks.npy"), nets)
        pd.Series(sorted_names if group_names_text is None else group_names_text).to_csv(
            os.path.join(folder, "tissue_names.txt"), index=False, header=False)
    if write_config:
        with open(os.path.join(folder, "config.json"), "w") as fh:
            json.dump({"hidden_dim": 16, "latent_dim": 8, "graph_threshold": THRESHOLD}, fh)
    return dict(genes=genes, samples=samples, labels=labels, x=x, adj=adj, mask=mask, population=population,
                embeddings=embeddings, nets=nets, group_names=sorted_names, signal=signal, flat=flat, ii=ii, jj=jj,
                column=column)
