"""Small omic tables in the layout of a user's files, with a known gene and sample structure (for gid.inputs)."""
import numpy as np
import pandas as pd

N_GENES, N_SAMPLES = 60, 40
GENES = [f"GENE{i:03d}" for i in range(N_GENES)]
SAMPLES = [f"S{i:03d}" for i in range(N_SAMPLES)]
GROUPS = {s: ["Lung", "Breast", "Skin"][i % 3] for i, s in enumerate(SAMPLES)}

# which samples and genes each layer holds
MRNA = (range(0, 36), range(0, 55))
PROTEIN = (range(10, 40), range(4, 60))
CNV = (range(5, 35), range(0, 58))
PRIOR_GENES = range(0, 50)


def _values(rng, rows, cols, nan=0.03):
    scale = np.linspace(0.5, 3.0, len(cols))
    x = rng.normal(size=(len(rows), len(cols))) * scale
    x[rng.random(x.shape) < nan] = np.nan
    return x


def user_tables(seed=0):
    """Returns dict(mrna, protein, cnv, prior, groups); every layer as samples x genes."""
    rng = np.random.default_rng(seed)

    def table(spec):
        rows, cols = [SAMPLES[i] for i in spec[0]], [GENES[j] for j in spec[1]]
        return pd.DataFrame(_values(rng, rows, cols), index=rows, columns=cols)

    mrna, protein = table(MRNA), table(PROTEIN)
    rows, cols = [SAMPLES[i] for i in CNV[0]], [GENES[j] for j in CNV[1]]
    calls = rng.integers(-2, 3, size=(len(rows), len(cols))).astype(float)
    calls[rng.random(calls.shape) < 0.03] = np.nan
    calls[:, 0] = 0.0                      # a constant gene
    cnv = pd.DataFrame(calls, index=rows, columns=cols)

    edges = [(GENES[i], GENES[j], float(rng.uniform(0.2, 1.0)))
             for i in PRIOR_GENES for j in PRIOR_GENES if i < j and rng.random() < 0.3]
    prior = pd.DataFrame(edges, columns=["gene_a", "gene_b", "score"])
    groups = pd.Series(GROUPS, name="tissue")
    return dict(mrna=mrna, protein=protein, cnv=cnv, prior=prior, groups=groups)


def measured_samples(layer):
    spec = dict(mrna=MRNA, protein=PROTEIN, cnv=CNV)[layer]
    return {SAMPLES[i] for i in spec[0]}


def expected_genes():
    """Genes in every layer and in the prior (variance filter off): rows 4 to 49."""
    return sorted(GENES[j] for j in set(MRNA[1]) & set(PROTEIN[1]) & set(CNV[1]) & set(PRIOR_GENES))


def expected_samples(min_layers=2):
    count = {s: sum(s in measured_samples(n) for n in ("mrna", "protein", "cnv")) for s in SAMPLES}
    return sorted(s for s, c in count.items() if c >= min_layers)
