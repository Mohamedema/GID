"""Statistics on the networks of a GID run: the comparison of two sets of samples and the similarity of groups."""
import warnings

import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.stats import rankdata
from scipy.stats import t as t_dist

LN10 = np.log(10.0)
P_FLOOR = 1e-300                # the smallest p-value reported (the true value can be smaller, neg_log10_p keeps it)
LOG_P_EXACT = -690.0            # the survival function of scipy is used above this ln p, the incomplete beta function below
MEMORY = 2 ** 29                # bytes of the working blocks read from the sample networks
CONFOUNDING_DISTANCE = 0.25     # composition difference between two sets of samples that triggers the warning


def bh_adjust(p):
    """Benjamini-Hochberg adjusted p-values (a missing p-value stays missing and does not count as a test)."""
    p = np.asarray(p, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    n = q.size
    if n:
        order = np.argsort(q, kind="stable")
        ranked = q[order] * n / np.arange(1, n + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        adjusted = np.empty(n)
        adjusted[order] = np.minimum(ranked, 1.0)
        out[ok] = adjusted
    return out


def stream_moments(x, rows, columns=None, max_bytes=MEMORY):
    """Count, mean and sum of squared deviations of the given rows of a samples x pairs matrix, for every column. The
    blocks of rows are combined with the update of Chan, Golub and LeVeque."""
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    width = x.shape[1] if columns is None else len(columns)
    per_row = x.shape[1] * 4 + width * 16                    # one row as read (float32) and its float64 working copies
    size = max(2, int(max_bytes // per_row))
    n = 0
    mean = np.zeros(width)
    m2 = np.zeros(width)
    for start in range(0, rows.size, size):
        block = np.asarray(x[rows[start:start + size]])
        if columns is not None:
            block = block[:, columns]
        block = block.astype(np.float64, copy=False)
        k = block.shape[0]
        block_mean = block.mean(axis=0)
        block_m2 = ((block - block_mean) ** 2).sum(axis=0)
        total = n + k
        delta = block_mean - mean
        mean = mean + delta * (k / total)
        m2 = m2 + block_m2 + delta ** 2 * (n * k / total)
        n = total
    return n, mean, m2


def _log_p_tail(t, df):
    """ln of the two-sided p-value of Student's t from the continued fraction of the incomplete beta function. It is
    used for large |t|, where p is far below the smallest float."""
    a = 0.5 * df
    b = 0.5
    x = df / (df + t * t)
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = np.ones_like(a)
    d = 1.0 - qab * x / qap
    d = 1.0 / np.where(np.abs(d) < tiny, tiny, d)
    h = d.copy()
    active = np.ones(a.shape, dtype=bool)
    for m in range(1, 100_000):
        m2 = 2 * m
        for step_a in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + step_a * d
            c = 1.0 + step_a / c
            d = 1.0 / np.where(np.abs(d) < tiny, tiny, d)
            c = np.where(np.abs(c) < tiny, tiny, c)
            factor = d * c
            h = np.where(active, h * factor, h)
        active &= np.abs(factor - 1.0) > 1e-15
        if not active.any():
            break
    return a * np.log(x) + b * np.log1p(-x) - betaln(a, b) + np.log(h) - np.log(a)


def log_two_sided_p(t, df):
    """Natural logarithm of the two-sided p-value of Student's t, finite however large |t| is (p can be far below 1e-308)."""
    t = np.minimum(np.abs(np.asarray(t, dtype=np.float64)), 1e150)
    df = np.broadcast_to(np.asarray(df, dtype=np.float64), t.shape)
    out = t_dist.logsf(t, df) + np.log(2.0)
    far = ~(out > LOG_P_EXACT)
    if far.any():
        out[far] = _log_p_tail(t[far], df[far])
    return np.minimum(out, 0.0)


def welch(n_a, mean_a, m2_a, n_b, mean_b, m2_b):
    """Welch t-test of two groups from their moments: delta (a - b), t, Satterthwaite d.f. and ln of the two-sided p.
    A pair with no variation in either group has t missing and p of 1."""
    if n_a < 2 or n_b < 2:
        raise ValueError("each group needs at least 2 samples")
    sa = m2_a / (n_a - 1) / n_a
    sb = m2_b / (n_b - 1) / n_b
    var = sa + sb
    delta = mean_a - mean_b
    flat = var <= 0
    safe = np.where(flat, 1.0, var)
    t = delta / np.sqrt(safe)
    denominator = sa ** 2 / (n_a - 1) + sb ** 2 / (n_b - 1)
    df = np.where(denominator > 0, safe ** 2 / np.where(denominator > 0, denominator, 1.0), n_a + n_b - 2.0)
    return delta, np.where(flat, np.nan, t), df, np.where(flat, 0.0, log_two_sided_p(t, df))


def _aligned(model, rows):
    """True when the samples are whole groups (every group they touch is there in full)."""
    labels = model.groups.to_numpy()
    inside = pd.Series(labels[rows]).value_counts()
    total = model.groups.value_counts()
    return bool((inside == total.reindex(inside.index)).all())


def composition_distance(model, rows_a, rows_b):
    """Half the sum of the absolute differences between the group proportions of two sets of samples (0: same mix, 1: disjoint)."""
    pa = pd.Series(model.groups.to_numpy()[rows_a]).value_counts(normalize=True)
    pb = pd.Series(model.groups.to_numpy()[rows_b]).value_counts(normalize=True)
    names = pa.index.union(pb.index)
    return 0.5 * float(np.abs(pa.reindex(names, fill_value=0.0) - pb.reindex(names, fill_value=0.0)).sum())


def _label(spec):
    if isinstance(spec, str):
        return spec
    if isinstance(spec, pd.Series):
        return f"{int(spec.sum())} samples"
    items = list(spec)
    return "+".join(map(str, items)) if len(items) <= 3 else f"{len(items)} items"


def _graph_pairs(model, min_prior):
    """Columns of the pairs that are edges of the graph the model was trained on: prior score >= threshold and above zero."""
    threshold = model.graph_threshold if min_prior is None else float(min_prior)
    if threshold is None:
        raise ValueError("the graph threshold of this run is not known (there is no config.json): give min_prior=")
    ii, jj = model.edge_pairs()
    score = model._adjacency()[ii, jj]
    cols = np.flatnonzero((score >= threshold) & (score > 0))
    if cols.size == 0:
        raise ValueError(f"no pair of the prior network has a score of at least {threshold:g}")
    return cols


def _select_pairs(model, pairs, min_prior, filtered):
    from .model import edge_column
    ii, jj = model.edge_pairs()
    if isinstance(pairs, str):
        if pairs == "prior":
            cols = _graph_pairs(model, min_prior)
        elif pairs == "all":
            if not filtered:
                raise ValueError("pairs='all' tests every pair of genes: give top=, fdr_max= or min_abs_delta= to keep "
                                 "only part of the table")
            return None, ii, jj
        else:
            raise ValueError("pairs is 'prior', 'all' or a list of gene pairs")
        return cols, ii[cols], jj[cols]
    if isinstance(pairs, pd.DataFrame):
        pairs = list(pairs.iloc[:, :2].itertuples(index=False, name=None))
    pairs = [tuple(p) for p in pairs]
    if not pairs:
        raise ValueError("give at least one pair of genes")
    a = model._gene_index([p[0] for p in pairs])
    b = model._gene_index([p[1] for p in pairs])
    if (a == b).any():
        raise ValueError("a pair needs two different genes")
    cols = edge_column(np.minimum(a, b), np.maximum(a, b), model.n_genes)
    _, first = np.unique(cols, return_index=True)
    cols = cols[np.sort(first)]
    return cols, ii[cols], jj[cols]


def compare_groups(model, a, b, pairs="prior", min_prior=None, top=None, fdr_max=None, min_abs_delta=None, max_bytes=MEMORY):
    """Welch t-test, pair by pair, of the scores in one set of samples against another (delta = mean in a - mean in
    b). a and b are a group, a list of groups, a list of sample ids or a boolean Series; pairs is 'prior' (the edges
    of the graph the model was trained on), 'all' or a list of (gene, gene) pairs.

    The sample networks are not independent, so the p-values rank the pairs and are not calibrated probabilities.
    There are no covariates: when a and b cut through the groups, use ``gid.mutations``, which adjusts for the group."""
    rows_a, rows_b = model.samples_of(a), model.samples_of(b)
    shared = np.intersect1d(rows_a, rows_b)
    if shared.size:
        raise ValueError(f"{shared.size} samples are in both sets, for instance {model.samples[int(shared[0])]}")
    if rows_a.size < 2 or rows_b.size < 2:
        raise ValueError(f"each set needs at least 2 samples (got {rows_a.size} and {rows_b.size})")
    for name, value in (("top", top), ("fdr_max", fdr_max), ("min_abs_delta", min_abs_delta)):
        if value is not None and value < 0:
            raise ValueError(f"{name} cannot be negative")
    if top is not None and top < 1:
        raise ValueError("top must be at least 1")
    distance = composition_distance(model, rows_a, rows_b)
    if distance > CONFOUNDING_DISTANCE and not (_aligned(model, rows_a) and _aligned(model, rows_b)):
        warnings.warn(f"the two sets of samples differ in their mix of groups (distance {distance:.2f}): a difference can "
                      "come from the groups and not from what separates the sets; gid.mutations adjusts for the group",
                      stacklevel=2)
    filtered = top is not None or fdr_max is not None or min_abs_delta is not None
    columns, ii, jj = _select_pairs(model, pairs, min_prior, filtered)
    x = model.edge_matrix()
    n_a, mean_a, m2_a = stream_moments(x, rows_a, columns, max_bytes)
    n_b, mean_b, m2_b = stream_moments(x, rows_b, columns, max_bytes)
    delta, t, df, log_p = welch(n_a, mean_a, m2_a, n_b, mean_b, m2_b)
    p = np.maximum(np.exp(log_p), P_FLOOR)
    fdr = bh_adjust(p)
    neg_log10_p = -log_p / LN10
    keep = np.ones(delta.size, dtype=bool)
    if fdr_max is not None:
        keep &= fdr <= fdr_max
    if min_abs_delta is not None:
        keep &= np.abs(delta) >= min_abs_delta
    chosen = np.flatnonzero(keep)
    order = chosen[np.lexsort((-np.abs(delta[chosen]), -neg_log10_p[chosen]))]
    if top is not None:
        order = order[:top]
    names = model._genes_array()
    adj = model._adjacency()
    table = pd.DataFrame({"gene_a": names[ii[order]], "gene_b": names[jj[order]], "mean_a": mean_a[order],
                          "mean_b": mean_b[order], "delta": delta[order], "t": t[order], "df": df[order], "p": p[order],
                          "fdr": fdr[order], "neg_log10_p": neg_log10_p[order],
                          "prior_score": adj[ii[order], jj[order]]}).reset_index(drop=True)
    table.attrs.update(group_a=_label(a), group_b=_label(b), n_a=int(n_a), n_b=int(n_b), tested=int(delta.size),
                       composition_distance=distance)
    return table


def group_edge_means(model, names, columns=None, max_bytes=MEMORY):
    """Mean score of every pair in every group: a (groups, pairs) float32 matrix, from the group networks of the run
    or else from the sample networks."""
    ii, jj = model.edge_pairs()
    if columns is not None:
        ii, jj = ii[columns], jj[columns]
    out = np.empty((len(names), ii.size), dtype=np.float32)
    if model.has_group_networks():
        available, nets = model._group_networks()
        missing = [name for name in names if name not in available]
        if missing:
            raise KeyError(f"the run has no network for the group {missing[0]!r}; its group networks are {available}")
        for k, name in enumerate(names):
            out[k] = np.asarray(nets[available.index(name)])[ii, jj]
        return out
    x = model.edge_matrix()
    labels = model.groups.to_numpy()
    for k, name in enumerate(names):
        _, mean, _ = stream_moments(x, np.flatnonzero(labels == name), columns, max_bytes)
        out[k] = mean
    return out


def pair_variance(model, max_bytes=MEMORY):
    """Variance of the score of every pair over all the samples (one pass over the sample networks)."""
    n, _, m2 = stream_moments(model.edge_matrix(), np.arange(model.n_samples), None, max_bytes)
    return m2 / n


def scaled_pairs(model, top_pct=5.0, max_bytes=MEMORY):
    """Samples x pairs matrix of the pairs in the top top_pct percent of the variance, every pair standardised: the
    matrix of the UMAP of the paper (``gid.embedding``). Returns it with the columns that were kept."""
    if not 0 < top_pct <= 100:
        raise ValueError("top_pct is a percentage between 0 and 100")
    variance = pair_variance(model, max_bytes)
    columns = np.flatnonzero(variance >= np.percentile(variance, 100 - top_pct))
    x = np.asarray(model.edge_matrix()[:, columns], dtype=np.float64)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    return (x - x.mean(axis=0)) / scale, columns


def zscore(m):
    """Every column standardised across the rows (the same formula as gid.resolution)."""
    return (m - m.mean(axis=0)) / (m.std(axis=0) + 1e-8)


def group_similarity(model, groups=None, top_pct=5.0, min_sample_variance=None, max_bytes=MEMORY):
    """Spearman correlation between groups, from the mean score of every pair in every group (a groups x groups
    table). The pairs are the top top_pct percent in the variance of their group means, as in the tissue similarity of
    the paper (``gid.resolution``)."""
    names = model.group_names if groups is None else list(groups)
    unknown = [g for g in names if g not in model.group_names]
    if unknown:
        raise KeyError(f"no group {unknown[0]!r}; the groups are {model.group_names}")
    if len(set(names)) != len(names):
        raise ValueError("a group is listed twice")
    if len(names) < 3:
        raise ValueError("the similarity needs at least 3 groups")
    if min_sample_variance is None and not 0 < top_pct <= 100:
        raise ValueError("top_pct is a percentage between 0 and 100")
    if min_sample_variance is not None:
        columns = np.flatnonzero(pair_variance(model, max_bytes) >= min_sample_variance)
        if columns.size < 2:
            raise ValueError(f"only {columns.size} pairs have a variance of at least {min_sample_variance:g}")
        means = group_edge_means(model, names, columns, max_bytes)
    else:
        everything = group_edge_means(model, names, None, max_bytes)
        variance = np.empty(everything.shape[1])
        for start in range(0, variance.size, 500_000):
            variance[start:start + 500_000] = everything[:, start:start + 500_000].var(axis=0, dtype=np.float64)
        columns = np.flatnonzero(variance >= np.percentile(variance, 100 - top_pct))
        means = everything[:, columns]
        del everything
    ranks = rankdata(zscore(means.astype(np.float64)), axis=1)
    table = pd.DataFrame(np.corrcoef(ranks), index=names, columns=names)
    table.attrs.update(pairs_used=int(columns.size))
    return table
