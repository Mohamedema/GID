"""Plots of a GID run. Every function takes the model first and returns the matplotlib Axes it drew on."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

MEASURED = "#2b5c8a"
IMPUTED = "#e3e3e3"
INK = "#444444"


def _axes(ax, figsize):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def group_colours(names):
    """One colour per group, assigned in alphabetical order so that it does not depend on which groups are drawn."""
    names = sorted(names)
    cycle = [c for name in ("tab10", "tab20b", "tab20c") for c in plt.get_cmap(name).colors]
    return {name: cycle[k % len(cycle)] for k, name in enumerate(names)}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax


def data_overview(model, ax=None):
    """Which layers were measured in which samples (dark) and which were imputed and masked (light), samples by group."""
    overview = model.get_data_overview()
    labels = model.groups.to_numpy()
    pattern = overview.to_numpy().astype(int)
    codes = np.unique(labels, return_inverse=True)[1]
    order = np.lexsort([-pattern[:, k] for k in range(pattern.shape[1] - 1, -1, -1)] + [codes])   # group first, then pattern
    ordered = pattern[order]
    ax = _axes(ax, (max(4.0, 0.9 * overview.shape[1] + 2.5), 6.0))
    ax.imshow(ordered, aspect="auto", interpolation="nearest", cmap=ListedColormap([IMPUTED, MEASURED]), vmin=0, vmax=1)
    ax.set_xticks(range(overview.shape[1]))
    ax.set_xticklabels(overview.columns, rotation=45, ha="right")
    ordered_labels = labels[order]
    starts = np.r_[0, np.flatnonzero(ordered_labels[1:] != ordered_labels[:-1]) + 1]
    ends = np.r_[starts[1:], len(ordered_labels)]
    for edge in starts[1:]:
        ax.axhline(edge - 0.5, color="white", linewidth=0.6)
    if len(starts) <= 40:
        ax.set_yticks((starts + ends - 1) / 2)
        ax.set_yticklabels(ordered_labels[starts], fontsize=7)
    else:
        ax.set_yticks([])
    ax.set_ylabel(f"{overview.shape[0]:,} samples")
    ax.legend(handles=[Patch(color=MEASURED, label="measured"), Patch(color=IMPUTED, label="imputed, masked")],
              loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False, fontsize=8)
    return ax


def training_loss(model, ax=None, log=False):
    """Training loss per epoch."""
    loss = model.get_training_loss()
    ax = _style(_axes(ax, (5.0, 3.2)))
    ax.plot(loss.index, loss.to_numpy(), color=MEASURED, linewidth=1.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if log:
        ax.set_yscale("log")
    return ax


def pca_coordinates(values, components=2):
    """Scores on the first principal components and the share of the variance each explains (samples x features input)."""
    x = np.asarray(values, dtype=np.float64)
    x = x - x.mean(axis=0)
    if x.shape[1] > x.shape[0]:                                 # many more features than samples: use the samples x samples matrix
        w, u = np.linalg.eigh(x @ x.T)
        order = np.argsort(w)[::-1]
        w, u = np.clip(w[order], 0.0, None), u[:, order]
        scores = u[:, :components] * np.sqrt(w[:components])
        share = w / max(w.sum(), 1e-300)
    else:
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        scores = u[:, :components] * s[:components]
        share = (s ** 2) / max((s ** 2).sum(), 1e-300)
    return scores, share[:components]


def _umap(values, seed):
    try:
        import inspect
        import umap
    except ImportError as exc:
        raise ImportError("method='umap' needs the umap-learn package: pip install umap-learn") from exc
    params = dict(n_neighbors=15, min_dist=0.1, metric="euclidean", n_components=2, random_state=seed, n_jobs=1)
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:       # keep the layout of the 0.5 releases
        params["compatibility_layout"] = True
    return umap.UMAP(**params).fit_transform(values)


def _colouring(model, color):
    """Values to colour the samples by and whether they are categories."""
    if color is None:
        return model.groups, True
    if isinstance(color, str):
        if color not in model.meta.columns:
            raise KeyError(f"no column {color!r} in the sample table; the columns are {list(model.meta.columns)}")
        values = model.meta[color]
    elif isinstance(color, pd.Series):
        values = color.reindex(model.samples)
    else:
        array = np.asarray(color)
        if array.shape[0] != model.n_samples:
            raise ValueError("color must have one value per sample")
        values = pd.Series(array, index=model.samples)
    numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values) and values.nunique() > 10
    return values, not numeric


def embeddings(model, method="pca", space="embeddings", top_pct=5.0, color=None, ax=None, seed=42, size=18, legend=True):
    """The samples on two axes (PCA, or UMAP with the settings of ``gid.embedding``), coloured by group. space is
    'embeddings' (the pooled sample embeddings) or 'networks' (the top variance pairs of the sample networks, as in
    the paper)."""
    if method not in ("pca", "umap"):
        raise ValueError("method is 'pca' or 'umap'")
    if space not in ("embeddings", "networks"):
        raise ValueError("space is 'embeddings' or 'networks'")
    if space == "embeddings":
        values = model.get_embeddings().to_numpy()
    else:
        from .stats import scaled_pairs
        values = scaled_pairs(model, top_pct)[0]
    if method == "pca":
        xy, share = pca_coordinates(values)
        names = [f"PC{k + 1} ({100 * share[k]:.1f}%)" for k in range(2)]
    else:
        xy = _umap(values, seed)
        names = ["UMAP1", "UMAP2"]
    values, categorical = _colouring(model, color)
    ax = _style(_axes(ax, (6.0, 5.0)))
    if categorical:
        values = values.astype(str)
        colours = group_colours(model.group_names if color is None else set(values))
        for name in sorted(colours):
            mine = (values == name).to_numpy()
            ax.scatter(xy[mine, 0], xy[mine, 1], s=size, color=colours[name], label=name, linewidths=0)
        if legend and len(colours) <= 30:
            ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=7, markerscale=1.2)
    else:
        points = ax.scatter(xy[:, 0], xy[:, 1], s=size, c=values.to_numpy(dtype=float), cmap="viridis", linewidths=0)
        ax.figure.colorbar(points, ax=ax, label=str(color) if isinstance(color, str) else "")
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    return ax


def group_similarity(model, similarity=None, ax=None, cluster=True, annotate=None, **options):
    """Heatmap of the Spearman correlation between groups (``model.group_similarity`` unless a table is given)."""
    table = similarity if similarity is not None else model.group_similarity(**options)
    names = list(table.index)
    if cluster and len(names) > 2:
        distance = squareform(np.clip(1.0 - table.to_numpy(), 0.0, None), checks=False)
        order = leaves_list(linkage(distance, method="average"))
        table = table.iloc[order, order]
    ax = _axes(ax, (0.45 * len(names) + 2.5, 0.45 * len(names) + 2.0))
    image = ax.imshow(table.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(table.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(table.index, fontsize=7)
    ax.figure.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="Spearman correlation")
    if annotate is None:
        annotate = len(names) <= 12
    if annotate:
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{table.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(table.iloc[i, j]) > 0.6 else INK)
    return ax


def network_heatmap(model, genes, group=None, sample=None, ax=None, cluster=True):
    """Scores among a list of genes in the population network, a group or a sample."""
    genes = list(genes)
    if len(genes) < 2:
        raise ValueError("give at least two genes")
    if group is not None and sample is not None:
        raise ValueError("give a group or a sample, not both")
    if sample is not None:
        network, title = model.get_sample_network(sample), f"sample {sample}"
    elif group is not None:
        network, title = model.get_group_network(group), group
    else:
        network, title = model.get_population_network(), "population"
    missing = [g for g in genes if g not in network.index]
    if missing:
        raise KeyError(f"genes not in the model: {missing[:5]}")
    table = network.loc[genes, genes]
    if cluster and len(genes) > 2:
        distance = squareform(np.clip(1.0 - table.to_numpy(), 0.0, None), checks=False)
        order = leaves_list(linkage(distance, method="average"))
        table = table.iloc[order, order]
    ax = _axes(ax, (0.3 * len(genes) + 2.5, 0.3 * len(genes) + 2.0))
    image = ax.imshow(table.to_numpy(), cmap="viridis", interpolation="nearest")
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(table.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(genes)))
    ax.set_yticklabels(table.index, fontsize=7)
    ax.set_title(title, fontsize=9)
    ax.figure.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="score")
    return ax


def edge_by_group(model, pair, groups=None, ax=None, seed=0):
    """Score of one pair of genes in every sample, one box per group (ordered by median)."""
    scores = model.get_edge_scores([pair], with_group=True)
    column = scores.columns[1]
    chosen = model.group_names if groups is None else list(groups)
    unknown = [g for g in chosen if g not in model.group_names]
    if unknown:
        raise KeyError(f"no group {unknown[0]!r}; the groups are {model.group_names}")
    by_group = {g: scores.loc[scores["group"] == g, column].to_numpy() for g in chosen}
    order = sorted(chosen, key=lambda g: np.median(by_group[g]), reverse=True)
    colours = group_colours(model.group_names)
    ax = _style(_axes(ax, (max(4.0, 0.35 * len(order) + 1.5), 4.0)))
    rng = np.random.default_rng(seed)
    box = ax.boxplot([by_group[g] for g in order], positions=range(len(order)), widths=0.6, showfliers=False,
                     patch_artist=True, medianprops=dict(color=INK, linewidth=1.2))
    for patch, g in zip(box["boxes"], order):
        patch.set_facecolor(colours[g])
        patch.set_alpha(0.35)
        patch.set_edgecolor(colours[g])
    for k, g in enumerate(order):
        ax.scatter(k + rng.uniform(-0.18, 0.18, len(by_group[g])), by_group[g], s=7, color=colours[g], linewidths=0, zorder=3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=90, fontsize=7)
    ax.set_ylabel(f"{pair[0]}--{pair[1]} score")
    return ax


def neighbours(model, gene, group=None, sample=None, top=15, ax=None):
    """The genes most associated with a gene, as bars of the score; the prior score of each pair is written next to its bar."""
    table = model.get_neighbours(gene, group=group, sample=sample, top=top)
    ax = _style(_axes(ax, (5.0, 0.28 * len(table) + 1.2)))
    y = np.arange(len(table))[::-1]
    ax.barh(y, table["score"], color=MEASURED, height=0.65)
    for height, score, prior in zip(y, table["score"], table["prior_score"]):
        ax.annotate(f"prior {prior:.2f}", (max(float(score), 0.0), height), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=6, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(table["gene"], fontsize=8)
    ax.set_xlabel("score")
    ax.margins(x=0.15)
    where = "population" if group is None and sample is None else (group if group is not None else f"sample {sample}")
    ax.set_title(f"{gene}, {where}", fontsize=9)
    return ax


def volcano(table, fdr=0.05, min_abs_delta=0.0, ax=None, label_top=0):
    """Difference in score against significance for the result of ``compare_groups``."""
    needed = {"delta", "neg_log10_p", "fdr", "gene_a", "gene_b"}
    if not needed <= set(table.columns):
        raise ValueError(f"the table needs the columns {sorted(needed)} (the output of compare_groups)")
    hit = ((table["fdr"] <= fdr) & (table["delta"].abs() >= min_abs_delta)).to_numpy()
    ax = _style(_axes(ax, (5.0, 4.0)))
    ax.scatter(table["delta"][~hit], table["neg_log10_p"][~hit], s=6, color=IMPUTED, linewidths=0)
    ax.scatter(table["delta"][hit], table["neg_log10_p"][hit], s=8, color=MEASURED, linewidths=0)
    ax.axvline(0, color=INK, linewidth=0.6)
    a, b = table.attrs.get("group_a"), table.attrs.get("group_b")
    ax.set_xlabel(f"delta ({a} - {b})" if a and b else "delta")
    ax.set_ylabel("-log10 p")
    for _, row in table.head(label_top).iterrows():
        ax.annotate(f"{row['gene_a']}--{row['gene_b']}", (row["delta"], row["neg_log10_p"]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    return ax
