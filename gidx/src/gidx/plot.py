"""Plots of a GID run. Every function takes the model first and returns the matplotlib Axes it drew on.

The figures follow the guidelines of Nature: a sans serif font (Arial when it is installed), text of 5 to 7 pt, thin lines,
89 mm for one column and 183 mm for two. ``set_style()`` gives figures of your own the same look."""
import functools
import inspect

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import ListedColormap, to_hex, to_rgb
from matplotlib.patches import Patch, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

MEASURED = "#2b5c8a"
IMPUTED = "#e3e3e3"
INK = "#444444"
HEATMAP = "Spectral_r"
ONE_COLUMN, TWO_COLUMNS = 89, 183

# the first eight colours stay apart for readers with red-green and blue-yellow colour blindness
PALETTE = ["#E8833A", "#2B2D42", "#56B4E9", "#6A4C93", "#C8463D", "#EDC948",
           "#1B8A8F", "#A1D6C6", "#8D99AE", "#8D6E63", "#7FB069", "#B86FAC"]
LEVELS = (0.0, 0.45, -0.35, 0.7, -0.55)


def mm(size):
    """Millimetres as inches, the unit of a figure size."""
    return size / 25.4


STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "FreeSans", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "axes.titlepad": 4,
    "axes.labelpad": 2,
    "axes.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=PALETTE),
    "mathtext.default": "regular",
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.fontsize": 6,
    "legend.frameon": False,
    "legend.handlelength": 1.0,
    "legend.handletextpad": 0.4,
    "legend.labelspacing": 0.3,
    "legend.borderaxespad": 0.0,
    "lines.linewidth": 0.8,
    "patch.linewidth": 0.5,
    "figure.figsize": (mm(ONE_COLUMN), mm(0.75 * ONE_COLUMN)),
    "figure.dpi": 150,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


def set_style():
    """Use the gidx style (Nature column widths, small text, thin lines, the group colours) for every figure made from now
    on. ``plt.rcdefaults()`` undoes it, and ``with plt.rc_context(gidx.plot.STYLE):`` applies it to one block."""
    plt.rcParams.update(STYLE)


def _styled(function):
    """Draw in the gidx style when the function makes its own figure; on axes given by the caller the caller's settings hold."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def draw(*args, **kwargs):
        if signature.bind(*args, **kwargs).arguments.get("ax") is not None:
            return function(*args, **kwargs)
        with plt.rc_context(STYLE):
            ax = function(*args, **kwargs)
            for each in ax.figure.axes:                          # the ticks are made when first needed, so make them here
                each.xaxis.get_major_ticks()
                each.yaxis.get_major_ticks()
        return ax
    return draw


def _axes(ax, width, height):
    if ax is None:
        _, ax = plt.subplots(figsize=(mm(width), mm(height)))
    return ax


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax


def _frameless(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    return ax


def _colourbar(ax, image, label, **options):
    settings = {"shrink": 0.6, "aspect": 14, "pad": 0.03}
    settings.update(options)
    bar = ax.figure.colorbar(image, ax=ax, label=label, **settings)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, width=0.5)
    return bar


def _text_on(colour):
    r, g, b = colour[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else INK


def _pair(a, b):
    return f"{a}-{b}"


def _mix(colour, amount):
    """Lighter (amount above 0, towards white) or darker (below 0, towards black) version of a colour."""
    target = 1.0 if amount > 0 else 0.0
    return to_hex([c + (target - c) * abs(amount) for c in to_rgb(colour)])


def group_colours(names):
    """One colour per group, assigned in alphabetical order so that it does not depend on which groups are drawn. Past the
    twelve colours of the palette come lighter and darker versions of them."""
    colours = {}
    for k, name in enumerate(sorted(names)):
        colours[name] = _mix(PALETTE[k % len(PALETTE)], LEVELS[(k // len(PALETTE)) % len(LEVELS)])
    return colours


def panel_labels(axes, first="a"):
    """Bold lower case letters (a, b, c, ...) above the top left corner of each axes, as Nature sets them."""
    for k, ax in enumerate(np.ravel(axes)):
        ax.set_title(chr(ord(first) + k), loc="left", fontsize=8, fontweight="bold", pad=4)


@_styled
def data_overview(model, ax=None):
    """Which layers were measured in which samples (dark) and which were imputed and masked (light), samples by group."""
    overview = model.get_data_overview()
    labels = model.groups.to_numpy()
    pattern = overview.to_numpy().astype(int)
    codes = np.unique(labels, return_inverse=True)[1]
    order = np.lexsort([-pattern[:, k] for k in range(pattern.shape[1] - 1, -1, -1)] + [codes])   # group first, then pattern
    ordered = pattern[order]
    ax = _frameless(_axes(ax, max(50, 12 * overview.shape[1] + 25), 75))
    ax.imshow(ordered, aspect="auto", interpolation="nearest", cmap=ListedColormap([IMPUTED, MEASURED]), vmin=0, vmax=1)
    ax.set_xticks(range(overview.shape[1]))
    ax.set_xticklabels(overview.columns, rotation=45, ha="right")
    ordered_labels = labels[order]
    starts = np.r_[0, np.flatnonzero(ordered_labels[1:] != ordered_labels[:-1]) + 1]
    ends = np.r_[starts[1:], len(ordered_labels)]
    for edge in starts[1:]:
        ax.axhline(edge - 0.5, color="white", linewidth=0.5)
    if len(starts) <= 40:
        ax.set_yticks((starts + ends - 1) / 2)
        ax.set_yticklabels(ordered_labels[starts])
    else:
        ax.set_yticks([])
    ax.set_ylabel(f"{overview.shape[0]:,} samples")
    ax.legend(handles=[Patch(color=MEASURED, label="measured"), Patch(color=IMPUTED, label="imputed, masked")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    return ax


@_styled
def training_loss(model, ax=None, log=False):
    """Training loss per epoch."""
    loss = model.get_training_loss()
    ax = _clean(_axes(ax, 60, 45))
    ax.plot(loss.index, loss.to_numpy(), color=MEASURED, linewidth=1.0)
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


@_styled
def embeddings(model, method="pca", space="embeddings", top_pct=5.0, color=None, ax=None, seed=42, size=None, legend=True):
    """The samples on two axes (PCA, or UMAP with the settings of ``gid.embedding``), coloured by group. space is
    'embeddings' (the pooled sample embeddings) or 'networks' (the top variance pairs of the sample networks, as in
    the paper). size is the area of a point, by default smaller for more samples."""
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
    if size is None:
        size = float(np.clip(1500 / model.n_samples, 2.5, 14))
    if categorical:
        values = values.astype(str)
        colours = group_colours(model.group_names if color is None else set(values))
        columns = int(np.ceil(len(colours) / 14))
        ax = _clean(_axes(ax, ONE_COLUMN + 20 * (columns - 1), 70))
        for name in sorted(colours):
            mine = (values == name).to_numpy()
            ax.scatter(xy[mine, 0], xy[mine, 1], s=size, color=colours[name], label=name, linewidths=0)
        if legend and len(colours) <= 42:
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=columns, markerscale=1.5)
    else:
        ax = _clean(_axes(ax, ONE_COLUMN, 70))
        points = ax.scatter(xy[:, 0], xy[:, 1], s=size, c=values.to_numpy(dtype=float), cmap="viridis", linewidths=0)
        _colourbar(ax, points, str(color) if isinstance(color, str) else "")
    ax.set_xlabel(names[0])
    ax.set_ylabel(names[1])
    return ax


@_styled
def group_similarity(model, similarity=None, ax=None, cluster=True, annotate=None, **options):
    """Heatmap of the Spearman correlation between groups (``model.group_similarity`` unless a table is given)."""
    table = similarity if similarity is not None else model.group_similarity(**options)
    names = list(table.index)
    if cluster and len(names) > 2:
        distance = squareform(np.clip(1.0 - table.to_numpy(), 0.0, None), checks=False)
        order = leaves_list(linkage(distance, method="average"))
        table = table.iloc[order, order]
    side = float(np.clip(5 * len(names), 25, 110))
    ax = _frameless(_axes(ax, side + 32, side + 20))
    image = ax.imshow(table.to_numpy(), cmap=HEATMAP, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(table.columns, rotation=90)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(table.index)
    _colourbar(ax, image, "Spearman correlation", ticks=[-1, -0.5, 0, 0.5, 1])
    if annotate is None:
        annotate = len(names) <= 12
    if annotate:
        for i in range(len(names)):
            for j in range(len(names)):
                value = table.iloc[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=5, color=_text_on(image.cmap(image.norm(value))))
    return ax


@_styled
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
    values = table.to_numpy()
    limit = float(np.abs(values[~np.eye(len(genes), dtype=bool)]).max()) or 1.0
    side = float(np.clip(3.2 * len(genes), 25, 140))
    ax = _frameless(_axes(ax, side + 30, side + 24))
    image = ax.imshow(values, cmap=HEATMAP, vmin=-limit, vmax=limit, interpolation="nearest")
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(table.columns, rotation=90)
    ax.set_yticks(range(len(genes)))
    ax.set_yticklabels(table.index)
    ax.set_title(title)
    _colourbar(ax, image, "score")
    return ax


@_styled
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
    ax = _clean(_axes(ax, max(45, 6 * len(order) + 25), 55))
    rng = np.random.default_rng(seed)
    box = ax.boxplot([by_group[g] for g in order], positions=range(len(order)), widths=0.6, showfliers=False, showcaps=False,
                     patch_artist=True, medianprops=dict(color=INK, linewidth=1.0), whiskerprops=dict(color=INK, linewidth=0.5),
                     boxprops=dict(linewidth=0.5))
    for patch, g in zip(box["boxes"], order):
        patch.set_facecolor(colours[g])
        patch.set_alpha(0.35)
        patch.set_edgecolor(colours[g])
    for k, g in enumerate(order):
        ax.scatter(k + rng.uniform(-0.18, 0.18, len(by_group[g])), by_group[g], s=5, color=colours[g], linewidths=0, zorder=3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_ylabel(f"{_pair(*pair)} score")
    return ax


@_styled
def neighbours(model, gene, group=None, sample=None, top=15, ax=None):
    """The genes most associated with a gene, as bars of the score; the prior score of each pair is written next to its bar."""
    table = model.get_neighbours(gene, group=group, sample=sample, top=top)
    ax = _clean(_axes(ax, 75, 14 + 3.6 * len(table)))
    y = np.arange(len(table))[::-1]
    ax.barh(y, table["score"], color=MEASURED, height=0.65)
    for height, score, prior in zip(y, table["score"], table["prior_score"]):
        ax.annotate(f"prior {prior:.2f}", (max(float(score), 0.0), height), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(table["gene"])
    ax.set_xlabel("score")
    ax.margins(x=0.18)
    where = "population" if group is None and sample is None else (group if group is not None else f"sample {sample}")
    ax.set_title(f"{gene}, {where}")
    return ax


def _name_points(ax, labelled):
    """Write the pairs of a table in two columns above the points, each joined to its point by a thin line. The lines
    are the shortest that do not cross, and the columns keep clear of the points and of each other."""
    left = (labelled["delta"] < 0).to_numpy()
    room = 0.03 + 0.055 * max(left.sum(), (~left).sum())
    low, high = ax.get_ylim()
    ax.set_ylim(low, low + (high - low) / (1.0 - room))
    names = [_pair(a, b) for a, b in zip(labelled["gene_a"], labelled["gene_b"])]
    longest = max(TextPath((0, 0), name, size=5).get_extents().width for name in names)
    width = 1.1 * longest / (ax.get_position().width * ax.figure.get_figwidth() * 72)        # of the axes, as drawn here
    reach = max(0.49 - width, 0.02) if left.any() and not left.all() else 0.7
    to_axes = ax.transData + ax.transAxes.inverted()
    for rows, align in ((labelled[left], "left"), (labelled[~left], "right")):
        if rows.empty:
            continue
        points = to_axes.transform(rows[["delta", "neg_log10_p"]].to_numpy())
        x = min(points[:, 0].max() + 0.04, reach) if align == "left" else max(points[:, 0].min() - 0.04, 1.0 - reach)
        slots = 0.98 - 0.055 * np.arange(len(rows))
        cost = np.hypot(points[:, [0]] - x, points[:, [1]] - slots[None, :])
        for k, slot in zip(*linear_sum_assignment(cost)):
            row = rows.iloc[k]
            ax.annotate(_pair(row["gene_a"], row["gene_b"]), (row["delta"], row["neg_log10_p"]), fontsize=5, ha=align,
                        va="center", xytext=(x, slots[slot]), textcoords="axes fraction",
                        arrowprops=dict(arrowstyle="-", linewidth=0.4, color=INK, shrinkA=1, shrinkB=1,
                                        relpos=(0.0 if align == "left" else 1.0, 0.5)))


@_styled
def volcano(table, fdr=0.05, min_abs_delta=0.0, ax=None, label_top=0):
    """Difference in score against significance for the result of ``compare_groups``. The most significant pairs are named
    in two columns at the top, each joined to its point by a thin line."""
    needed = {"delta", "neg_log10_p", "fdr", "gene_a", "gene_b"}
    if not needed <= set(table.columns):
        raise ValueError(f"the table needs the columns {sorted(needed)} (the output of compare_groups)")
    hit = ((table["fdr"] <= fdr) & (table["delta"].abs() >= min_abs_delta)).to_numpy()
    ax = _clean(_axes(ax, 75, 65))
    ax.scatter(table["delta"][~hit], table["neg_log10_p"][~hit], s=5, color="#c4c4c4", linewidths=0)
    ax.scatter(table["delta"][hit], table["neg_log10_p"][hit], s=7, color=MEASURED, linewidths=0)
    ax.axvline(0, color=INK, linewidth=0.5)
    a, b = table.attrs.get("group_a"), table.attrs.get("group_b")
    ax.set_xlabel(f"delta ({a} - {b})" if a and b else "delta")
    ax.set_ylabel(r"$-\log_{10}$ p")
    if label_top > 0 and len(table):
        _name_points(ax, table.head(label_top))
    return ax


@_styled
def edge_heatmap(model, pairs, groups=None, limit=2.0, ax=None):
    """Score of gene pairs in every sample as z scores, one row per pair (a list of gene pairs or a table such as the head of
    ``compare_groups``) and one column per sample. Samples are grouped, pairs are ordered by the group where they are highest,
    so a pair that marks one group appears on the diagonal of the heatmap."""
    scores = model.get_edge_scores(pairs, with_group=True)
    chosen = model.group_names if groups is None else list(groups)
    unknown = [g for g in chosen if g not in model.group_names]
    if unknown:
        raise KeyError(f"no group {unknown[0]!r}; the groups are {model.group_names}")
    scores = scores[scores["group"].isin(chosen)]
    labels = scores["group"].to_numpy()
    names = [c.replace("--", "-") for c in scores.columns[1:]]
    values = scores.iloc[:, 1:].to_numpy(dtype=float)
    spread = values.std(axis=0, ddof=1)
    z = (values - values.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    means = np.vstack([z[labels == g].mean(axis=0) for g in chosen])
    peak = means.argmax(axis=0)
    rows = np.lexsort((-means.max(axis=0), peak))
    columns = []
    for k, g in enumerate(chosen):
        members = np.flatnonzero(labels == g)
        mine = rows[peak[rows] == k]
        key = z[np.ix_(members, mine)].mean(axis=1) if len(mine) else np.zeros(len(members))
        columns.extend(members[np.argsort(-key, kind="stable")])
    shown = z[np.ix_(columns, rows)].T
    ax = _frameless(_axes(ax, ONE_COLUMN, min(20 + 2.4 * len(rows), 240)))
    image = ax.imshow(shown, cmap=HEATMAP, vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
    colours = group_colours(model.group_names)
    starts = np.r_[0, np.cumsum([int((labels == g).sum()) for g in chosen])]
    gap, height = 0.3, max(1.2, 0.05 * len(rows))
    for k, g in enumerate(chosen):
        ax.add_patch(Rectangle((starts[k] - 0.5, -0.5 - gap - height), starts[k + 1] - starts[k], height,
                               facecolor=colours[g], linewidth=0, clip_on=False))
    for edge in starts[1:-1]:
        ax.axvline(edge - 0.5, color="white", linewidth=0.5)
    ax.set_xlim(-0.5, shown.shape[1] - 0.5)
    ax.set_ylim(shown.shape[0] - 0.5, -0.5 - gap - height)
    ax.set_xticks((starts[:-1] + starts[1:] - 1) / 2)
    ax.set_xticklabels(chosen, rotation=45, ha="right")
    if len(rows) <= 45:
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([names[r] for r in rows], fontsize=5 if len(rows) > 25 else 6)
    else:
        ax.set_yticks([])
    _colourbar(ax, image, "Z score", ticks=np.arange(-int(limit), int(limit) + 1), shrink=0.3, aspect=8, anchor=(0.0, 1.0))
    return ax
