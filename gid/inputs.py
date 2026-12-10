"""Input from your own tables, with the rules used for the cell lines."""
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import OmicsData
from .preprocess import (LOW_VARIANCE, dense_scores, drop_low_variance, minmax, string_gene_names,
                         string_scores)

ENTREZ_SUFFIX = re.compile(r"\s*\(\d+\)\s*$")     # "TP53 (7157)" as written in the DepMap downloads
MAX_LEVELS = 10                                   # a discrete layer with more classes is probably continuous
MIN_GENES, MIN_SAMPLES = 10, 3
EDGE_COLUMNS = ("gene_a", "gene_b", "score")
GROUP_LABEL = "tissue"                            # the column that every GID module reads the group labels from
UNLABELLED = "unlabelled"


def _separator(path):
    lower = path.lower()
    plain = lower[:-3] if lower.endswith(".gz") else lower
    if plain.endswith(".csv"):
        return ","
    if plain.endswith((".tsv", ".txt", ".tab")):
        return "\t"
    return None


def read_table(source, index_col=0):
    """DataFrame from a DataFrame or a path (.csv, .tsv, .txt, .xlsx, gzipped or not). The first column is the index."""
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = os.fspath(source)
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, index_col=index_col)
    sep = _separator(path)
    if sep is None:
        return pd.read_csv(path, sep=None, engine="python", index_col=index_col)
    table = pd.read_csv(path, sep=sep, index_col=index_col)
    if table.shape[1] <= 1:                      # a .txt written with commas, a .csv written with tabs
        other = pd.read_csv(path, sep="\t" if sep == "," else ",", index_col=index_col)
        if other.shape[1] > table.shape[1]:
            return other
    return table


def clean_names(names):
    """Strip blanks and the Entrez suffix of the DepMap downloads; missing names become ''."""
    out = []
    for name in names:
        if pd.isna(name):
            out.append("")
        else:
            out.append(ENTREZ_SUFFIX.sub("", str(name).strip()))
    return out


@dataclass
class Prior:
    """The prior network: the gene symbols it knows and a function that gives its scores among a list of genes."""
    name: str
    genes: set
    scores: object = field(repr=False)             # callable: list of genes -> (G, G) matrix scaled to [0, 1]


def read_edges(source):
    """Edge list with the columns gene_a, gene_b and score from a DataFrame or a path."""
    if isinstance(source, pd.DataFrame):
        table = source.copy()
    else:
        path = os.fspath(source)
        sep = _separator(path)
        table = pd.read_csv(path, sep=sep, engine="python" if sep is None else "c")
    missing = [c for c in EDGE_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"the prior network lacks the columns {missing} (it needs gene_a, gene_b and score)")
    table = table[list(EDGE_COLUMNS)].copy()
    table["gene_a"] = clean_names(table["gene_a"])
    table["gene_b"] = clean_names(table["gene_b"])
    table["score"] = pd.to_numeric(table["score"], errors="coerce")
    table = table.dropna(subset=["score"])
    return table[(table["gene_a"] != "") & (table["gene_b"] != "")]


def load_prior(edges=None, string_links=None, string_info=None):
    """The prior network, either an edge list or the two STRING files (protein links and protein info)."""
    if edges is not None:
        table = read_edges(edges)
        if table.empty:
            raise ValueError("the prior network has no edge with a numeric score")
        genes = set(table["gene_a"]) | set(table["gene_b"])
        return Prior("edge list", genes,
                     lambda g: dense_scores(table["gene_a"], table["gene_b"], table["score"], g))
    if string_links is not None and string_info is not None:
        string_links, string_info = os.fspath(string_links), os.fspath(string_info)
        return Prior("STRING", string_gene_names(string_info), lambda g: string_scores(string_links, string_info, g))
    raise ValueError("give the prior network: an edge list (edges=...) or the STRING files "
                     "(string_links=... and string_info=...)")


def _numeric(table, name):
    """Float table; text entries become missing. A table that is mostly text is not an omic table."""
    if not all(pd.api.types.is_numeric_dtype(t) for t in table.dtypes):
        before = int(table.isna().sum().sum())
        table = table.apply(pd.to_numeric, errors="coerce")
        text = int(table.isna().sum().sum()) - before
        if table.size and text > 0.5 * table.size:
            raise ValueError(f"layer {name}: {text:,} of {table.size:,} entries are not numbers; "
                             "check that the first column holds the ids and the header row the names")
    return table.astype("float64").replace([np.inf, -np.inf], np.nan)


def prepare_layer(name, source, universe, orientation="auto", low_variance=LOW_VARIANCE):
    """One layer as a samples x genes table with clean names, and what was done to it (the axis that holds more genes
    of the prior network is the gene axis)."""
    raw = read_table(source)
    label = os.path.basename(os.fspath(source)) if not isinstance(source, pd.DataFrame) else "DataFrame"
    rows, cols = clean_names(raw.index), clean_names(raw.columns)
    in_rows, in_cols = len(set(rows) & universe), len(set(cols) & universe)
    if orientation == "auto":
        if in_rows == 0 and in_cols == 0:
            raise ValueError(
                f"layer {name}: none of the {len(rows):,} row names ({', '.join(rows[:3])}, ...) or the {len(cols):,} "
                f"column names ({', '.join(cols[:3])}, ...) is a gene of the prior network. The features must be gene "
                "symbols of the same species as the prior (not Ensembl or Entrez ids)")
        samples_in_rows = in_cols >= in_rows
    elif orientation in ("samples_in_rows", "samples_in_columns"):
        samples_in_rows = orientation == "samples_in_rows"
        if (in_cols if samples_in_rows else in_rows) == 0:
            side = "columns" if samples_in_rows else "rows"
            hint = "; the table looks transposed" if (in_rows if samples_in_rows else in_cols) else ""
            raise ValueError(f"layer {name}: no gene of the prior network among the {side}{hint}")
    else:
        raise ValueError(f"orientation must be 'auto', 'samples_in_rows' or 'samples_in_columns', not {orientation!r}")
    if not samples_in_rows:
        raw, rows, cols = raw.T, cols, rows
    raw.index, raw.columns = rows, cols

    info = dict(source=label, orientation="samples in rows" if samples_in_rows else "samples in columns",
                features_in_table=raw.shape[1], samples_in_table=raw.shape[0])
    raw = raw.loc[[r != "" for r in rows], [c != "" for c in cols]]
    dup_samples = raw.index.duplicated(keep="first")
    dup_genes = raw.columns.duplicated(keep="first")
    info["duplicate_samples_removed"] = int(dup_samples.sum())
    info["duplicate_features_removed"] = int(dup_genes.sum())
    raw = _numeric(raw.loc[~dup_samples, ~dup_genes], name)
    empty = raw.columns[raw.isna().all()]
    info["empty_features_removed"] = len(empty)
    raw = raw.drop(columns=empty)
    info["features_in_prior"] = int(raw.columns.isin(list(universe)).sum())
    info["samples_in_table"] = int(raw.notna().any(axis=1).sum())
    table = drop_low_variance(raw, low_variance) if low_variance > 0 else raw
    info["features_after_variance_filter"] = table.shape[1]
    return raw, table, info


def discrete_levels(raw_tables, levels=None):
    """Class values of the discrete layers: the integers from the lowest to the highest call, unless given."""
    values = []
    for name, raw in raw_tables.items():
        v = np.unique(raw.to_numpy()[np.isfinite(raw.to_numpy())])
        if v.size == 0:
            raise ValueError(f"discrete layer {name} has no values")
        if not np.allclose(v, np.round(v)):
            raise ValueError(f"layer {name} is declared discrete but holds values that are not whole numbers "
                             f"({', '.join(f'{x:g}' for x in v[:5])}, ...); call them first or treat the layer as continuous")
        values.append(v)
    seen = np.unique(np.concatenate(values))
    if levels is None:
        levels = tuple(float(x) for x in range(int(seen.min()), int(seen.max()) + 1))
    levels = tuple(float(x) for x in levels)
    outside = sorted(set(seen.tolist()) - set(levels))
    if outside:
        raise ValueError(f"discrete layers hold the values {outside} that are not among the levels {list(levels)}")
    if not 2 <= len(levels) <= MAX_LEVELS:
        raise ValueError(f"a discrete layer needs between 2 and {MAX_LEVELS} classes, found {len(levels)}: {list(levels)}")
    if any(b - a != 1 for a, b in zip(levels, levels[1:])):
        raise ValueError(f"the levels must be consecutive integers, got {list(levels)}")
    return levels


def looks_discrete(table, limit=7, cap=1_000_000):
    """True when a table holds only a few whole numbers (copy number calls, for instance)."""
    v = table.to_numpy()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return False
    if v.size > cap:
        v = v[:: v.size // cap]
    u = np.unique(v)
    return u.size <= limit and bool(np.allclose(u, np.round(u)))


def sample_meta(groups, group_column, samples):
    """Sample table for the kept samples with the group label in the column 'tissue'. Returns (meta, warnings)."""
    warnings = []
    if groups is None:
        meta = pd.DataFrame(index=pd.Index(samples))
        meta[GROUP_LABEL] = "all samples"
        return meta, warnings
    if isinstance(groups, pd.Series):
        table, column = groups.rename(GROUP_LABEL).to_frame(), GROUP_LABEL
    else:
        table = read_table(groups)
        if group_column is not None:
            if group_column not in table.columns:
                raise ValueError(f"the sample table has no column {group_column!r}; its columns are {list(table.columns)}")
            column = group_column
        elif GROUP_LABEL in table.columns:
            column = GROUP_LABEL
        elif table.shape[1] == 1:
            column = table.columns[0]
        else:
            raise ValueError(f"say which column of the sample table holds the groups (group_column=...): {list(table.columns)}")
    table = table.copy()
    table.index = clean_names(table.index)
    table = table[~table.index.duplicated(keep="first")]
    meta = table.reindex(list(samples))
    if column != GROUP_LABEL and GROUP_LABEL in meta.columns:
        warnings.append(f"the column '{GROUP_LABEL}' of the sample table was replaced by the labels of '{column}'")
    labels = meta[column].astype(object)
    meta[GROUP_LABEL] = labels.where(~labels.isna(), UNLABELLED).astype(str)
    return meta, warnings


def _fmt(n):
    return f"{int(n):,}"


@dataclass
class InputReport:
    """What the input check found: a table per layer, per sample and per gene, and a summary."""
    layers: pd.DataFrame
    samples: pd.DataFrame
    genes: pd.DataFrame
    summary: dict
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def text(self):
        s = self.summary
        cols = ["samples_in_table", "features_in_table", "features_after_variance_filter", "genes_if_left_out",
                "samples_measured", "samples_imputed", "missing_pct"]
        names = {"samples_in_table": "samples", "features_in_table": "features",
                 "features_after_variance_filter": "after variance filter", "genes_if_left_out": "genes if left out",
                 "samples_measured": "kept, measured", "samples_imputed": "kept, imputed", "missing_pct": "missing %"}
        table = self.layers[cols].rename(columns=names).copy()
        table["missing %"] = table["missing %"].map(lambda v: f"{v:.1f}")
        for c in table.columns[:-1]:
            table[c] = table[c].map(lambda v: "" if pd.isna(v) else _fmt(v))
        by = s["samples_by_n_layers"]
        out = ["GID input check", "---------------", table.to_string(), "",
               f"genes    {_fmt(s['n_genes'])} are in all {s['n_layers']} layers"
               + (f" and in the prior network ({s['prior']})" if s["prior"] else "")
               + f"  (variance filter: lowest {s['low_variance']:.0%} of each layer removed)"]
        if s["n_layers"] > 1:
            limit = self.layers["genes_if_left_out"].idxmax()
            if self.layers.loc[limit, "genes_if_left_out"] > s["n_genes"]:
                out.append(f"         the layer that limits the gene set most is {limit!r} "
                           f"(without it {_fmt(self.layers.loc[limit, 'genes_if_left_out'])} genes)")
        out.append(f"samples  {_fmt(s['n_samples'])} kept of {_fmt(s['n_samples_seen'])} (measured in at least "
                   f"{s['min_layers']} of {s['n_layers']} layers)")
        out.append("         by number of layers: " + ", ".join(f"{k}: {_fmt(v)}" for k, v in sorted(by.items(), reverse=True)))
        if s["n_layers"] > 1:
            out.append("         a layer that is missing for a kept sample is filled with the feature mean and masked")
        if s.get("levels"):
            out.append(f"discrete {', '.join(s['discrete'])} (classes {', '.join(f'{x:g}' for x in s['levels'])})")
        out.append(f"groups   {_fmt(s['n_groups'])}: " + ", ".join(f"{k} ({v})" for k, v in list(s["group_sizes"].items())[:8])
                   + (", ..." if s["n_groups"] > 8 else ""))
        out += [""] + [f"note     {n}" for n in self.notes] + [f"WARNING  {w}" for w in self.warnings]
        return "\n".join(out).rstrip() + "\n"

    __str__ = text

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.layers.to_csv(os.path.join(folder, "layers.csv"))
        self.samples.to_csv(os.path.join(folder, "samples.csv"))
        self.genes.to_csv(os.path.join(folder, "genes.csv"))
        with open(os.path.join(folder, "summary.json"), "w") as fh:
            json.dump({**self.summary, "warnings": self.warnings, "notes": self.notes}, fh, indent=2, default=float)
        with open(os.path.join(folder, "report.txt"), "w") as fh:
            fh.write(self.text())


def build_input(layers, prior=None, string_links=None, string_info=None, groups=None, group_column=None,
                discrete=(), orientation="auto", min_layers=None, low_variance=LOW_VARIANCE, levels=None,
                build_adjacency=True):
    """OmicsData and InputReport from the tables of any number of omic layers (tables or paths); discrete names the
    layers of calls such as copy number."""
    if not isinstance(layers, dict) or not layers:
        raise ValueError("layers must be a dict {layer name: table} with at least one layer")
    names = [str(n) for n in layers]
    if len(set(names)) != len(names) or any(not n.strip() for n in names):
        raise ValueError(f"layer names must be unique and not empty: {names}")
    discrete = [str(d) for d in (discrete or ())]
    unknown = [d for d in discrete if d not in names]
    if unknown:
        raise ValueError(f"discrete layers {unknown} are not among the layers {names}")
    n_layers = len(names)
    min_layers = min(2, n_layers) if min_layers is None else int(min_layers)
    if not 1 <= min_layers <= n_layers:
        raise ValueError(f"min_layers must be between 1 and the number of layers ({n_layers}), not {min_layers}")
    if not 0 <= low_variance < 1:
        raise ValueError(f"low_variance is a fraction between 0 and 1, not {low_variance}")

    if prior is None and string_links is None and string_info is None:
        raise ValueError("give the prior network: prior=<edge list> or string_links=... and string_info=...")
    pri = load_prior(prior, string_links, string_info)

    raw, tables, infos = {}, {}, {}
    for name in names:
        raw[name], tables[name], infos[name] = prepare_layer(name, layers[name], pri.genes, orientation, low_variance)

    after_filter = {n: set(t.columns) for n, t in tables.items()}
    in_layers = set.intersection(*after_filter.values())
    common = sorted(in_layers & pri.genes)
    for n in names:
        others = [after_filter[m] for m in names if m != n]
        infos[n]["genes_if_left_out"] = len(set.intersection(*others) & pri.genes) if others else np.nan
        infos[n]["genes_in_prior"] = len(after_filter[n] & pri.genes)
    if not common:
        detail = "; ".join(f"{n}: {infos[n]['features_after_variance_filter']:,} features, {infos[n]['genes_in_prior']:,} in the prior"
                           for n in names)
        raise ValueError(f"no gene is shared by all layers and the prior network ({detail}). Do the layers use the same "
                         "gene symbols? 'genes if left out' in the report shows which layer is responsible")

    measured = {}
    for n in names:
        m = tables[n].reindex(columns=common).notna().any(axis=1)
        measured[n] = m[m]
    seen = sorted(set().union(*[set(m.index) for m in measured.values()]))
    present = pd.DataFrame({n: pd.Series(True, index=measured[n].index).reindex(seen, fill_value=False) for n in names})
    present = present.astype(bool)
    n_have = present.sum(axis=1)
    kept = n_have >= min_layers
    samples = list(present.index[kept])
    if not samples:
        raise ValueError(f"no sample is measured in {min_layers} or more layers; layer sizes: "
                         + ", ".join(f"{n}: {len(measured[n]):,}" for n in names) + ". Are the sample ids written the same way?")

    # order: continuous layers first, the discrete ones last
    order = [n for n in names if n not in discrete] + [n for n in names if n in discrete]
    levels = discrete_levels({n: raw[n] for n in discrete}, levels) if discrete else None

    values, masks = [], []
    for n in order:
        d = tables[n].reindex(columns=common)
        if n not in discrete:
            d = minmax(d)
        d = d.reindex(index=samples)
        m = d.isna()
        d = d.fillna(d.mean())
        values.append(d.fillna(0.0).to_numpy())
        masks.append(m.to_numpy())
        infos[n]["samples_measured"] = int(present.loc[samples, n].sum())
        infos[n]["samples_imputed"] = len(samples) - infos[n]["samples_measured"]
        rows = present.loc[samples, n].to_numpy()
        infos[n]["missing_pct"] = float(100 * m.to_numpy()[rows].mean()) if rows.any() else 100.0
    values, masks = np.stack(values, axis=1), np.stack(masks, axis=1)

    meta_all, warnings = sample_meta(groups, group_column, seen)
    meta = meta_all.loc[samples]
    if groups is not None and (meta[GROUP_LABEL] == UNLABELLED).any():
        lost = meta.index[meta[GROUP_LABEL] == UNLABELLED]
        warnings.append(f"{len(lost)} of {len(meta)} kept samples have no group label and are called '{UNLABELLED}'; "
                        f"their ids look like {', '.join(map(str, lost[:3]))}")
    adj = None
    if build_adjacency:
        try:
            adj = pri.scores(common)
        except ValueError as err:
            raise ValueError(f"the prior network has no pair of the {len(common):,} genes ({err})") from err
        if not np.isfinite(adj).all() or adj.max() <= 0:
            raise ValueError("the prior network has no edge with a different score among the genes of the input")
    else:
        adj = np.zeros((len(common), len(common)))

    data = OmicsData(values, masks, common, meta, adj, order, [n for n in order if n in discrete])

    layer_table = pd.DataFrame(infos).T.loc[names]
    layer_table.insert(1, "discrete", [n in discrete for n in names])
    for c in layer_table.columns:
        if c not in ("source", "orientation", "discrete"):
            layer_table[c] = pd.to_numeric(layer_table[c])
    sample_table = present.copy()
    sample_table["n_layers"] = n_have
    sample_table["kept"] = kept
    sample_table["group"] = meta_all[GROUP_LABEL].reindex(sample_table.index).to_numpy()

    every = sorted(set().union(*[set(r.columns) for r in raw.values()]))
    gene_table = pd.DataFrame(index=every)
    for n in names:
        status = pd.Series("absent", index=every)
        status[list(raw[n].columns)] = "low variance"
        status[list(tables[n].columns)] = "kept"
        gene_table[n] = status
    gene_table["in_prior"] = gene_table.index.isin(list(pri.genes))
    gene_table["kept"] = gene_table.index.isin(common)

    def reason(row):
        why = [f"{('absent from' if row[n] == 'absent' else 'low variance in')} {n}" for n in names if row[n] != "kept"]
        if not row["in_prior"]:
            why.append("not in the prior")
        return "; ".join(why)

    gene_table["reason"] = [reason(r) if not r["kept"] else "" for _, r in gene_table.iterrows()]

    sizes = meta[GROUP_LABEL].value_counts()
    summary = dict(n_layers=n_layers, layers=order, discrete=[n for n in order if n in discrete],
                   levels=list(levels) if levels else None, n_genes=len(common),
                   n_genes_in_all_layers=len(in_layers), n_samples=len(samples), n_samples_seen=len(seen),
                   n_samples_dropped=int((~kept).sum()), min_layers=min_layers, low_variance=low_variance,
                   prior=pri.name, samples_by_n_layers={int(k): int(v) for k, v in n_have[kept].value_counts().items()},
                   n_groups=int(sizes.size), group_sizes={str(k): int(v) for k, v in sizes.items()})

    notes = [f"layer '{n}' holds only the integers {int(np.nanmin(raw[n].to_numpy()))} to {int(np.nanmax(raw[n].to_numpy()))}: "
             f"if these are copy number calls, pass discrete=['{n}'] to score them with the cross entropy of the paper"
             for n in names if n not in discrete and looks_discrete(raw[n])]
    notes += [f"layer '{n}': {infos[n]['duplicate_features_removed']:,} duplicated gene symbols, the first of each was kept"
              for n in names if infos[n]["duplicate_features_removed"]]
    warn = list(warnings)
    if len(common) < 200:
        warn.append(f"only {len(common)} genes are left: the graph will be small (a lower low_variance or a larger prior may help)")
    if len(samples) < 30:
        warn.append(f"only {len(samples)} samples: the sample networks (leave-one-out) will be noisy")
    for n in names:
        if infos[n]["features_in_prior"] < 0.3 * max(1, infos[n]["features_in_table"] - infos[n]["duplicate_features_removed"]):
            warn.append(f"layer '{n}': only {infos[n]['features_in_prior']:,} of its {infos[n]['features_in_table']:,} features "
                        f"are genes of the prior network; are they gene symbols of the same species?")
        if n_layers > 1:
            ids = set(tables[n].index)
            elsewhere = set().union(*[set(tables[m].index) for m in names if m != n])
            share = len(ids & elsewhere) / max(1, len(ids))
            if share < 0.5:
                warn.append(f"layer '{n}': only {share:.0%} of its {len(ids):,} samples are in another layer; are the sample ids "
                            f"written the same way (case, '.' or '-')? examples: {', '.join(sorted(ids)[:2])} against "
                            f"{', '.join(sorted(elsewhere)[:2])}")
    if n_layers > 1 and infos and max(i["genes_if_left_out"] for i in infos.values()) >= 1.5 * len(common):
        worst = max(infos, key=lambda k: infos[k]["genes_if_left_out"])
        warn.append(f"layer '{worst}' cuts the gene set from {infos[worst]['genes_if_left_out']:,} to {len(common):,} genes")
    if len(common) < MIN_GENES or len(samples) < MIN_SAMPLES:
        raise ValueError(f"{len(common)} genes and {len(samples)} samples are too few to train the model")

    report = InputReport(layer_table, sample_table, gene_table, summary, warn, notes)
    return data, report
