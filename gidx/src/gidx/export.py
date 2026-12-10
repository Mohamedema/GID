"""Files for other programs: the edges of a network and its genes as tables Cytoscape reads."""
import os

import pandas as pd


def network_label(group=None, sample=None):
    if group is not None and sample is not None:
        raise ValueError("give a group or a sample, not both")
    if sample is not None:
        return f"sample {sample}"
    return f"group {group}" if group is not None else "population"


def cytoscape_tables(model, group=None, sample=None, top=500, min_score=None, genes=None):
    """Edge and node tables of the strongest pairs of one network."""
    edges = model.get_edges(group=group, sample=sample, top=top, min_score=min_score, genes=genes)
    label = network_label(group, sample)
    table = pd.DataFrame({"Source": edges["gene_a"], "Target": edges["gene_b"], "Edge_Weight": edges["score"].round(6),
                          "Prior_Score": edges["prior_score"].round(6)})
    threshold = model.graph_threshold
    if threshold is not None:
        table["In_Prior_Graph"] = ((edges["prior_score"] >= threshold) & (edges["prior_score"] > 0)).astype(int)
    table["Network"] = label
    ends = pd.concat([table[["Source", "Edge_Weight"]].rename(columns={"Source": "Node"}),
                      table[["Target", "Edge_Weight"]].rename(columns={"Target": "Node"})])
    nodes = ends.groupby("Node", sort=False)["Edge_Weight"].agg(Degree="size", Mean_Edge_Weight="mean").reset_index()
    nodes["Mean_Edge_Weight"] = nodes["Mean_Edge_Weight"].round(6)
    nodes["Network"] = label
    return table, nodes


def to_cytoscape(model, prefix, group=None, sample=None, top=500, min_score=None, genes=None):
    """Write ``<prefix>_edges.csv`` and ``<prefix>_nodes.csv``; returns their paths."""
    edges, nodes = cytoscape_tables(model, group, sample, top, min_score, genes)
    folder = os.path.dirname(os.fspath(prefix))
    if folder:
        os.makedirs(folder, exist_ok=True)
    paths = (f"{os.fspath(prefix)}_edges.csv", f"{os.fspath(prefix)}_nodes.csv")
    edges.to_csv(paths[0], index=False)
    nodes.to_csv(paths[1], index=False)
    return paths


def to_edge_list(model, path, group=None, sample=None, top=None, min_score=None, genes=None):
    """Write the pairs of one network with their scores to a csv (or tsv when the name ends in .tsv); returns the table."""
    table = model.get_edges(group=group, sample=sample, top=top, min_score=min_score, genes=genes)
    folder = os.path.dirname(os.fspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    table.to_csv(path, index=False, sep="\t" if str(path).endswith(".tsv") else ",")
    return table
