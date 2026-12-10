# gidx

Reads the results of a [GID](https://github.com/Mohamedema/GID) run. GID trains the model and writes a folder, `gidx` opens the
folder and gives the networks, the statistics and the plots, the way `mofax` does for MOFA. It needs numpy, pandas, SciPy and
matplotlib and not PyTorch, so a run folder can be copied from the cluster and opened on a laptop. The network of every sample
stays on disk and is read in blocks.

## Install

From a clone of the GID repository, in the conda environment of its README:

```
pip install -e gidx
```

The UMAP plot needs `umap-learn`, which that environment already has.

## Use

```python
import gidx

m = gidx.gid_model("runs/my_cohort")                      # the folder written by `gid run`
m.get_edges(group="Lung", top=20)                         # strongest pairs of the Lung network, with their prior score
m.get_neighbours("TP53", group="Lung")
m.get_edge_scores([("TP53", "MDM2")], with_group=True)    # that pair in every sample
m.compare_groups("Lung", "Breast", fdr_max=0.05)
m.group_similarity()

gidx.plot.set_style()                                     # figures in the style of Nature, also for plots of your own
gidx.plot.embeddings(m, method="umap")
gidx.plot.group_similarity(m)
gidx.plot.edge_heatmap(m, m.compare_groups("Lung", "Breast").head(30))
gidx.export.to_cytoscape(m, "out/lung", group="Lung", top=300)
```

`compare_groups` is a Welch test of every edge of the graph, sample network against sample network. The sample networks are not
independent, so the p values rank the pairs and are not calibrated. The test has no covariates: when the two sets cut through
the groups (mutated against wild type lines, for example), use `gid.mutations`, which adjusts for the group.

The plots are made for a printed page. The font is Arial, or the first of Helvetica, Liberation Sans, Nimbus Sans, FreeSans and
DejaVu Sans that is installed, the text is 5 to 7 pt, the lines are thin and the figures are 89 mm (one column) or 183 mm (two
columns) wide. A function draws its own figure in that style unless it is given an `ax`; `gidx.plot.set_style()` applies the style
to the figures that you make, and `gidx.plot.mm(183)` gives a width in inches for `figsize`. Heatmaps use `Spectral_r`, and groups
the colours of `gidx.plot.PALETTE`, whose first eight stay apart for readers with red-green or blue-yellow colour blindness.
`gidx.plot.panel_labels(axes)` writes the letters a, b, c above the panels. `plt.savefig("figure.pdf")` keeps the text editable and
a png is saved at 600 dpi.

`help(gidx.GIDModel)` lists the methods, and `notebooks/gid_simulated_tutorial.ipynb` in the GID repository uses most of them.

## Tests

```
pip install -e ".[dev]"
pytest
```

MIT license.
