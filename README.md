# GID: Graph Inferred Deconvolution

![GID overview](GID_figure_main.png)

GID infers a protein–protein association network for every sample of a multi-omics cohort. A graph convolutional
autoencoder is trained on the omic profiles of the genes, with STRING as the prior network. The cosine similarity of the
learned gene embeddings gives a population level network, and a leave-one-out step in the style of LIONESS turns it into
one network per sample. The average of the sample networks within a tissue is the tissue level network.

The input is one table per omic, a prior network and, if the samples fall into groups (tissue, subtype, condition), a
table with the group of each sample. The output is a folder with the networks, which the [`gidx`](gidx/README.md)
package opens. The code of the manuscript is in this repository too, see
[Reproducing the manuscript](#reproducing-the-manuscript).

## Installation

```
git clone https://github.com/Mohamedema/GID.git
cd GID
conda env create -f environment.yml
conda activate gid
pip install -e gidx
```

The environment file installs GID in editable mode, and `gidx` reads the results of a run (it needs no PyTorch). Without
conda, `pip install -r requirements.txt` followed by `pip install -e .` and `pip install -e gidx` does the same. On a
GPU machine install the CUDA build of PyTorch first (pytorch.org) and use `--device cuda` when training.

The code is tested with Python 3.13, PyTorch 2.15, PyTorch Geometric 2.8, pandas 3.1, NumPy 2.5 and scikit-learn 1.9. The
tests also pass with pandas 2.2, NumPy 2.1 and scikit-learn 1.5.

## Quick start

This simulates a study of 150 samples with three omics and trains GID on it. It takes under a minute on a laptop CPU.

```
gid simulate --n-omics 3 --out runs/simulated
gid run --layer mrna=runs/simulated/mrna.csv --layer protein=runs/simulated/protein.csv \
    --layer crispr=runs/simulated/crispr.csv --groups runs/simulated/samples.csv --group-column group \
    --prior runs/simulated/prior.tsv --low-variance 0 --out runs/simulated/run --epochs 200
```

`gid run` checks the input, trains the model and writes the networks to `runs/simulated/run`. `--epochs 200` keeps it
short (the default is the 1000 epochs of the paper) and `--low-variance 0` keeps every simulated feature (the default
drops the 20% of the features with the lowest variance in each omic). `gid info runs/simulated/run` summarises the run
and `gid --help` lists the commands. The result opens with `gidx`:

```python
import gidx

m = gidx.gid_model("runs/simulated/run")
m.get_edges(group="Group A", top=10)                    # strongest pairs of a group, with their prior score
m.compare_groups("Group A", "Group B", fdr_max=0.05)    # pairs that differ between two groups
```

## Tutorial

```
pip install jupyterlab
cd notebooks
jupyter lab gid_simulated_tutorial.ipynb
```

[`notebooks/gid_simulated_tutorial.ipynb`](notebooks/gid_simulated_tutorial.ipynb) runs GID on simulated data from the
input tables to the comparison of two groups. The number of samples, omics and genes is set in its settings cell
(section 0). Set `OWN` in the same cell to your own tables and the same notebook runs on them.

## Your own data

```
gid check --layer mrna=mrna.csv --layer protein=protein.csv --groups samples.csv --group-column tissue \
    --string-links 9606.protein.links.v12.0.txt.gz --string-info 9606.protein.info.v12.0.txt.gz
```

`gid check` reads the tables and reports the samples and genes the model would use, without training. `gid run` takes
the same arguments and `--out runs/my_run`, and `gidx.gid_model("runs/my_run")` opens the result. The notebook does the
same through `OWN`.

Each omic is a table with the samples in rows, the genes in columns and the sample ids in the first column (csv, tsv,
txt or xlsx, gzipped or not; `--orientation samples_in_columns` reads the transposed layout). `--discrete cnv` marks an
omic of calls such as copy number. A sample has to be in at least two omics. The `--groups` table has one row per sample
with the same ids and a column with the group; `gid run` does not need it, and without it all samples form one group.
The genes kept are those in every omic and in the prior network, after the 20% of the features with the lowest variance
of each omic are dropped (`--low-variance`).

The STRING files come from the Download page of string-db.org: choose Homo sapiens and take
`9606.protein.links.v12.0.txt.gz` (scored links between proteins) and `9606.protein.info.v12.0.txt.gz` (the proteins
with their names). The manuscript used version 12.0 (version-12-0.string-db.org). Another prior network goes in as an
edge list with the columns `gene_a`, `gene_b` and `score` (`--prior`).

The network of every sample is stored as the upper triangle of a genes by genes matrix, so the size grows with the
square of the genes: 1000 samples and 2000 genes take about 8 GB. `gid run` stops if the disk is too small.

## Reproducing the manuscript

This repository holds the code of the manuscript *Graph inferred deconvolution of sample-specific protein–protein
association networks* (Emam, Monteiro, Gonçalves and Antunes): the model, the analysis of 1,007 cancer cell lines of the
Cancer Dependency Map (five omic layers, 28 tissue types), the comparison with LIONESS, SSN and BONOBO, the mutation
analysis, the TCGA-BRCA validation and the code of the figures.

The figures are drawn with R 4.3 or newer and the packages ggplot2, dplyr, tidyr, readr, stringr, ggrepel, cowplot,
scales, circlize, ComplexHeatmap, ape and ggsci (ragg and ggrastr are used when they are installed). Cytoscape with the
py4cytoscape package is needed only for the network figures.

### Data

The raw files come from Cell Model Passports, Project Score, STRING and the resources listed in
[`data/README.md`](data/README.md), which also gives the file names that the scripts expect and the table that each step
writes. Put the downloads in `data/raw/`. The scripts expect the two STRING files unpacked (`gunzip` the `.gz` files).

### Running the analysis

Every step is a module with its own command line (`python -m gid.<module> --help`). The scripts in `scripts/` run the
steps in order. `RAW` is the folder with the downloads (`data/raw` by default) and `DEVICE` is `cpu` or `cuda`.

```
DEVICE=cuda bash scripts/run_depmap.sh      # cell lines, STRING as prior network
DEVICE=cuda bash scripts/run_tcga.sh        # TCGA-BRCA tumours
DEVICE=cuda bash scripts/run_hippie.sh      # cell lines, HIPPIE as prior network
bash scripts/make_figures.sh
```

The steps of `run_depmap.sh` one at a time:

**1. Input.** Missing values are replaced by the feature mean and recorded in a mask, the 20% of features with the lowest
variance are dropped in each layer, and the genes found in all five layers and in STRING (1,998) are kept. The STRING
scores are rescaled to [0, 1] among these genes.

```
python -m gid.preprocess --raw data/raw --out data/depmap
```

**2. Training.** The hyperparameters are in `configs/depmap_gid.json` (Table 1 of the manuscript); the seed is 42. With
`--layers` the model is trained on one layer only, which gives the single omic models of Figure 2.

```
python -m gid.train --data data/depmap --out runs/depmap/all_omics --config configs/depmap_gid.json --device cuda
python -m gid.train --data data/depmap --out runs/depmap/protein --layers protein --config configs/depmap_gid.json
```

**3. Networks.** The population network, the network of every sample (LIONESS in the embedding space) and the tissue
networks. The sample networks are written as the upper triangle of each matrix, about 8 GB for the cell lines.

```
python -m gid.infer --data data/depmap --model runs/depmap/all_omics/model.pt --out runs/depmap/all_omics --device cuda
```

**4. Evaluation.** Recovery of CORUM and STRING pairs by the population network (ROC), resolution of the tissue of origin
by the sample networks (Calinski–Harabasz and Davies–Bouldin indices, tissue and organ system similarity), and the
benchmark against LIONESS, SSN and BONOBO. `--name` labels the output files; the single omic models are evaluated in the
same way with their own name.

```
python -m gid.evaluate --data data/depmap --population runs/depmap/all_omics/population_network.npy \
    --corum data/raw/corum_humanComplexes.txt --name all_omics --out results
python -m gid.resolution --data data/depmap --networks runs/depmap/all_omics/sample_networks.npy \
    --name all_omics --anatomy data/tissue_anatomy.csv --similarity --out results
python -m gid.benchmark --data data/depmap --networks runs/depmap/all_omics/sample_networks.npy --out results/benchmark
```

**5. Tissue level analyses.** The probability that a pair is associated in each tissue, the CORUM complexes specific to a
tissue (95th percentile of each tissue network, density of the complex, 90th percentile rule) and the overlap between
tissues (Jaccard index of the top 60% of the pairs, overall and within each reference resource).

```
python -m gid.association --data data/depmap --networks runs/depmap/all_omics/sample_networks.npy --out results
python -m gid.complexes --networks runs/depmap/all_omics/tissue_networks.npy --names runs/depmap/all_omics/tissue_names.txt \
    --genes data/depmap/genes.txt --corum data/raw/corum_humanComplexes.txt --out results
python -m gid.conservation --data data/depmap --networks runs/depmap/all_omics/tissue_networks.npy \
    --names runs/depmap/all_omics/tissue_names.txt --references data/raw --out results
```

CORUM lists a subunit twice in a few complexes. `gid.complexes --unique-genes` counts such a subunit once; without it the
complex is counted as listed.

**6. Validation and applications.** Enrichment of IntAct and SynLethDB pairs among the highest scoring edges, the
differential association analysis of every gene with at least five mutated cell lines in tissues that also hold wild
type lines (one folder per gene in `results/mutations`), the first degree network of the leukaemia seed genes of Open
Targets in the haematopoietic and lymphoid network, and the pooled sample embeddings.

```
python -m gid.validation intact --data data/depmap --file data/raw/Cancer.txt \
    --networks runs/depmap/all_omics/tissue_networks.npy --names runs/depmap/all_omics/tissue_names.txt \
    --tissue "Haematopoietic and Lymphoid" --out results
python -m gid.validation synlethdb --data data/depmap --file data/raw/Human.SL.detailed.tsv \
    --population runs/depmap/all_omics/population_network.npy --all-cells --suffix _SynLethDB_population --out results
python -m gid.mutations --data data/depmap --networks runs/depmap/all_omics/sample_networks.npy \
    --genomics data/raw/cell_line_mutations.csv --targets data/raw/open_targets_leukaemia.tsv --out results/mutations
python -m gid.seed_network --data data/depmap --networks runs/depmap/all_omics/tissue_networks.npy \
    --names runs/depmap/all_omics/tissue_names.txt --targets data/raw/open_targets_leukaemia.tsv --out results
python -m gid.pooling --data data/depmap --model runs/depmap/all_omics/model.pt --out results
```

`gid.mutations` models the score of each association as `tissue + status` and reports the coefficient of status
(mutated against wild type within a tissue) with a Welch test, a limma test as a second opinion, TREAT, a permutation of
the status within tissues and a leave-one-tissue-out check. `--genes RB1 SMARCA4` restricts the run to some genes, and
genes that are finished are skipped when the command is repeated.

**7. Enrichment of the first degree genes.** `gid.seed_network` also writes the genes of the complete first degree
neighbourhood (`Luk_lioness_1st_degree_first_degree_genes.txt`). Run them through g:Profiler (Homo sapiens, g:SCS
correction, annotated genes as the statistical domain; GO:BP, GO:CC, KEGG, TRANSFAC and Human Phenotype Ontology) and
save the table of the web server as `results/gprofiler_first_degree.csv`.

#### TCGA-BRCA

`run_tcga.sh` expects `fpkm_data.csv`, `gistic_data.csv` and `sample_classes.csv` in `data/raw/tcga_brca/`. The model has
two layers (mRNA and copy number), the PAM50 subtypes take the place of the tissues, and the graph is built without
a threshold on the STRING score (`configs/tcga_brca.json`). The tumour networks take about 26 GB.

#### Another prior network

`gid.preprocess --prior` replaces STRING by an edge list with the columns `gene_a`, `gene_b` and `score` (tab
separated, gene symbols). `run_hippie.sh` trains and analyses the model with HIPPIE this way and writes to
`results/hippie/`.

## Tests

```
pip install -e ".[dev]"
pytest
```

The tests use small synthetic data and run in under a minute. The numerical parts are checked against independent
implementations (scikit-learn, SciPy, statsmodels and the limma port of inmoose) or against hand computed values, and one
test runs the command line steps one after the other as in `scripts/run_depmap.sh`.

## Repository layout

```
gid/        the package, one module per step
gidx/       reads the run folders (pip install -e gidx)
notebooks/  the tutorial on simulated data and on your own tables
scripts/    shell scripts that run the steps in order
configs/    hyperparameters of the DepMap and TCGA models
R/          figure scripts in R
python/     figure scripts in Python
tests/      unit tests and a test of the whole chain
data/       tissue_anatomy.csv, the raw files (data/raw) and the processed input
```

## Citation and license

The manuscript is not published yet; until it is, please cite this repository (see `CITATION.cff`). The code is
released under the MIT license.
