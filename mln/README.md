# Multilayer network analysis with MuxVizPy

**MuxVizPy** is a Python package for multilayer and multiplex network analysis, inspired by the original [MuxViz](http://muxviz.net/) software.
It provides tools to compute centralities, structural descriptors, mesoscale properties, percolation, and versatile visualizations—backed by [`graph-tool`](https://graph-tool.skewed.de/) and the scientific Python ecosystem.

---

## Installation

This project uses a **conda + [uv](https://docs.astral.sh/uv/) hybrid** workflow: conda provides `graph-tool` (a C++ library not available on PyPI), and uv handles all Python dependencies.

### 1. Create conda environment with graph-tool

```bash
conda create -n muxvizpy python=3.12 graph-tool -c conda-forge
conda activate muxvizpy
```

### 2. Install uv (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 3. Install the package

```bash
git clone https://github.com/your-username/MuxVizPy.git
cd MuxVizPy

# Core install
uv pip install -e .

# mln install, install the extra libraries
uv pip install -r mln/requirements-mln.txt

# With development tools (pytest, ruff, mypy)
uv pip install -e ".[dev]"
```

> **Important**: Use `uv pip install` (not `uv sync`) so that uv operates inside the activated conda environment and can see the conda-installed `graph-tool`.

### Optional: PyTorch support

For tensor decomposition and sparse tensor operations:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install torch-sparse -f https://data.pyg.org/whl/torch-2.8.0+cpu.html
uv pip install -e ".[torch]"
```

---

## MLN workflow and script examples

Run the commands below from the repository root. Paths in the examples are
relative to that directory. The supplied datasets include RNA, DNA
methylation, RPPA, and pathway-network CSV files; replace them with your own
gene-by-sample matrices and pathway edge list as needed.

### Build multiplex networks

The generalized builder accepts two or three named layers. Each `--layer`
argument is written as `NAME=CSV_PATH`; all layer matrices must share sample
IDs and use genes as rows. The pathway CSV must have `from` and `to` columns.

Two-layer example:

```bash
python mln/build_multiplex_networks.py \
  --layer RNA=mln/data/RNAscaled_TCGA_COAD.csv \
  --layer DNA_methylation=mln/data/Methylationscaled_TCGA_COAD.csv \
  --pathway_path mln/data/networks/PathwayInCancer.csv \
  --omega 1.5 --agg_func median \
  --output_dir output/pathway_in_cancer/multiplex_networks
```

Three-layer example (RNA, DNA methylation, and RPPA):

```bash
python mln/build_multiplex_networks.py \
  --layer RNA=mln/data/RNAscaled_TCGA_COAD.csv \
  --layer DNA_methylation=mln/data/Methylationscaled_TCGA_COAD.csv \
  --layer RPPA=mln/data/RPPAscaled_TCGA_COAD.csv \
  --pathway_path mln/data/networks/PathwayInCancer.csv \
  --omega 1.5 --agg_func median \
  --output_dir output/pathway_in_cancer/multiplex_networks_3layer
```

For compatibility with existing two-layer commands and pipeline configs, the
builder also accepts `--rna_path FILE --methyl_path FILE` in place of the two
`--layer` arguments. `build_multiplex_networks_RNA_DNA.py` is the retained
RNA/DNA-specific version and can be run directly with:

```bash
python mln/build_multiplex_networks_RNA_DNA.py \
  --rna_path mln/data/RNAscaled_TCGA_COAD.csv \
  --methyl_path mln/data/Methylationscaled_TCGA_COAD.csv \
  --pathway_path mln/data/networks/PathwayInCancer.csv \
  --omega 1.5 --agg_func median \
  --output_dir output/pathway_in_cancer/multiplex_networks
```

### Compute multilayer PageRank

Point PageRank at the root containing the generated patient network folders:

```bash
python mln/run_pagerank.py \
  --input-dir output/pathway_in_cancer/multiplex_networks_3layer \
  --output-dir output/pathway_in_cancer/pagerank/MLN_3layer \
  --alpha 0.90 --tol 1e-10 --max-iter 5000
```

For PageRank on one molecular matrix and a pathway network, use the
single-layer script instead:

```bash
python mln/run_pagerank_single.py \
  --input-path mln/data/RNAscaled_TCGA_COAD.csv \
  --pathway-path mln/data/networks/PathwayInCancer.csv \
  --output-dir output/pathway_in_cancer/pagerank/RNA
```

### Run clustering

Cluster directly on an original gene-by-sample matrix:

```bash
python mln/run_clustering.py \
  --input-path mln/data/RNAscaled_TCGA_COAD.csv \
  --input-type original \
  --output-dir output/pathway_in_cancer/clustering/RNA_original \
  --clinical-file mln/data/Clinical_features.csv
```

Cluster on multilayer PageRank output (the default input type is `pagerank`):

```bash
python mln/run_clustering.py \
  --input-path output/pathway_in_cancer/pagerank/MLN_3layer \
  --input-type pagerank \
  --output-dir output/pathway_in_cancer/clustering/MLN_3layer \
  --clinical-file mln/data/Clinical_features.csv \
  --k-min 2 --k-max 5 --distances euclidean cosine correlation
```

To prepare pathway-node matrices before clustering an original matrix, run:

```bash
python mln/prepare_pathway_matrices.py \
  --pathway-path mln/data/networks/PathwayInCancer.csv \
  --dna-path mln/data/Methylationscaled_TCGA_COAD.csv \
  --rna-path mln/data/RNAscaled_TCGA_COAD.csv \
  --output-dir output/pathway_in_cancer/processed
```

### Run the configured pipeline

`run_pipeline.py` reads one of the YAML files in `mln/configs/` and runs the
enabled stages. Its current network-construction step uses the legacy RNA/DNA
inputs; use the direct builder command above for a three-layer network.

```bash
python mln/run_pipeline.py --config mln/configs/clustering_MLN_STRING_net_pagerank.yaml
```

Skip stages or run clustering alone with:

```bash
python mln/run_pipeline.py --config mln/configs/clustering_MLN_pagerank.yaml --skip-network --skip-pagerank
python mln/run_pipeline.py --config mln/configs/clustering_RNA_original.yaml --only-clustering
```

### Compare all seven omics setups fairly

To compare the contribution of each omics layer and their integration, use
`run_omics_comparison.py`. It first normalizes TCGA sample IDs, then restricts
**every setup to the same samples shared by RPPA, RNA, and DNA methylation that
also have a Tumor group and a CMS label**. It saves the filtered matrices and
cohort label table under `shared_cohort/`, then runs:

1. Single-layer: RPPA, RNA, and DNA methylation.
2. Pairwise: RPPA + RNA, RPPA + DNA methylation, and RNA + DNA methylation.
3. Three-layer: RPPA + RNA + DNA methylation.

With the currently supplied CSVs, the shared CMS cohort contains **224 tumor
samples** (CMS1: 43, CMS2: 54, CMS3: 37, CMS4: 90). The script recomputes this
intersection from the files at runtime, so it will adapt if the inputs change.
It also combines all seven clustering metric tables into
`seven_setups_metrics.csv` under the configured output directory.

Run the complete comparison from the repository root:

```bash
python mln/run_omics_comparison.py \
  --config mln/configs/clustering_MLN_7setups_STRING_net.yaml
```

The YAML config sets STRING as the shared pathway topology and contains the
input paths and common network, PageRank, and clustering parameters. Mass
Spectrometry is intentionally excluded; RPPA is the proteomics layer.
To make summary plots from the seven per-setup metrics files after the run:

```bash
python mln/plot_metrics.py output/string_net/TCGA_COAD_CMS_7setups
```

### Plot and inspect results

Plot metrics from all `ALL_clustering_metrics.csv` files below a result root:

```bash
python mln/plot_metrics.py output/pathway_in_cancer
```

Plot a specific clustering result (the selected assignment and its saved PCA,
UMAP, and t-SNE coordinate files must be present):

```bash
python mln/plot_clusterings.py \
  --base-dir output/pathway_in_cancer/clustering/MLN_3layer \
  --clusterings euclidean,hierarchical,3 cosine,hierarchical,2 cosine,louvain,none
```

`plot_selected_clusterings.py` runs multiple plotting selections defined in
its `PLOTS` list. Edit the listed result directories and clusterings, then run:

```bash
python mln/plot_selected_clusterings.py
```

The following visualization scripts use paths or settings configured inside
the file, so edit their constants before running them on a different result:

```bash
python mln/visualize_for_k.py   # silhouette score vs. k
python mln/true_labels.py       # embeddings colored by Normal/CMS labels
python mln/visualize_graphs.py  # one patient's multiplex graph layer
```

`clustering_metrics.py` contains metric and stability functions imported by
`run_clustering.py`; it is a library module rather than a standalone command.
Use `--help` on command-line scripts to see their available options, for
example `python mln/run_clustering.py --help`.
