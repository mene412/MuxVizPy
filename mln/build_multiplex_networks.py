"""Build patient multiplex networks from two or three molecular layers.

Each layer is a gene-by-sample CSV and all layers share one pathway topology.
For each sample shared by every input matrix, the pathway adjacency is weighted
within each layer by the product of endpoint values. Corresponding nodes are
coupled pairwise across layers with weight ``omega * value_i * value_j``.
The resulting network is saved as GraphML and as a sparse supra-adjacency
matrix for the multilayer PageRank workflow.

The legacy ``--rna_path`` and ``--methyl_path`` options remain supported. To
provide arbitrary layer names or three layers, repeat ``--layer NAME=CSV``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import graph_tool as gt
import numpy as np
import pandas as pd
import scipy.sparse as sp


def load_and_preprocess_data(
    layer_paths: Dict[str, Path],
    pathway_path: Path,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Load molecular matrices and a pathway edge list, then validate them.

    Matrices must have genes as rows and samples as columns. Values are parsed
    as numbers, gene names and sample IDs are stripped of surrounding spaces,
    and missing measurements are filled with each gene's median across
    samples. Every layer must have at least one sample in common with the
    others, and pathway rows must contain ``from`` and ``to`` columns.

    Args:
        layer_paths: Ordered mapping from layer name to its molecular CSV.
        pathway_path: CSV containing the shared pathway topology.

    Returns:
        Pair of cleaned layer matrices and the cleaned pathway edge list.

    Raises:
        ValueError: If a matrix is empty, has a gene with no measurements,
            contains non-finite values, or required pathway columns are absent.
    """
    matrices = {}
    for layer_name, path in layer_paths.items():
        matrix = pd.read_csv(path, index_col=0)
        if matrix.empty:
            raise ValueError(f"The {layer_name} matrix is empty: {path}")

        matrix.index = matrix.index.astype(str).str.strip()
        matrix.columns = matrix.columns.astype(str).str.strip()
        matrix = matrix.apply(pd.to_numeric, errors="coerce")

        missing_count = int(matrix.isna().sum().sum())
        if missing_count:
            gene_medians = matrix.median(axis=1)
            all_missing = gene_medians[gene_medians.isna()].index.tolist()
            if all_missing:
                raise ValueError(
                    f"{layer_name} has {len(all_missing)} genes with no numeric "
                    "measurements; their missing values cannot be imputed."
                )
            matrix = matrix.T.fillna(gene_medians).T
            print(
                f"Imputed {missing_count} missing {layer_name} values "
                "with gene-wise medians across samples."
            )

        if not np.isfinite(matrix.to_numpy(dtype=float)).all():
            raise ValueError(
                f"{layer_name} matrix contains non-finite values after preprocessing."
            )
        matrices[layer_name] = matrix.astype(float)

    shared_samples = set.intersection(
        *(set(matrix.columns) for matrix in matrices.values())
    )
    if not shared_samples:
        raise ValueError("The molecular matrices have no samples in common.")
    if any(set(matrix.columns) != shared_samples for matrix in matrices.values()):
        print(
            f"Warning: layer sample columns differ; using the "
            f"{len(shared_samples)} samples shared by all layers."
        )

    pathway = pd.read_csv(pathway_path)
    required = {"from", "to"}
    if not required.issubset(pathway.columns):
        raise ValueError(
            "Pathway file must contain 'from' and 'to' columns; "
            f"found {list(pathway.columns)}."
        )

    pathway = pathway[["from", "to"]].dropna().copy()
    pathway["from"] = pathway["from"].astype(str).str.strip()
    pathway["to"] = pathway["to"].astype(str).str.strip()
    pathway = pathway[(pathway["from"] != "") & (pathway["to"] != "")]
    if pathway.empty:
        raise ValueError("The pathway file contains no valid interactions.")

    pathway_nodes = set(pathway["from"]) | set(pathway["to"])
    pathway_genes = {
        gene.strip()
        for node in pathway_nodes
        for gene in node.split(",")
        if gene.strip()
    }
    measured_genes = set().union(
        *(set(matrix.index) for matrix in matrices.values())
    )
    unmeasured = pathway_genes - measured_genes
    if unmeasured:
        print(
            f"Warning: {len(unmeasured)} of {len(pathway_genes)} pathway genes "
            "are absent from all molecular matrices; they will be ignored when "
            "complex-node values are aggregated. A node with no measured genes "
            "gets value zero."
        )

    return matrices, pathway


def extract_pathway_nodes(pathway: pd.DataFrame) -> List[str]:
    """Return sorted unique node names appearing in the pathway edge list.

    Comma-separated complex names remain a single network node.

    Args:
        pathway: Edge list with ``from`` and ``to`` columns.

    Returns:
        Sorted list of distinct pathway node names.
    """
    nodes = set(pathway["from"]) | set(pathway["to"])
    return sorted(nodes)


def aggregate_complex_value(
    node_name: str,
    sample_values: pd.Series,
    agg_func: str = "mean",
) -> float:
    """Get a sample-specific value for a gene or complex pathway node.

    For a complex, values of component genes present in ``sample_values`` are
    combined by mean or median. A node with no measured component genes gets
    value zero.

    Args:
        node_name: Gene name or comma-separated complex name.
        sample_values: One sample's molecular values indexed by gene name.
        agg_func: Aggregation method, either ``mean`` or ``median``.

    Returns:
        Aggregated floating-point molecular value.

    Raises:
        ValueError: If ``agg_func`` is unsupported.
    """
    genes = [gene.strip() for gene in node_name.split(",") if gene.strip()]
    available = [gene for gene in genes if gene in sample_values.index]
    if not available:
        return 0.0

    values = sample_values.loc[available].to_numpy(dtype=float)
    if agg_func == "mean":
        return float(np.mean(values))
    if agg_func == "median":
        return float(np.median(values))
    raise ValueError(f"Unsupported complex-node aggregation: {agg_func}")


def build_patient_multiplex(
    patient_id: str,
    layer_matrices: Dict[str, pd.DataFrame],
    pathway: pd.DataFrame,
    omega: float = 1.0,
    agg_func: str = "mean",
) -> Tuple[sp.csr_matrix, Dict[str, int], Dict[int, str], gt.Graph, pd.DataFrame]:
    """Build a weighted multiplex graph for one sample across all input layers.

    Every layer uses the same directed pathway topology. Each intra-layer edge
    is scaled by the product of its endpoint values. Every pair of layers is
    coupled symmetrically at each physical node with weight ``omega`` times
    the two layer-specific values.

    Layer blocks are ordered as they appear in ``layer_matrices``. Within each
    block, physical nodes use the sorted order returned by
    :func:`extract_pathway_nodes`.

    Args:
        patient_id: Sample ID present in every layer matrix.
        layer_matrices: Ordered mapping from layer name to gene-by-sample data.
        pathway: Shared pathway edge list with ``from`` and ``to`` columns.
        omega: Pairwise inter-layer coupling strength.
        agg_func: Complex-node aggregation method (``mean`` or ``median``).

    Returns:
        Tuple containing the CSR supra-adjacency matrix, node-name-to-index
        mapping, reverse index-to-name mapping, graph-tool graph, and a table
        of per-node values with one column per layer.
    """
    if len(layer_matrices) not in (2, 3):
        raise ValueError("Multiplex networks must contain two or three layers.")
    if not np.isfinite(omega) or omega < 0:
        raise ValueError("omega must be a finite non-negative number.")
    if agg_func not in {"mean", "median"}:
        raise ValueError("agg_func must be 'mean' or 'median'.")

    layer_names = list(layer_matrices)
    nodes = extract_pathway_nodes(pathway)
    n_nodes = len(nodes)
    if n_nodes == 0:
        raise ValueError("The pathway contains no nodes.")
    node_to_id = {node: idx for idx, node in enumerate(nodes)}
    id_to_node = {idx: node for node, idx in node_to_id.items()}

    # Create one sparse adjacency matrix for the shared directed topology.
    edge_rows = []
    edge_cols = []
    for source, target in pathway[["from", "to"]].itertuples(index=False, name=None):
        if source in node_to_id and target in node_to_id:
            edge_rows.append(node_to_id[source])
            edge_cols.append(node_to_id[target])
    topology = sp.coo_matrix(
        (np.ones(len(edge_rows)), (edge_rows, edge_cols)),
        shape=(n_nodes, n_nodes),
        dtype=float,
    ).tocsr()

    layer_values = {}
    weighted_intra = []
    for layer_name, matrix in layer_matrices.items():
        if patient_id not in matrix.columns:
            raise KeyError(f"Sample {patient_id!r} is missing from layer {layer_name!r}.")
        sample_values = matrix[patient_id]
        values = np.asarray(
            [aggregate_complex_value(node, sample_values, agg_func) for node in nodes],
            dtype=float,
        )
        layer_values[layer_name] = values
        diagonal = sp.diags(values, format="csr")
        weighted_intra.append((diagonal @ topology @ diagonal).tocsr())

    n_layers = len(layer_names)
    blocks = [[None for _ in range(n_layers)] for _ in range(n_layers)]
    for layer_idx, adjacency in enumerate(weighted_intra):
        blocks[layer_idx][layer_idx] = adjacency

    # Couple every distinct layer pair using corresponding physical nodes.
    for first in range(n_layers):
        for second in range(first + 1, n_layers):
            weights = omega * layer_values[layer_names[first]] * layer_values[layer_names[second]]
            coupling = sp.diags(weights, format="csr")
            blocks[first][second] = coupling
            blocks[second][first] = coupling

    supra_adj = sp.bmat(blocks, format="csr")

    # Store only nonzero supra-adjacency entries in the graph-tool graph.
    coo = supra_adj.tocoo()
    graph = gt.Graph(directed=True)
    graph.add_vertex(n_layers * n_nodes)
    if coo.nnz:
        graph.add_edge_list(np.column_stack((coo.row, coo.col)))
        edge_weight = graph.new_edge_property("double")
        edge_weight.a = coo.data
        graph.ep["weight"] = edge_weight

    vertex_name = graph.new_vertex_property("string")
    vertex_layer = graph.new_vertex_property("int")
    vertex_layer_name = graph.new_vertex_property("string")
    vertex_value = graph.new_vertex_property("double")
    for layer_idx, layer_name in enumerate(layer_names):
        offset = layer_idx * n_nodes
        for node_idx, node_name in enumerate(nodes):
            vertex = offset + node_idx
            vertex_name[vertex] = node_name
            vertex_layer[vertex] = layer_idx
            vertex_layer_name[vertex] = layer_name
            vertex_value[vertex] = layer_values[layer_name][node_idx]

    graph.vp["name"] = vertex_name
    graph.vp["layer"] = vertex_layer
    graph.vp["layer_name"] = vertex_layer_name
    # Retain this property name for compatibility with existing plotting code.
    graph.vp["expression_or_methylation_val"] = vertex_value

    node_attributes = pd.DataFrame({"node_name": nodes})
    for layer_name in layer_names:
        node_attributes[layer_name] = layer_values[layer_name]
    node_attributes.index = pd.RangeIndex(n_nodes, name="node_id")

    return supra_adj, node_to_id, id_to_node, graph, node_attributes


def save_multiplex_network(
    output_dir: Path,
    patient_id: str,
    layer_names: List[str],
    supra_adj: sp.csr_matrix,
    graph: gt.Graph,
    node_attributes: pd.DataFrame,
    omega: float,
    agg_func: str,
) -> Path:
    """Save a sample's graph, supra-adjacency matrix, and node values.

    Each sample/configuration gets a folder whose name includes the layer
    names, coupling strength, and aggregation method. Filenames retain the
    suffixes consumed by ``run_pagerank.py``.

    Args:
        output_dir: Root output directory.
        patient_id: Sample ID used in filenames.
        layer_names: Ordered names of the multiplex layers.
        supra_adj: Sparse supra-adjacency matrix.
        graph: Graph-tool representation of the multiplex graph.
        node_attributes: Physical-node values for all layers.
        omega: Pairwise inter-layer coupling strength.
        agg_func: Complex-node aggregation method.

    Returns:
        Path to the created sample/configuration directory.
    """
    layer_tag = "-".join(
        "".join(char if char.isalnum() or char in "_.-" else "_" for char in name)
        for name in layer_names
    )
    folder_name = f"{patient_id}_layers_{layer_tag}_omega_{omega}_agg_func_{agg_func}"
    patient_dir = output_dir / folder_name
    patient_dir.mkdir(parents=True, exist_ok=True)

    graph.save(str(patient_dir / f"{patient_id}_multiplex.graphml"))
    sp.save_npz(patient_dir / f"{patient_id}_supra_adj.npz", supra_adj)
    node_attributes.to_csv(patient_dir / f"{patient_id}_node_attributes.csv")
    return patient_dir


def _parse_layer_specification(specification: str) -> Tuple[str, Path]:
    """Parse one ``NAME=CSV`` layer command-line value."""
    if "=" not in specification:
        raise argparse.ArgumentTypeError("Layer must use the form NAME=CSV_PATH.")
    name, path = specification.split("=", 1)
    name = name.strip()
    if not name or not path.strip():
        raise argparse.ArgumentTypeError("Layer name and CSV path must be non-empty.")
    return name, Path(path.strip())


def parse_arguments() -> argparse.Namespace:
    """Parse generalized layer inputs and multiplex construction options.

    Use repeated ``--layer NAME=CSV`` options for two or three arbitrary
    layers. The legacy ``--rna_path`` and ``--methyl_path`` options can still
    be used together for the original RNA/DNA workflow.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Build two- or three-layer multiplex networks from omics and pathway data."
    )
    parser.add_argument(
        "--layer",
        action="append",
        type=_parse_layer_specification,
        metavar="NAME=CSV",
        help="Layer name and gene-by-sample CSV; repeat for each layer (2 or 3).",
    )
    parser.add_argument("--rna_path", type=Path, help="Legacy RNA matrix CSV.")
    parser.add_argument("--methyl_path", type=Path, help="Legacy DNA methylation matrix CSV.")
    parser.add_argument(
        "--pathway_path",
        type=Path,
        required=True,
        help="Pathway edge-list CSV with 'from' and 'to' columns.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output/multiplex_networks"),
        help="Root directory for sample network folders.",
    )
    parser.add_argument("--omega", type=float, default=1.0, help="Pairwise inter-layer coupling strength.")
    parser.add_argument(
        "--agg_func",
        choices=("mean", "median"),
        default="mean",
        help="How to aggregate component genes in complex pathway nodes.",
    )
    args = parser.parse_args()

    if args.layer:
        if args.rna_path or args.methyl_path:
            parser.error("Use either --layer options or the legacy RNA/DNA options, not both.")
        if len(args.layer) not in (2, 3):
            parser.error("Provide exactly two or three --layer options.")
        layer_paths = dict(args.layer)
        if len(layer_paths) != len(args.layer):
            parser.error("Layer names must be unique.")
    else:
        if not args.rna_path or not args.methyl_path:
            parser.error("Provide two or three --layer options, or both --rna_path and --methyl_path.")
        layer_paths = {
            "RNA": args.rna_path,
            "DNA_methylation": args.methyl_path,
        }

    args.layer_paths = layer_paths
    return args


def main() -> None:
    """Build and save one multiplex network for each shared sample."""
    args = parse_arguments()
    for layer_name, path in args.layer_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Input file for layer {layer_name!r} not found: {path}")
    if not args.pathway_path.is_file():
        raise FileNotFoundError(f"Pathway file not found: {args.pathway_path}")
    if not np.isfinite(args.omega) or args.omega < 0:
        raise ValueError("--omega must be a finite non-negative number.")

    print("Loading molecular layers and pathway data...")
    layer_matrices, pathway = load_and_preprocess_data(
        args.layer_paths,
        args.pathway_path,
    )
    patients = sorted(
        set.intersection(*(set(matrix.columns) for matrix in layer_matrices.values()))
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layer_names = list(layer_matrices)
    print(f"Found {len(patients)} samples shared by all {len(layer_names)} layers.")

    for index, patient_id in enumerate(patients, start=1):
        supra_adj, _, _, graph, node_attributes = build_patient_multiplex(
            patient_id=patient_id,
            layer_matrices=layer_matrices,
            pathway=pathway,
            omega=args.omega,
            agg_func=args.agg_func,
        )
        patient_dir = save_multiplex_network(
            output_dir=args.output_dir,
            patient_id=patient_id,
            layer_names=layer_names,
            supra_adj=supra_adj,
            graph=graph,
            node_attributes=node_attributes,
            omega=args.omega,
            agg_func=args.agg_func,
        )
        print(f"[{index}/{len(patients)}] Saved multiplex network: {patient_dir}")

    print("Multiplex network generation completed.")


if __name__ == "__main__":
    main()
