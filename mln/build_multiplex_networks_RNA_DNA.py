"""Build and save patient-specific RNA/DNA methylation multiplex networks.

The command-line workflow loads gene-by-sample molecular matrices and a
pathway edge list, then creates one two-layer network for each sample shared
by both matrices. Intra-layer pathway edges and inter-layer node couplings are
weighted by that sample's molecular values. Outputs include GraphML, a sparse
supra-adjacency matrix, and node-attribute CSVs.
"""

import argparse
import os
import pandas as pd
import numpy as np
import scipy.sparse as sp
import graph_tool as gt
from typing import Dict, List, Tuple

from MuxVizPy.utils import parsing as parsing_utils


def load_and_preprocess_data(
    rna_path: str, 
    methyl_path: str, 
    pathway_path: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate molecular matrices and the pathway edge list.

    RNA and methylation matrices are expected to have genes as rows and
    samples as columns. Values are converted to numbers; missing values are
    filled with the corresponding gene's median across samples. The pathway
    table must contain ``from`` and ``to`` columns. Differences between the
    two sets of sample columns and pathway nodes missing from the RNA matrix
    are reported, since later processing uses shared samples and assigns
    missing node values zero.

    Args:
        rna_path: Path to the RNA expression CSV.
        methyl_path: Path to the DNA methylation CSV.
        pathway_path: Path to the pathway interaction CSV.

    Returns:
        Tuple of ``(rna_matrix, methylation_matrix, pathway_edges)``.

    Raises:
        ValueError: If a matrix contains a gene with no numeric measurements,
            non-finite values remain, or the pathway columns are missing.
    """
    rna_df = pd.read_csv(rna_path, index_col=0)
    methyl_df = pd.read_csv(methyl_path, index_col=0)
    pathway_df = pd.read_csv(pathway_path)

    # These matrices are expected to contain gene x sample numeric values.
    # Missing molecular measurements would otherwise propagate NaNs into
    # weighted adjacency matrices and make PageRank invalid. Impute each
    # gene's missing measurements with its median across samples.
    for matrix_name, matrix in (
        ("RNA", rna_df),
        ("methylation", methyl_df),
    ):
        matrix = matrix.apply(pd.to_numeric, errors="coerce")
        missing_count = int(matrix.isna().sum().sum())
        if missing_count:
            gene_medians = matrix.median(axis=1)
            all_missing_genes = gene_medians[gene_medians.isna()].index
            if len(all_missing_genes):
                raise ValueError(
                    f"{matrix_name} matrix has {len(all_missing_genes)} genes "
                    "with no numeric measurements; cannot median-impute them."
                )
            matrix = matrix.T.fillna(gene_medians).T
            print(
                f"Imputed {missing_count} missing {matrix_name} values "
                "with gene-wise medians across samples."
            )

        if not np.isfinite(matrix.to_numpy(dtype=float)).all():
            raise ValueError(
                f"{matrix_name} matrix contains non-finite values after preprocessing."
            )

        if matrix_name == "RNA":
            rna_df = matrix
        else:
            methyl_df = matrix

    missing_columns = set(rna_df.columns).symmetric_difference(methyl_df.columns)
    if missing_columns:
        print(
            f"Warning: RNA and methylation sample columns differ; "
            f"the network builder will use their {len(set(rna_df.columns) & set(methyl_df.columns))} "
            "shared samples."
        )

    required_pathway_columns = {"from", "to"}
    if not required_pathway_columns.issubset(pathway_df.columns):
        raise ValueError(
            "Pathway file must contain 'from' and 'to' columns; "
            f"found {list(pathway_df.columns)}."
        )

    pathway_nodes = set(
        pathway_df["from"].dropna().astype(str).str.strip()
    ) | set(
        pathway_df["to"].dropna().astype(str).str.strip()
    )
    measured_genes = set(rna_df.index.astype(str).str.strip())
    unmeasured_nodes = pathway_nodes - measured_genes
    if unmeasured_nodes:
        print(
            f"Warning: {len(unmeasured_nodes)} of {len(pathway_nodes)} "
            "STRING nodes are absent from the molecular matrices; their "
            "values will be set to zero."
        )
    
    return rna_df, methyl_df, pathway_df


def extract_pathway_nodes(pathway_df: pd.DataFrame) -> List[str]:
    """Return sorted unique node names appearing in pathway edge endpoints.

    Comma-separated complex names are kept as one pathway node.

    Args:
        pathway_df: Edge list with ``from`` and ``to`` columns.

    Returns:
        Sorted list of distinct non-missing endpoint names.
    """
    nodes = set(pathway_df["from"].dropna().unique()).union(
        set(pathway_df["to"].dropna().unique())
    )
    return sorted(list(nodes))


def aggregate_complex_value(
    complex_node: str, 
    patient_col: pd.Series, 
    agg_func: str = "mean"
) -> float:
    """Aggregate a sample's molecular values for a pathway node.

    A simple node uses its matching gene value. For a complex node, the values
    of component genes present in the sample series are combined using the
    selected mean or median. If no component genes are present, zero is used.

    Args:
        complex_node: Single gene name or comma-separated complex name.
        patient_col: Molecular values for one sample, indexed by gene name.
        agg_func: ``mean`` or ``median`` aggregation method.

    Returns:
        The aggregated value as a float.
    """
    genes = [g.strip() for g in complex_node.split(",")]
    # Filter only genes actually present in the patient's matrix
    available_genes = [g for g in genes if g in patient_col.index]
    
    if not available_genes:
        return 0.0  # Fallback default if no gene is found in the dataset
    
    values = patient_col.loc[available_genes].to_numpy(dtype=float)
    
    if agg_func == "median":
        return float(np.median(values))
    else:  # Default: mean
        return float(np.mean(values))


def build_patient_multiplex(
    patient_id: str,
    rna_df: pd.DataFrame,
    methyl_df: pd.DataFrame,
    pathway_df: pd.DataFrame,
    omega: float = 1.0,
    agg_func: str = "mean"
) -> Tuple[sp.csr_matrix, Dict[str, int], Dict[int, str], gt.Graph, pd.DataFrame]:
    """Construct the patient's weighted RNA/methylation multiplex network.

    Layer 0 represents RNA and layer 1 represents DNA methylation. Each layer
    uses the pathway topology, with an edge weight scaled by the product of its
    endpoint values. Corresponding nodes across layers are coupled with weight
    ``omega * rna_value * methylation_value``.

    Args:
        patient_id: Sample column shared by both molecular matrices.
        rna_df: Gene-by-sample RNA expression matrix.
        methyl_df: Gene-by-sample DNA methylation matrix.
        pathway_df: Pathway edge list with ``from`` and ``to`` columns.
        omega: Strength of coupling between corresponding layer nodes.
        agg_func: Aggregation method for component genes in complex nodes.

    Returns:
        Tuple containing the CSR supra-adjacency matrix, node-name-to-index
        mapping, reverse index-to-name mapping, graph-tool multiplex graph,
        and per-node RNA/methylation attribute DataFrame.
    """
    nodes = extract_pathway_nodes(pathway_df)
    N = len(nodes)
    print(f"{N} nodes in the network")
    node_to_id = {node: idx for idx, node in enumerate(nodes)}
    id_to_node = {idx: node for idx, node in enumerate(nodes)}

    # 1. Intra-Layer Graph Construction (Pathway)
    # Initializes a new directed graph using graph-tool
    g_intra = gt.Graph(directed=True)
    # Add N vertices to the graph
    g_intra.add_vertex(N)
    
    edge_list = []
    for _, row in pathway_df.iterrows():
        u_str, v_str = str(row["from"]).strip(), str(row["to"]).strip()
        if u_str in node_to_id and v_str in node_to_id:
            edge_list.append((node_to_id[u_str], node_to_id[v_str]))

    # Add all validated edges  
    g_intra.add_edge_list(edge_list)
    
    # Intra-layer adjacency matrix NxN in SciPy Sparse CSR format
    intra_adj = gt.spectral.adjacency(g_intra).tocsr()
    # Both layers share the same intra-layer pathway topology
    intra_networks = [intra_adj, intra_adj]
    
    # 2. Compute RNA and Methylation profiles for the specific patient
    patient_rna = rna_df[patient_id]
    patient_methyl = methyl_df[patient_id]
    
    rna_vals = np.array([aggregate_complex_value(node, patient_rna, agg_func) for node in nodes])
    methyl_vals = np.array([aggregate_complex_value(node, patient_methyl, agg_func) for node in nodes])
    
    node_attributes_df = pd.DataFrame({
        "node_name": nodes,
        "rna_expression": rna_vals,
        "dna_methylation": methyl_vals
    }, index=[node_to_id[node] for node in nodes])

    # 3. Intra-Layer Weighted Construction
    D_rna = sp.diags(rna_vals, format="csr")
    D_methyl = sp.diags(methyl_vals, format="csr")

    # Double diagonal multiplication scales row u by Value_u and column v by Value_v
    intra_adj_rna = D_rna @ intra_adj @ D_rna
    intra_adj_methyl = D_methyl @ intra_adj @ D_methyl

    # Combine weighted intra-layer topologies into block-diagonal structure
    intra_block = sp.block_diag([intra_adj_rna, intra_adj_methyl], format="csr")
    
    # 4. Inter-Layer Weighted Construction
    # Compute node-specific interlayer coupling weights: omega * rna * methylation
    interlayer_weights = omega * rna_vals * methyl_vals

    # Off-diagonal blocks: Weighted diagonal coupling between replica nodes across layers
    inter_diag = sp.diags(interlayer_weights, format="csr")

    # Create off-diagonal blocks for 2 layers (Layer 0 <-> Layer 1)
    inter_block = sp.bmat([
        [None, inter_diag],
        [inter_diag, None]
    ], format="csr")

    # Final supra-adjacency matrix (2N x 2N)
    supra_adj = intra_block + inter_block

    # 5. Generate Integrated graph-tool Graph
    g_multi = gt.Graph(directed=True)
    g_multi.add_vertex(2 * N)  # N nodes at layer 0 + N nodes at layer 1
    
    # Add edges from the supra-adjacency matrix
    coo = supra_adj.tocoo()
    g_multi.add_edge_list(np.vstack([coo.row, coo.col]).T)
    ep_weight = g_multi.new_edge_property("double")
    ep_weight.a = coo.data
    g_multi.ep["weight"] = ep_weight
    
    # Node and edge properties
    vp_name = g_multi.new_vertex_property("string")
    vp_layer = g_multi.new_vertex_property("int")
    vp_value = g_multi.new_vertex_property("double")
    
    for i in range(N):
        # Layer 0 (RNA)
        v0 = i
        vp_name[v0] = id_to_node[i]
        vp_layer[v0] = 0
        vp_value[v0] = rna_vals[i]
        
        # Layer 1 (Methylation)
        v1 = i + N
        vp_name[v1] = id_to_node[i]
        vp_layer[v1] = 1
        vp_value[v1] = methyl_vals[i]
        
    g_multi.vp["name"] = vp_name
    g_multi.vp["layer"] = vp_layer
    g_multi.vp["expression_or_methylation_val"] = vp_value
    
    return supra_adj, node_to_id, id_to_node, g_multi, node_attributes_df


def save_multiplex_network(
    output_dir: str,
    patient_id: str,
    supra_adj: sp.csr_matrix,
    g_multi: gt.Graph,
    node_attributes_df: pd.DataFrame,
    omega: float = 1.0,
    agg_func: str = "mean"
) -> None:
    """Save multiplex graph artifacts in a patient/configuration subdirectory.

    The folder name includes the patient ID, ``omega``, and aggregation
    method. It contains a GraphML graph, compressed sparse supra-adjacency
    matrix, and CSV of per-node RNA and methylation values.

    Args:
        output_dir: Root directory under which patient folders are created.
        patient_id: Sample identifier used in filenames and folder name.
        supra_adj: Sparse multiplex supra-adjacency matrix.
        g_multi: Graph-tool representation of the multiplex network.
        node_attributes_df: Per-node RNA and methylation values.
        omega: Inter-layer coupling strength included in the folder name.
        agg_func: Complex-node aggregation method included in the folder name.
    """
    # Format directory name with patient ID, omega, and agg_func
    folder_name = f"{patient_id}_omega_{omega}_agg_func_{agg_func}"
    patient_dir = os.path.join(output_dir, folder_name)
    os.makedirs(patient_dir, exist_ok=True)
    
    # Save complete Graph in GraphML format
    graphml_path = os.path.join(patient_dir, f"{patient_id}_multiplex.graphml")
    g_multi.save(graphml_path)
    
    # Save Supra-Adjacency Matrix in compressed sparse NPZ format
    npz_path = os.path.join(patient_dir, f"{patient_id}_supra_adj.npz")
    sp.save_npz(npz_path, supra_adj)
    
    # Save Node Attributes to CSV
    attr_path = os.path.join(patient_dir, f"{patient_id}_node_attributes.csv")
    node_attributes_df.to_csv(attr_path)


def parse_arguments() -> argparse.Namespace:
    """Parse molecular input paths, network output options, and parameters.

    Returns:
        Namespace containing the parsed command-line options.
    """
    parser = argparse.ArgumentParser(
        description="Build multi-layer patient multiplex networks from omics and pathway data."
    )
    parser.add_argument(
        "--rna_path",
        type=str,
        required=True,
        help="Path to RNA data CSV (rows=genes, columns=samples).",
    )
    parser.add_argument(
        "--methyl_path",
        type=str,
        required=True,
        help="Path to Methylation data CSV (rows=genes, columns=samples).",
    )
    parser.add_argument(
        "--pathway_path",
        type=str,
        required=True,
        help="Path to pathway interactions CSV with 'from' and 'to' columns.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output/multiplex_networks",
        help="Root directory where output patient folders are stored (default: output/multiplex_networks).",
    )
    parser.add_argument(
        "--omega",
        type=float,
        default=1.0,
        help="Inter-layer coupling strength (default: 1.0).",
    )
    parser.add_argument(
        "--agg_func",
        type=str,
        choices=["mean", "median"],
        default="mean",
        help="Aggregation method for complex nodes: 'mean' or 'median' (default: mean).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    print("Loading datasets...")
    rna_df, methyl_df, pathway_df = load_and_preprocess_data(
        rna_path=args.rna_path,
        methyl_path=args.methyl_path,
        pathway_path=args.pathway_path,
    )

    patients = sorted(
        list(set(rna_df.columns).intersection(set(methyl_df.columns)))
    )
    print(f"Found {len(patients)} common patients.")

    print(
        f"Starting multiplex generation (omega={args.omega}, agg_func={args.agg_func})..."
    )
    for idx, p_id in enumerate(patients):
        supra_adj, node_to_id, id_to_node, g_multi, node_attrs = (
            build_patient_multiplex(
                patient_id=p_id,
                rna_df=rna_df,
                methyl_df=methyl_df,
                pathway_df=pathway_df,
                omega=args.omega,
                agg_func=args.agg_func,
            )
        )

        save_multiplex_network(
            output_dir=args.output_dir,
            patient_id=p_id,
            supra_adj=supra_adj,
            g_multi=g_multi,
            node_attributes_df=node_attrs,
            omega=args.omega,
            agg_func=args.agg_func,
        )
        print(
            f"[{idx+1}/{len(patients)}] Saved multiplex network for patient: {p_id}"
        )

    print("Processing complete!")
