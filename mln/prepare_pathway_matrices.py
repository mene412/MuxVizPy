"""Convert gene-by-sample molecular data to pathway-node feature matrices.

Each pathway endpoint becomes one output feature. Simple nodes use their
matching gene's measurements; comma-separated complex nodes aggregate the
measurements of their component genes. The command-line workflow prepares both
DNA methylation and RNA expression matrices and writes samples-by-nodes CSVs.
"""

from pathlib import Path
from typing import List
import argparse

import numpy as np
import pandas as pd


def extract_pathway_nodes(pathway_df: pd.DataFrame) -> List[str]:
    """Return the sorted unique nodes used by the pathway edge list.

    Complex names such as ``CASP9,APPL1`` remain a single pathway node.

    Args:
        pathway_df: DataFrame with ``from`` and ``to`` endpoint columns.

    Returns:
        Sorted list of distinct non-missing endpoint names.
    """
    nodes = set(pathway_df["from"].dropna().unique()).union(
        set(pathway_df["to"].dropna().unique())
    )

    return sorted(nodes)


def aggregate_complex_value(
    complex_node: str,
    patient_col: pd.Series,
    agg_func: str = "mean",
) -> float:
    """Combine the available component-gene values for one complex node.

    For example, ``CASP9,APPL1`` uses the mean or median of those genes' values
    in the selected sample. Component genes absent from the sample series are
    ignored; if none are present, the result is zero.

    Args:
        complex_node: Comma-separated component genes, or a single gene name.
        patient_col: One sample's molecular values indexed by gene name.
        agg_func: ``mean`` or ``median`` aggregation method.

    Returns:
        Aggregated floating-point value for the pathway node.
    """
    genes = [g.strip() for g in complex_node.split(",")]

    available_genes = [
        gene for gene in genes
        if gene in patient_col.index
    ]

    if not available_genes:
        return 0.0

    values = patient_col.loc[available_genes].to_numpy(dtype=float)

    if agg_func == "median":
        return float(np.median(values))

    return float(np.mean(values))


def build_pathway_node_matrix(
    molecular_matrix: pd.DataFrame,
    pathway_nodes: List[str],
    agg_func: str = "mean",
) -> pd.DataFrame:
    """Convert a gene-by-sample matrix to a pathway-node-by-sample matrix.

    Simple pathway nodes copy the matching gene row, or receive zero if that
    gene is absent. Complex nodes are aggregated separately for each sample
    using :func:`aggregate_complex_value`.

    Args:
        molecular_matrix: DataFrame with genes as rows and samples as columns.
        pathway_nodes: Node names to include in the result.
        agg_func: Aggregation method for component genes in complex nodes.

    Returns:
        DataFrame with pathway nodes as rows and samples as columns.
    """
    molecular_matrix = molecular_matrix.copy()

    molecular_matrix.index = (
        molecular_matrix.index.astype(str).str.strip()
    )

    # Transpose once so that each patient/sample becomes a column.
    # The original molecular matrices are gene x sample.
    result = pd.DataFrame(
        index=pathway_nodes,
        columns=molecular_matrix.columns,
        dtype=float,
    )

    for node in pathway_nodes:

        if "," not in node:

            # Single-gene node.
            if node in molecular_matrix.index:
                result.loc[node] = molecular_matrix.loc[node]
            else:
                # Same fallback used by aggregate_complex_value().
                result.loc[node] = 0.0

        else:

            # Complex node.
            for sample in molecular_matrix.columns:
                result.loc[node, sample] = aggregate_complex_value(
                    node,
                    molecular_matrix[sample],
                    agg_func=agg_func,
                )

    return result


def prepare_matrix(
    molecular_path: Path,
    pathway_path: Path,
    output_path: Path,
    agg_func: str = "mean",
) -> None:
    """Prepare and save one sample-by-pathway-node feature matrix.

    The molecular CSV must have genes as rows and samples as columns. The
    pathway CSV supplies ``from`` and ``to`` node names. Missing output values
    are imputed using each pathway node's median across samples, with zero used
    for nodes whose values are all missing.

    Args:
        molecular_path: Input gene-by-sample molecular CSV.
        pathway_path: Pathway edge-list CSV.
        output_path: Destination CSV path; parent directories are created.
        agg_func: Aggregation method for complex nodes (``mean`` or ``median``).

    Raises:
        ValueError: If prepared values contain NaN or infinity after imputation.
    """

    print(f"\nLoading molecular matrix: {molecular_path}")

    molecular = pd.read_csv(
        molecular_path,
        index_col=0,
    )

    print(
        f"Input: {molecular.shape[0]} genes x "
        f"{molecular.shape[1]} samples"
    )

    print(f"Loading pathway: {pathway_path}")

    pathway_df = pd.read_csv(pathway_path)

    pathway_nodes = extract_pathway_nodes(pathway_df)

    print(
        f"Pathway network nodes: {len(pathway_nodes)}"
    )

    # Build the network-node representation.
    node_matrix = build_pathway_node_matrix(
        molecular_matrix=molecular,
        pathway_nodes=pathway_nodes,
        agg_func=agg_func,
    )

    # Transpose to sample x node because this is the format
    # expected by run_clustering.py for original matrices.
    sample_matrix = node_matrix.T

    # Make sure values are numeric.
    sample_matrix = sample_matrix.astype(float)

    # Handle missing values using node-wise median across samples.
    # This does not modify the original molecular matrix.
    if sample_matrix.isna().any().any():

        n_missing = int(
            sample_matrix.isna().sum().sum()
        )

        print(
            f"Warning: {n_missing} missing values detected. "
            "Imputing using node-wise medians."
        )

        node_medians = sample_matrix.median(axis=0)

        # Fallback for nodes with no valid values.
        node_medians = node_medians.fillna(0.0)

        sample_matrix = sample_matrix.fillna(node_medians)

    if not np.isfinite(sample_matrix.to_numpy()).all():
        raise ValueError(
            "Prepared matrix contains NaN or infinite values."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    sample_matrix.to_csv(output_path)

    print(
        f"Output: {sample_matrix.shape[0]} samples x "
        f"{sample_matrix.shape[1]} network nodes"
    )

    print(f"Saved to: {output_path}")


def main():
    """Parse file locations and prepare the configured DNA and RNA matrices.

    Each output is written as a samples-by-pathway-nodes CSV under
    ``--output-dir``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Prepare DNA and RNA matrices using nodes from a pathway CSV. "
            "Derived matrices are written outside the input data directory."
        )
    )
    parser.add_argument(
        "--pathway-path",
        type=Path,
        required=True,
        help="Pathway CSV containing 'from' and 'to' columns.",
    )
    parser.add_argument(
        "--dna-path",
        type=Path,
        default=Path("mln/data/DNAmethyl_minmax.csv"),
        help="Gene x sample DNA methylation matrix.",
    )
    parser.add_argument(
        "--rna-path",
        type=Path,
        default=Path("mln/data/RNAprof_logTPM_minmax.csv"),
        help="Gene x sample RNA expression matrix.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/pathway_in_cancer/processed"),
        help="Directory for the generated pathway-node matrices.",
    )
    args = parser.parse_args()

    dna_output = args.output_dir / "DNAmethyl_pathway_nodes.csv"
    rna_output = args.output_dir / "RNAprof_logTPM_pathway_nodes.csv"

    prepare_matrix(
        molecular_path=args.dna_path,
        pathway_path=args.pathway_path,
        output_path=dna_output,
        agg_func="mean",
    )

    prepare_matrix(
        molecular_path=args.rna_path,
        pathway_path=args.pathway_path,
        output_path=rna_output,
        agg_func="mean",
    )


if __name__ == "__main__":
    main()
