"""Create comparison figures for selected clustering results.

The script reads cluster assignments, saved PCA/UMAP/t-SNE coordinates,
clinical metadata, and clustering metrics. For each requested result it writes
a figure comparing cluster labels with tumor/normal groups and, when available,
a separate tumor-only figure comparing clusters with CMS labels.
"""

from pathlib import Path
import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------


sns.set_theme(style="whitegrid", context="notebook")


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

def load_data(metadata_file, metrics_file):
    """Read the sample metadata and clustering metrics CSV files.

    Args:
        metadata_file: Path to the CSV containing sample-level annotations.
        metrics_file: Path to the CSV containing clustering evaluation rows.

    Returns:
        A pair of DataFrames: ``(metadata, metrics)``.
    """
    metadata = pd.read_csv(metadata_file)
    metrics = pd.read_csv(metrics_file)

    return metadata, metrics


def load_saved_embeddings(cluster_file):
    """Load PCA, UMAP, and t-SNE coordinates paired with an assignments file.

    The assignments filename must end in ``_assignments.csv``. The matching
    coordinate CSVs are expected beside it, with a ``sample_id`` column and
    the relevant two coordinate columns. Returned tables are indexed by
    normalized sample ID and use the common dimension names ``Dimension 1``
    and ``Dimension 2``.

    Args:
        cluster_file: Path to the selected cluster assignment CSV.

    Returns:
        A mapping from embedding name to its sample-indexed coordinate table.

    Raises:
        ValueError: If the assignment filename or coordinate columns are
            invalid.
        FileNotFoundError: If a matching coordinate file is missing.
    """

    suffix = "_assignments"
    if not cluster_file.stem.endswith(suffix):
        raise ValueError(
            f"Cannot determine coordinate filenames from assignment file: "
            f"{cluster_file}"
        )

    prefix = cluster_file.stem[:-len(suffix)]
    coordinate_files = {
        "PCA": (f"{prefix}_pca.csv", ("PC1", "PC2")),
        "UMAP": (f"{prefix}_umap_coordinates.csv", ("dim1", "dim2")),
        "t-SNE": (f"{prefix}_tsne_coordinates.csv", ("dim1", "dim2")),
    }

    embeddings = {}
    for name, (filename, coordinate_columns) in coordinate_files.items():
        path = cluster_file.parent / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing saved {name} coordinates for {cluster_file}: {path}"
            )

        coordinates = pd.read_csv(path)
        required = {"sample_id", *coordinate_columns}
        missing = required.difference(coordinates.columns)
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {sorted(missing)}"
            )

        coordinates = coordinates[
            ["sample_id", *coordinate_columns]
        ].copy()
        coordinates["sample_id"] = (
            coordinates["sample_id"].astype(str).str.strip()
        )
        coordinates = coordinates.drop_duplicates("sample_id").set_index(
            "sample_id"
        )
        coordinates.columns = ["Dimension 1", "Dimension 2"]
        embeddings[name] = coordinates

    return embeddings


# ---------------------------------------------------------------------
# Cluster assignment discovery
# ---------------------------------------------------------------------

def find_cluster_file(base_dir, distance, algorithm, k):
    """Find the assignment CSV matching a distance, algorithm, and cluster count.

    The search prefers ``base_dir/all_samples`` when present, otherwise it
    searches ``base_dir``. Both filenames and directory names are checked.
    If multiple candidates remain ambiguous, the function prints them and
    returns ``None`` rather than selecting one arbitrarily.

    Args:
        base_dir: Root directory containing clustering outputs.
        distance: Distance name to match, such as ``cosine``.
        algorithm: Clustering algorithm name to match.
        k: Cluster count to match, or ``None`` for methods without a fixed k.

    Returns:
        The matching assignment path, or ``None`` if there is no unique match.
    """

    search_root = base_dir / "all_samples"

    if not search_root.exists():
        search_root = base_dir

    candidates = []

    for path in search_root.rglob("*.csv"):
        name = path.name.lower()
        full_path = str(path.relative_to(base_dir)).lower()

        if not any(
            token in name
            for token in ("assignment", "cluster_label", "cluster_labels")
        ):
            continue

        if algorithm not in full_path:
            continue

        if algorithm != "louvain" and distance not in full_path:
            continue

        if k is not None:
            # Match a complete k value: k2 must not also match k20-k25.
            if not re.search(rf"(?<![a-z0-9])k(?:_|-)?{k}(?!\d)", full_path):
                continue

        candidates.append(path)

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        exact_candidates = [
            path for path in candidates
            if "assignments" in path.name.lower()
        ]

        if len(exact_candidates) == 1:
            return exact_candidates[0]

        print(
            f"  Multiple assignment files match "
            f"{algorithm}, {distance}, k={k}:"
        )

        for path in candidates:
            print(f"    {path}")

        print("  Skipping this clustering to avoid choosing incorrectly.")
        return None

    print(
        f"  No assignment file found for "
        f"{algorithm}, {distance}, k={k}."
    )

    return None


def load_cluster_labels(path):
    """Load and normalize sample IDs and cluster labels from an assignment CSV.

    Common sample and cluster column names are recognized. If no recognized
    name is present, the first column is treated as the sample ID and the
    remaining column must be unambiguous.

    Args:
        path: Path to the assignment CSV.

    Returns:
        A DataFrame indexed by sample ID with one ``cluster`` column.

    Raises:
        ValueError: If the file is empty or its sample/cluster columns cannot
            be identified.
    """

    df = pd.read_csv(path)

    if df.empty or len(df.columns) < 2:
        raise ValueError(f"Invalid assignment file: {path}")

    sample_candidates = [
        "sample_id",
        "sample",
        "participant_tissue",
        "patient_id",
        "patient",
    ]

    cluster_candidates = [
        "cluster",
        "cluster_label",
        "cluster_labels",
        "label",
        "labels",
        "community",
    ]

    sample_col = next(
        (col for col in sample_candidates if col in df.columns),
        None,
    )

    cluster_col = next(
        (col for col in cluster_candidates if col in df.columns),
        None,
    )

    if sample_col is None:
        unnamed = [
            col for col in df.columns
            if str(col).lower().startswith("unnamed")
        ]

        sample_col = unnamed[0] if unnamed else df.columns[0]

    if cluster_col is None:
        remaining = [
            col for col in df.columns
            if col != sample_col
        ]

        if len(remaining) != 1:
            raise ValueError(
                f"Could not identify the cluster column in {path}. "
                f"Columns: {list(df.columns)}"
            )

        cluster_col = remaining[0]

    labels = df[[sample_col, cluster_col]].copy()
    labels.columns = ["sample_id", "cluster"]

    labels["sample_id"] = labels["sample_id"].astype(str).str.strip()

    return labels.drop_duplicates("sample_id").set_index("sample_id")


# ---------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------

def plot_panel(ax, embedding, labels, title, show_legend=False):
    """Draw one two-dimensional embedding, coloring samples by a label series.

    Samples without a label are omitted. If no labeled samples remain, the
    panel displays a short message instead of a scatter plot.

    Args:
        ax: Matplotlib axes on which to draw.
        embedding: Coordinate DataFrame indexed by sample ID.
        labels: Categorical labels indexed by sample ID.
        title: Panel title.
        show_legend: Whether to display the category legend.
    """

    plot_df = embedding.copy()
    plot_df["label"] = labels.reindex(plot_df.index)
    plot_df = plot_df.dropna(subset=["label"])

    if plot_df.empty:
        ax.set_title(f"{title}\nNo valid labels")
        return

    plot_df["label"] = plot_df["label"].astype(str)

    categories = sorted(plot_df["label"].unique())
    palette = dict(
        zip(
            categories,
            sns.color_palette("tab10", n_colors=len(categories)),
        )
    )

    sns.scatterplot(
        data=plot_df,
        x="Dimension 1",
        y="Dimension 2",
        hue="label",
        hue_order=categories,
        palette=palette,
        s=35,
        alpha=0.85,
        linewidth=0,
        legend=show_legend,
        ax=ax,
    )

    ax.set_title(title)
    ax.set_xlabel(embedding.columns[0])
    ax.set_ylabel(embedding.columns[1])

    if show_legend:
        ax.legend(
            title=None,
            loc="best",
            fontsize=8,
            frameon=True,
        )


def metric_text(row):
    """Format stability, silhouette, group ARI, and CMS ARI for a figure title.

    Missing metric values are shown as ``NA``.
    """

    def fmt(column):
        """Format one numeric metric value to three decimals or ``NA``."""
        value = row.get(column, np.nan)

        if pd.isna(value):
            return "NA"

        return f"{value:.3f}"

    return (
        f"Stability ARI: {fmt('stability_ARI')}  |  "
        f"Silhouette: {fmt('silhouette')}  |  "
        f"ARI group: {fmt('ari_group')}  |  "
        f"ARI CMS: {fmt('ari_cms')}"
    )


def plot_clusters_and_group(
    embeddings,
    cluster_labels,
    group_labels,
    method_name,
    row,
    output_path,
):
    """Save a 2-by-3 comparison of clusters and tumor/normal groups.

    Columns correspond to the available embeddings; the top row is colored by
    cluster and the bottom row by clinical group. The clustering metrics are
    included in the figure title. The figure is closed after saving.

    Args:
        embeddings: Mapping of embedding names to sample-indexed coordinates.
        cluster_labels: Cluster labels indexed by sample ID.
        group_labels: Clinical group labels indexed by sample ID.
        method_name: Clustering name used in the title.
        row: Metrics row whose values appear in the title.
        output_path: Destination image path.
    """

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 10),
    )

    embedding_names = list(embeddings.keys())

    for col, embedding_name in enumerate(embedding_names):
        embedding = embeddings[embedding_name]

        plot_panel(
            axes[0, col],
            embedding,
            cluster_labels,
            f"{embedding_name}: clusters",
            show_legend=(col == 0),
        )

        plot_panel(
            axes[1, col],
            embedding,
            group_labels,
            f"{embedding_name}: Tumor / Normal",
            show_legend=(col == 0),
        )

    fig.suptitle(
        f"{method_name}\n{metric_text(row)}",
        fontsize=13,
        y=1.02,
    )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_cms(
    embeddings,
    cms_labels,
    cluster_labels,
    method_name,
    row,
    output_path,
):
    """Save a tumor-only comparison of clusters and CMS labels.

    Samples without CMS labels are excluded. If there are no CMS labels, a
    message is printed and no figure is created. The figure is closed after
    saving.

    Args:
        embeddings: Mapping of embedding names to sample-indexed coordinates.
        cms_labels: CMS labels indexed by sample ID, with non-tumor samples
            masked as missing.
        cluster_labels: Cluster labels indexed by sample ID.
        method_name: Clustering name used in the title.
        row: Metrics row whose values appear in the title.
        output_path: Destination image path.
    """

    valid_cms = cms_labels.dropna().index

    if len(valid_cms) == 0:
        print("  No valid CMS labels; skipping CMS figure.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    for col, (embedding_name, embedding) in enumerate(
        embeddings.items()
    ):
        tumor_embedding = embedding.loc[
            embedding.index.intersection(valid_cms)
        ]

        plot_panel(
            axes[0, col],
            tumor_embedding,
            cluster_labels,
            f"{embedding_name}: clusters (Tumor only)",
            show_legend=(col == 0),
        )

        plot_panel(
            axes[1, col],
            tumor_embedding,
            cms_labels,
            f"{embedding_name}: CMS",
            show_legend=(col == 0),
        )

    fig.suptitle(
        f"{method_name} — Tumor samples only\n{metric_text(row)}",
        fontsize=12,
        y=1.02,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    """Parse plotting options and validate selected clustering specifications.

    Each ``--clusterings`` entry has the form
    ``DISTANCE,ALGORITHM,K``. The string ``none`` is accepted for ``K`` on
    Louvain selections, since Louvain chooses its own number of communities.

    Returns:
        Parsed arguments with ``clusterings`` converted to tuples of
        ``(distance, algorithm, k)``.
    """
    parser = argparse.ArgumentParser(
        description="Plot selected clustering results."
    )

    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("output/clustering/DNA_original_pathway"),
        help="Directory containing the clustering results.",
    )

    parser.add_argument(
        "--clusterings",
        nargs="+",
        default=[
            "cosine,hierarchical,2",
            "euclidean,kmeans,2",
            "correlation,hierarchical,3",
            "euclidean,kmeans,4",
            "cosine,louvain,none",
        ],
        metavar="DISTANCE,ALGORITHM,K",
        help=(
            "Selected clusterings. Specify each as "
            "'distance,algorithm,k'. Louvain does not use k; if an integer "
            "is supplied, it is ignored with a warning."
        ),
    )

    parser.add_argument(
        "--skip-cms",
        action="store_true",
        help="Do not create the tumor-only CMS comparison figure.",
    )

    args = parser.parse_args()

    selected_clusterings = []

    for item in args.clusterings:
        parts = item.split(",")

        if len(parts) != 3:
            parser.error(
                f"Invalid clustering '{item}'. "
                "Expected DISTANCE,ALGORITHM,K."
            )

        distance, algorithm, k_string = (
            part.strip().lower() for part in parts
        )

        if distance not in {
            "euclidean",
            "cosine",
            "correlation",
        }:
            parser.error(f"Unsupported distance: {distance}")

        if algorithm not in {
            "hierarchical",
            "kmeans",
            "louvain",
        }:
            parser.error(f"Unsupported algorithm: {algorithm}")

        if k_string == "none":
            k = None
        else:
            try:
                k = int(k_string)
            except ValueError:
                parser.error(f"Invalid k value: {k_string}")

            if k < 2:
                parser.error("k must be at least 2.")

        if algorithm == "louvain" and k is not None:
            print(
                f"Warning: k={k} is ignored for Louvain; "
                "Louvain determines its own number of clusters."
            )

        if algorithm != "louvain" and k is None:
            parser.error(
                f"{algorithm} requires an integer k."
            )

        selected_clusterings.append(
            (distance, algorithm, k)
        )

    args.clusterings = selected_clusterings

    return args

# ---------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------

def main():
    """Load selected analysis results and write their comparison figures.

    The script expects metadata and metrics at the configured base directory,
    finds each requested assignment file and its saved embeddings, and writes
    figures plus a compact summary under ``<base-dir>/plots``.
    """
    args = parse_args()

    base_dir = args.base_dir
    output_dir = base_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = (
        base_dir / "all_samples" / "all_samples_clustering_metrics.csv"
    )
    metadata_file = base_dir / "sample_metadata_used_for_analysis.csv"

    metadata, metrics = load_data(
        metadata_file,
        metrics_file,
    )

    metadata["participant_tissue"] = (
        metadata["participant_tissue"].astype(str).str.strip()
    )

    metadata = metadata.set_index("participant_tissue")

    selected_clusterings = args.clusterings

    group_col = "group" if "group" in metadata.columns else None
    cms_col = "CMScaller" if "CMScaller" in metadata.columns else None

    if group_col is None:
        raise ValueError(
            "The clinical metadata must contain a 'group' column."
        )

    # Restrict CMS reference labels to tumor samples.
    if cms_col is not None:
        tumor_mask = (
            metadata[group_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("tumor")
        )

        cms_labels = metadata[cms_col].where(tumor_mask)
    else:
        cms_labels = pd.Series(
            index=metadata.index,
            dtype=object,
        )

    summary_rows = []

    for distance, algorithm, k in selected_clusterings:
        print(
            f"Processing {algorithm}, {distance}, k={k}"
        )

        matching = metrics[
            (metrics["algorithm"] == algorithm)
            & (metrics["distance"] == distance)
        ].copy()

        if algorithm == "louvain" or k is None:
            matching = matching[matching["k"].isna()]
        else:
            matching = matching[matching["k"] == float(k)]

        if matching.empty:
            print("  No matching metrics row; skipping.")
            continue

        row = matching.iloc[0]

        cluster_file = find_cluster_file(
            base_dir,
            distance,
            algorithm,
            None if algorithm == "louvain" else k,
        )

        if cluster_file is None:
            continue

        labels = load_cluster_labels(cluster_file)
        embeddings = load_saved_embeddings(cluster_file)
        sample_ids = embeddings["UMAP"].index
        cluster_labels = labels["cluster"].reindex(sample_ids)

        if cluster_labels.notna().sum() == 0:
            print("  No sample IDs matched the saved coordinates; skipping.")
            continue

        method_name = (
            f"{algorithm}_{distance}"
            if algorithm != "louvain"
            else "louvain"
        )

        if algorithm != "louvain" and k is not None:
            method_name += f"_k{k}"

        combined_path = output_dir / f"{method_name}.png"
        cms_path = output_dir / "cms" / f"{method_name}_cms.png"

        if cms_col is not None and not args.skip_cms:
            cms_path.parent.mkdir(parents=True, exist_ok=True)

        plot_clusters_and_group(
            embeddings=embeddings,
            cluster_labels=cluster_labels,
            group_labels=metadata[group_col],
            method_name=method_name,
            row=row,
            output_path=combined_path,
        )

        if cms_col is not None and not args.skip_cms:
            plot_cms(
                embeddings=embeddings,
                cms_labels=cms_labels,
                cluster_labels=cluster_labels,
                method_name=method_name,
                row=row,
                output_path=cms_path,
            )

        summary_rows.append(
            {
                "distance": distance,
                "algorithm": algorithm,
                "k": None if algorithm == "louvain" else k,
                "assignment_file": str(cluster_file),
                "n_clusters": row.get("n_clusters", np.nan),
                "stability_ARI": row.get("stability_ARI", np.nan),
                "silhouette": row.get("silhouette", np.nan),
                "ari_group": row.get("ari_group", np.nan),
                "ari_cms": row.get("ari_cms", np.nan),
            }
        )

        print(f"  Saved {combined_path}")
        if cms_col is not None and not args.skip_cms:
            print(f"  Saved {cms_path}")

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(
            output_dir / "selected_clusterings_summary.csv",
            index=False,
        )

    print(f"\nFinished. Compact figures are in: {output_dir}")


if __name__ == "__main__":
    main()
