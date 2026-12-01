"""Run a fair CMS comparison across three single, three pairwise, and one
three-layer omics setup.

Before running any analysis, this script normalizes TCGA sample-ID punctuation
and builds one cohort shared by RPPA, RNA, DNA methylation, and clinical CMS
annotations. The same saved cohort matrices and labels are then used for all
seven PageRank and clustering workflows.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml


def normalize_sample_id(sample_id: object) -> str:
    """Normalize TCGA sample IDs so dots and hyphens compare consistently."""
    return str(sample_id).strip().replace(".", "-")


def prepare_shared_cohort(
    matrix_paths: dict[str, Path],
    clinical_path: Path,
    cohort_dir: Path,
) -> tuple[dict[str, Path], Path, pd.DataFrame]:
    """Save all input matrices restricted to one shared tumor/CMS cohort.

    The selected samples must occur in every molecular matrix and have both
    ``group == Tumor`` and a non-missing ``CMScaller`` label in the clinical
    table. Molecular values and feature sets are otherwise preserved.

    Args:
        matrix_paths: Mapping from omics name to gene-by-sample CSV path.
        clinical_path: Clinical metadata CSV with participant, group, and CMS.
        cohort_dir: Directory receiving the filtered matrices and cohort table.

    Returns:
        Tuple of filtered matrix paths, filtered clinical CSV path, and the
        cohort table indexed by canonical sample ID.

    Raises:
        ValueError: If files have duplicate normalized IDs, required clinical
            columns are absent, or no labeled shared tumor samples remain.
    """
    matrices = {}
    normalized_samples = {}

    for omics_name, path in matrix_paths.items():
        matrix = pd.read_csv(path, index_col=0)
        matrix.index = matrix.index.astype(str).str.strip()
        if matrix.index.has_duplicates:
            raise ValueError(f"{omics_name} matrix has duplicate feature names: {path}")

        canonical_columns = [normalize_sample_id(value) for value in matrix.columns]
        if len(set(canonical_columns)) != len(canonical_columns):
            raise ValueError(
                f"{omics_name} matrix has duplicate sample IDs after normalization."
            )
        matrix.columns = canonical_columns
        matrices[omics_name] = matrix
        normalized_samples[omics_name] = set(canonical_columns)

    clinical = pd.read_csv(
        clinical_path,
        usecols=["participant_tissue", "group", "CMScaller"],
    )
    clinical["participant_tissue"] = clinical["participant_tissue"].map(
        normalize_sample_id
    )
    if clinical["participant_tissue"].duplicated().any():
        duplicates = clinical.loc[
            clinical["participant_tissue"].duplicated(keep=False),
            "participant_tissue",
        ].unique()
        raise ValueError(
            "Clinical metadata has duplicate participant_tissue IDs after "
            f"normalization, including: {list(duplicates[:5])}"
        )

    common_samples = set.intersection(*normalized_samples.values())
    clinical = clinical.set_index("participant_tissue")
    labeled_tumor_samples = set(
        clinical.index[
            clinical["group"].astype(str).str.strip().str.lower().eq("tumor")
            & clinical["CMScaller"].notna()
            & clinical["CMScaller"].astype(str).str.strip().ne("")
        ]
    )
    cohort_ids = sorted(common_samples & labeled_tumor_samples)
    if not cohort_ids:
        raise ValueError(
            "No samples are shared across all omics and labeled as Tumor with a CMS subtype."
        )

    cohort_dir.mkdir(parents=True, exist_ok=True)
    filtered_paths = {}
    for omics_name, matrix in matrices.items():
        filtered = matrix.loc[:, cohort_ids]
        filtered_path = cohort_dir / f"{omics_name}.csv"
        filtered.to_csv(filtered_path)
        filtered_paths[omics_name] = filtered_path

    cohort = clinical.loc[cohort_ids, ["group", "CMScaller"]].copy()
    cohort.index.name = "participant_tissue"
    clinical_output = cohort_dir / "clinical_CMS_cohort.csv"
    cohort.reset_index().to_csv(clinical_output, index=False)
    cohort["CMScaller"].value_counts().sort_index().rename_axis(
        "CMS"
    ).to_csv(cohort_dir / "cms_sample_counts.csv", header=["n_samples"])

    return filtered_paths, clinical_output, cohort


def run_command(command: list[str]) -> None:
    """Print and run one pipeline command, stopping if it fails."""
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def run_clustering(
    pagerank_dir: Path,
    output_dir: Path,
    clinical_file: Path,
    settings: dict,
) -> None:
    """Run the shared clustering and CMS evaluation settings on PageRank files."""
    command = [
        sys.executable,
        "mln/run_clustering.py",
        "--input-path", str(pagerank_dir),
        "--input-type", "pagerank",
        "--output-dir", str(output_dir),
        "--clinical-file", str(clinical_file),
        "--k-min", str(settings.get("k_min", 2)),
        "--k-max", str(settings.get("k_max", 6)),
        "--distances", *settings.get(
            "distances", ["euclidean", "cosine", "correlation"]
        ),
        "--n-repeats-stability", str(settings.get("n_repeats_stability", 100)),
        "--stability-fraction", str(settings.get("stability_fraction", 0.8)),
        "--louvain-n-neighbors", str(settings.get("louvain_n_neighbors", 20)),
        "--louvain-resolution", str(settings.get("louvain_resolution", 0.5)),
        "--louvain-metric", str(settings.get("louvain_metric", "cosine")),
        "--random-state", str(settings.get("random_state", 42)),
    ]
    if settings.get("louvain_mutual", False):
        command.append("--louvain-mutual")
    run_command(command)


def run_comparison(config_path: Path) -> Path:
    """Prepare the matched cohort and run all seven requested omics setups.

    The three single-layer setups use the single-layer PageRank script. The
    three pairwise and one three-layer setups use the generalized multiplex
    builder followed by multilayer PageRank. Every PageRank directory is then
    evaluated with the same clustering settings and clinical cohort.

    Args:
        config_path: YAML file specifying inputs, output root, and parameters.

    Returns:
        Path to the combined metrics CSV for the seven setups.
    """
    with config_path.open() as stream:
        config = yaml.safe_load(stream)

    data = config["data"]
    matrix_paths = {
        name: Path(path)
        for name, path in data["layers"].items()
    }
    expected_names = {"RPPA", "RNA", "DNA_methylation"}
    if set(matrix_paths) != expected_names:
        raise ValueError(
            "The comparison config must define exactly RPPA, RNA, and "
            "DNA_methylation under data.layers."
        )

    output_root = Path(config["output_dir"])
    cohort_dir = output_root / "shared_cohort"
    filtered_paths, clinical_path, cohort = prepare_shared_cohort(
        matrix_paths,
        Path(data["clinical_file"]),
        cohort_dir,
    )
    print(
        f"Using the same {len(cohort)} tumor samples with CMS labels "
        f"for all seven setups. CMS counts: "
        f"{cohort['CMScaller'].value_counts().sort_index().to_dict()}"
    )

    pathway_path = Path(data["pathway"])
    network_settings = config.get("network", {})
    pagerank_settings = config.get("pagerank", {})
    clustering_settings = config.get("clustering", {})
    omega = str(network_settings.get("omega", 1.5))
    agg_func = str(network_settings.get("aggregation", "median"))
    alpha = str(pagerank_settings.get("alpha", 0.9))
    tolerance = str(pagerank_settings.get("tolerance", 1e-10))
    max_iterations = str(pagerank_settings.get("max_iterations", 5000))

    setups = [
        ("single_RPPA", ("RPPA",)),
        ("single_RNA", ("RNA",)),
        ("single_DNA_methylation", ("DNA_methylation",)),
        ("pair_RPPA_RNA", ("RPPA", "RNA")),
        ("pair_RPPA_DNA_methylation", ("RPPA", "DNA_methylation")),
        ("pair_RNA_DNA_methylation", ("RNA", "DNA_methylation")),
        ("triple_RPPA_RNA_DNA_methylation", ("RPPA", "RNA", "DNA_methylation")),
    ]
    # Preserve the three single-modality PageRank baselines.
    for setup_name, layer_names in setups[:3]:
        condition_dir = output_root / setup_name
        pagerank_dir = condition_dir / "pagerank"
        command = [
            sys.executable,
            "mln/run_pagerank_single.py",
            "--input-path", str(filtered_paths[layer_names[0]]),
            "--pathway-path", str(pathway_path),
            "--output-dir", str(pagerank_dir),
            "--alpha", alpha,
            "--tol", tolerance,
            "--max-iter", max_iterations,
        ]
        run_command(command)
        run_clustering(
            pagerank_dir,
            condition_dir / "clustering",
            clinical_path,
            clustering_settings,
        )

    # Run each of the three pairwise combinations and the full multiplex.
    for setup_name, layer_names in setups[3:]:
        condition_dir = output_root / setup_name
        network_dir = condition_dir / "multiplex_networks"
        pagerank_dir = condition_dir / "pagerank"
        command = [sys.executable, "mln/build_multiplex_networks.py"]
        for layer_name in layer_names:
            command.extend([
                "--layer",
                f"{layer_name}={filtered_paths[layer_name]}",
            ])
        command.extend([
            "--pathway_path", str(pathway_path),
            "--output_dir", str(network_dir),
            "--omega", omega,
            "--agg_func", agg_func,
        ])
        run_command(command)
        run_command([
            sys.executable,
            "mln/run_pagerank.py",
            "--input-dir", str(network_dir),
            "--output-dir", str(pagerank_dir),
            "--alpha", alpha,
            "--tol", tolerance,
            "--max-iter", max_iterations,
        ])
        run_clustering(
            pagerank_dir,
            condition_dir / "clustering",
            clinical_path,
            clustering_settings,
        )

    # Combine the seven per-setup metric tables for direct comparison.
    metric_tables = []
    for setup_name, _ in setups:
        metrics_path = output_root / setup_name / "clustering" / "ALL_clustering_metrics.csv"
        metrics = pd.read_csv(metrics_path)
        metrics.insert(0, "setup", setup_name)
        metrics.insert(1, "cohort_size", len(cohort))
        metric_tables.append(metrics)

    combined_metrics = pd.concat(metric_tables, ignore_index=True)
    combined_path = output_root / "seven_setups_metrics.csv"
    combined_metrics.to_csv(combined_path, index=False)
    print(f"\nAll seven setups completed. Combined metrics: {combined_path}")
    return combined_path


def main() -> None:
    """Parse the config path and run the seven-setup comparison."""
    parser = argparse.ArgumentParser(
        description=(
            "Run three single-omics, three pairwise, and one three-omics "
            "CMS comparison on one shared sample cohort."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("mln/configs/clustering_MLN_7setups_STRING_net.yaml"),
        help="YAML setup file (default: the seven-setup STRING configuration).",
    )
    args = parser.parse_args()
    run_comparison(args.config)


if __name__ == "__main__":
    main()
