"""Plot individually selected clusterings from result directories.

Edit PLOTS below, then run:

    python mln/plot_all_clusterings.py

Each selected clustering gets PCA, UMAP, and t-SNE figures via
``plot_clusterings.py``. For Louvain, the final field can be ``none`` to plot
its result regardless of size, or an integer to select the result only when
Louvain detected that many clusters.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------
# User configuration: choose methods separately for each result folder.
# ---------------------------------------------------------------------

PLOTS = [
    ## BASELINE
    {
         "base_dir": Path("output/string_net/clustering/baseline_k2-25/RNA_k2-25/RNA_k2-25"),
         "clusterings": ["cosine,hierarchical,6", "cosine, louvain, none"],
    },
    {
        "base_dir": Path("output/string_net/clustering/baseline_k2-25/DNA_k2-25/DNA_k2-25"),
        "clusterings": ["euclidean,hierarchical,4", "euclidean,kmeans,3"],
    },
    ## PAGERANK
    # {
    #     "base_dir": Path("output/string_net/clustering/pagerank_k2-25/RNA_k2-25"),
    #     "clusterings": ["euclidean,hierarchical,3", "euclidean,kmeans,6"],
    # },
    # {
    #     "base_dir": Path("output/string_net/clustering/pagerank_k2-25/DNA_k2-25"),
    #     "clusterings": ["euclidean,hierarchical,2", "euclidean,hierarchical,3"],
    # },
    # ## MLN
    # {
    #     "base_dir": Path("output/string_net/clustering/MLN_pagerank_k2-25"),
    #     "clusterings": ["euclidean,kmeans,6", "cosine,louvain,none"],
    # },
]


def main() -> None:
    script = Path(__file__).with_name("plot_clusterings.py")
    missing = [
        str(item["base_dir"])
        for item in PLOTS
        if not item["base_dir"].is_dir()
    ]
    if missing:
        print("Skipping missing result directories:")
        for directory in missing:
            print(f"  {directory}")

    for item in PLOTS:
        directory = item["base_dir"]
        if not directory.is_dir():
            continue

        clusterings = item["clusterings"]
        print(f"\nPlotting {directory}: {', '.join(clusterings)}")
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--base-dir",
                str(directory),
                "--clusterings",
                *clusterings,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
