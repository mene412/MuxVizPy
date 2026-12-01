"""Draw multiplex patient networks and their RNA or DNA methylation layers.

The plotting functions expect a ``graph_tool`` graph with a vertex property
named ``layer`` (0 for RNA, 1 for DNA methylation) and a vertex property named
``expression_or_methylation_val`` for the normalized value used as node color.
Run this module directly to load and display one layer for the first patient
folder found under ``output/multiplex_networks``.
"""

import os
import matplotlib.pyplot as plt
import graph_tool as gt
from MuxVizPy import visualization
from MuxVizPy.utils import parsing as parsing_utils
import graph_tool.draw as gtdraw


def plot_patient_multiplex_3d(g_multi, patient_id: str):
    """Display both layers of one patient's multiplex graph in 3D.

    The RNA layer (index 0) and DNA methylation layer (index 1) are extracted
    from ``g_multi`` and passed to MuxVizPy, which lays them out as separate
    planes using their aggregate network. The figure is shown interactively.

    Args:
        g_multi: A ``graph_tool.Graph`` containing both layers and a vertex
            property map called ``layer``.
        patient_id: Identifier included in the figure title.
    """
    # Select each layer from the multiplex graph.
    g_layer0 = gt.GraphView(g_multi, vfilt=lambda v: g_multi.vp["layer"][v] == 0)
    g_layer1 = gt.GraphView(g_multi, vfilt=lambda v: g_multi.vp["layer"][v] == 1)

    # Copy and prune each view so its vertices are indexed independently.
    g_list = [gt.Graph(g_layer0, prune=True), gt.Graph(g_layer1, prune=True)]

    # Build the aggregate graph used to calculate the shared 3D layout.
    g_agg = parsing_utils.get_aggregate_network(g_list, obj_type="glist")

    # Render the two layers as separate planes.
    visualization.plotMultiplex(
        g_list=g_list,
        g_agg=g_agg,
        elev=25,
        azim=30,
        show_edges=True,
        edge_alpha=0.3,
        min_size=20,
        max_size=120,
        size_mode="per_layer",
    )

    plt.suptitle(f"Multiplex Network 3D - Patient: {patient_id}", fontsize=14)
    plt.show()


def plot_multiplex_side_by_side(g_multi, patient_id: str):
    """Show the RNA and DNA methylation layers in side-by-side 2D plots.

    Both layers are extracted from ``g_multi`` and drawn using a layout
    computed from the RNA layer. Node colors come from the
    ``expression_or_methylation_val`` vertex property, with a separate
    colormap for each layer. The figure is shown interactively.

    Args:
        g_multi: A ``graph_tool.Graph`` with ``layer`` and
            ``expression_or_methylation_val`` vertex properties.
        patient_id: Identifier included in the subplot titles.
    """
    # Extract and prune each layer.
    g_rna_view = gt.GraphView(g_multi, vfilt=lambda v: g_multi.vp["layer"][v] == 0)
    g_met_view = gt.GraphView(g_multi, vfilt=lambda v: g_multi.vp["layer"][v] == 1)

    g_rna = gt.Graph(g_rna_view, prune=True)
    g_met = gt.Graph(g_met_view, prune=True)

    # Use one layout for both panels, calculated from the RNA layer.
    pos = gtdraw.sfdp_layout(g_rna)

    # Create one panel for each layer.
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # RNA expression layer.
    axes[0].set_title(f"RNA Expression Layer\nPatient: {patient_id}", fontsize=12)
    gtdraw.graph_draw(
        g_rna,
        pos=pos,
        vertex_fill_color=g_rna.vp["expression_or_methylation_val"],
        vcmap=plt.cm.Blues,
        vertex_size=12,
        edge_pen_width=0.6,
        mpl_axes=axes[0]
    )

    # DNA methylation layer.
    axes[1].set_title(f"DNA Methylation Layer\nPatient: {patient_id}", fontsize=12)
    gtdraw.graph_draw(
        g_met,
        pos=pos,
        vertex_fill_color=g_met.vp["expression_or_methylation_val"],
        vcmap=plt.cm.YlOrRd,
        vertex_size=12,
        edge_pen_width=0.6,
        mpl_axes=axes[1]
    )

    # Add colorbars showing the normalized value scales.
    sm_rna = plt.cm.ScalarMappable(cmap=plt.cm.Blues, norm=plt.Normalize(vmin=0, vmax=1))
    sm_rna._A = []
    cbar_rna = fig.colorbar(sm_rna, ax=axes[0], shrink=0.7)
    cbar_rna.set_label("RNA Expression (MinMax)", fontsize=10)

    sm_met = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, norm=plt.Normalize(vmin=0, vmax=1))
    sm_met._A = []
    cbar_met = fig.colorbar(sm_met, ax=axes[1], shrink=0.7)
    cbar_met.set_label("DNA Methylation (MinMax)", fontsize=10)

    plt.tight_layout()
    plt.show()


def plot_single_layer(g_multi, patient_id: str, layer_index: int = 0):
    """Display one layer of a patient's multiplex graph in 2D.

    The selected layer is laid out with graph-tool's SFDP algorithm and node
    colors represent normalized expression or methylation values. The figure
    is shown interactively.

    Args:
        g_multi: A ``graph_tool.Graph`` with ``layer`` and
            ``expression_or_methylation_val`` vertex properties.
        patient_id: Identifier included in the plot title.
        layer_index: Layer to display: 0 for RNA expression or 1 for DNA
            methylation.

    Raises:
        ValueError: If ``layer_index`` is neither 0 nor 1.
    """
    # Select the display name and colormap for the requested layer.
    if layer_index == 0:
        layer_name = "RNA Expression"
        cmap = plt.cm.Blues
        cbar_label = "RNA Expression (Normalized)"
    elif layer_index == 1:
        layer_name = "DNA Methylation"
        cmap = plt.cm.YlOrRd
        cbar_label = "DNA Methylation (Normalized)"
    else:
        raise ValueError("layer_index must be 0 (RNA) or 1 (DNA methylation).")

    # Extract and prune the requested layer.
    g_layer_view = gt.GraphView(g_multi, vfilt=lambda v: g_multi.vp["layer"][v] == layer_index)
    g_layer = gt.Graph(g_layer_view, prune=True)

    # Calculate a 2D layout for the layer.
    pos = gtdraw.sfdp_layout(g_layer)

    # Draw the graph.
    fig, ax = plt.subplots(figsize=(10, 8))

    gtdraw.graph_draw(
        g_layer,
        pos=pos,
        vertex_fill_color=g_layer.vp["expression_or_methylation_val"],
        vcmap=cmap,
        vertex_size=14,
        edge_pen_width=0.8,
        mpl_axes=ax
    )

    # Add a colorbar to interpret node values.
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm._A = []
    cbar = fig.colorbar(sm, ax=ax, shrink=0.8)
    cbar.set_label(cbar_label, fontsize=11)

    plt.title(f"Patient: {patient_id}\nLayer {layer_index}: {layer_name}", fontsize=13)
    plt.tight_layout()
    plt.show()


def main():
    """Load and plot the selected layer for the first available patient.

    Patient graph files are expected at
    ``output/multiplex_networks/<patient>/<patient>_multiplex.graphml``.
    The ``LAYER_TO_PLOT`` setting below chooses RNA (0) or DNA methylation
    (1). Missing output directories or graph files raise ``FileNotFoundError``
    or the error raised by ``graph_tool`` when loading the graph.
    """
    output_dir = "output/multiplex_networks"

    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"Output directory '{output_dir}' does not exist.")

    # Sort patient folders so the selected patient is deterministic.
    patient_dirs = sorted([
        d for d in os.listdir(output_dir) 
        if os.path.isdir(os.path.join(output_dir, d))
    ])

    if not patient_dirs:
        raise FileNotFoundError(f"No patient folders found in '{output_dir}'.")

    # Select the first patient folder alphabetically.
    target_patient_id = patient_dirs[0]
    graphml_path = os.path.join(
        output_dir, target_patient_id, f"{target_patient_id}_multiplex.graphml"
    )

    if not os.path.isfile(graphml_path):
        raise FileNotFoundError(f"Multiplex graph not found: '{graphml_path}'.")

    print(f"Loading graph for patient: {target_patient_id}")
    g_multi = gt.load_graph(graphml_path)

    # Choose which layer to display: 0 for RNA or 1 for DNA methylation.
    layer_to_plot = 0

    print(f"Displaying layer {layer_to_plot}...")
    plot_single_layer(g_multi, patient_id=target_patient_id, layer_index=layer_to_plot)


if __name__ == "__main__":
    main()
