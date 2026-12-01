"""Molecular quality reports shared across molecular datasets."""

from eval.molecular.metrics.stability import analyze_stability_for_molecules
from eval.molecular.metrics.jodo import analyze_jodo_2d_stability_for_molecules

def decoded_molecule_list(x, categorical, node_mask, limit=None):
    """Convert a padded decoded batch to molecular metric inputs."""
    positions = x.detach().float().cpu()
    atom_indices = categorical.detach().argmax(dim=-1).cpu()
    masks = node_mask.detach().squeeze(-1).bool().cpu()
    batch_size = positions.size(0)
    if limit is not None:
        batch_size = min(batch_size, max(int(limit), 0))
    return [
        (positions[index][masks[index]], atom_indices[index][masks[index]])
        for index in range(batch_size)
    ]


def molecular_metrics(molecules, dataset_info):
    """Report 3D quality and, when generated bonds exist, separate 2D quality.

    Unique uses all generated samples as its denominator. Novelty is not
    computed. Bond inference and generated chemical bonds remain distinct.
    """
    stability, _ = analyze_stability_for_molecules(molecules, dataset_info)
    result = {"metrics_3d": stability}
    if "bond_orders" in molecules:
        metrics_2d, _ = analyze_jodo_2d_stability_for_molecules(molecules, dataset_info)
        result["metrics_2d"] = metrics_2d
    result["novelty"] = None
    return result
