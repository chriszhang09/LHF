"""Coordinate-inferred stability shared by QM9, GEOM and FMG."""

import numpy as np
import torch
from eval.molecular.metrics import bond_analyze

try:
    from eval.molecular.metrics.rdkit_functions import BasicMolecularMetrics
    use_rdkit = True
except ModuleNotFoundError:
    use_rdkit = False

def check_stability(positions, atom_type, dataset_info, debug=False):
    assert len(positions.shape) == 2
    assert positions.shape[1] == 3
    atom_decoder = dataset_info['atom_decoder']
    x = positions[:, 0]
    y = positions[:, 1]
    z = positions[:, 2]

    nr_bonds = np.zeros(len(x), dtype='int')

    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            p1 = np.array([x[i], y[i], z[i]])
            p2 = np.array([x[j], y[j], z[j]])
            dist = np.sqrt(np.sum((p1 - p2) ** 2))
            atom1, atom2 = atom_decoder[atom_type[i]], atom_decoder[atom_type[j]]
            pair = sorted([atom_type[i], atom_type[j]])
            if dataset_info['name'] in {'qm9', 'qm9_second_half',
                                        'qm9_first_half', 'fmg_chiral'}:
                order = bond_analyze.get_bond_order(atom1, atom2, dist)
            elif dataset_info['name'] in {'geom', 'geom_jodo'}:
                order = bond_analyze.geom_predictor(
                    (atom_decoder[pair[0]], atom_decoder[pair[1]]), dist)
            nr_bonds[i] += order
            nr_bonds[j] += order
    nr_stable_bonds = 0
    for atom_type_i, nr_bonds_i in zip(atom_type, nr_bonds):
        possible_bonds = bond_analyze.allowed_bonds[atom_decoder[atom_type_i]]
        if type(possible_bonds) == int:
            is_stable = possible_bonds == nr_bonds_i
        else:
            is_stable = nr_bonds_i in possible_bonds
        if not is_stable and debug:
            print("Invalid bonds for molecule %s with %d bonds" % (atom_decoder[atom_type_i], nr_bonds_i))
        nr_stable_bonds += int(is_stable)

    molecule_stable = nr_stable_bonds == len(x)
    return molecule_stable, nr_stable_bonds, len(x)


def analyze_stability_for_molecule_list(
        processed_list, dataset_info, validity_only=False):
    """Apply EDM/GeoLDM stability and RDKit metrics to masked molecules.

    ``validity_only`` skips QM9 training-set SMILES lookup and the unrelated
    uniqueness/novelty calculations. This is useful for frequent VAE
    reconstruction checks, where only RDKit validity is reported.
    """
    n_samples = len(processed_list)
    if n_samples == 0:
        raise ValueError('cannot analyze an empty molecule list')

    if use_rdkit and not validity_only:
        from eval.molecular.metrics.jodo import (
            analyze_jodo_3d_stability_for_molecule_list)
        return analyze_jodo_3d_stability_for_molecule_list(
            processed_list, dataset_info)

    molecule_stable = 0
    nr_stable_bonds = 0
    n_atoms = 0

    for mol in processed_list:
        pos, atom_type = mol
        validity_results = check_stability(pos, atom_type, dataset_info)

        molecule_stable += int(validity_results[0])
        nr_stable_bonds += int(validity_results[1])
        n_atoms += int(validity_results[2])

    # Validity
    fraction_mol_stable = molecule_stable / float(n_samples)
    fraction_atm_stable = nr_stable_bonds / float(n_atoms)
    validity_dict = {
        'mol_stable': fraction_mol_stable,
        'atm_stable': fraction_atm_stable,
    }

    if use_rdkit:
        if validity_only:
            metrics = BasicMolecularMetrics(
                dataset_info, dataset_smiles_list=[])
            valid, validity = metrics.compute_validity(processed_list)
            print(
                f"Validity over {len(processed_list)} molecules: "
                f"{validity * 100:.2f}%")
            rdkit_metrics = ([validity, 0.0, 0.0], valid)
        else:
            metrics = BasicMolecularMetrics(dataset_info)
            rdkit_metrics = metrics.evaluate(processed_list)
        #print("Unique molecules:", rdkit_metrics[1])
        return validity_dict, rdkit_metrics
    else:
        return validity_dict, None


def analyze_stability_for_molecules(molecule_list, dataset_info):
    one_hot = molecule_list['one_hot']
    x = molecule_list['x']
    node_mask = molecule_list['node_mask']

    if isinstance(node_mask, torch.Tensor):
        atomsxmol = torch.sum(node_mask, dim=1)
    else:
        atomsxmol = [torch.sum(m) for m in node_mask]

    processed_list = []
    for i in range(len(x)):
        atom_type = one_hot[i].argmax(1).cpu().detach()
        pos = x[i].cpu().detach()

        atom_type = atom_type[0:int(atomsxmol[i])]
        pos = pos[0:int(atomsxmol[i])]
        processed_list.append((pos, atom_type))

    return analyze_stability_for_molecule_list(processed_list, dataset_info)
