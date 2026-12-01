"""JODO's generated-graph (2D) molecular stability metrics.

This is a local, tensor-oriented adaptation of ``evaluation/stability.py``
and ``evaluation/rdkit_metric.py`` from GRAPH-0/JODO commit ``0e6326a``.
Unlike EDM's coordinate metric, bonds come directly from the model's decoded
bond-order matrix and allowed valence depends on decoded formal charge.
"""

from __future__ import annotations

import copy

import torch


ALLOWED_FORMAL_CHARGE_BONDS = {
    'H': {0: 1, 1: 0, -1: 0},
    'C': {0: [3, 4], 1: 3, -1: 3},
    'N': {0: [2, 3], 1: [2, 3, 4], -1: 2},
    'O': {0: 2, 1: 3, -1: 1},
    'F': {0: 1, -1: 0},
    'B': 3,
    'Al': 3,
    'Si': 4,
    'P': {0: [3, 5], 1: 4},
    'S': {0: [2, 6], 1: [2, 3], 2: 4, 3: 5, -1: 3},
    'Cl': 1,
    'As': 3,
    'Br': {0: 1, 1: 2},
    'I': 1,
    'Hg': [1, 2],
    'Bi': [3, 5],
    'Se': [2, 4, 6],
}


def _is_allowed_valence(symbol: str, formal_charge: int, valence: int) -> bool:
    allowed = ALLOWED_FORMAL_CHARGE_BONDS[symbol]
    if isinstance(allowed, dict):
        expected = allowed.get(formal_charge, allowed[0])
    else:
        expected = allowed
    if isinstance(expected, int):
        return valence == expected
    return valence in expected


def check_jodo_2d_stability(
        positions, atom_types, formal_charges, bond_orders, dataset_info):
    """Reproduce JODO ``check_2D_stability`` for one generated graph."""
    try:
        from rdkit import Chem
        from rdkit.Geometry import Point3D
    except ModuleNotFoundError as error:
        raise RuntimeError('RDKit is required for JODO stability') from error

    atom_types = torch.as_tensor(atom_types).long().reshape(-1)
    formal_charges = torch.as_tensor(formal_charges).long().reshape(-1)
    bond_orders = torch.as_tensor(bond_orders).long()
    atom_count = atom_types.numel()
    if formal_charges.numel() != atom_count:
        raise ValueError('formal-charge count does not match atom count')
    if bond_orders.shape != (atom_count, atom_count):
        raise ValueError('bond-order matrix does not match atom count')
    if not torch.equal(bond_orders, bond_orders.transpose(0, 1)):
        raise ValueError('JODO bond-order matrix must be symmetric')
    if torch.any(torch.diagonal(bond_orders) != 0):
        raise ValueError('JODO bond-order matrix diagonal must be zero')
    if torch.any((bond_orders < 0) | (bond_orders > 4)):
        raise ValueError('JODO bond orders must be in [0, 4]')

    atom_decoder = dataset_info['atom_decoder']
    molecule = Chem.RWMol()
    for atom_type in atom_types:
        molecule.AddAtom(Chem.Atom(atom_decoder[int(atom_type)]))

    known_formal_charges = dataset_info.get('atom_fc_num', {})
    for atom_index, formal_charge in enumerate(formal_charges.tolist()):
        atom = molecule.GetAtomWithIdx(atom_index)
        charge_key = atom.GetSymbol() + str(formal_charge)
        if formal_charge != 0 and charge_key in known_formal_charges:
            atom.SetFormalCharge(formal_charge)

    if positions is not None:
        positions = torch.as_tensor(positions).reshape(atom_count, 3)
        conformer = Chem.Conformer(atom_count)
        for atom_index, position in enumerate(positions.tolist()):
            conformer.SetAtomPosition(atom_index, Point3D(*position))
        molecule.AddConformer(conformer)

    bond_types = [
        None,
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    ]
    for source in range(atom_count):
        for destination in range(source + 1, atom_count):
            order = int(bond_orders[source, destination])
            if order:
                molecule.AddBond(source, destination, bond_types[order])

    # JODO Kekulizes a copy before summing valences. Aromatic bonds therefore
    # contribute their resulting integer single/double orders.
    valence_molecule = copy.deepcopy(molecule)
    try:
        Chem.Kekulize(valence_molecule)
    except Exception:
        pass
    bond_order_values = {
        Chem.rdchem.BondType.SINGLE: 1,
        Chem.rdchem.BondType.DOUBLE: 2,
        Chem.rdchem.BondType.TRIPLE: 3,
        Chem.rdchem.BondType.AROMATIC: 1.5,
    }
    valences = [0] * atom_count
    for bond in valence_molecule.GetBonds():
        order = bond_order_values[bond.GetBondType()]
        valences[bond.GetBeginAtomIdx()] += order
        valences[bond.GetEndAtomIdx()] += order

    stable_atoms = sum(
        _is_allowed_valence(
            atom_decoder[int(atom_type)], int(formal_charge), valence)
        for atom_type, formal_charge, valence in zip(
            atom_types, formal_charges, valences)
    )
    return stable_atoms == atom_count, stable_atoms, atom_count, molecule


def _jodo_rdkit_metrics(molecules):
    """Reproduce JODO ``eval_rdmol`` without optional train-set novelty."""
    from rdkit import Chem

    valid_smiles = []
    complete = 0
    for molecule in molecules:
        molecule = copy.deepcopy(molecule)
        try:
            Chem.SanitizeMol(molecule)
            smiles = Chem.MolToSmiles(molecule)
        except (ValueError, RuntimeError):
            continue
        try:
            fragments = Chem.rdmolops.GetMolFrags(molecule, asMols=True)
        except Exception:
            continue
        if len(fragments) == 1:
            complete += 1
        largest = max(
            fragments, default=molecule, key=lambda item: item.GetNumAtoms())
        try:
            Chem.SanitizeMol(largest)
            valid_smiles.append(Chem.MolToSmiles(largest))
        except (ValueError, RuntimeError):
            continue

    count = len(molecules)
    validity = len(valid_smiles) / count if count else 0.0
    return {
        'Validity': validity,
        'Complete': complete / count if count else 0.0,
        'Unique': len(set(valid_smiles)) / count if count else 0.0,
        'Novelty': -1.0,
    }, valid_smiles


def analyze_jodo_3d_stability_for_molecule_list(
        processed_list, dataset_info):
    """Evaluate coordinate samples using JODO's 3D protocol.

    Bond types are inferred from interatomic distances, then the same inferred
    graph is used for both valence stability and RDKit metrics.  ``Unique`` is
    JODO's valid-and-unique fraction over all generated samples, and
    ``Complete`` is the fraction containing exactly one connected component.
    """
    if not processed_list:
        raise ValueError('cannot analyze an empty molecule list')

    # Stability dispatches to this evaluator; import locally to avoid a cycle.
    from eval.molecular.metrics.stability import check_stability
    from eval.molecular.metrics.rdkit_functions import build_molecule

    molecule_stable = 0
    stable_atoms = 0
    total_atoms = 0
    rdkit_molecules = []
    for positions, atom_types in processed_list:
        stability = check_stability(positions, atom_types, dataset_info)
        molecule_stable += int(stability[0])
        stable_atoms += int(stability[1])
        total_atoms += int(stability[2])
        rdkit_molecules.append(
            build_molecule(positions, atom_types, dataset_info))

    molecule_count = len(processed_list)
    molecule_stability = molecule_stable / molecule_count
    atom_stability = stable_atoms / total_atoms if total_atoms else 0.0
    rdkit_metrics, valid_smiles = _jodo_rdkit_metrics(rdkit_molecules)
    result = {
        'mol_stable': molecule_stability,
        'atm_stable': atom_stability,
        'jodo_3d_mol_stable': molecule_stability,
        'jodo_3d_atom_stable': atom_stability,
        'jodo_3d_stable_atoms': stable_atoms,
        'jodo_3d_total_atoms': total_atoms,
        'jodo_3d_validity': rdkit_metrics['Validity'],
        'jodo_3d_complete': rdkit_metrics['Complete'],
        'jodo_3d_unique': rdkit_metrics['Unique'],
    }
    rdkit_tuple = ([
        rdkit_metrics['Validity'],
        rdkit_metrics['Unique'],
        rdkit_metrics['Novelty'],
    ], valid_smiles)
    print(
        f"JODO 3D metrics over {molecule_count} molecules: "
        f"validity={100.0 * rdkit_metrics['Validity']:.2f}%, "
        f"complete={100.0 * rdkit_metrics['Complete']:.2f}%, "
        f"valid & unique={100.0 * rdkit_metrics['Unique']:.2f}%")
    return result, rdkit_tuple


def analyze_jodo_2d_stability_for_molecules(molecule_list, dataset_info):
    """Evaluate a padded generated batch using JODO's explicit bonds."""
    required = {
        'one_hot', 'x', 'node_mask', 'formal_charges', 'bond_orders'}
    missing = required - set(molecule_list)
    if missing:
        raise KeyError(f'JODO stability inputs are missing {sorted(missing)}')

    molecule_stable = 0
    stable_atoms = 0
    total_atoms = 0
    rdkit_molecules = []
    batch_size = len(molecule_list['x'])
    for index in range(batch_size):
        atom_count = int(molecule_list['node_mask'][index].sum())
        atom_types = molecule_list['one_hot'][index, :atom_count].argmax(-1)
        result = check_jodo_2d_stability(
            molecule_list['x'][index, :atom_count],
            atom_types,
            molecule_list['formal_charges'][index, :atom_count],
            molecule_list['bond_orders'][index, :atom_count, :atom_count],
            dataset_info,
        )
        molecule_stable += int(result[0])
        stable_atoms += int(result[1])
        total_atoms += int(result[2])
        rdkit_molecules.append(result[3])

    return _summarize_jodo_2d_results(
        molecule_stable, stable_atoms, total_atoms, rdkit_molecules)


def _summarize_jodo_2d_results(
        molecule_stable, stable_atoms, total_atoms, rdkit_molecules):
    """Build the common JoDo 2D metric payload from per-molecule results."""
    batch_size = len(rdkit_molecules)
    stability = {
        'mol_stable': molecule_stable / batch_size if batch_size else 0.0,
        'atm_stable': stable_atoms / total_atoms if total_atoms else 0.0,
        'jodo_2d_mol_stable': (
            molecule_stable / batch_size if batch_size else 0.0),
        'jodo_2d_atom_stable': (
            stable_atoms / total_atoms if total_atoms else 0.0),
        'jodo_2d_stable_atoms': stable_atoms,
        'jodo_2d_total_atoms': total_atoms,
    }
    rdkit_metrics, valid_smiles = _jodo_rdkit_metrics(rdkit_molecules)
    # Compatibility with the existing training logger.
    rdkit_tuple = ([
        rdkit_metrics['Validity'],
        rdkit_metrics['Unique'],
        rdkit_metrics['Novelty'],
    ], valid_smiles)
    stability.update({
        'jodo_2d_validity': rdkit_metrics['Validity'],
        'jodo_2d_complete': rdkit_metrics['Complete'],
        'jodo_2d_unique': rdkit_metrics['Unique'],
    })
    return stability, rdkit_tuple


def analyze_jodo_2d_stability_for_rdkit_molecules(
        molecules, dataset_info):
    """Evaluate an RDKit molecule list without dense cross-sample padding."""
    try:
        from rdkit import Chem
    except ModuleNotFoundError as error:
        raise RuntimeError('RDKit is required for JODO stability') from error

    if not molecules:
        raise ValueError('cannot analyze an empty molecule list')
    bond_encoder = {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
        Chem.BondType.AROMATIC: 4,
    }
    atom_encoder = dataset_info['atom_encoder']
    molecule_stable = 0
    stable_atoms = 0
    total_atoms = 0
    rdkit_molecules = []
    for index, molecule in enumerate(molecules):
        atom_count = molecule.GetNumAtoms()
        if molecule.GetNumConformers() < 1:
            raise ValueError(f'molecule {index} has no 3D conformer')
        atom_types = torch.tensor([
            atom_encoder[atom.GetSymbol()] for atom in molecule.GetAtoms()
        ])
        formal_charges = torch.tensor([
            atom.GetFormalCharge() for atom in molecule.GetAtoms()
        ])
        bond_orders = torch.zeros(atom_count, atom_count, dtype=torch.long)
        for bond in molecule.GetBonds():
            if bond.GetBondType() not in bond_encoder:
                raise ValueError(
                    f'molecule {index} has unsupported bond '
                    f'{bond.GetBondType()}')
            source = bond.GetBeginAtomIdx()
            destination = bond.GetEndAtomIdx()
            order = bond_encoder[bond.GetBondType()]
            bond_orders[source, destination] = order
            bond_orders[destination, source] = order
        result = check_jodo_2d_stability(
            torch.as_tensor(molecule.GetConformer().GetPositions()),
            atom_types,
            formal_charges,
            bond_orders,
            dataset_info,
        )
        molecule_stable += int(result[0])
        stable_atoms += int(result[1])
        total_atoms += int(result[2])
        rdkit_molecules.append(result[3])

    return _summarize_jodo_2d_results(
        molecule_stable, stable_atoms, total_atoms, rdkit_molecules)
