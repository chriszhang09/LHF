#!/usr/bin/env python3
"""Strip and validate JoDo's official one-conformer GEOM-Drugs dataset.

The official serialization stores PyG ``Data`` objects and attached RDKit
molecules.  Training only needs the five tensors below.  This CPU preprocessing
stage removes the unused Python/RDKit payload while proving that the split,
atom vocabulary, formal charges, bond directions, and aromatic bond labels are
intact.  JoDo's dense EdgeCom transform remains a collate-time operation.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import torch


FIELDS = ('atom_type', 'pos', 'fc', 'edge_index', 'edge_type', 'num_atom')


def torch_load_full(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def field(molecule, name):
    if isinstance(molecule, dict):
        return molecule[name]
    return getattr(molecule, name)


def validate_split(split, molecule_count):
    if set(split) != {'train', 'valid', 'test'}:
        raise ValueError(
            'split must contain exactly train/valid/test, got '
            f'{sorted(split)}')
    indices = {
        name: np.asarray(values, dtype=np.int64).reshape(-1)
        for name, values in split.items()
    }
    combined = np.concatenate(list(indices.values()))
    if combined.size != molecule_count:
        raise ValueError(
            f'split covers {combined.size} entries, expected {molecule_count}')
    if combined.min() != 0 or combined.max() != molecule_count - 1:
        raise ValueError('split indices do not cover the complete dataset')
    if np.unique(combined).size != molecule_count:
        raise ValueError('split indices overlap or contain duplicates')
    return indices


def validate_and_strip(molecule):
    missing = [name for name in FIELDS if not (
        name in molecule if isinstance(molecule, dict)
        else hasattr(molecule, name))]
    if missing:
        raise ValueError(f'molecule is missing fields: {missing}')

    num_atoms = int(field(molecule, 'num_atom'))
    atom_type = field(molecule, 'atom_type').detach().cpu().long().contiguous()
    positions = field(molecule, 'pos').detach().cpu().float().contiguous()
    formal_charges = field(molecule, 'fc').detach().cpu().long().contiguous()
    edge_index = field(molecule, 'edge_index').detach().cpu().long().contiguous()
    edge_type = field(molecule, 'edge_type').detach().cpu().long().contiguous()

    if not 1 <= num_atoms <= 181:
        raise ValueError(f'num_atom={num_atoms} lies outside [1, 181]')
    if atom_type.shape != (num_atoms,):
        raise ValueError('atom_type shape does not match num_atom')
    if positions.shape != (num_atoms, 3):
        raise ValueError('position shape does not match num_atom x 3')
    if formal_charges.shape != (num_atoms,):
        raise ValueError('formal-charge shape does not match num_atom')
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError('edge_index must have shape [2, E]')
    if edge_type.shape != (edge_index.size(1),):
        raise ValueError('edge_type length does not match edge_index')
    if atom_type.min().item() < 0 or atom_type.max().item() >= 16:
        raise ValueError('atom types lie outside JoDo GEOM vocabulary [0, 15]')
    if edge_index.numel():
        if edge_index.min().item() < 0 or edge_index.max().item() >= num_atoms:
            raise ValueError('edge_index lies outside molecule node range')
        if edge_type.min().item() < 1 or edge_type.max().item() > 4:
            raise ValueError('bond types must be single/double/triple/aromatic')
        keys = edge_index[0] * num_atoms + edge_index[1]
        reverse_keys = edge_index[1] * num_atoms + edge_index[0]
        ordering = torch.argsort(keys)
        reverse_ordering = torch.argsort(reverse_keys)
        if not torch.equal(keys[ordering], reverse_keys[reverse_ordering]):
            raise ValueError('bond directions are not symmetric')
        if not torch.equal(edge_type[ordering], edge_type[reverse_ordering]):
            raise ValueError('reverse bond directions have different types')

    return {
        'atom_type': atom_type,
        'pos': positions,
        'fc': formal_charges,
        'edge_index': edge_index,
        'edge_type': edge_type,
        'num_atom': num_atoms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument(
        '--input-file', default='data_geom_drug_1.pt')
    parser.add_argument(
        '--split-file', default='split_dict_geom_drug_1.pt')
    parser.add_argument(
        '--output-file', default='data_geom_drug_1_tensors.pt')
    parser.add_argument(
        '--manifest-file', default='geom_jodo_manifest.json')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    input_path = data_dir / args.input_file
    split_path = data_dir / args.split_file
    output_path = data_dir / args.output_file
    manifest_path = data_dir / args.manifest_file
    if not input_path.is_file() or not split_path.is_file():
        raise FileNotFoundError(
            f'missing official JoDo files: {input_path}, {split_path}')
    if output_path.exists() and not args.overwrite:
        if not manifest_path.is_file():
            raise FileExistsError(
                f'{output_path} exists without a manifest; use --overwrite')
        print(f'JoDo preprocessing already complete: {output_path}')
        print(manifest_path.read_text())
        return

    print(f'Loading official JoDo GEOM data: {input_path}')
    molecules = torch_load_full(input_path)
    print(f'Loading official JoDo split: {split_path}')
    split = validate_split(torch_load_full(split_path), len(molecules))

    stripped = []
    atom_types = Counter()
    formal_charges = Counter()
    bond_types = Counter()
    node_counts = []
    for index, molecule in enumerate(molecules):
        clean = validate_and_strip(molecule)
        stripped.append(clean)
        node_counts.append(clean['num_atom'])
        atom_types.update(clean['atom_type'].tolist())
        formal_charges.update(clean['fc'].tolist())
        # Official JoDo data stores both edge directions. Report undirected
        # counts in the manifest without changing the serialized tensors.
        directed_counts = Counter(clean['edge_type'].tolist())
        if any(count % 2 for count in directed_counts.values()):
            raise ValueError('directed bond-type counts are not even')
        bond_types.update({
            bond_type: count // 2
            for bond_type, count in directed_counts.items()
        })
        if (index + 1) % 10000 == 0 or index + 1 == len(molecules):
            print(f'Validated {index + 1}/{len(molecules)} molecules')

    train_histogram = Counter(
        node_counts[int(index)] for index in split['train'])
    manifest = {
        'format': 'jodo_geom_one_conformer_v1',
        'source': str(input_path),
        'source_size_bytes': input_path.stat().st_size,
        'molecules': len(stripped),
        'split_sizes': {
            name: int(values.size) for name, values in split.items()},
        'max_atoms': max(node_counts),
        'atom_type_counts': dict(sorted(atom_types.items())),
        'formal_charge_counts': dict(sorted(formal_charges.items())),
        'undirected_bond_type_counts': dict(sorted(bond_types.items())),
        'aromatic_bonds_preserved': int(bond_types[4]),
        'train_node_histogram': dict(sorted(train_histogram.items())),
        'edgecom': [
            'bond_exists', 'nonaromatic_bond_order_div_3', 'aromatic',
        ],
    }

    temporary_path = output_path.with_suffix(output_path.suffix + '.tmp')
    torch.save(stripped, temporary_path)
    os.replace(temporary_path, output_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f'Wrote stripped JoDo GEOM data: {output_path}')
    print(f'Wrote preprocessing manifest: {manifest_path}')
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
