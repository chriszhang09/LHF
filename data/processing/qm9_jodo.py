#!/usr/bin/env python3
"""Prepare exact JODO QM9 formal-charge and EdgeCom graph supplements.

The EDM QM9 NPZ files already use the same 130,831 characterized molecules
and seed-0 split membership as JODO. They do not retain SDF chemical bonds.
This script reads JODO's original ``gdb9.sdf`` with RDKit using
``removeHs=False, sanitize=False``, verifies atom order and coordinates against
the EDM NPZ records, and writes compact formal-charge and symmetric bond-type
arrays in the identical split order. ``PreprocessQM9`` applies JODO's
``EdgeCom(include_aromatic=False)`` transform when collating a batch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


JODO_REPOSITORY = 'https://github.com/GRAPH-0/JODO'
JODO_COMMIT = '0e6326a'
QM9_ARCHIVE_URL = (
    'https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/'
    'molnet_publish/qm9.zip')
EXPECTED_SPLIT_SIZES = {'train': 100000, 'valid': 17748, 'test': 13083}
ATOMIC_NUMBERS = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def locate_or_download_sdf(
        raw_root: Path, download_if_missing: bool) -> Path:
    candidates = [
        raw_root / 'raw' / 'gdb9.sdf',
        raw_root / 'gdb9.sdf',
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if not download_if_missing:
        raise FileNotFoundError(
            'gdb9.sdf was not found under ' + str(raw_root.resolve()))

    raw_dir = raw_root / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_root / 'qm9.zip'
    temporary = raw_root / 'qm9.zip.partial'
    print(f'Downloading original JODO/PyG QM9 archive: {QM9_ARCHIVE_URL}')
    with urllib.request.urlopen(QM9_ARCHIVE_URL) as response, \
            temporary.open('wb') as output:
        shutil.copyfileobj(response, output)
    temporary.replace(archive)
    sdf = raw_dir / 'gdb9.sdf'
    with zipfile.ZipFile(archive) as source:
        matches = [name for name in source.namelist() if Path(name).name == sdf.name]
        if len(matches) != 1:
            raise ValueError('Expected one gdb9.sdf in the QM9 archive')
        partial = sdf.with_suffix('.sdf.partial')
        with source.open(matches[0]) as member, partial.open('wb') as output:
            shutil.copyfileobj(member, output)
        partial.replace(sdf)
    if not sdf.is_file():
        raise FileNotFoundError(f'archive did not contain {sdf}')
    return sdf.resolve()


def load_base_splits(base_root: Path) -> dict[str, dict[str, np.ndarray]]:
    splits = {}
    for split, expected_size in EXPECTED_SPLIT_SIZES.items():
        path = base_root / f'{split}.npz'
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path) as data:
            required = {'index', 'num_atoms', 'charges', 'positions'}
            if not required.issubset(data.files):
                raise KeyError(f'{path} is missing {sorted(required - set(data.files))}')
            split_data = {key: np.asarray(data[key]) for key in required}
        if len(split_data['index']) != expected_size:
            raise ValueError(
                f'{split} has {len(split_data["index"])} records; '
                f'JODO expects {expected_size}')
        if len(np.unique(split_data['index'])) != expected_size:
            raise ValueError(f'{split} contains duplicate raw QM9 indices')
        splits[split] = split_data
    combined = np.concatenate([splits[name]['index'] for name in splits])
    if len(np.unique(combined)) != 130831:
        raise ValueError('QM9 split union is not the 130,831 JODO molecules')
    # JODO applies NumPy's seed-0 permutation to the characterized molecules
    # in raw SDF order. The EDM NPZs store raw 1-based QM9 indices, so compare
    # split membership directly while allowing their harmless sorted row order.
    characterized_indices = np.sort(combined)
    permutation = np.random.RandomState(0).permutation(len(combined))
    boundaries = {
        'train': permutation[:100000],
        'valid': permutation[100000:117748],
        'test': permutation[117748:],
    }
    for split, positions in boundaries.items():
        expected_indices = characterized_indices[positions]
        if not np.array_equal(
                np.sort(splits[split]['index']),
                np.sort(expected_indices)):
            raise ValueError(
                f'{split} membership does not match JODO seed-0 QM9 split')
    return splits


def rdkit_graph(
        molecule,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from rdkit.Chem.rdchem import BondType

    bond_codes = {
        BondType.SINGLE: 1,
        BondType.DOUBLE: 2,
        BondType.TRIPLE: 3,
        BondType.AROMATIC: 4,
    }
    atomic_numbers = np.asarray([
        ATOMIC_NUMBERS[atom.GetSymbol()] for atom in molecule.GetAtoms()
    ], dtype=np.int64)
    formal_charges = np.asarray([
        atom.GetFormalCharge() for atom in molecule.GetAtoms()
    ], dtype=np.int8)
    edge_types = np.zeros(
        (molecule.GetNumAtoms(), molecule.GetNumAtoms()), dtype=np.uint8)
    for bond in molecule.GetBonds():
        try:
            code = bond_codes[bond.GetBondType()]
        except KeyError as error:
            raise ValueError(
                f'unsupported QM9 bond type {bond.GetBondType()}') from error
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_types[begin, end] = code
        edge_types[end, begin] = code
    positions = np.asarray(
        molecule.GetConformer().GetPositions(), dtype=np.float32)
    return atomic_numbers, formal_charges, edge_types, positions


def prepare(args: argparse.Namespace) -> dict:
    try:
        from rdkit import Chem, rdBase
    except ModuleNotFoundError as error:
        raise SystemExit('RDKit is required for JODO QM9 preprocessing') from error

    base_root = args.base_root.resolve()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    outputs = {
        split: output_root / f'{split}.npz'
        for split in EXPECTED_SPLIT_SIZES}
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            'Refusing to overwrite existing graph supplements: ' +
            ', '.join(map(str, existing)))

    sdf_path = locate_or_download_sdf(
        args.raw_root.resolve(), args.download_if_missing)
    base = load_base_splits(base_root)
    lookup = {}
    results = {}
    for split, split_data in base.items():
        count = len(split_data['index'])
        max_nodes = split_data['charges'].shape[1]
        results[split] = {
            'index': split_data['index'].astype(np.int64, copy=True),
            'formal_charges': np.zeros((count, max_nodes), dtype=np.int8),
            'edge_types': np.zeros(
                (count, max_nodes, max_nodes), dtype=np.uint8),
            'filled': np.zeros(count, dtype=bool),
        }
        for row, raw_index in enumerate(split_data['index'].tolist()):
            lookup[int(raw_index)] = (split, row)

    supplier = Chem.SDMolSupplier(
        str(sdf_path), removeHs=False, sanitize=False)
    maximum_position_error = 0.0
    aromatic_bonds = 0
    processed = 0
    for sdf_index, molecule in enumerate(supplier, start=1):
        location = lookup.get(sdf_index)
        if location is None:
            continue
        if molecule is None:
            raise ValueError(f'RDKit failed to read SDF molecule {sdf_index}')
        split, row = location
        atomic_numbers, formal_charges, edge_types, positions = rdkit_graph(
            molecule)
        node_count = int(base[split]['num_atoms'][row])
        if len(atomic_numbers) != node_count:
            raise ValueError(
                f'atom-count mismatch for QM9 {sdf_index}: '
                f'{len(atomic_numbers)} != {node_count}')
        expected_atomic_numbers = base[split]['charges'][row, :node_count]
        if not np.array_equal(atomic_numbers, expected_atomic_numbers):
            raise ValueError(f'atom-order mismatch for QM9 {sdf_index}')
        position_error = float(np.max(np.abs(
            positions - base[split]['positions'][row, :node_count])))
        maximum_position_error = max(maximum_position_error, position_error)
        if position_error > args.position_tolerance:
            raise ValueError(
                f'coordinate mismatch for QM9 {sdf_index}: '
                f'max error {position_error:g}')
        results[split]['formal_charges'][row, :node_count] = formal_charges
        results[split]['edge_types'][row, :node_count, :node_count] = edge_types
        results[split]['filled'][row] = True
        aromatic_bonds += int(np.count_nonzero(edge_types == 4) // 2)
        processed += 1
        if processed % 10000 == 0:
            print(f'Validated {processed}/130831 JODO QM9 molecular graphs')

    if processed != 130831:
        raise ValueError(f'processed {processed} graphs instead of 130831')
    for split, output in outputs.items():
        result = results[split]
        if not result['filled'].all():
            raise ValueError(
                f'{split} is missing {np.count_nonzero(~result["filled"])} graphs')
        temporary_output = output.with_suffix(output.suffix + '.partial')
        with temporary_output.open('wb') as handle:
            np.savez_compressed(
                handle,
                index=result['index'],
                formal_charges=result['formal_charges'],
                edge_types=result['edge_types'],
            )
        temporary_output.replace(output)
        print(f'Wrote {len(result["index"])} {split} graphs to {output}')

    metadata = {
        'name': 'qm9_jodo_graph_supplements',
        'jodo_repository': JODO_REPOSITORY,
        'jodo_commit': JODO_COMMIT,
        'qm9_archive_url': QM9_ARCHIVE_URL,
        'sdf_path': str(sdf_path),
        'sdf_sha256': sha256(sdf_path),
        'split_sizes': EXPECTED_SPLIT_SIZES,
        'split_method': 'JODO NumPy seed-0 permutation (membership verified)',
        'atom_order': ['H', 'C', 'N', 'O', 'F'],
        'bond_type_codes': {
            'none': 0, 'single': 1, 'double': 2,
            'triple': 3, 'aromatic': 4},
        'edgecom': ['edge_exists', 'bond_order_divided_by_3'],
        'include_aromatic': False,
        'aromatic_bonds_seen': aromatic_bonds,
        'maximum_position_error': maximum_position_error,
        'rdkit_version': rdBase.rdkitVersion,
    }
    with (output_root / 'metadata.json').open('w', encoding='utf-8') as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write('\n')
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--base-root', type=Path, required=True,
        help='existing EDM QM9 split directory')
    parser.add_argument(
        '--raw-root', type=Path, required=True,
        help='directory containing raw/gdb9.sdf')
    parser.add_argument(
        '--output', type=Path, required=True)
    parser.add_argument(
        '--download-if-missing', action='store_true',
        help='download the original QM9 SDF archive when absent')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--position-tolerance', type=float, default=1.0e-3)
    args = parser.parse_args()
    if args.position_tolerance < 0:
        parser.error('--position-tolerance must be non-negative')
    return args


def main() -> None:
    metadata = prepare(parse_args())
    print(
        'Prepared exact JODO QM9 graphs; maximum coordinate error '
        f'{metadata["maximum_position_error"]:.3g} A')


if __name__ == '__main__':
    main()
