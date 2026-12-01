"""Extract the 30-conformer EDM data and verify the published split."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


PERMUTATION_SHA256 = '5e5fdcd5c7c277ed5f70eb23c6f2e908c148f32a56c9ffb44f058c9085986bda'


def validate(data_dir):
    numbers = np.load(data_dir / 'geom_drugs_n_30.npy', mmap_mode='r')
    dataset = np.load(data_dir / 'geom_drugs_30.npy', mmap_mode='r')
    permutation = np.load(data_dir / 'geom_permutation.npy', mmap_mode='r')
    if len(numbers) != len(permutation):
        raise ValueError('The processed conformer count differs from the EDM split size')
    if dataset.shape != (int(numbers.sum()), 5):
        raise ValueError('Expected one row per atom with conformer id, atomic number and xyz')
    print(f'Validated {len(numbers):,} conformers and {len(dataset):,} atoms')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--data-file', default='drugs_crude.msgpack')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    args.data_dir = args.data_dir.expanduser().resolve()
    permutation = args.data_dir / 'geom_permutation.npy'
    if hashlib.sha256(permutation.read_bytes()).hexdigest() != PERMUTATION_SHA256:
        raise ValueError('Download the original EDM geom_permutation.npy listed in data/README.md')
    if not args.validate_only:
        from data.loaders.molecular.build_geom_dataset import extract_conformers
        args.conformations = 30
        args.remove_h = False
        extract_conformers(args)
    validate(args.data_dir)


if __name__ == '__main__':
    main()
