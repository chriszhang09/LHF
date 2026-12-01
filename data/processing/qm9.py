#!/usr/bin/env python3
"""Prepare the standard EDM/GeoLDM QM9 NPZ splits."""

import argparse
from pathlib import Path

import numpy as np

from data.loaders.molecular.qm9.prepare import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datadir', type=Path, required=True)
    parser.add_argument('--cleanup', action='store_true')
    args = parser.parse_args()
    root = args.datadir.expanduser()
    split_root = root / 'qm9'
    expected = [split_root / f'{split}.npz' for split in ('train', 'valid', 'test')]
    if not all(path.is_file() for path in expected):
        prepare_dataset(str(root), 'qm9', cleanup=args.cleanup)
    for path in expected:
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path) as data:
            required = {'positions', 'charges', 'num_atoms'}
            missing = required - set(data.files)
            if missing:
                raise KeyError(f'{path} is missing {sorted(missing)}')
            print(f'{path}: {len(data["num_atoms"])} molecules')


if __name__ == '__main__':
    main()
