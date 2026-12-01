"""Build native CLN025 splits from an ordered heavy-atom trajectory in angstroms."""
import argparse
import json
from pathlib import Path

import numpy as np


def split_indices(n_frames, seed=42):
    # The original sklearn ShuffleSplit takes the first 20% of the MT19937
    # permutation for holdout. A second generator shuffles both partitions.
    permutation = np.random.RandomState(seed).permutation(n_frames)
    n_holdout = int(np.ceil(0.2 * n_frames))
    held_out, train = np.split(permutation, [n_holdout])
    reorder = np.random.default_rng(seed)
    train = train[reorder.permutation(len(train))]
    valid, test = np.array_split(held_out[reorder.permutation(n_holdout)], 2)
    return {'train': train, 'valid': valid, 'test': test}


def prepare_native(trajectory, pdb, output):
    coordinates = np.load(trajectory, mmap_mode='r', allow_pickle=False)
    if coordinates.shape != (530_000, 93, 3):
        raise ValueError(f'Expected 530000 chronological frames of 93 heavy atoms, got {coordinates.shape}')
    records = [line for line in pdb.read_text().splitlines() if line.startswith('ATOM  ')]
    elements = {'C': 6, 'N': 7, 'O': 8}
    atom_info = [(line[12:16].strip(), line[22:26].strip()) for line in records]
    numbers = np.array([elements[line[76:78].strip()] for line in records], dtype=np.int64)
    if len(records) != 93 or len(set(atom_info)) != 93:
        raise ValueError('Expected one matching 93-heavy-atom CLN025 PDB model')
    if output.is_dir() and any(output.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'chignolin_atom_info.npy', np.asarray(atom_info, dtype='U8'))
    manifest = {'seed': 42, 'frame_count': len(coordinates), 'units': 'angstrom', 'splits': {}}
    for split, indices in split_indices(len(coordinates)).items():
        positions = coordinates[indices].astype(np.float32, copy=False)
        if not np.isfinite(positions).all():
            raise ValueError(f'Nonfinite coordinates in {split}')
        np.savez_compressed(output / f'{split}.npz', positions=positions,
                            charges=np.broadcast_to(numbers, (len(indices), 93)),
                            num_atoms=np.full(len(indices), 93, dtype=np.int64))
        manifest['splits'][split] = len(indices)
        print(f'{split}: {len(indices)} native snapshots')
    (output / 'metadata.json').write_text(json.dumps(manifest, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory', required=True, type=Path)
    parser.add_argument('--pdb', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    prepare_native(args.trajectory, args.pdb, args.out)


if __name__ == '__main__':
    main()
