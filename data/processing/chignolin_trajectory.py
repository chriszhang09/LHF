"""Convert chronological, whole-protein trajectory segments into CLN025 heavy-atom frames."""
import argparse
from pathlib import Path

import numpy as np


def convert(segments, topology, reference, output):
    import mdtraj as md

    top = md.load_topology(str(topology))
    atoms = top.select('protein and (element C or element N or element O)')
    if len(atoms) != 93:
        raise ValueError(f'Expected 93 peptide C, N and O atoms; found {len(atoms)}')
    if len(set(segments)) != len(segments):
        raise ValueError('Duplicate trajectory segment')
    if output.is_dir() and any(output.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    coordinate_file = output / 'heavy_aligned.npy'
    partial = output / 'heavy_aligned.partial.npy'
    shape = (530_000, len(atoms), 3)
    coordinates = np.lib.format.open_memmap(partial, mode='w+', dtype='float32', shape=shape)
    aligned_to = None
    if reference:
        aligned_to = md.load(str(reference))
        if aligned_to.n_frames != 1 or aligned_to.n_atoms != 93:
            raise ValueError('Alignment reference must have one frame and exactly 93 heavy atoms')
    start = 0
    ca = None
    for segment in segments:
        for chunk in md.iterload(str(segment), top=top, atom_indices=atoms, chunk=2048):
            if ca is None:
                ca = chunk.topology.select('name CA')
                if len(ca) != 10:
                    raise ValueError('Expected ten alpha carbons')
                if aligned_to is None:
                    aligned_to = chunk[0]
                key = lambda t: [(a.residue.name, a.residue.resSeq, a.name) for a in t.topology.atoms]
                if key(chunk) != key(aligned_to):
                    raise ValueError('The alignment reference and trajectory atom order differ')
                chunk[0].save_pdb(str(output / 'cln025_heavy.pdb'))
            end = start + chunk.n_frames
            if end > len(coordinates):
                raise ValueError('More than 530000 snapshots; check stride and segment order')
            chunk.superpose(aligned_to, atom_indices=ca)
            coordinates[start:end] = chunk.xyz * 10.0  # MDTraj returns nanometers.
            start = end
    if start != len(coordinates):
        raise ValueError(f'Expected {len(coordinates)} snapshots at 200 ps intervals, got {start}')
    coordinates.flush()
    del coordinates
    partial.replace(coordinate_file)
    print(coordinate_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segments', type=Path, nargs='+', required=True,
                        help='200 ps trajectory segments in acquisition order (e.g. DCD or XTC)')
    parser.add_argument('--topology', type=Path, required=True, help='Matching protein PDB')
    parser.add_argument('--reference', type=Path, help='Folded CLN025 heavy-atom PDB for alignment')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    convert(args.segments, args.topology, args.reference, args.out)


if __name__ == '__main__':
    main()
