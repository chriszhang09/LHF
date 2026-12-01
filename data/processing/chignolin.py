"""Prepare a prescribed whole-peptide mirror mixture and evaluate geometry.

Residue L/R labels refer to native/inverted alpha-carbon stereochemistry,
not to CIP R/S. Glycine is excluded; threonine beta centers are checked too.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from eval.chignolin.metrics import bond_angles, classify, evaluate, volumes


RESIDUE_CODES = dict(GLY='G', TYR='Y', ASP='D', PRO='P', GLU='E', THR='T', TRP='W')


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def topology(pdb, atom_info, training_reference):

    records = []
    for line in Path(pdb).read_text().splitlines():
        if line.startswith('ATOM  '):
            records.append(dict(name=line[12:16].strip(), residue=int(line[22:26]),
                residue_name=line[17:20].strip(), element=line[76:78].strip()))
    expected = np.asarray([(r['name'], str(r['residue'])) for r in records])
    if not np.array_equal(expected, np.load(atom_info, allow_pickle=False)):
        raise ValueError('PDB order does not match trajectory atom metadata')
    mol = Chem.MolFromPDBFile(str(pdb), removeHs=False, sanitize=False, proximityBonding=True)
    if mol is None or mol.GetNumAtoms() != len(records):
        raise ValueError('Unable to reconstruct peptide topology')
    z = [a.GetAtomicNum() for a in mol.GetAtoms()]
    bond_list = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    adjacency = np.zeros((len(z), len(z)), dtype=bool)
    for i, j in bond_list:
        adjacency[i, j] = adjacency[j, i] = True
    distances = np.where(adjacency, 1, len(z) + 1)
    np.fill_diagonal(distances, 0)
    for k in range(len(z)):
        distances = np.minimum(distances, distances[:, k, None] + distances[None, k, :])
    if (distances > len(z)).any():
        raise ValueError('Peptide topology is disconnected')
    residues = sorted(set(r['residue'] for r in records))
    names = {res: records[next(i for i, r in enumerate(records) if r['residue'] == res)]['residue_name'] for res in residues}
    lookup = {(r['residue'], r['name']): i for i, r in enumerate(records)}
    centers, neighbors, chiral_residues = [], [], []
    beta_centers, beta_neighbors, beta_alpha_index = [], [], []
    planar_groups = []
    for res in residues:
        if names[res] != 'GLY':
            centers.append(lookup[res, 'CA'])
            neighbors.append([lookup[res, name] for name in ('N', 'C', 'CB')])
            chiral_residues.append(res)
            if names[res] == 'THR':
                beta_centers.append(lookup[res, 'CB'])
                beta_neighbors.append([lookup[res, name] for name in ('CA', 'OG1', 'CG2')])
                beta_alpha_index.append(len(centers) - 1)
        if names[res] == 'TYR':
            planar_groups.append([lookup[res, a] for a in ('CG', 'CD1', 'CE1', 'CZ', 'CE2', 'CD2')])
        if names[res] == 'TRP':
            planar_groups.append([lookup[res, a] for a in ('CG', 'CD1', 'NE1', 'CE2', 'CD2', 'CE3', 'CZ3', 'CH2', 'CZ2')])
    for res, nxt in zip(residues[:-1], residues[1:]):
        c, nitrogen = lookup[res, 'C'], lookup[nxt, 'N']
        if not adjacency[c, nitrogen]:
            raise ValueError('Missing peptide bond')
        planar_groups.append([lookup[res, 'CA'], c, lookup[res, 'O'], nitrogen])
    for center, neighbors_ in zip(centers, neighbors):
        if not adjacency[center, neighbors_].all():
            raise ValueError('Incorrect stereocenter connectivity')
    angles = [(int(i), j, int(k)) for j in range(len(z)) for i, k in itertools.combinations(np.where(adjacency[j])[0], 2)]
    reference = np.asarray(training_reference, dtype=np.float64)
    signed = volumes(reference, centers, neighbors)
    signs = np.sign(np.median(signed, axis=0))
    if not ((signed * signs) > .15).all():
        raise ValueError('Calibration frames contain degenerate or inverted native residues')
    beta_signs = np.sign(np.median(volumes(reference, beta_centers, beta_neighbors), axis=0))
    bonds = np.asarray(bond_list)
    lengths = np.linalg.norm(reference[:, bonds[:, 0]] - reference[:, bonds[:, 1]], axis=-1)
    periodic_table = Chem.GetPeriodicTable()
    count = len(centers)
    meta = dict(format_version=1, peptide='CLN025', sequence=''.join(RESIDUE_CODES[names[r]] for r in residues),
        n_residues=len(residues), n_atoms=len(z), n_chiral_residues=count,
        residue_numbers=residues, chiral_residue_numbers=chiral_residues,
        glycine_residue_numbers=[r for r in residues if names[r] == 'GLY'], atom_records=records,
        atomic_numbers=z, centers=centers, neighbors=neighbors, l_reference_sign=signs.tolist(),
        beta_centers=beta_centers, beta_neighbors=beta_neighbors, beta_alpha_index=beta_alpha_index,
        beta_reference_sign=beta_signs.tolist(), bonds=bond_list, angles=angles,
        bond_eq=np.median(lengths, axis=0).tolist(),
        angle_eq=np.median(bond_angles(reference, angles), axis=0).tolist(),
        graph_distances=distances.tolist(), planar_groups=planar_groups,
        vdw_radii=[periodic_table.GetRvdw(int(number)) for number in z],
        target={'L' * count: .7, 'R' * count: .3},
        label_convention='L=native L amino-acid alpha stereochemistry; R=whole-peptide inverted D stereochemistry; not CIP R/S',
        geometry_thresholds=dict(normalized_volume_min=.15, max_bond_error_A=.2,
            max_angle_error_deg=25., clash_vdw_fraction=.75, max_planarity_error_A=.2),
        geometry_calibration='Per-bond and per-angle medians from training frames only',
        units='angstrom', source_pdb_sha256=sha256(pdb), source_atom_info_sha256=sha256(atom_info))
    if meta['sequence'] != 'YYDPETGTWY' or count != 9 or len(z) != 93 or len(bond_list) != 98:
        raise ValueError('Expected authentic 93-heavy-atom CLN025 topology')
    return meta


def prepare(source_dir, pdb, atom_info, out, seed=42):
    source_dir, out = Path(source_dir), Path(out)
    if out.is_dir() and any(out.iterdir()):
        raise ValueError('Refusing to replace a prepared dataset')
    out.mkdir(parents=True, exist_ok=True)
    with np.load(source_dir / 'train.npz', allow_pickle=False) as archive:
        reference = archive['positions'][:10000].copy()
    meta = topology(pdb, atom_info, reference)
    save_json(out / 'topology.json', meta)
    manifest = dict(peptide=meta['peptide'], sequence=meta['sequence'], seed=seed,
        target_L_fraction=.7, transformation='Reflect x coordinate of 30% of whole clean conformations about their centroid; no residue-wise random flips',
        split_rule='Retain the existing train/valid/test assignments before mirroring; never copy mirror partners across splits',
        geometry_calibration_split='train', geometry_calibration_frames=len(reference),
        source_metadata=json.loads((source_dir / 'metadata.json').read_text()), splits={})
    for offset, split in enumerate(('train', 'valid', 'test')):
        path = source_dir / (split + '.npz')
        with np.load(path, allow_pickle=False) as archive:
            x = archive['positions']
            if x.shape[1:] != (meta['n_atoms'], 3) or not np.isfinite(x).all():
                raise ValueError('Incorrect/nonfinite trajectory coordinates')
            expected = np.asarray(meta['atomic_numbers'])
            if not np.equal(archive['charges'], expected[None]).all():
                raise ValueError('Trajectory atomic-number order mismatch')
        # Authenticate native chirality over every source frame in chunks.
        for start in range(0, len(x), 4096):
            labels, reliable, _ = classify(x[start:start + 4096], meta)
            if not reliable.all() or not (labels == 'L' * meta['n_chiral_residues']).all():
                raise ValueError('Native split has inverted or degenerate residue centers')
        rng = np.random.default_rng(seed + offset)
        reflected = np.zeros(len(x), dtype=bool)
        reflected[rng.permutation(len(x))[:round(.3 * len(x))]] = True
        destination = np.lib.format.open_memmap(out / (split + '.npy'), mode='w+', dtype='float32', shape=x.shape)
        for start in range(0, len(x), 4096):
            chunk = x[start:start + 4096].copy()
            chunk -= chunk.mean(1, keepdims=True)
            chunk[reflected[start:start + len(chunk)], :, 0] *= -1
            destination[start:start + len(chunk)] = chunk
        destination.flush()
        del destination
        np.save(out / (split + '_reflected.npy'), reflected)
        indices = rng.choice(len(x), min(10000, len(x)), replace=False)
        mixed = np.load(out / (split + '.npy'), mmap_mode='r')
        audited = mixed[indices]
        labels, reliable, _ = classify(audited, meta)
        expected_labels = np.where(reflected[indices], 'R' * meta['n_chiral_residues'], 'L' * meta['n_chiral_residues'])
        if not reliable.all() or not np.array_equal(labels, expected_labels):
            raise ValueError('Mirror transformation did not flip all stereocenters together')
        geometry = evaluate(audited, meta)
        manifest['splits'][split] = dict(n=len(x), L=int((~reflected).sum()), R=int(reflected.sum()),
            source_path=str(path.resolve()), source_sha256=sha256(path),
            output_sha256=sha256(out / (split + '.npy')),
            labels_sha256=sha256(out / (split + '_reflected.npy')), geometry_audit=geometry)
        print(json.dumps({split: {k: v for k, v in manifest['splits'][split].items() if k != 'geometry_audit'}}), flush=True)
        del x, mixed
    manifest.update(passed=True, topology_sha256=sha256(out / 'topology.json'))
    save_json(out / 'prepared.json', manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--pdb', type=Path, required=True)
    parser.add_argument('--atom-info', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source_dir, args.pdb, args.atom_info, args.out)
