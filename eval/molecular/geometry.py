"""Compare generated coordinates to held-out geometry statistics with the JODO MMD."""

import argparse
import math
import pickle
import random
from pathlib import Path

import numpy as np
from rdkit import Chem

from eval.molecular.checkpoint import write_metrics
from eval.molecular.jodo_reference.enumerate_geometry import (
    cal_bond_angle, cal_bond_distance, cal_dihedral_angle,
)
from eval.molecular.jodo_reference.stability import check_stability
from eval.molecular.score import read_samples

FAMILIES = [
    ("bond", "top_bond_sym", cal_bond_distance),
    ("angle", "top_angle_sym", cal_bond_angle),
    ("dihedral", "top_dihedral_sym", cal_dihedral_angle),
]
BONDS = (None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)


def geometry_molecules(payload, info):
    for i, positions in enumerate(payload["x"]):
        mask = payload["node_mask"][i].reshape(-1).bool()
        xyz = positions[mask]
        elements = payload["one_hot"][i][mask].argmax(-1)
        if "bond_orders" not in payload:
            yield check_stability(xyz, elements, info)[3]
            continue
        molecule = Chem.RWMol()
        conformer = Chem.Conformer(len(xyz))
        charges = payload["formal_charges"][i][mask].reshape(-1)
        for j, (element, charge) in enumerate(zip(elements, charges)):
            atom = Chem.Atom(info["atom_decoder"][int(element)])
            atom.SetFormalCharge(int(charge))
            molecule.AddAtom(atom)
            conformer.SetAtomPosition(j, xyz[j].tolist())
        bonds = payload["bond_orders"][i][mask][:, mask].triu(1)
        for a, b in bonds.nonzero().tolist():
            molecule.AddBond(a, b, BONDS[int(bonds[a, b])])
        molecule.AddConformer(conformer)
        yield molecule


def mmd_squared(source, target):
    """Biased JODO five-RBF estimator, with float64 blockwise accumulation."""
    x, y = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    pooled = np.concatenate((x, y))
    bandwidth = 2 * len(pooled) * np.var(pooled) / (len(pooled) - 1)
    if bandwidth == 0:
        return 0.0
    sigmas = bandwidth * np.exp2(np.arange(-2, 3))

    def kernel_mean(a, b):
        total = 0.0
        for i in range(0, len(a), 512):
            for j in range(0, len(b), 512):
                squared = (a[i:i + 512, None] - b[None, j:j + 512]) ** 2
                total += sum(np.exp(-squared / sigma).sum() for sigma in sigmas)
        return total / (len(a) * len(b))

    return float(kernel_mean(x, x) + kernel_mean(y, y) - 2 * kernel_mean(x, y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--reference", required=True, type=Path,
                        help="Trusted JODO target_geometry_stat.pk or an SDF of held-out reference molecules with hydrogens")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    payload, info = read_samples(args.samples)
    molecules = list(geometry_molecules(payload, info))
    if args.reference.suffix.lower() == ".sdf":
        test = list(Chem.SDMolSupplier(str(args.reference), sanitize=False, removeHs=False))
        if not test or any(m is None for m in test):
            raise ValueError("The reference SDF is empty or contains unreadable molecules")
        target = {}
        for _, key, measure in FAMILIES:
            target.update(measure(test, info[key]))
    else:
        with args.reference.open("rb") as handle:
            target = pickle.load(handle)

    rng = random.Random(args.seed)
    result = {"n_samples": len(molecules), "seed": args.seed,
              "graph": "generated" if "bond_orders" in payload else "coordinate_inferred"}
    for family, key, measure in FAMILIES:
        generated = measure(molecules, info[key])
        scores = {}
        for symbol in info[key]:
            source, reference = generated[symbol], target[symbol]
            if len(reference) > 20000:
                reference = rng.sample(list(reference), 20000)
            if len(source) > 20000:
                source = rng.sample(list(source), 20000)
            scores[symbol] = mmd_squared(source, reference) if len(source) and len(reference) else None
        observed = [v for v in scores.values() if v is not None]
        if not all(math.isfinite(v) for v in observed):
            raise ValueError(f"Nonfinite {family} geometry in generated or reference data")
        result[family] = {"per_type": scores, "mean_mmd_squared": np.mean(observed).item() if observed else None}
    write_metrics(args.output, result)


if __name__ == "__main__":
    main()
