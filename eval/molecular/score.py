"""Score a saved molecular sample archive with the reference JODO graph metrics."""

import argparse
from pathlib import Path

import torch

from eval.molecular.checkpoint import write_metrics
from eval.molecular.jodo_reference.rdkit_metric import eval_rdmol
from eval.molecular.jodo_reference.stability import check_2D_stability, check_stability
from eval.molecular.jodo_reference.types import DATASETS


def read_samples(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    dataset = payload["dataset"].removesuffix("_jodo")
    info = DATASETS[dataset]
    if not len(payload["x"]):
        raise ValueError("The archive contains no molecules")
    return payload, info


def score_graphs(payload, info, generated):
    molecules = []
    stable_molecules = stable_atoms = total_atoms = 0
    for index, positions in enumerate(payload["x"]):
        mask = payload["node_mask"][index].reshape(-1).bool()
        xyz = positions[mask]
        elements = payload["one_hot"][index, mask].argmax(-1)
        if generated:
            charges = payload["formal_charges"][index, mask].reshape(-1).long()
            bonds = payload["bond_orders"][index][mask][:, mask]
            result = check_2D_stability(xyz, elements, charges, bonds, info)
        else:
            result = check_stability(xyz, elements, info)
        molecule_stable, n_stable, n_atoms, molecule = result
        stable_molecules += int(molecule_stable)
        stable_atoms += int(n_stable)
        total_atoms += n_atoms
        molecules.append(molecule)
    statistics = eval_rdmol(molecules)
    return {
        "molecule_stability": stable_molecules / len(molecules),
        "atom_stability": stable_atoms / total_atoms,
        "validity": statistics["Validity"],
        "valid_and_connected": statistics["Complete"],
        "valid_and_unique": statistics["Unique"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload, info = read_samples(args.samples)
    scores = {"n_samples": len(payload["x"]), "coordinate_inferred": score_graphs(payload, info, False)}
    if "bond_orders" in payload:
        scores["generated"] = score_graphs(payload, info, True)
    write_metrics(args.output, scores)


if __name__ == "__main__":
    main()
