"""Geometry and stereochemistry metrics used for CLN025. R in stored sign counts denotes the inverted (D) configuration."""

import itertools

import numpy as np


def volumes(x, centers, neighbors):
    vectors = x[:, np.asarray(neighbors)] - x[:, np.asarray(centers), None, :]
    vectors = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True).clip(1e-12)
    return np.linalg.det(vectors)


def bond_angles(x, angles):
    a = np.asarray(angles)
    u, v = x[:, a[:, 0]] - x[:, a[:, 1]], x[:, a[:, 2]] - x[:, a[:, 1]]
    cosine = (u * v).sum(-1) / (
        np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    ).clip(1e-12)
    return np.rad2deg(np.arccos(cosine.clip(-1, 1)))


def classify(x, meta):
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x).all(axis=(1, 2))
    signed = volumes(x, meta["centers"], meta["neighbors"])
    is_l = signed * np.asarray(meta["l_reference_sign"]) > 0
    labels = np.asarray(
        ["".join("L" if value else "R" for value in row) for row in is_l]
    )
    reliable = (
        np.abs(signed) > meta["geometry_thresholds"]["normalized_volume_min"]
    ).all(1) & finite
    return labels, reliable, is_l


def wilson(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    p, denominator = successes / total, 1 + z * z / total
    midpoint = (p + z * z / (2 * total)) / denominator
    halfwidth = (
        z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    )
    return [float(midpoint - halfwidth), float(midpoint + halfwidth)]


def evaluate(x, meta):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    labels, reliable, is_l = classify(x, meta)
    finite = np.isfinite(x).all(axis=(1, 2))
    threshold = meta["geometry_thresholds"]
    bonds = np.asarray(meta["bonds"])
    bond_error = np.abs(
        np.linalg.norm(x[:, bonds[:, 0]] - x[:, bonds[:, 1]], axis=-1) - meta["bond_eq"]
    )
    angle_error = np.abs(bond_angles(x, meta["angles"]) - meta["angle_eq"])
    distance = np.asarray(meta["graph_distances"])
    i, j = np.where(np.triu(distance > 2, 1))
    radii = np.asarray(meta["vdw_radii"])
    clash = np.zeros(n, dtype=bool)
    allowed = threshold["clash_vdw_fraction"] * (radii[i] + radii[j])
    for offset in range(0, n, 128):
        block = x[offset : offset + 128]
        separations = np.linalg.norm(block[:, i] - block[:, j], axis=-1)
        clash[offset : offset + len(block)] = (separations < allowed).any(1)
    good_bonds = (bond_error < threshold["max_bond_error_A"]).all(1)
    good_angles = (angle_error < threshold["max_angle_error_deg"]).all(1)
    plane_error = np.zeros(n)
    # Nonfinite samples fail checks; keep SVD well-defined for diagnostics.
    clean = np.where(np.isfinite(x), x, 0.0)
    for indices in meta["planar_groups"]:
        points = clean[:, indices]
        centered = points - points.mean(1, keepdims=True)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        deviation = np.abs((centered * vh[:, None, -1]).sum(-1)).max(1)
        plane_error = np.maximum(plane_error, deviation)
    good_planes = plane_error < threshold["max_planarity_error_A"]
    beta = volumes(x, meta["beta_centers"], meta["beta_neighbors"])
    beta_is_l = beta * np.asarray(meta["beta_reference_sign"]) > 0
    beta_consistent = (
        (beta_is_l == is_l[:, meta["beta_alpha_index"]])
        & (np.abs(beta) > threshold["normalized_volume_min"])
    ).all(1) & finite
    valid = reliable & good_bonds & good_angles & ~clash & good_planes & beta_consistent
    patterns = [
        "".join(p) for p in itertools.product("LR", repeat=meta["n_chiral_residues"])
    ]

    def counts(mask):
        return {p: int(((labels == p) & mask).sum()) for p in patterns}

    raw, reliable_counts, valid_counts = counts(finite), counts(reliable), counts(valid)
    l, r = "L" * meta["n_chiral_residues"], "R" * meta["n_chiral_residues"]
    coordinated = (labels == l) | (labels == r)
    coord_n = reliable_counts[l] + reliable_counts[r]
    valid_n = valid_counts[l] + valid_counts[r]
    probabilities = np.asarray([reliable_counts[p] / n for p in patterns])
    target = np.asarray([meta["target"].get(p, 0.0) for p in patterns])
    finite_values = lambda a: (
        float(np.mean(a[np.isfinite(a)])) if np.isfinite(a).any() else None
    )
    return dict(
        n=n,
        n_chiral_residues=meta["n_chiral_residues"],
        raw_sign_counts=raw,
        counts=reliable_counts,
        valid_counts=valid_counts,
        nonfinite=int((~finite).sum()),
        degenerate_or_nonfinite=int((~reliable).sum()),
        raw_sign_coordination=float((coordinated & finite).mean()),
        coordination_all=float((coordinated & reliable).mean()),
        geometry_valid_rate=float(valid.mean()),
        L_fraction_within_coordinated=reliable_counts[l] / coord_n if coord_n else None,
        L_fraction_within_valid_coordinated=(
            valid_counts[l] / valid_n if valid_n else None
        ),
        valid_coordinated_count=valid_n,
        valid_coordinated_L=valid_counts[l],
        valid_coordinated_R=valid_counts[r],
        L_fraction_valid_coordinated_wilson95=wilson(valid_counts[l], valid_n),
        total_variation_patterns_plus_invalid=float(
            0.5 * (np.abs(probabilities - target).sum() + 1 - probabilities.sum())
        ),
        bond_mae_A=finite_values(bond_error),
        angle_mae_deg=finite_values(angle_error),
        all_bonds_within_point2_A=float(good_bonds.mean()),
        all_angles_within_25deg=float(good_angles.mean()),
        clash_free_rate=float((~clash & finite).mean()),
        plane_valid_rate=float((good_planes & finite).mean()),
        threonine_beta_consistency_rate=float(beta_consistent.mean()),
        geometry_definition=threshold,
    )


def main():
    """Score a generated NumPy coordinate archive against a prepared topology."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--topology", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    samples = np.load(args.samples, mmap_mode="r", allow_pickle=False)
    meta = json.loads(args.topology.read_text())
    if (
        samples.ndim != 3
        or samples.shape[1:] != (meta["n_atoms"], 3)
        or len(samples) == 0
    ):
        parser.error("Expected one or more samples with shape (frames, heavy atoms, 3)")
    result = evaluate(samples, meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
