"""Proper frames from permutation-invariant, rotation-invariant atom selection.

Coordinates and frame axes are row vectors. Away from ties and degeneracies,
F(X @ R) = F(X) @ R for R in SO(3). Ties and degenerate geometries use isotropic
randomness, preserving symmetry in distribution. For pathwise checks, permute
atom-attached priorities and rotate auxiliary vectors with the input.
"""
from __future__ import annotations

import torch


def atom_triplet_frames(x, atomic_numbers, node_mask=None, *, priorities=None,
                        tie_rtol=1e-6, degeneracy_rtol=1e-3,
                        fallback=True, auxiliary_vectors=None,
                        return_info=False):
    """Select an ordered triplet, then apply Gram--Schmidt and a cross product.

    i: highest atomic number, then farthest from the molecular centroid.
    j: farthest from i.
    k: farthest from the line through i and j (largest triangle height).

    Only atom types and squared distances enter selection; stereo labels,
    coordinate axes, and atom indices do not. Near ties within tie_rtol of
    the largest candidate score are resolved by random attached priorities.
    When triangle height / molecular extent <= degeneracy_rtol, keep a reliable
    first axis and sample a perpendicular second axis. For coincident atoms or
    a single valid atom, sample a proper Haar frame. This also handles two-atom
    molecules. Set fallback=False to reject degenerate inputs instead.

    The relative threshold is a practical conditioning guard, not just a
    division-by-zero guard. Sampling occurs only during initialization: callers
    must hold the resulting frame fixed throughout the diffusion trajectory.
    auxiliary_vectors optionally supplies two isotropic vectors [B,2,3]; rotate
    these by R when coupling a rotated call. Supplied ill-conditioned auxiliary
    vectors raise an error; internally sampled vectors are rejection sampled.

    x: [B,N,3]; atomic_numbers: [N] or [B,N]; mask: [B,N] or [B,N,1].
    Returned axes are rows of [B,3,3], always right handed.
    With return_info, fallback_kind is 0 (triplet), 1 (axis completion), or
    2 (Haar); missing triplet indices are -1. Angles/heights describe the atom
    geometry before fallback, not the sampled completion.
    """
    if x.ndim != 3 or x.shape[-1] != 3 or not x.is_floating_point():
        raise ValueError('Expected floating coordinates [B,N,3]')
    batch, atoms, _ = x.shape
    if batch == 0 or atoms == 0:
        raise ValueError('Expected a nonempty batch and atom dimension')
    mask = (torch.ones(batch, atoms, dtype=torch.bool, device=x.device)
            if node_mask is None else node_mask.to(device=x.device).reshape(batch, atoms).bool())
    if (mask.sum(-1) < 1).any():
        raise ValueError('At least one valid atom per molecule is required')
    if not torch.isfinite(x[mask]).all():
        raise ValueError('Valid atom coordinates must be finite')
    z = torch.as_tensor(atomic_numbers, device=x.device)
    if z.shape == (atoms,):
        z = z.expand(batch, -1)
    if z.shape != (batch, atoms) or not torch.isfinite(z[mask]).all():
        raise ValueError('Expected finite atomic numbers [N] or [B,N]')
    if not (0 <= tie_rtol < 1) or not (0 < degeneracy_rtol < 1):
        raise ValueError('Invalid relative tolerance')
    if auxiliary_vectors is not None:
        auxiliary_vectors = torch.as_tensor(auxiliary_vectors, device=x.device, dtype=torch.float64)
        if auxiliary_vectors.shape != (batch, 2, 3) or not torch.isfinite(auxiliary_vectors).all():
            raise ValueError('Expected finite auxiliary vectors [B,2,3]')

    # Double precision reduces frame-selection flips from roundoff after rotations.
    coordinates = torch.where(mask[..., None], x.double(), 0.)
    centroid = coordinates.sum(1, keepdim=True) / mask.sum(-1)[:, None, None]
    radial2 = (coordinates-centroid).square().sum(-1)
    extent2 = radial2.masked_fill(~mask, 0.).max(-1).values
    if not torch.isfinite(extent2).all():
        raise ValueError('Coordinates exceed the supported numerical range')
    if priorities is None:
        priorities = torch.rand(batch, atoms, device=x.device, dtype=torch.float64)
    else:
        priorities = torch.as_tensor(priorities, device=x.device, dtype=torch.float64)
    if priorities.shape != (batch, atoms) or not torch.isfinite(priorities[mask]).all():
        raise ValueError('Expected finite atom-attached priorities [B,N]')

    tie_counts = []

    def select(score, candidates):
        available = candidates.any(-1)
        maximum = score.masked_fill(~candidates, -torch.inf).max(-1).values
        maximum = torch.where(available, maximum, 0.)
        tolerance = tie_rtol * maximum.abs()
        tied = candidates & (score >= maximum[:, None]-tolerance[:, None])
        priority = priorities.masked_fill(~tied, -torch.inf)
        winners = tied & (priority == priority.max(-1).values[:, None])
        if (available & (winners.sum(-1) != 1)).any():
            raise ValueError('Tied atom priorities: supply distinct priorities or resample')
        tie_counts.append(tied.sum(-1))
        return torch.where(available, winners.long().argmax(-1), -1)

    max_z = z.double().masked_fill(~mask, -torch.inf).max(-1).values
    i = select(radial2, mask & (z == max_z[:, None]))
    rows = torch.arange(batch, device=x.device)
    origin = coordinates[rows, i]
    displacements = coordinates-origin[:, None]
    distance2 = displacements.square().sum(-1)
    remaining = mask.clone()
    remaining[rows, i] = False
    j = select(distance2, remaining)
    a = torch.where((j >= 0)[:, None], displacements[rows, j.clamp_min(0)], 0.)
    baseline = a.norm(dim=-1)
    tiny = torch.finfo(torch.float64).tiny
    e1 = a / baseline.clamp_min(tiny)[:, None]
    perpendicular = displacements-(displacements*e1[:, None]).sum(-1, keepdim=True)*e1[:, None]
    height2 = perpendicular.square().sum(-1)
    has_j = j >= 0
    remaining[rows[has_j], j[has_j]] = False
    k = select(height2, remaining)
    b_perp = torch.where((k >= 0)[:, None], perpendicular[rows, k.clamp_min(0)], 0.)
    height = b_perp.norm(dim=-1)
    extent = extent2.sqrt()
    no_axis = (j < 0) | (baseline <= degeneracy_rtol*extent) | (extent == 0)
    needs_completion = no_axis | (k < 0) | (height <= degeneracy_rtol*extent)
    if not fallback and needs_completion.any():
        raise ValueError('Degenerate atom geometry requires a randomized frame fallback')
    e2 = b_perp / height.clamp_min(tiny)[:, None]
    e3 = torch.cross(e1, e2, dim=-1)
    frame = torch.stack([e1, e2, e3], dim=1)
    fallback_kind = torch.zeros(batch, dtype=torch.long, device=x.device)
    if needs_completion.any():
        indices = torch.where(needs_completion)[0]
        random_axis = no_axis[indices]
        supplied = auxiliary_vectors is not None
        auxiliary = (auxiliary_vectors[indices].clone() if supplied else
                     torch.randn(len(indices), 2, 3, device=x.device, dtype=torch.float64))

        def complete(vectors):
            first_norm = vectors[:, 0].norm(dim=-1)
            first = torch.where(random_axis[:, None],
                vectors[:, 0]/first_norm.clamp_min(tiny)[:, None], e1[indices])
            second = vectors[:, 1]-(vectors[:, 1]*first).sum(-1, keepdim=True)*first
            second_norm = second.norm(dim=-1)
            input_norm = vectors[:, 1].norm(dim=-1)
            # Reject vectors within ~14.5 degrees of the first axis. Rotationally
            # invariant rejection preserves the uniform perpendicular direction.
            good = ((~random_axis | ((first_norm > 0) & torch.isfinite(first_norm))) &
                    (second_norm > 0) & torch.isfinite(second_norm) &
                    torch.isfinite(input_norm) & (second_norm >= .25*input_norm))
            return first, second, second_norm, good

        first, second, second_norm, good = complete(auxiliary)
        while not good.all():
            if supplied:
                raise ValueError('Auxiliary vectors are zero or too nearly parallel; resample them')
            auxiliary[~good] = torch.randn(int((~good).sum()), 2, 3,
                device=x.device, dtype=torch.float64)
            first, second, second_norm, good = complete(auxiliary)
        second = second/second_norm[:, None]
        third = torch.cross(first, second, dim=-1)
        third = third/third.norm(dim=-1, keepdim=True)
        second = torch.cross(third, first, dim=-1)
        frame[indices] = torch.stack([first, second, third], dim=1)
        fallback_kind[indices] = torch.where(random_axis, 2, 1)
    frame = frame.to(x.dtype)
    if not return_info:
        return frame
    return frame, dict(indices=torch.stack([i, j, k], dim=-1),
                       tie_counts=torch.stack(tie_counts, dim=-1),
                       baseline=baseline, height=height,
                       height_over_extent=height/extent.clamp_min(tiny),
                       sine_angle=height/displacements[rows, k.clamp_min(0)].norm(dim=-1).clamp_min(tiny),
                       fallback_used=needs_completion, fallback_kind=fallback_kind)
