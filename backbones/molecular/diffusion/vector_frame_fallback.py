"""Isotropic SO(3) completion around the strongest unnormalized candidate axis."""

import torch


def largest_vector_frames(candidates, threshold=1e-5, auxiliary_vectors=None):
    """Complete [B,3,3] candidate row axes, retaining the largest reliable row.

    A projected isotropic Gaussian gives a uniform angle about the retained
    axis. If every candidate is below threshold, sample a full Haar frame.
    Ties use the first row; row identities are fixed, not atom identities.
    Rotate supplied auxiliary vectors with candidates for pathwise equivariance.
    This numerical fallback deliberately does not backpropagate through axes.
    """
    if candidates.ndim != 3 or candidates.shape[1:] != (3, 3):
        raise ValueError('Expected candidate axes [B,3,3]')
    if threshold <= 0 or not torch.isfinite(candidates).all():
        raise ValueError('Expected positive threshold and finite candidates')
    with torch.no_grad(), torch.autocast(device_type=candidates.device.type, enabled=False):
        vectors = candidates.double()
        norms = vectors.norm(dim=-1)
        longest, selected = norms.max(-1)
        rows = torch.arange(len(vectors), device=vectors.device)
        no_axis = longest < threshold
        axis = vectors[rows, selected] / longest.clamp_min(torch.finfo(vectors.dtype).tiny)[:, None]
        supplied = auxiliary_vectors is not None
        if supplied:
            auxiliary = torch.as_tensor(auxiliary_vectors, device=vectors.device, dtype=vectors.dtype)
            if auxiliary.shape != (len(vectors), 2, 3) or not torch.isfinite(auxiliary).all():
                raise ValueError('Expected finite auxiliary vectors [B,2,3]')
            auxiliary = auxiliary.clone()
        else:
            auxiliary = torch.randn(len(vectors), 2, 3, device=vectors.device, dtype=vectors.dtype)

        def complete():
            first_norm = auxiliary[:, 0].norm(dim=-1)
            first = torch.where(no_axis[:, None],
                auxiliary[:, 0] / first_norm.clamp_min(1e-300)[:, None], axis)
            perpendicular = auxiliary[:, 1] - (auxiliary[:, 1] * first).sum(-1, keepdim=True) * first
            length = perpendicular.norm(dim=-1)
            good = ((~no_axis | (first_norm > 0)) & (length > 0)
                    & (length >= .25 * auxiliary[:, 1].norm(dim=-1)))
            return first, perpendicular, length, good

        first, perpendicular, length, good = complete()
        while not good.all():
            if supplied:
                raise ValueError('Auxiliary vectors are zero or too nearly parallel; resample them')
            auxiliary[~good] = torch.randn(int((~good).sum()), 2, 3,
                device=vectors.device, dtype=vectors.dtype)
            first, perpendicular, length, good = complete()
        second = perpendicular / length[:, None]
        third = torch.cross(first, second, dim=-1)
        third = third / third.norm(dim=-1, keepdim=True)
        second = torch.cross(third, first, dim=-1)
        # Cyclic row assignment preserves determinant +1 and the axis's slot.
        frame = torch.empty_like(vectors)
        frame[rows, selected] = first
        frame[rows, (selected + 1) % 3] = second
        frame[rows, (selected + 2) % 3] = third
        return frame.to(candidates.dtype), torch.where(no_axis, -1, selected)
