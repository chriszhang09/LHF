import torch


COORDINATE_RBF_CENTERS = (-1.0, 0.0, 1.0)
COORDINATE_RBF_WIDTH = 0.5


def _coordinate_moment_frame(
        coordinates, node_mask, radial_centers=COORDINATE_RBF_CENTERS,
        radial_width=COORDINATE_RBF_WIDTH, eps=1.0e-8):
    """Construct three polar vectors from an unlabeled coordinate cloud."""
    if coordinates.ndim != 3 or coordinates.size(-1) != 3:
        raise ValueError("coordinates must have shape [batch, nodes, 3]")
    if radial_width <= 0:
        raise ValueError("radial_width must be positive")
    if len(radial_centers) != 3:
        raise ValueError("exactly three radial centers are required")

    # Explicitly leave any surrounding BF16 autocast region. Merely casting
    # the operands to float is insufficient because autocast can select a
    # BF16 einsum kernel and feed BF16 to torch.linalg.det on CUDA.
    with torch.autocast(device_type=coordinates.device.type, enabled=False):
        x = coordinates.float()
        mask = node_mask.to(device=x.device, dtype=x.dtype)
        count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)

        x = x * mask
        x = x - (x.sum(dim=1, keepdim=True) / count) * mask

        radius_squared = x.square().sum(dim=-1, keepdim=True) * mask
        radius_mean = radius_squared.sum(dim=1, keepdim=True) / count
        centered_radius = (radius_squared - radius_mean * mask) * mask
        radius_scale = (
            centered_radius.square().sum(dim=1, keepdim=True) / count
        ).sqrt().clamp_min(eps)
        normalized_radius = centered_radius / radius_scale * mask

        centers = x.new_tensor(radial_centers).view(1, 1, 3)
        weights = torch.exp(
            -0.5 * ((normalized_radius - centers) / radial_width).square()
        ) * mask
        weights = weights - (
            weights.sum(dim=1, keepdim=True) / count
        ) * mask

        # frame[b, k, d] = sum_i weights[b, i, k] * x[b, i, d]
        frame = torch.einsum("bnk,bnd->bkd", weights, x)
    return frame


def coordinate_moment_pseudoscalar(
        coordinates, node_mask, radial_centers=COORDINATE_RBF_CENTERS,
        radial_width=COORDINATE_RBF_WIDTH, eps=1.0e-8):
    """Return a normalized, permutation-invariant reflection-odd statistic.

    The raw oriented volume is divided by the product of the three moment
    vector norms. The resulting value lies in ``[-1, 1]`` and is invariant to
    uniform coordinate scaling. Its sign is identical to that of the raw
    determinant whenever the moment frame is nondegenerate.
    """
    frame = _coordinate_moment_frame(
        coordinates, node_mask, radial_centers=radial_centers,
        radial_width=radial_width, eps=eps)
    normalized, _, _ = _normalized_oriented_volume(frame)
    return normalized


def _normalized_oriented_volume(frame):
    """Return normalized determinant, raw determinant, and frame scale."""
    with torch.autocast(device_type=frame.device.type, enabled=False):
        frame_float = frame.float()
        # Scalar triple product is exactly the 3x3 determinant, remains on
        # Apple MPS (where linalg.det otherwise falls back to CPU), and keeps
        # the same gradients on CUDA and CPU.
        raw_determinant = torch.sum(
            frame_float[:, 0] * torch.cross(
                frame_float[:, 1], frame_float[:, 2], dim=-1),
            dim=-1)
        frame_scale = torch.linalg.vector_norm(
            frame_float, dim=-1).prod(dim=-1)
        denominator = frame_scale.clamp_min(
            torch.finfo(frame_float.dtype).tiny)
        normalized = (raw_determinant / denominator).clamp(-1.0, 1.0)
    return normalized, raw_determinant, frame_scale


def fold_coordinate_prior(
        z, node_mask, n_dims=3, eps=1.0e-8,
        radial_centers=COORDINATE_RBF_CENTERS,
        radial_width=COORDINATE_RBF_WIDTH):
    """Fold a coordinate prior into one reflection half-space.

    Three permutation-invariant coordinate moments are formed by pooling the
    centered coordinates with radial-basis weights. Their normalized oriented
    volume is scale invariant, invariant under proper rotations, and odd under
    reflections. Samples with a negative value are mapped to their inverted
    coordinate cloud.

    The fold depends only on coordinates. Scalar features are unchanged and
    remain independent of the folded coordinate prior.

    Returns:
        folded_z: State with folded coordinates and unchanged features.
        chi_before: Per-graph normalized oriented volume before folding.
        degenerate: Per-graph numerical degeneracy mask.
        diagnostics: Detached determinant tensors and batch statistics.
    """
    if n_dims != 3:
        raise ValueError(
            "coordinate-moment chiral prior fold requires three dimensions"
        )

    z_x = z[:, :, :n_dims]
    z_h = z[:, :, n_dims:]
    mask = node_mask.to(device=z.device, dtype=z.dtype)
    count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)

    z_x = z_x * mask
    z_x = z_x - (z_x.sum(dim=1, keepdim=True) / count) * mask

    with torch.autocast(device_type=z.device.type, enabled=False):
        frame = _coordinate_moment_frame(
            z_x, node_mask, radial_centers=radial_centers,
            radial_width=radial_width, eps=eps)
        chi_before, raw_determinant, frame_scale = \
            _normalized_oriented_volume(frame)
    tiny = torch.finfo(frame_scale.dtype).tiny
    degenerate = (
        (frame_scale <= tiny) |
        (raw_determinant.abs() <= eps * frame_scale)
    )

    parity = torch.where(
        chi_before < 0,
        -torch.ones_like(chi_before),
        torch.ones_like(chi_before),
    )
    parity = torch.where(degenerate, torch.ones_like(parity), parity)

    folded_x = z_x * parity.to(z_x.dtype)[:, None, None]
    folded_z = torch.cat([folded_x, z_h], dim=2)
    chi_after = chi_before * parity
    diagnostics = {
        'chi_before': chi_before.detach(),
        'chi_after': chi_after.detach(),
        'raw_determinant_before': raw_determinant.detach(),
        'frame_scale': frame_scale.detach(),
        'degenerate': degenerate.detach(),
        # Avoid synchronizing the GPU on every sampling call.
        'negative_fraction_before':
            (chi_before < 0).float().mean().detach(),
        'negative_fraction_after':
            (chi_after < 0).float().mean().detach(),
        'degenerate_fraction': degenerate.float().mean().detach(),
    }
    return folded_z, chi_before, degenerate, diagnostics
