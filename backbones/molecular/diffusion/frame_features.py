"""Linear-memory scalar geometry features for learned molecular frames."""


def mean_squared_distances_by_type(coordinates, type_weights, radius2=None,
                                   min_count=1.):
    """Return weighted mean squared distances without constructing atom pairs.

    For every query atom i and type k, compute
      sum_j w[j,k] * ||x[i] - x[j]||^2 / max(sum_j w[j,k], min_count).
    Coordinates have shape [B,N,3], weights [B,N,K]. Masked atoms must have
    zero weights; callers already sanitize masked coordinates. Both hard
    element groups and continuous noisy type weights are supported.

    The unnormalized type mass multiplying ||x[i]||^2 is essential: it
    preserves the old denominator clamp for absent or very low-mass types.
    No parameters or buffers are added, so existing checkpoints load strictly.
    Work and storage are linear in N for a fixed number of type channels K.
    """
    if radius2 is None:
        radius2 = coordinates.square().sum(-1, keepdim=True)
    mass = type_weights.sum(1, keepdim=True)
    first_moment = coordinates.transpose(1, 2) @ type_weights
    second_moment = radius2.transpose(1, 2) @ type_weights
    weighted_sum = (radius2 * mass + second_moment
                    - 2 * (coordinates @ first_moment))
    # The exact expression is nonnegative. Clamp only roundoff at zero;
    # the original pairwise implementation likewise clamps squared distances.
    return weighted_sum.clamp_min(0.) / mass.clamp_min(min_count)
