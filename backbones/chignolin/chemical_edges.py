"""Fixed chemical-neighbor graph matching the LHF directed edge count."""
import numpy as np


def matched_physical_graph(distance, extra_directed, seed=20261014):
    distance = np.asarray(distance)
    base = (distance > 0) & (distance <= 2)
    if not np.array_equal(distance, distance.T) or not np.all(np.diag(distance) == 0):
        raise ValueError('Expected symmetric chemical hop distances')
    if int(extra_directed) != extra_directed or extra_directed < 0 or extra_directed % 2:
        raise ValueError('Extra directed budget must be a nonnegative even integer')
    pairs = np.argwhere(np.triu(~base, 1))
    if extra_directed // 2 > len(pairs):
        raise ValueError('Insufficient physical pairs')
    rng = np.random.default_rng(seed)
    pairs = pairs[rng.permutation(len(pairs))]
    pairs = pairs[np.argsort(distance[pairs[:,0], pairs[:,1]], kind='stable')]
    chosen = pairs[:extra_directed // 2]
    result = base.copy()
    result[chosen[:,0], chosen[:,1]] = True
    result[chosen[:,1], chosen[:,0]] = True
    assert result.sum() == base.sum() + extra_directed
    return result
