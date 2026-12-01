"""Edge-count control on the noisy physical radius graph."""
import torch

@torch.no_grad()
def append_nearest_missing_pairs(xyz, radius_edges, extra_directed=564):
    """Append exactly extra_directed unique bidirectional edges per molecule.

xyz is [batch, physical_atoms, 3] in angstrom. radius_edges uses flattened
batch indices and contains the native radius edges. Distance ties use the
fixed topology's atom-pair order. Selected edges carry gradients through their
geometry when the caller subsequently computes displacements from xyz.
    """
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError('Expected [batch, atoms, 3] positions')
    if extra_directed < 0 or extra_directed % 2:
        raise ValueError('The directed budget must be nonnegative and even')
    b, n, _ = xyz.shape
    if radius_edges.shape[0] != 2 or radius_edges.dtype != torch.long:
        raise ValueError('Expected long edge indices with shape [2, edges]')
    if extra_directed == 0:
        return radius_edges
    pairs = torch.triu_indices(n, n, offset=1, device=xyz.device)
    present = torch.zeros((b, n, n), device=xyz.device, dtype=torch.bool)
    source, target = radius_edges
    batch = torch.div(source, n, rounding_mode='floor')
    present[batch, source % n, target % n] = True
    present[batch, target % n, source % n] = True
    blocked = present[:, pairs[0], pairs[1]]
    wanted = extra_directed // 2
    if wanted > pairs.shape[1] or bool(((~blocked).sum(-1) < wanted).any()):
        raise ValueError('Insufficient missing physical pairs for the LHF budget')
    # Float64 ordering avoids low-precision ties near a selection boundary.
    points = xyz.to(torch.float64)
    scores = (points[:, pairs[0]] - points[:, pairs[1]]).square().sum(-1)
    scores.masked_fill_(blocked, float('inf'))
    chosen = scores.argsort(dim=1, stable=True)[:, :wanted]
    selected = pairs[:, chosen] + torch.arange(b, device=xyz.device)[None, :, None] * n
    extra = torch.cat((selected, selected.flip(0)), dim=2).reshape(2, -1)
    return torch.cat((radius_edges, extra), dim=1)
