"""Definition of g: invariant atom MLP, two attention heads, vector completion."""

import torch
from torch import nn
from .features import mean_squared_distances_by_type

class CleanLHFEncoder(nn.Module):
    """O(N) clean-geometry encoder g; frame axes are rows."""
    def __init__(self, hidden=64, elements=(1, 6, 7, 8, 9, 17, 35)):
        super().__init__()
        self.register_buffer('elements', torch.tensor(elements, dtype=torch.long))
        # Per-type mean squared distances supply permutation-invariant geometry
        # context without expensive dense learned pair tensors.
        self.scores = nn.Sequential(
            nn.Linear(2 * len(elements) + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        nn.init.normal_(self.scores[-1].weight, std=0.5)
        nn.init.zeros_(self.scores[-1].bias)

    def forward(self, x, atomic_numbers, node_mask=None):
        if x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError('Expected coordinates [B,N,3]')
        batch, atoms, _ = x.shape
        z = torch.as_tensor(atomic_numbers, device=x.device).reshape(-1, atoms)
        if z.shape[0] == 1:
            z = z.expand(batch, -1)
        mask = (torch.ones(batch, atoms, 1, device=x.device, dtype=x.dtype)
                if node_mask is None else node_mask.reshape(batch, atoms, 1).to(x))
        if z.shape != (batch, atoms) or (mask.sum(1) < 1).any():
            raise ValueError('Invalid element labels or empty molecule')
        with torch.autocast(device_type=x.device.type, enabled=False):
            coordinates = torch.where(mask.bool(), x.float(), 0.)
            weights_mask = mask.float()
            count = weights_mask.sum(1, keepdim=True)
            center = coordinates.sum(1, keepdim=True) / count
            centered = (coordinates - center) * weights_mask
            extent2 = centered.square().sum(-1, keepdim=True).sum(1, keepdim=True) / count
            scaled = centered / extent2.clamp_min(1e-12).sqrt()
            types = (z[..., None] == self.elements).float() * weights_mask
            if ((types.sum(-1) != 1) & mask[..., 0].bool()).any():
                raise ValueError('Frame encoder encountered an unsupported element')
            radius2 = scaled.square().sum(-1, keepdim=True)
            distance_features = mean_squared_distances_by_type(
                scaled, types, radius2, min_count=1.)
            features = torch.cat([types, radius2, distance_features], -1)
            logits = self.scores(features).masked_fill(~mask.bool(), -torch.inf)
            attention = logits.softmax(dim=1)
            vectors = attention.transpose(1, 2) @ scaled
            first, second = vectors.unbind(1)
            first_norm = first.norm(dim=-1)
            e1 = first / first_norm.clamp_min(1e-8)[:, None]
            perpendicular = second - (second * e1).sum(-1, keepdim=True) * e1
            perpendicular_norm = perpendicular.norm(dim=-1)
            e2 = perpendicular / perpendicular_norm.clamp_min(1e-8)[:, None]
            e3 = torch.cross(e1, e2, dim=-1)
            # Recomplete to suppress accumulated roundoff in SO(3).
            e3 = e3 / e3.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            e2 = torch.cross(e3, e1, dim=-1)
            frame = torch.stack([e1, e2, e3], dim=1)
        return frame.to(x.dtype)
