"""Learn two molecular vectors and complete a persistent right-handed frame.

All atom scores depend only on element labels and scalar geometry. Frames have
axes as rows, hence F(X @ R) = F(X) @ R for proper rotations. The third row is
axial under reflection. No coordinate-axis constants, atom indices, stereo
labels, or detached learned vectors enter the normal frame construction.
"""

import torch
from torch import nn

from backbones.molecular.diffusion.atom_frames import atom_triplet_frames
from backbones.molecular.diffusion.frame_features import mean_squared_distances_by_type
from backbones.molecular.diffusion.vector_frame_fallback import largest_vector_frames
from backbones.molecular.diffusion.geometry import sample_haar_so3


class LearnedFrameEncoder(nn.Module):
    """Encode a learned frame without replacing degenerate vectors by default.

    Epsilon-clamped normalization keeps degenerate outputs finite, but those
    outputs need not be orthonormal or have determinant one. ``degenerate``
    diagnostics report these cases; legacy fallback requires explicit opt-in.
    """
    def __init__(self, hidden=64, elements=(1, 6, 7, 8, 9, 17, 35),
                 degeneracy_threshold=1e-5, allow_fallback=False, fallback_mode=None):
        super().__init__()
        self.register_buffer('elements', torch.tensor(elements, dtype=torch.long))
        self.degeneracy_threshold = float(degeneracy_threshold)
        self.allow_fallback = bool(allow_fallback)
        self.fallback_mode = fallback_mode or ('atom_triplet' if allow_fallback else 'none')
        if self.fallback_mode not in {'none', 'atom_triplet', 'largest_vector', 'haar'}:
            raise ValueError('Unknown clean frame fallback mode')
        self.allow_fallback = self.fallback_mode != 'none'
        # Default LHF keeps the learned vectors, including on degenerate inputs.
        # Replacement is available only as an explicit legacy opt-in.
        # Per-type mean squared distances supply permutation-invariant geometry
        # context without expensive dense learned pair tensors.
        self.scores = nn.Sequential(
            nn.Linear(2 * len(elements) + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        nn.init.normal_(self.scores[-1].weight, std=0.5)
        nn.init.zeros_(self.scores[-1].bias)

    def _encode_vectors(self, scaled, types, weights_mask, features):
        logits = self.scores(features).masked_fill(~weights_mask.bool(), -torch.inf)
        attention = logits.softmax(dim=1)
        return attention.transpose(1, 2) @ scaled, attention

    def forward(self, x, atomic_numbers, node_mask=None, *, auxiliary_vectors=None,
                _apply_fallback=True):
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
            vectors, attention = self._encode_vectors(scaled, types, weights_mask, features)
            first, second = vectors.unbind(1)
            first_norm = first.norm(dim=-1)
            second_norm = second.norm(dim=-1)
            # Bound derivatives of branches that will be replaced. Legacy
            # no-fallback arithmetic is unchanged for old checkpoints.
            epsilon = (self.degeneracy_threshold if self.allow_fallback
                       and self.fallback_mode in {'largest_vector', 'haar'} else 1e-8)
            e1 = first / first_norm.clamp_min(epsilon)[:, None]
            perpendicular = second - (second * e1).sum(-1, keepdim=True) * e1
            perpendicular_norm = perpendicular.norm(dim=-1)
            e2 = perpendicular / perpendicular_norm.clamp_min(epsilon)[:, None]
            e3 = torch.cross(e1, e2, dim=-1)
            # Recomplete to suppress accumulated roundoff in SO(3).
            e3 = e3 / e3.norm(dim=-1, keepdim=True).clamp_min(epsilon)
            e2 = torch.cross(e3, e1, dim=-1)
            frame = torch.stack([e1, e2, e3], dim=1)
            pre_fallback_determinant = (frame[:, 0] * torch.cross(
                frame[:, 1], frame[:, 2], dim=-1)).sum(-1)
            sine = perpendicular_norm / second_norm.clamp_min(1e-8)
            degenerate = ((first_norm < self.degeneracy_threshold)
                          | (perpendicular_norm < self.degeneracy_threshold))
            if self.allow_fallback and self.fallback_mode in {'largest_vector', 'haar'}:
                degenerate = degenerate | (sine < self.degeneracy_threshold)
            if self.allow_fallback and self.fallback_mode == 'haar':
                degenerate = degenerate | (pre_fallback_determinant < .99)
            fallback = degenerate if self.allow_fallback else torch.zeros_like(degenerate)
            fallback_axis = torch.full_like(first_norm, -2, dtype=torch.long)
            if fallback.any() and _apply_fallback:
                # Exact molecular symmetries cannot admit a deterministic full
                # equivariant frame. Use the existing equivariant-in-law fallback.
                aux = None if auxiliary_vectors is None else auxiliary_vectors[fallback]
                if self.fallback_mode == 'haar':
                    # A full independent Haar rotation: do not retain any
                    # learned axis, molecular triplet, or preferred lab axis.
                    replacement = sample_haar_so3(int(fallback.sum()), x.device)
                    fallback_axis[fallback] = -1
                elif self.fallback_mode == 'largest_vector':
                    # Compare raw vectors, before normalization erases their
                    # magnitude. The third candidate is the raw cross product.
                    candidates = torch.stack([first, second,
                        torch.cross(first, second, dim=-1)], dim=1)
                    replacement, chosen = largest_vector_frames(
                        candidates[fallback], self.degeneracy_threshold, aux)
                    fallback_axis[fallback] = chosen
                else:
                    replacement = atom_triplet_frames(
                        x[fallback], z[fallback], mask[fallback], fallback=True,
                        auxiliary_vectors=aux)
                frame = frame.clone()
                frame[fallback] = replacement.float()
            penalty = (torch.relu(0.05 - first_norm).square()
                       + torch.relu(0.05 - second_norm).square()
                       + torch.relu(0.15 - sine).square())
        diagnostics = dict(first_norm=first_norm, second_norm=second_norm,
                           sine_angle=sine, fallback=fallback, degenerate=degenerate,
                           fallback_axis=fallback_axis,
                           pre_fallback_determinant=pre_fallback_determinant,
                           frame_determinant=(frame[:, 0] * torch.cross(frame[:, 1], frame[:, 2], dim=-1)).sum(-1),
                           regularization=penalty, attention=attention)
        return frame.to(x.dtype), diagnostics


class LearnedCleanFrameMixin:
    """Use an encoded clean frame at loss time; fixed identity at sampling.

The encoder belongs to the diffusion module, so optimizer, EMA and checkpoint
operations include it. The frame retains its gradient graph while being held
constant throughout the parent's loss evaluation. Coordinates are not aligned
to a reference or rotated into the learned frame.
    """
    def __init__(self, *args, frame_encoder, frame_regularization_weight=1e-3,
                 frame_atomic_numbers=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.rotate_physical_by_frame or self.frame_group != 'so3':
            raise ValueError('Learned clean frames require unrotated SO(3) frame diffusion')
        self.frame_encoder = frame_encoder
        self.frame_regularization_weight = float(frame_regularization_weight)
        if frame_atomic_numbers is not None:
            mapping = torch.as_tensor(frame_atomic_numbers, dtype=torch.long)
            if mapping.shape != (self.num_classes,):
                raise ValueError('Frame element map must match categorical channels')
            self.register_buffer('_frame_atomic_numbers', mapping)
        self._pending_learned_frame = None
        self.last_learned_frame_diagnostics = None

    def _draw_rotation(self, node_mask, fixed=False):
        if self._pending_learned_frame is not None:
            return self._pending_learned_frame
        return torch.eye(3, device=node_mask.device, dtype=node_mask.dtype).expand(node_mask.size(0), -1, -1)

    def forward(self, x, h, node_mask=None, edge_mask=None, context=None):
        if self._pending_learned_frame is not None:
            raise RuntimeError('Nested learned-frame losses are unsupported')
        if hasattr(self, '_frame_atomic_numbers'):
            # GEOM EDM deliberately trains an all-zero integer channel. Its
            # clean element labels are supplied by the categorical channel.
            numbers = self._frame_atomic_numbers[h['categorical'].argmax(dim=-1)]
        else:
            numbers = (self.fixed_integer.expand(len(x), -1, -1)[..., 0]
                       if hasattr(self, 'fixed_integer') else h['integer'].reshape(x.shape[:2]))
        frame, diagnostics = self.frame_encoder(x, numbers, node_mask)
        self.last_learned_frame_diagnostics = {
            k: value.detach() for k, value in diagnostics.items() if k != 'attention'}
        self._pending_learned_frame = frame
        try:
            loss = super().forward(x, h, node_mask, edge_mask, context)
            if self.training:
                loss = loss + self.frame_regularization_weight * diagnostics['regularization']
            return loss
        finally:
            self._pending_learned_frame = None
