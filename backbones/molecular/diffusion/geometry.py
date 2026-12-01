"""Masked molecular geometry and fixed Haar-frame operations shared by diffusion models."""

import torch
from backbones.molecular.diffusion import utils

FRAME_NODE_COUNT = 3
FRAME_ROLE_COUNT = 4

def _masked_mean(value, mask):
    count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (value * mask).sum(dim=1, keepdim=True) / count

def sample_haar_so3(batch_size, device, dtype=torch.float32):
    """Sample proper rotation matrices from normalized Haar measure.

    QR decomposition of an iid Gaussian matrix is Haar on O(3) after fixing
    the signs of ``R``'s diagonal.  Flipping the last column when necessary
    selects the determinant-positive component, giving Haar measure on SO(3).
    Linear algebra is kept in float32 outside any surrounding autocast region.
    """
    if batch_size < 1:
        raise ValueError('Haar SO(3) sampling requires a positive batch size')
    with torch.autocast(device_type=device.type, enabled=False):
        gaussian = torch.randn(
            batch_size, 3, 3, device=device, dtype=torch.float32)
        orthogonal, triangular = torch.linalg.qr(gaussian)
        diagonal = torch.diagonal(triangular, dim1=-2, dim2=-1)
        signs = torch.where(
            diagonal < 0, -torch.ones_like(diagonal),
            torch.ones_like(diagonal))
        orthogonal = orthogonal * signs.unsqueeze(-2)
        determinant = torch.linalg.det(orthogonal)
        orientation = torch.ones_like(signs)
        orientation[:, -1] = torch.where(
            determinant < 0,
            -torch.ones_like(determinant),
            torch.ones_like(determinant),
        )
        rotation = orthogonal * orientation.unsqueeze(-2)
    return rotation.to(dtype=dtype)

def sample_haar_o3(batch_size, device, dtype=torch.float32):
    """Sample orthogonal matrices from normalized Haar measure on O(3).

    Haar O(3) is the equal mixture of its two connected components.  We first
    draw Haar SO(3), then independently flip one column with probability 1/2.
    The result therefore has determinant +1 or -1 with equal probability
    without changing any frame dimension, scale, or model capacity.
    """
    rotation = sample_haar_so3(batch_size, device, dtype=torch.float32)
    with torch.autocast(device_type=device.type, enabled=False):
        parity = torch.where(
            torch.rand(batch_size, device=device) < 0.5,
            -torch.ones(batch_size, device=device),
            torch.ones(batch_size, device=device),
        )
        rotation[:, :, -1] = rotation[:, :, -1] * parity[:, None]
    return rotation.to(dtype=dtype)

def masked_kabsch_align(source, target, node_mask):
    """Align ``source`` to ``target`` with a masked proper rotation.

    Coordinates use the row-vector convention, so the returned coordinates are
    ``source @ rotation``. The determinant correction explicitly restricts the
    Kabsch solution to SO(3); reflections are excluded and handedness is preserved.
    """
    if source.shape != target.shape or source.ndim != 3:
        raise ValueError(
            'source and target must have matching [batch, nodes, dims] shapes')
    if source.size(-1) != 3:
        raise ValueError('masked Kabsch alignment requires 3D coordinates')

    with torch.autocast(device_type=source.device.type, enabled=False):
        mask = node_mask.to(device=source.device, dtype=torch.float32)
        count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        source_float = source.float() * mask
        target_float = target.float() * mask
        source_float = source_float - (
            source_float.sum(dim=1, keepdim=True) / count
        ) * mask
        target_float = target_float - (
            target_float.sum(dim=1, keepdim=True) / count
        ) * mask

        # Fit the optimal rotation on detached
        # coordinates.  Gradients still flow through ``source_float @ rotation``;
        # avoiding SVD derivatives removes a major source of seed-sensitive
        # spikes when the covariance has nearly repeated singular values.
        with torch.no_grad():
            covariance = (
                source_float.detach().transpose(1, 2) @ target_float.detach())
            u, _, vh = torch.linalg.svd(covariance, full_matrices=False)
            unconstrained_rotation = u @ vh
            correction = torch.eye(
                3, device=source.device, dtype=torch.float32
            ).unsqueeze(0).repeat(source.size(0), 1, 1)
            correction[:, -1, -1] = torch.where(
                torch.linalg.det(unconstrained_rotation) < 0,
                -torch.ones(source.size(0), device=source.device),
                torch.ones(source.size(0), device=source.device),
            )
            rotation = u @ correction @ vh
        aligned = (source_float @ rotation) * mask

        squared_before = ((source_float - target_float) ** 2 * mask).sum(
            dim=(1, 2))
        squared_after = ((aligned - target_float) ** 2 * mask).sum(
            dim=(1, 2))
        denominator = (count.squeeze(-1).squeeze(-1) * 3).clamp_min(1.0)
        diagnostics = {
            'rotation_determinant': torch.linalg.det(rotation).detach(),
            'rmsd_before': (squared_before / denominator).sqrt().detach(),
            'rmsd_after': (squared_after / denominator).sqrt().detach(),
        }

    return aligned.to(dtype=source.dtype), rotation, diagnostics

class FrameGeometry:
    """Lift physical atoms into a graph with three fixed ordered frame nodes."""

    @staticmethod
    def augmented_node_mask(node_mask):
        if node_mask.ndim != 3 or node_mask.size(-1) != 1:
            raise ValueError('physical node mask must have shape [B, N, 1]')
        frame_mask = node_mask.new_ones(
            node_mask.size(0), FRAME_NODE_COUNT, 1)
        return torch.cat([node_mask, frame_mask], dim=1)

    @classmethod
    def augmented_edge_mask(cls, node_mask):
        graph_mask = cls.augmented_node_mask(node_mask)
        graph_nodes = graph_mask.size(1)
        edge_mask = graph_mask[:, :, None, :] * graph_mask[:, None, :, :]
        diagonal = torch.eye(
            graph_nodes, device=node_mask.device, dtype=torch.bool)
        edge_mask = edge_mask * (~diagonal)[None, :, :, None]
        return edge_mask.reshape(node_mask.size(0), graph_nodes * graph_nodes)

    @staticmethod
    def augment_context(context):
        if context is None:
            return None
        frame_context = context.new_zeros(
            context.size(0), FRAME_NODE_COUNT, context.size(2))
        return torch.cat([context, frame_context], dim=1)

    def frame_base(self, rotation, node_mask):
        """Return ``C_{N+3}([0; rho Q])`` including zero features."""
        batch_size, n_nodes = node_mask.shape[:2]
        if rotation.shape != (batch_size, 3, 3):
            raise ValueError('rotation must have shape [batch, 3, 3]')
        graph_mask = self.augmented_node_mask(node_mask)
        coordinate = torch.cat([
            rotation.new_zeros(batch_size, n_nodes, 3),
            self.frame_scale * rotation,
        ], dim=1)
        coordinate = (
            coordinate - _masked_mean(coordinate, graph_mask) * graph_mask
        ) * graph_mask
        features = coordinate.new_zeros(
            batch_size, n_nodes + FRAME_NODE_COUNT, self.in_node_nf)
        return torch.cat([coordinate, features], dim=-1)

    def physical_residual(self, physical_state, rotation, node_mask):
        """Lift centered physical values with zero virtual-node residual.

        The molecular coordinates are optionally expressed in the sampled
        frame.  When that option is disabled, ``rotation`` affects only the
        three virtual frame nodes constructed by :meth:`frame_base`.
        """
        batch_size, n_nodes = node_mask.shape[:2]
        if physical_state.shape != (
                batch_size, n_nodes, self.n_dims + self.in_node_nf):
            raise ValueError('physical state has the wrong shape')
        if rotation.shape != (batch_size, 3, 3):
            raise ValueError('rotation must have shape [batch, 3, 3]')
        coordinate = physical_state[:, :, :self.n_dims] * node_mask
        coordinate = utils.remove_mean_with_mask(coordinate, node_mask)
        if self.rotate_physical_by_frame:
            coordinate = torch.matmul(coordinate, rotation) * node_mask
        features = physical_state[:, :, self.n_dims:] * node_mask
        frame_coordinate = coordinate.new_zeros(
            batch_size, FRAME_NODE_COUNT, self.n_dims)
        frame_features = features.new_zeros(
            batch_size, FRAME_NODE_COUNT, self.in_node_nf)
        return torch.cat([
            torch.cat([coordinate, frame_coordinate], dim=1),
            torch.cat([features, frame_features], dim=1),
        ], dim=-1)

    def lift_physical_state(self, physical_state, rotation, node_mask):
        return self.project_augmented_state(
            self.frame_base(rotation, node_mask) +
            self.physical_residual(physical_state, rotation, node_mask),
            node_mask,
        )

    def project_augmented_state(self, state, node_mask):
        """Mask padding and keep total CoM zero without moving the frame."""
        batch_size, n_nodes = node_mask.shape[:2]
        expected_shape = (
            batch_size, n_nodes + FRAME_NODE_COUNT,
            self.n_dims + self.in_node_nf)
        if state.shape != expected_shape:
            raise ValueError(
                f'augmented state must have shape {expected_shape}')
        atom_coordinate = state[:, :n_nodes, :self.n_dims] * node_mask
        frame_coordinate = state[
            :, n_nodes:n_nodes + FRAME_NODE_COUNT, :self.n_dims]
        count = node_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        total = (
            atom_coordinate.sum(dim=1, keepdim=True) +
            frame_coordinate.sum(dim=1, keepdim=True))
        atom_coordinate = (
            atom_coordinate - total / count * node_mask) * node_mask
        coordinate = torch.cat(
            [atom_coordinate, frame_coordinate], dim=1)
        atom_features = (
            state[:, :n_nodes, self.n_dims:] * node_mask)
        frame_features = state.new_zeros(
            batch_size, FRAME_NODE_COUNT, self.in_node_nf)
        features = torch.cat([atom_features, frame_features], dim=1)
        return torch.cat([coordinate, features], dim=-1)

    def unlift_state(self, state, node_mask):
        """Strip the frame and recenter physical coordinates analytically."""
        n_nodes = node_mask.size(1)
        coordinate = state[:, :n_nodes, :self.n_dims] * node_mask
        coordinate = utils.remove_mean_with_mask(coordinate, node_mask)
        features = state[:, :n_nodes, self.n_dims:] * node_mask
        return torch.cat([coordinate, features], dim=-1)

    def recover_frame(self, state, node_mask):
        """Recover frame vectors relative to the physical-atom centroid."""
        n_nodes = node_mask.size(1)
        atom_coordinate = state[:, :n_nodes, :self.n_dims]
        atom_mean = _masked_mean(atom_coordinate, node_mask)
        return state[
            :, n_nodes:n_nodes + FRAME_NODE_COUNT, :self.n_dims
        ] - atom_mean

    def frame_determinant(self, state, node_mask):
        frame = self.recover_frame(state, node_mask)
        with torch.autocast(device_type=state.device.type, enabled=False):
            frame = frame.float()
            return torch.sum(
                frame[:, 0] * torch.cross(
                    frame[:, 1], frame[:, 2], dim=-1), dim=-1)

    def _draw_physical_noise(self, node_mask, fixed=False):
        batch_size, n_nodes = node_mask.shape[:2]
        draws = 1 if fixed else batch_size
        coordinate = torch.randn(
            draws, n_nodes, self.n_dims,
            device=node_mask.device, dtype=node_mask.dtype)
        features = torch.randn(
            draws, n_nodes, self.in_node_nf,
            device=node_mask.device, dtype=node_mask.dtype)
        if fixed and batch_size > 1:
            coordinate = coordinate.expand(batch_size, -1, -1)
            features = features.expand(batch_size, -1, -1)
        coordinate = utils.remove_mean_with_mask(
            coordinate * node_mask, node_mask)
        coordinate = self.atom_noise_scale * coordinate
        features = features * node_mask
        return torch.cat([coordinate, features], dim=-1)

    def _draw_rotation(self, node_mask, fixed=False):
        batch_size = node_mask.size(0)
        draws = 1 if fixed else batch_size
        sampler = sample_haar_o3 if self.frame_group == 'o3' else sample_haar_so3
        rotation = sampler(draws, node_mask.device, dtype=node_mask.dtype)
        if fixed and batch_size > 1:
            rotation = rotation.expand(batch_size, -1, -1)
        return rotation

    def sample_augmented_prior(
            self, node_mask, rotation=None, fixed=False,
            physical_prior=None):
        if rotation is None:
            rotation = self._draw_rotation(node_mask, fixed=fixed)
        if physical_prior is None:
            physical_prior = self._draw_physical_noise(
                node_mask, fixed=fixed)
        prior = self.lift_physical_state(
            physical_prior, rotation, node_mask)
        determinant = self.frame_determinant(prior, node_mask)
        self.last_frame_diagnostics = {
            'prior_determinant': determinant.detach(),
            'prior_determinant_mean': determinant.detach().mean(),
            'prior_determinant_min': determinant.detach().min(),
        }
        return prior, rotation, self.frame_base(rotation, node_mask)
