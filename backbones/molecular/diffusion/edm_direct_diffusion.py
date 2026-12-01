"""Original EDM variational diffusion conditioned on a fixed Haar frame.

The physical ``N``-node diffusion is exactly :class:`EnVariationalDiffusion`:
epsilon prediction, the configured EDM gamma schedule, the original reverse
transition, and the original discrete atom-feature decoder.  A sampled ordered
frame is only added while evaluating the EGNN.  It is fixed for the complete
loss evaluation or reverse chain and is outside the diffusion covariance.
"""

import torch

from backbones.molecular.diffusion import utils
from backbones.molecular.diffusion.en_diffusion import EnVariationalDiffusion
from backbones.molecular.diffusion.geometry import (
    FrameGeometry, sample_haar_o3, sample_haar_so3, masked_kabsch_align,
)

class EnEDMFrameDiffusion(FrameGeometry, EnVariationalDiffusion):
    """Hoogeboom et al. EDM with three fixed ordered frame nodes.

    The state passed to the parent diffusion always has shape ``[B, N, D]``.
    Immediately before a denoiser call it is lifted to ``[B, N+3, D]`` around
    a fixed frame base.  ``FrameAugmentedEGNNDynamics`` appends four static
    one-hot role channels and forces all three frame-node outputs to zero.
    """

    def __init__(
            self, dynamics, in_node_nf, n_dims=3, timesteps=1000,
            parametrization='eps', noise_schedule='polynomial_2',
            noise_precision=1.0e-5, loss_type='l2',
            norm_values=(1.0, 4.0, 10.0),
            norm_biases=(None, 0.0, 0.0), include_charges=True,
            frame_scale=2.0, atom_noise_scale=1.0, frame_group='so3',
            rotate_physical_by_frame=False):
        if n_dims != 3:
            raise ValueError('a Haar frame requires three dimensions')
        if frame_scale <= 0:
            raise ValueError('frame scale must be positive')
        if atom_noise_scale != 1.0:
            raise ValueError(
                'original EDM requires unit physical Gaussian noise')
        if frame_group not in {'so3', 'o3'}:
            raise ValueError('frame group must be so3 or o3')
        if getattr(dynamics, 'generated_node_nf', None) != in_node_nf:
            raise ValueError(
                'frame EDM dynamics feature width does not match the state')
        if getattr(dynamics, 'evolve_frame', False):
            raise ValueError('EDM diffusion requires a fixed frame')
        super().__init__(
            dynamics=dynamics,
            in_node_nf=in_node_nf,
            n_dims=n_dims,
            timesteps=timesteps,
            parametrization=parametrization,
            noise_schedule=noise_schedule,
            noise_precision=noise_precision,
            loss_type=loss_type,
            norm_values=norm_values,
            norm_biases=norm_biases,
            include_charges=include_charges,
            chiral_prior_fold=False,
        )
        self.frame_scale = float(frame_scale)
        self.atom_noise_scale = 1.0
        self.frame_group = frame_group
        self.rotate_physical_by_frame = bool(rotate_physical_by_frame)
        self._active_rotation = None
        self.last_frame_diagnostics = None

    def _draw_rotation(self, node_mask, fixed=False):
        draws = 1 if fixed else node_mask.size(0)
        sampler = sample_haar_o3 if self.frame_group == 'o3' else sample_haar_so3
        rotation = sampler(
            draws, node_mask.device, dtype=node_mask.dtype)
        if fixed and node_mask.size(0) > 1:
            rotation = rotation.expand(node_mask.size(0), -1, -1)
        return rotation

    def _lift_state(self, physical_state, rotation, node_mask):
        # The parent EDM state already lives in the sampled frame when
        # rotate_physical_by_frame is enabled (see normalize).  Rotating it
        # again here would apply Q twice and mix coordinate bases across
        # reverse steps.  The frame is therefore appended directly in the
        # same coordinate system as the EDM state.
        if self.rotate_physical_by_frame:
            batch_size, n_nodes = node_mask.shape[:2]
            coordinate = utils.remove_mean_with_mask(
                physical_state[:, :, :self.n_dims] * node_mask, node_mask)
            features = physical_state[:, :, self.n_dims:] * node_mask
            frame_coordinate = coordinate.new_zeros(
                batch_size, 3, self.n_dims)
            frame_features = features.new_zeros(
                batch_size, 3, self.in_node_nf)
            residual = torch.cat([
                torch.cat([coordinate, frame_coordinate], dim=1),
                torch.cat([features, frame_features], dim=1),
            ], dim=-1)
        else:
            residual = self.physical_residual(
                physical_state, rotation, node_mask)
        return self.project_augmented_state(
            self.frame_base(rotation, node_mask) +
            residual,
            node_mask,
        )

    def _unlift_prediction(self, prediction, rotation, node_mask):
        """Strip fixed nodes and return epsilon in the physical coordinates."""
        del rotation
        n_nodes = node_mask.size(1)
        coordinate = prediction[:, :n_nodes, :self.n_dims] * node_mask
        coordinate = utils.remove_mean_with_mask(coordinate, node_mask)
        features = prediction[:, :n_nodes, self.n_dims:] * node_mask
        return torch.cat([coordinate, features], dim=-1)

    def _rotate_normalized_coordinate(self, coordinate, node_mask):
        """Express training coordinates in the active sampled Haar frame."""
        if not self.rotate_physical_by_frame:
            return coordinate
        if self._active_rotation is None:
            raise RuntimeError(
                'rotated frame EDM normalization requires an active frame')
        coordinate = torch.matmul(
            coordinate, self._active_rotation) * node_mask
        return utils.remove_mean_with_mask(coordinate, node_mask)

    def normalize(self, x, h, node_mask):
        coordinate, features, delta_log_px = super().normalize(
            x, h, node_mask)
        coordinate = self._rotate_normalized_coordinate(
            coordinate, node_mask)
        return coordinate, features, delta_log_px

    def phi(self, state, time, node_mask, edge_mask, context):
        """Evaluate the original EDM epsilon predictor on the lifted graph."""
        del edge_mask
        if self._active_rotation is None:
            raise RuntimeError(
                'frame EDM denoising requires an active fixed Haar frame')
        rotation = self._active_rotation
        augmented_state = self._lift_state(state, rotation, node_mask)
        prediction = self.dynamics._forward(
            time,
            augmented_state,
            self.augmented_node_mask(node_mask),
            self.augmented_edge_mask(node_mask),
            self.augment_context(context),
        )
        return self._unlift_prediction(prediction, rotation, node_mask)

    def _with_new_frame(self, node_mask, fixed, function, *args, **kwargs):
        if self._active_rotation is not None:
            raise RuntimeError('nested frame EDM calls are not supported')
        self._active_rotation = self._draw_rotation(node_mask, fixed=fixed)
        try:
            return function(*args, **kwargs)
        finally:
            self._active_rotation = None

    def forward(self, x, h, node_mask=None, edge_mask=None, context=None):
        return self._with_new_frame(
            node_mask, False, super().forward,
            x, h, node_mask, edge_mask, context)

    @torch.no_grad()
    def sample(
            self, n_samples, n_nodes, node_mask, edge_mask, context,
            fix_noise=False):
        return self._with_new_frame(
            node_mask, fix_noise, super().sample,
            n_samples, n_nodes, node_mask, edge_mask, context, fix_noise)

    @torch.no_grad()
    def sample_chain(
            self, n_samples, n_nodes, node_mask, edge_mask, context,
            keep_frames=None):
        return self._with_new_frame(
            node_mask, False, super().sample_chain,
            n_samples, n_nodes, node_mask, edge_mask, context, keep_frames)

    def sample_augmented_prior(
            self, node_mask, rotation=None, fixed=False,
            physical_prior=None):
        """Expose the complete Haar-times-Gaussian prior for diagnostics."""
        if rotation is None:
            rotation = self._draw_rotation(node_mask, fixed=fixed)
        if physical_prior is None:
            draws = 1 if fixed else node_mask.size(0)
            physical_prior = self.sample_combined_position_feature_noise(
                draws, node_mask.size(1), node_mask)
            if fixed and node_mask.size(0) > 1:
                physical_prior = physical_prior.expand(
                    node_mask.size(0), -1, -1)
        prior = self._lift_state(physical_prior, rotation, node_mask)
        determinant = self.frame_determinant(prior, node_mask)
        self.last_frame_diagnostics = {
            'prior_determinant': determinant.detach(),
            'prior_determinant_mean': determinant.detach().mean(),
            'prior_determinant_min': determinant.detach().min(),
        }
        return prior, rotation, self.frame_base(rotation, node_mask)

    def log_info(self):
        info = super().log_info()
        info.update({
            'edm_original_variational_diffusion': 1,
            'edm_parametrization_eps': 1,
            'edm_prior_haar_so3': int(self.frame_group == 'so3'),
            'edm_prior_haar_o3': int(self.frame_group == 'o3'),
            'edm_prior_gaussian': 0,
            'edm_frame_fixed': 1,
            'edm_frame_scale': self.frame_scale,
            'edm_frame_role_channels': 4,
            'edm_rotate_physical_by_frame': int(
                self.rotate_physical_by_frame),
        })
        return info


class EnEDMGaussianDiffusion(EnVariationalDiffusion):
    """Frame-free original Hoogeboom et al. EDM compatibility wrapper."""

    def __init__(self, *args, **kwargs):
        kwargs.pop('frame_scale', None)
        kwargs.pop('atom_noise_scale', None)
        kwargs.pop('frame_group', None)
        kwargs.pop('rotate_physical_by_frame', None)
        super().__init__(*args, **kwargs)

    def sample_augmented_prior(
            self, node_mask, rotation=None, fixed=False,
            physical_prior=None):
        if rotation is not None:
            raise ValueError('Gaussian EDM has no frame rotation')
        if physical_prior is None:
            draws = 1 if fixed else node_mask.size(0)
            physical_prior = self.sample_combined_position_feature_noise(
                draws, node_mask.size(1), node_mask)
            if fixed and node_mask.size(0) > 1:
                physical_prior = physical_prior.expand(
                    node_mask.size(0), -1, -1)
        base = torch.zeros_like(physical_prior)
        return physical_prior, None, base

    def log_info(self):
        info = super().log_info()
        info.update({
            'edm_original_variational_diffusion': 1,
            'edm_parametrization_eps': 1,
            'edm_prior_haar_so3': 0,
            'edm_prior_haar_o3': 0,
            'edm_prior_gaussian': 1,
            'edm_frame_fixed': 0,
            'edm_frame_role_channels': 0,
        })
        return info


