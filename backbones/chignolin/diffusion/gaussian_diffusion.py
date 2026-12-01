import torch
from .edm_engine import EnVariationalDiffusion
from .coordinate_diffusion import _FixedTopologyCoordinateEDMMixin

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


class EnAIB9CoordinateGaussianDiffusion(
        _FixedTopologyCoordinateEDMMixin, EnEDMGaussianDiffusion):
    """Original Gaussian EDM conditioned on an immutable peptide topology."""

    def __init__(
            self, dynamics, fixed_categorical, fixed_integer,
            canonical_reference=None, n_dims=3, timesteps=1000,
            parametrization='eps', noise_schedule='polynomial_2',
            noise_precision=1.0e-5, loss_type='l2',
            norm_values=(1.0, 4.0, 10.0)):
        super().__init__(
            dynamics=dynamics, in_node_nf=0, n_dims=n_dims,
            timesteps=timesteps, parametrization=parametrization,
            noise_schedule=noise_schedule, noise_precision=noise_precision,
            loss_type=loss_type, norm_values=norm_values,
            norm_biases=(None, 0.0, 0.0), include_charges=False)
        self._init_fixed_topology(
            fixed_categorical, fixed_integer, canonical_reference,
            random_so3_augmentation=True)

    def forward(self, x, h, node_mask=None, edge_mask=None, context=None):
        return self._coordinate_forward(
            x, h, node_mask, edge_mask, context)

    @torch.no_grad()
    def sample_chain(
            self, n_samples, n_nodes, node_mask, edge_mask, context,
            keep_frames=None):
        return self._sample_coordinate_chain(
            n_samples, n_nodes, node_mask, edge_mask, context, keep_frames)

    def log_info(self):
        return self._fixed_topology_log_info(super().log_info())
