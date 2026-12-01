import torch
from . import utils
from .edm_engine import EnVariationalDiffusion
from .geometry import FrameGeometry,sample_haar_so3,masked_kabsch_align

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
        if frame_group != 'so3':
            raise ValueError('frame group must be so3')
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
        )
        self.frame_scale = float(frame_scale)
        self.atom_noise_scale = 1.0
        self.frame_group = frame_group
        self.rotate_physical_by_frame = bool(rotate_physical_by_frame)
        self._active_rotation = None
        self.last_frame_diagnostics = None

    def _draw_rotation(self, node_mask, fixed=False):
        draws = 1 if fixed else node_mask.size(0)
        sampler = sample_haar_so3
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
            'edm_prior_gaussian': 0,
            'edm_frame_fixed': 1,
            'edm_frame_scale': self.frame_scale,
            'edm_frame_role_channels': 4,
            'edm_rotate_physical_by_frame': int(
                self.rotate_physical_by_frame),
        })
        return info

class _FixedTopologyCoordinateEDMMixin:
    """Original coordinate EDM with immutable per-atom conditioning.

    Atomic numbers and the other fixed-topology descriptors are inputs to the
    denoiser at every time step.  They are deliberately absent from the
    diffusion state, epsilon target, reverse covariance, and loss.
    """

    def _init_fixed_topology(
            self, fixed_categorical, fixed_integer, canonical_reference,
            random_so3_augmentation):
        fixed_categorical = torch.as_tensor(
            fixed_categorical, dtype=torch.float32)
        fixed_integer = torch.as_tensor(fixed_integer, dtype=torch.long)
        if fixed_categorical.ndim != 2 or fixed_categorical.size(0) < 1:
            raise ValueError(
                'fixed categorical fields must have shape [atoms, types]')
        if fixed_integer.shape != (fixed_categorical.size(0), 1):
            raise ValueError('fixed integer fields must have shape [atoms, 1]')
        if self.in_node_nf != 0 or self.include_charges:
            raise ValueError(
                'fixed-topology coordinate EDM must diffuse coordinates only')
        static_conditioning = getattr(
            self.dynamics, 'static_node_conditioning', None)
        if (static_conditioning is None or
                static_conditioning.size(1) != fixed_categorical.size(0)):
            raise ValueError(
                'coordinate EDM dynamics conditioning must match the fixed '
                'topology')
        self.output_num_classes = int(fixed_categorical.size(-1))
        self.register_buffer(
            'fixed_categorical', fixed_categorical.unsqueeze(0))
        self.register_buffer('fixed_integer', fixed_integer.unsqueeze(0))
        self.random_so3_augmentation = bool(random_so3_augmentation)

        if canonical_reference is None:
            canonical_reference = torch.empty(0, self.n_dims)
        else:
            canonical_reference = torch.as_tensor(
                canonical_reference, dtype=torch.float32)
            expected_shape = (fixed_categorical.size(0), self.n_dims)
            if canonical_reference.shape != expected_shape:
                raise ValueError(
                    'fixed canonical reference must have shape '
                    f'{expected_shape}')
            if not torch.isfinite(canonical_reference).all():
                raise ValueError('fixed canonical reference must be finite')
            canonical_reference = canonical_reference / self.norm_values[0]
            canonical_reference = (
                canonical_reference - canonical_reference.mean(
                    dim=0, keepdim=True))
        self.register_buffer(
            'canonical_reference', canonical_reference.unsqueeze(0))
        self.last_canonicalization_diagnostics = None

    @property
    def fixed_atom_count(self):
        return int(self.fixed_categorical.size(1))

    @property
    def uses_fixed_reference_canonicalization(self):
        return self.canonical_reference.size(1) == self.fixed_atom_count

    def _validate_physical_layout(self, node_mask):
        if node_mask.ndim != 3 or node_mask.size(-1) != 1:
            raise ValueError('node mask must have shape [batch, atoms, 1]')
        if node_mask.size(1) != self.fixed_atom_count:
            raise ValueError(
                'fixed-topology coordinate EDM requires exactly '
                f'{self.fixed_atom_count} atoms, got {node_mask.size(1)}')

    def _validate_fixed_features(self, h, node_mask):
        if not isinstance(h, dict):
            raise ValueError('fixed-topology coordinate EDM requires features')
        categorical = h.get('categorical')
        integer = h.get('integer')
        expected_categorical = self.fixed_categorical.to(
            device=node_mask.device, dtype=categorical.dtype).expand(
                node_mask.size(0), -1, -1) * node_mask
        expected_integer = self.fixed_integer.to(
            device=node_mask.device).expand(node_mask.size(0), -1, -1)
        expected_integer = expected_integer * node_mask.to(
            dtype=expected_integer.dtype)
        if categorical.shape != expected_categorical.shape:
            raise ValueError('categorical atom identities do not match topology')
        if integer.shape != expected_integer.shape:
            raise ValueError('atomic-number charges do not match topology')
        if not torch.equal(
                categorical.to(dtype=expected_categorical.dtype),
                expected_categorical):
            raise ValueError('categorical atom identities changed across frames')
        if not torch.equal(integer.long(), expected_integer):
            raise ValueError('atomic-number charges changed across frames')

    def _canonicalize_coordinate(self, coordinate, node_mask):
        if self.uses_fixed_reference_canonicalization:
            reference = self.canonical_reference.to(
                device=coordinate.device, dtype=coordinate.dtype).expand(
                    coordinate.size(0), -1, -1)
            coordinate, _, diagnostics = masked_kabsch_align(
                coordinate, reference, node_mask)
            self.last_canonicalization_diagnostics = diagnostics
        else:
            self.last_canonicalization_diagnostics = None
        if self.random_so3_augmentation:
            rotation = sample_haar_so3(
                coordinate.size(0), coordinate.device,
                dtype=coordinate.dtype)
            coordinate = torch.matmul(coordinate, rotation) * node_mask
        return utils.remove_mean_with_mask(coordinate * node_mask, node_mask)

    def normalize(self, x, h, node_mask):
        del h
        self._validate_physical_layout(node_mask)
        coordinate = utils.remove_mean_with_mask(
            x / self.norm_values[0], node_mask)
        coordinate = self._canonicalize_coordinate(coordinate, node_mask)
        rotate_normalized = getattr(
            self, '_rotate_normalized_coordinate', None)
        if rotate_normalized is not None:
            coordinate = rotate_normalized(coordinate, node_mask)
        delta_log_px = (
            -self.subspace_dimensionality(node_mask) *
            torch.log(coordinate.new_tensor(float(self.norm_values[0]))))
        empty = coordinate.new_zeros(
            coordinate.size(0), coordinate.size(1), 0)
        return coordinate, {'categorical': empty, 'integer': empty}, delta_log_px

    def decode(self, normalized_coordinate, node_mask):
        self._validate_physical_layout(node_mask)
        expected_shape = (
            node_mask.size(0), self.fixed_atom_count, self.n_dims)
        if normalized_coordinate.shape != expected_shape:
            raise ValueError(
                'normalized coordinate state must have shape '
                f'{expected_shape}')
        coordinate = utils.remove_mean_with_mask(
            normalized_coordinate * self.norm_values[0] * node_mask,
            node_mask)
        categorical = self.fixed_categorical.to(
            device=coordinate.device, dtype=coordinate.dtype).expand(
                coordinate.size(0), -1, -1) * node_mask
        integer = self.fixed_integer.to(device=coordinate.device).expand(
            coordinate.size(0), -1, -1)
        integer = integer * node_mask.to(dtype=integer.dtype)
        return coordinate, {
            'categorical': categorical,
            'integer': integer,
        }

    def log_pxh_given_z0_without_constants(
            self, x, h, z_t, gamma_0, eps, net_out, node_mask,
            epsilon=1.0e-10):
        del x, h, z_t, epsilon
        return -0.5 * self.compute_error(
            net_out[:, :, :self.n_dims], gamma_0,
            eps[:, :, :self.n_dims])

    def sample_p_xh_given_z0(
            self, z0, node_mask, edge_mask, context, fix_noise=False):
        zeros = torch.zeros(size=(z0.size(0), 1), device=z0.device)
        gamma_0 = self.gamma(zeros)
        sigma_x = self.SNR(-0.5 * gamma_0).unsqueeze(1)
        net_out = self.phi(z0, zeros, node_mask, edge_mask, context)
        mu_x = self.compute_x_pred(net_out, z0, gamma_0)
        normalized_coordinate = self.sample_normal(
            mu=mu_x, sigma=sigma_x, node_mask=node_mask,
            fix_noise=fix_noise)
        return self.decode(normalized_coordinate, node_mask)

    def unnormalize_z(self, z, node_mask):
        coordinate, _ = self.decode(z[:, :, :self.n_dims], node_mask)
        return coordinate

    def _decoded_chain_state(self, state, node_mask):
        coordinate, features = self.decode(state, node_mask)
        return torch.cat([
            coordinate,
            features['categorical'].to(dtype=coordinate.dtype),
            features['integer'].to(dtype=coordinate.dtype),
        ], dim=-1)

    @torch.no_grad()
    def _sample_coordinate_chain(
            self, n_samples, n_nodes, node_mask, edge_mask, context,
            keep_frames=None):
        self._validate_physical_layout(node_mask)
        if n_nodes != self.fixed_atom_count:
            raise ValueError(
                f'sampling requested {n_nodes} nodes instead of '
                f'{self.fixed_atom_count}')
        z = self.sample_combined_position_feature_noise(
            n_samples, n_nodes, node_mask)
        if keep_frames is None:
            keep_frames = self.T
        if not 1 <= keep_frames <= self.T:
            raise ValueError('keep_frames must lie between 1 and T')
        output_width = self.n_dims + self.output_num_classes + 1
        chain = z.new_zeros(
            keep_frames, n_samples, n_nodes, output_width)
        for s in reversed(range(0, self.T)):
            s_array = torch.full(
                (n_samples, 1), fill_value=s, device=z.device) / self.T
            t_array = s_array + 1.0 / self.T
            z = self.sample_p_zs_given_zt(
                s_array, t_array, z, node_mask, edge_mask, context)
            write_index = (s * keep_frames) // self.T
            chain[write_index] = self._decoded_chain_state(z, node_mask)
        coordinate, features = self.sample_p_xh_given_z0(
            z, node_mask, edge_mask, context)
        chain[0] = torch.cat([
            coordinate,
            features['categorical'].to(dtype=coordinate.dtype),
            features['integer'].to(dtype=coordinate.dtype),
        ], dim=-1)
        return chain.view(
            n_samples * keep_frames, n_nodes, output_width)

    def _coordinate_forward(
            self, x, h, node_mask, edge_mask, context):
        if context is not None:
            raise ValueError(
                'fixed-topology coordinate EDM uses registered per-atom '
                'conditioning and does not accept external context')
        self._validate_physical_layout(node_mask)
        self._validate_fixed_features(h, node_mask)
        return EnVariationalDiffusion.forward(
            self, x, h, node_mask, edge_mask, context)

    def _fixed_topology_log_info(self, info):
        info.update({
            'edm_coordinate_only': 1,
            'edm_fixed_atom_count': self.fixed_atom_count,
            'edm_fixed_atom_features': self.output_num_classes + 1,
            'edm_topology_conditioning_dim': int(
                self.dynamics.static_conditioning_nf),
            'edm_atomic_number_conditioning': 1,
            'edm_fixed_reference_canonicalization': int(
                self.uses_fixed_reference_canonicalization),
        })
        return info

class EnAIB9CoordinateFrameDiffusion(
        _FixedTopologyCoordinateEDMMixin, EnEDMFrameDiffusion):
    """Original coordinate EDM with fixed topology and a fixed Haar frame."""

    def __init__(
            self, dynamics, fixed_categorical, fixed_integer,
            canonical_reference=None, n_dims=3, timesteps=1000,
            parametrization='eps', noise_schedule='polynomial_2',
            noise_precision=1.0e-5, loss_type='l2',
            norm_values=(1.0, 4.0, 10.0), frame_scale=2.0,
            atom_noise_scale=1.0, frame_group='so3',
            rotate_physical_by_frame=True):
        super().__init__(
            dynamics=dynamics, in_node_nf=0, n_dims=n_dims,
            timesteps=timesteps, parametrization=parametrization,
            noise_schedule=noise_schedule, noise_precision=noise_precision,
            loss_type=loss_type, norm_values=norm_values,
            norm_biases=(None, 0.0, 0.0), include_charges=False,
            frame_scale=frame_scale, atom_noise_scale=atom_noise_scale,
            frame_group=frame_group,
            rotate_physical_by_frame=rotate_physical_by_frame)
        self._init_fixed_topology(
            fixed_categorical, fixed_integer, canonical_reference,
            random_so3_augmentation=False)

    def forward(self, x, h, node_mask=None, edge_mask=None, context=None):
        return self._with_new_frame(
            node_mask, False, self._coordinate_forward,
            x, h, node_mask, edge_mask, context)

    @torch.no_grad()
    def sample_chain(
            self, n_samples, n_nodes, node_mask, edge_mask, context,
            keep_frames=None):
        return self._with_new_frame(
            node_mask, False, self._sample_coordinate_chain,
            n_samples, n_nodes, node_mask, edge_mask, context, keep_frames)

    def log_info(self):
        return self._fixed_topology_log_info(super().log_info())
