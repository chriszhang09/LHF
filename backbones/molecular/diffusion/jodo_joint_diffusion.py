"""JoDo's cosine VP diffusion with a fixed ordered Haar frame.

This module keeps the public JoDo GEOM-Drugs diffusion objective and
ancestral posterior update.  The sole generative change is that every graph
is augmented by three ordered virtual nodes sampled from Haar SO(3) (or the
capacity-matched Haar O(3) ablation).  The frame is fixed throughout the
forward and reverse processes; diffusion acts only on physical molecular
variables and chemical edges.
"""

import math
import random

import torch

from backbones.molecular.diffusion import utils
from torch.nn import functional as F
from backbones.molecular.diffusion.geometry import (
    FrameGeometry,
    FRAME_NODE_COUNT,
    masked_kabsch_align,
)


def decode_jodo_bond_orders(edge_features):
    """Decode unnormalized EdgeCom channels with upstream JoDo thresholds.

    Bond existence does not force a positive order. Half-integer orders round
    upward, and the optional aromatic channel applies only to order-zero bonds.
    """
    exists = edge_features[..., 0] >= 0.5
    scaled_order = 3.0 * edge_features[..., 1]
    order = sum((scaled_order >= threshold).long() for threshold in (0.5, 1.5, 2.5))
    order = order * exists.long()
    if edge_features.size(-1) == 3:
        aromatic = (edge_features[..., 2] >= 0.5) & exists & (order == 0)
        order = torch.where(aromatic, torch.full_like(order, 4), order)
    return order


class JoDoCosineVPSchedule:
    """Pinned JoDo cosine VP schedule from GRAPH-0/JODO commit 0e6326a."""

    def __init__(self):
        self.cosine_s = 0.008
        self.cosine_beta_max = 999.0
        self.cosine_log_alpha_0 = math.log(
            math.cos(self.cosine_s / (1.0 + self.cosine_s) * math.pi / 2.0)
        )
        # Upstream computes cosine_t_max separately, but explicitly uses this
        # shorter endpoint for the actual cosine sampling schedule.
        self.T = 0.9946

    def marginal_prob(self, time):
        angle = (time + self.cosine_s) / (1.0 + self.cosine_s) * math.pi / 2.0
        log_alpha = torch.log(torch.cos(angle)) - self.cosine_log_alpha_0
        alpha = torch.exp(log_alpha)
        sigma = torch.sqrt((1.0 - torch.exp(2.0 * log_alpha)).clamp_min(0.0))
        return alpha, sigma

    def log_snr(self, time):
        alpha, sigma = self.marginal_prob(time)
        return torch.log(alpha.square() / sigma.square())


class EnJointJODOFrameDiffusion(FrameGeometry, torch.nn.Module):
    """Original JoDo data-prediction diffusion conditioned on a Haar frame.

    In normalized physical coordinates, the forward marginal is

        z_t = alpha(t) z_0 + sigma(t) epsilon.

    Three ordered frame nodes form a fixed base ``B(R)`` and are excluded
    from the diffusion covariance.  Training and sampling otherwise follow
    the pinned upstream GEOM-Drugs implementation, including direct clean-data
    prediction, one-pass self-conditioning, proper-rotation Kabsch target
    alignment, SNR loss weighting, and the analytic ancestral posterior.
    """

    def __init__(
        self,
        dynamics,
        in_node_nf,
        n_dims=3,
        norm_values=(1.0, 4.0, 4.0),
        include_charges=True,
        diffusion_steps=1000,
        training_time_epsilon=1.0e-5,
        sampling_time_epsilon=1.0e-3,
        frame_scale=2.0,
        atom_noise_scale=1.0,
        frame_group="so3",
        rotate_physical_by_frame=False,
        noise_align=True,
        self_condition=True,
        edge_loss_weight=0.1,
        edge_norm=1.0,
        reduce_mean=False,
    ):
        if diffusion_steps < 1:
            raise ValueError("JoDo diffusion steps must be positive")
        if not 0.0 < training_time_epsilon < 1.0:
            raise ValueError("JoDo training epsilon must lie in (0, 1)")
        if not 0.0 < sampling_time_epsilon < 1.0:
            raise ValueError("JoDo sampling epsilon must lie in (0, 1)")
        if not getattr(dynamics, "pred_data", False):
            raise ValueError("JoDo diffusion requires a data-prediction DGT")
        if bool(getattr(dynamics, "self_condition", False)) != bool(self_condition):
            raise ValueError("JoDo diffusion and DGT self-conditioning flags disagree")

        super().__init__()
        if n_dims != 3 or in_node_nf < 2:
            raise ValueError("JODO requires 3D coordinates and atom/charge fields")
        if frame_group not in {"so3", "o3"} or frame_scale <= 0:
            raise ValueError(
                "a fixed Haar frame requires SO(3)/O(3) and positive scale"
            )
        if atom_noise_scale != 1.0:
            raise ValueError("JODO diffusion requires unit Gaussian atom noise")
        if edge_loss_weight < 0 or not math.isfinite(edge_norm) or edge_norm <= 0:
            raise ValueError("invalid JODO edge loss weight or normalization")
        if len(norm_values) != 3 or any(v <= 0 for v in norm_values):
            raise ValueError("three positive normalization factors are required")
        if getattr(dynamics, "generated_node_nf", None) != in_node_nf:
            raise ValueError("JODO dynamics feature width does not match the state")
        # Preserve the historical diffusion state-dictionary buffer key.
        self.register_buffer("buffer", torch.zeros(1))
        self.dynamics = dynamics
        self.n_dims = int(n_dims)
        self.in_node_nf = int(in_node_nf)
        self.include_charges = bool(include_charges)
        self.num_classes = self.in_node_nf - int(self.include_charges)
        self.norm_values = tuple(norm_values)
        self.norm_biases = (None, 0.0, 0.0)
        self.frame_scale = float(frame_scale)
        self.atom_noise_scale = float(atom_noise_scale)
        self.frame_group = frame_group
        self.rotate_physical_by_frame = bool(rotate_physical_by_frame)
        self.edge_loss_weight = float(edge_loss_weight)
        self.edge_norm = float(edge_norm)
        self.reduce_mean = bool(reduce_mean)
        self.edge_state_nf = int(dynamics.edge_state_nf)
        self.last_sampled_edge_features = None
        self.last_sampled_bond_orders = None
        self.last_frame_diagnostics = None
        self.diffusion_steps = int(diffusion_steps)
        self.training_time_epsilon = float(training_time_epsilon)
        self.sampling_time_epsilon = float(sampling_time_epsilon)
        self.noise_align = bool(noise_align)
        self.self_condition = bool(self_condition)
        self.noise_schedule = JoDoCosineVPSchedule()
        self.last_alignment_diagnostics = None

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Earlier diffusion wrappers carried an unused diagnostic prior module.
        # Its scalar zero buffer never participated in the diffusion process.
        legacy_key = prefix + "tilted_prior.buffer"
        if legacy_key in state_dict:
            value = state_dict[legacy_key]
            if value.shape == (1,) and torch.count_nonzero(value).item() == 0:
                state_dict.pop(legacy_key)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @staticmethod
    def physical_pair_mask(node_mask):
        pair = node_mask[:, :, None, :] * node_mask[:, None, :, :]
        diagonal = torch.eye(
            node_mask.size(1), device=node_mask.device, dtype=torch.bool
        )
        return pair * (~diagonal)[None, :, :, None]

    def augment_edge_state(self, edge_state, node_mask):
        batch_size, n_nodes = node_mask.shape[:2]
        if edge_state.shape != (batch_size, n_nodes, n_nodes, self.edge_state_nf):
            raise ValueError("physical JODO edge tensor has the wrong shape")
        augmented = edge_state.new_zeros(
            batch_size,
            n_nodes + FRAME_NODE_COUNT,
            n_nodes + FRAME_NODE_COUNT,
            self.edge_state_nf,
        )
        augmented[:, :n_nodes, :n_nodes] = edge_state
        return augmented

    def project_edge_state(self, edge_state, node_mask):
        n_nodes = node_mask.size(1)
        physical = edge_state[:, :n_nodes, :n_nodes]
        physical = 0.5 * (physical + physical.transpose(1, 2))
        physical = physical * self.physical_pair_mask(node_mask)
        return self.augment_edge_state(physical, node_mask)

    def normalize_edge_target(self, edge_features, node_mask):
        return (
            (2.0 * edge_features.float() - 1.0)
            / self.edge_norm
            * self.physical_pair_mask(node_mask)
        )

    def normalize(self, x, h, node_mask):
        """Apply JODO's centered QM9 scaler to node fields."""
        x = x / self.norm_values[0]
        h_cat = (
            (2.0 * h["categorical"].float() - 1.0) / self.norm_values[1]
        ) * node_mask
        h_int = h["integer"].float() / self.norm_values[2]
        if self.include_charges:
            h_int = h_int * node_mask
        return x, {"categorical": h_cat, "integer": h_int}

    def unnormalize(self, x, h_cat, h_int, node_mask):
        x = x * self.norm_values[0]
        h_cat = ((h_cat * self.norm_values[1] + 1.0) / 2.0) * node_mask
        h_int = h_int * self.norm_values[2]
        if self.include_charges:
            h_int = h_int * node_mask
        return x, h_cat, h_int

    def draw_edge_prior(self, node_mask, fixed=False):
        batch_size, n_nodes = node_mask.shape[:2]
        draws = 1 if fixed else batch_size
        noise = torch.randn(
            draws,
            n_nodes,
            n_nodes,
            self.edge_state_nf,
            device=node_mask.device,
            dtype=node_mask.dtype,
        )
        if fixed and batch_size > 1:
            noise = noise.expand(batch_size, -1, -1, -1)
        noise = (noise + noise.transpose(1, 2)) / math.sqrt(2.0)
        noise = noise * self.physical_pair_mask(node_mask)
        return self.augment_edge_state(noise, node_mask)

    def project_state(self, state, node_mask):
        """Project coordinates to zero CoM and clear all padded values."""
        coordinate = state[:, :, : self.n_dims] * node_mask
        count = node_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        coordinate = (
            coordinate - coordinate.sum(dim=1, keepdim=True) / count * node_mask
        )
        features = state[:, :, self.n_dims :] * node_mask
        return torch.cat([coordinate, features], dim=2)

    def decode(self, normalized_state, node_mask):
        x = normalized_state[:, :, : self.n_dims]
        h_cat = normalized_state[:, :, self.n_dims : self.n_dims + self.num_classes]
        if self.include_charges:
            h_int = normalized_state[:, :, self.n_dims + self.num_classes :]
        else:
            h_int = normalized_state.new_zeros(
                normalized_state.size(0), normalized_state.size(1), 0
            )

        x, h_cat, h_int = self.unnormalize(x, h_cat, h_int, node_mask)
        h_cat = F.one_hot(torch.argmax(h_cat, dim=2), self.num_classes) * node_mask
        h_int = torch.round(h_int).long()
        if self.include_charges:
            h_int = h_int * node_mask
        return x, {"categorical": h_cat, "integer": h_int}

    @torch.no_grad()
    def sample(
        self, n_samples, n_nodes, node_mask, edge_mask, context, fix_noise=False
    ):
        normalized_state = self.sample_normalized_state(
            n_samples, n_nodes, node_mask, edge_mask, context, fix_noise=fix_noise
        )
        x, h = self.decode(normalized_state, node_mask)
        utils.assert_mean_zero_with_mask(x, node_mask)
        return x, h

    def forward(self, x, h, node_mask=None, edge_mask=None, context=None):
        return self.compute_loss(x, h, node_mask, edge_mask, context)

    def _draw_transition_noise(self, node_mask):
        """Standard Brownian increment in the fixed-frame physical subspace."""
        batch_size, n_nodes = node_mask.shape[:2]
        coordinate = torch.randn(
            batch_size,
            n_nodes,
            self.n_dims,
            device=node_mask.device,
            dtype=node_mask.dtype,
        )
        coordinate = utils.remove_mean_with_mask(coordinate * node_mask, node_mask)
        features = (
            torch.randn(
                batch_size,
                n_nodes,
                self.in_node_nf,
                device=node_mask.device,
                dtype=node_mask.dtype,
            )
            * node_mask
        )
        frame_noise = coordinate.new_zeros(
            batch_size, FRAME_NODE_COUNT, self.n_dims + self.in_node_nf
        )
        return torch.cat(
            [
                torch.cat([coordinate, features], dim=-1),
                frame_noise,
            ],
            dim=1,
        )

    @staticmethod
    def _expand_node(value):
        return value[:, None, None]

    @staticmethod
    def _expand_edge(value):
        return value[:, None, None, None]

    def _predict_data(
        self,
        time,
        node_state,
        edge_state,
        graph_mask,
        graph_edges,
        graph_context,
        self_condition=None,
        edge_self_condition=None,
    ):
        noise_level = self.noise_schedule.log_snr(time.reshape(-1))
        return self.dynamics._forward_joint(
            time,
            node_state,
            edge_state,
            graph_mask,
            graph_edges,
            graph_context,
            self_condition=self_condition,
            edge_self_condition=edge_self_condition,
            noise_level=noise_level,
        )

    def _clean_condition(self, base, node_prediction, node_mask):
        return self.project_augmented_state(base + node_prediction, node_mask)

    def _align_clean_coordinates(self, clean_residual, noisy_state, base, node_mask):
        n_nodes = node_mask.size(1)
        noisy_residual = noisy_state - base
        if not self.noise_align:
            self.last_alignment_diagnostics = None
            return clean_residual
        with torch.no_grad():
            aligned, _, diagnostics = masked_kabsch_align(
                clean_residual[:, :n_nodes, : self.n_dims],
                noisy_residual[:, :n_nodes, : self.n_dims],
                node_mask,
            )
        target = clean_residual.clone()
        target[:, :n_nodes, : self.n_dims] = aligned
        self.last_alignment_diagnostics = diagnostics
        return target

    def _condition_aligned_training_state(self, clean_target, noisy_state, base, h, node_mask):
        """Attach optional conditioning after the physical target is aligned.

        The Gaussian/Haar baseline keeps its original base. Learned-frame
        subclasses can replace the base without changing physical corruption.
        """
        return base, noisy_state

    def compute_loss(self, x, h, node_mask, edge_mask, context):
        if "edge" not in h:
            raise ValueError('joint JoDo diffusion training requires h["edge"]')
        x, normalized_h = self.normalize(x, h, node_mask)
        physical_clean = torch.cat(
            [
                x,
                normalized_h["categorical"],
                normalized_h["integer"],
            ],
            dim=-1,
        )
        batch_size, n_nodes = x.shape[:2]

        rotation = self._draw_rotation(node_mask)
        base = self.frame_base(rotation, node_mask)
        clean_residual = self.physical_residual(physical_clean, rotation, node_mask)
        noise_residual = self.physical_residual(
            self._draw_physical_noise(node_mask), rotation, node_mask
        )
        clean_edge = self.augment_edge_state(
            self.normalize_edge_target(h["edge"], node_mask), node_mask
        )
        noise_edge = self.draw_edge_prior(node_mask)

        time = (
            torch.rand(batch_size, device=x.device, dtype=torch.float32)
            * (1.0 - self.training_time_epsilon)
            + self.training_time_epsilon
        )
        alpha, sigma = self.noise_schedule.marginal_prob(time)
        node_state = self.project_augmented_state(
            base
            + self._expand_node(alpha) * clean_residual
            + self._expand_node(sigma) * noise_residual,
            node_mask,
        )
        edge_state = self.project_edge_state(
            self._expand_edge(alpha) * clean_edge
            + self._expand_edge(sigma) * noise_edge,
            node_mask,
        )
        clean_target = self._align_clean_coordinates(
            clean_residual, node_state, base, node_mask
        )
        base, node_state = self._condition_aligned_training_state(
            clean_target, node_state, base, h, node_mask
        )

        graph_mask = self.augmented_node_mask(node_mask)
        graph_edges = self.augmented_edge_mask(node_mask)
        graph_context = self.augment_context(context)
        time_input = time[:, None]
        self_condition = None
        edge_self_condition = None
        # Upstream JoDo draws one Python scalar, so the complete batch either
        # receives one detached preliminary prediction or no condition.
        if self.self_condition and random.random() < 0.5:
            with torch.no_grad():
                preliminary_node, preliminary_edge = self._predict_data(
                    time_input,
                    node_state,
                    edge_state,
                    graph_mask,
                    graph_edges,
                    graph_context,
                )
                self_condition = self._clean_condition(
                    base, preliminary_node, node_mask
                )
                edge_self_condition = preliminary_edge.detach()

        predicted_node, predicted_edge = self._predict_data(
            time_input,
            node_state,
            edge_state,
            graph_mask,
            graph_edges,
            graph_context,
            self_condition,
            edge_self_condition,
        )

        coordinate_error = (
            (
                predicted_node[:, :n_nodes, : self.n_dims]
                - clean_target[:, :n_nodes, : self.n_dims]
            )
            .square()
            .mean(dim=-1)
            .sum(dim=-1)
        )
        feature_error = (
            (
                predicted_node[:, :n_nodes, self.n_dims :]
                - clean_target[:, :n_nodes, self.n_dims :]
            )
            .square()
            .mean(dim=-1)
            .sum(dim=-1)
        )
        pair_mask = self.physical_pair_mask(node_mask)
        edge_error = (
            (predicted_edge[:, :n_nodes, :n_nodes] - clean_edge[:, :n_nodes, :n_nodes])
            .square()
            .mean(dim=-1)
        )
        edge_error = (
            (edge_error * pair_mask[..., 0]).reshape(batch_size, -1).sum(dim=-1)
        )

        if self.reduce_mean:
            node_count = node_mask.sum(dim=(1, 2)).clamp_min(1.0)
            pair_count = pair_mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
            coordinate_error = coordinate_error / node_count
            feature_error = feature_error / node_count
            edge_error = edge_error / pair_count

        unweighted = (
            coordinate_error + 0.25 * feature_error + self.edge_loss_weight * edge_error
        )
        # This unusual fourth-root SNR weight is exactly upstream JoDo:
        # sqrt(alpha_t / sigma_t), where alpha and sigma are standard
        # deviations rather than their squares.
        snr_weight = torch.sqrt(alpha / sigma)
        loss = snr_weight * unweighted
        self.last_joint_field_diagnostics = {
            "coordinate_loss": coordinate_error.detach().mean(),
            "feature_loss": feature_error.detach().mean(),
            "edge_loss": edge_error.detach().mean(),
            "snr_weight": snr_weight.detach().mean(),
            "joint_loss": loss.detach().mean(),
        }
        return loss

    @torch.no_grad()
    def _ancestral_sample(
        self, node_state, edge_state, node_mask, context, base, record=None
    ):
        graph_mask = self.augmented_node_mask(node_mask)
        graph_edges = self.augmented_edge_mask(node_mask)
        graph_context = self.augment_context(context)
        batch_size = node_state.size(0)
        times = torch.linspace(
            self.noise_schedule.T,
            self.sampling_time_epsilon,
            self.diffusion_steps,
            device=node_state.device,
            dtype=node_state.dtype,
        )
        next_times = torch.cat([times[1:], times.new_zeros(1)])
        self_condition = None
        edge_self_condition = None

        for step_index, (time_value, next_time_value) in enumerate(
            zip(times, next_times)
        ):
            time = node_state.new_full((batch_size, 1), time_value)
            predicted_node, predicted_edge = self._predict_data(
                time,
                node_state,
                edge_state,
                graph_mask,
                graph_edges,
                graph_context,
                self_condition,
                edge_self_condition,
            )
            if self.self_condition:
                self_condition = self._clean_condition(base, predicted_node, node_mask)
                edge_self_condition = predicted_edge

            alpha_t, sigma_t = self.noise_schedule.marginal_prob(time_value.reshape(1))
            alpha_s, sigma_s = self.noise_schedule.marginal_prob(
                next_time_value.reshape(1)
            )
            alpha_t_given_s = alpha_t / alpha_s
            variance_t_given_s = (
                sigma_t.square() - alpha_t_given_s.square() * sigma_s.square()
            ).clamp_min(0.0)
            posterior_sigma = torch.sqrt(variance_t_given_s) * sigma_s / sigma_t
            current_weight = alpha_t_given_s * sigma_s.square() / sigma_t.square()
            clean_weight = alpha_s * variance_t_given_s / sigma_t.square()

            node_residual = node_state - base
            node_mean = current_weight * node_residual + clean_weight * predicted_node
            node_residual = node_mean + posterior_sigma * self._draw_transition_noise(
                node_mask
            )
            node_state = self.project_augmented_state(base + node_residual, node_mask)

            edge_mean = current_weight * edge_state + clean_weight * predicted_edge
            edge_state = self.project_edge_state(
                edge_mean + posterior_sigma * self.draw_edge_prior(node_mask),
                node_mask,
            )

            if step_index == self.diffusion_steps - 1:
                # Upstream consumes the final noise draws but returns the
                # posterior means. sigma(0) can remain nonzero in float32.
                node_state = self.project_augmented_state(base + node_mean, node_mask)
                edge_state = self.project_edge_state(edge_mean, node_mask)

            if not (
                torch.isfinite(node_state).all() and torch.isfinite(edge_state).all()
            ):
                raise FloatingPointError(
                    "JoDo Haar ancestral diffusion produced a non-finite state"
                )

            if record is not None:
                record(step_index, node_state)

        return node_state, edge_state

    @torch.no_grad()
    def sample_normalized_state(
        self, n_samples, n_nodes, node_mask, edge_mask, context, fix_noise=False
    ):
        del edge_mask
        # JoDo's sampling function explicitly switches the network to eval
        # mode. Do the same here so dropout is not independently resampled at
        # every ancestral step, while preserving the caller's previous mode.
        was_training = self.training
        self.eval()
        try:
            prior, _, base = self.sample_augmented_prior(node_mask, fixed=fix_noise)
            edge_prior = self.draw_edge_prior(node_mask, fixed=fix_noise)
            endpoint, edge_endpoint = self._ancestral_sample(
                prior, edge_prior, node_mask, context, base
            )
        finally:
            self.train(was_training)

        physical_edge = edge_endpoint[:, :n_nodes, :n_nodes]
        decoded = ((physical_edge * self.edge_norm + 1.0) / 2.0).clamp(0.0, 1.0)
        order = decode_jodo_bond_orders(decoded)
        order = torch.triu(order, diagonal=1)
        self.last_sampled_bond_orders = order + order.transpose(1, 2)
        self.last_sampled_edge_features = decoded
        return self.unlift_state(endpoint, node_mask)

    @torch.no_grad()
    def sample_chain(
        self, n_samples, n_nodes, node_mask, edge_mask, context, keep_frames=None
    ):
        """Return a physical-node ancestral trajectory, with the decoded endpoint first.

        This matches EDM's visualization layout [frames * batch, atoms, fields].
        The same Haar frame is held fixed for the complete chain.
        """
        del edge_mask
        keep_frames = self.diffusion_steps if keep_frames is None else int(keep_frames)
        if not 1 <= keep_frames <= self.diffusion_steps:
            raise ValueError("keep_frames must lie between 1 and diffusion_steps")
        selected = set(
            torch.linspace(0, self.diffusion_steps - 1, keep_frames).long().tolist()
        )
        frames = []

        def record(step, state):
            if step in selected:
                physical = self.unlift_state(state, node_mask)
                x = physical[..., : self.n_dims]
                cat = physical[..., self.n_dims : self.n_dims + self.num_classes]
                integer = physical[..., self.n_dims + self.num_classes :]
                x, cat, integer = self.unnormalize(x, cat, integer, node_mask)
                frames.append(torch.cat([x, cat, integer], dim=-1))

        was_training = self.training
        self.eval()
        try:
            prior, _, base = self.sample_augmented_prior(node_mask)
            endpoint, _ = self._ancestral_sample(
                prior, self.draw_edge_prior(node_mask), node_mask, context, base, record
            )
            x, h = self.decode(self.unlift_state(endpoint, node_mask), node_mask)
            frames[-1] = torch.cat([x, h["categorical"], h["integer"]], dim=-1)
        finally:
            self.train(was_training)
        return torch.stack(list(reversed(frames))).reshape(
            keep_frames * n_samples, n_nodes, self.n_dims + self.in_node_nf
        )

    def log_info(self):
        info = {
            "jodo_diffusion": 1,
            "jodo_diffusion_cosine_vp": 1,
            "jodo_diffusion_pred_data": 1,
            "jodo_diffusion_noise_align": int(self.noise_align),
            "jodo_diffusion_self_condition": int(self.self_condition),
            "jodo_frame_coordinate_only": int(
                getattr(self.dynamics, "frame_coordinate_only", False)
            ),
            "jodo_frame_fully_connected": int(
                getattr(self.dynamics, "fully_connect_frame_nodes", False)
            ),
            "jodo_diffusion_ancestral_steps": self.diffusion_steps,
            "jodo_diffusion_terminal_time": self.noise_schedule.T,
            "jodo_diffusion_training_time_epsilon": (self.training_time_epsilon),
            "jodo_diffusion_sampling_time_epsilon": (self.sampling_time_epsilon),
            "jodo_prior_haar_so3": int(self.frame_group == "so3"),
            "jodo_prior_haar_o3": int(self.frame_group == "o3"),
            "jodo_frame_scale": self.frame_scale,
            "jodo_rotate_physical_by_frame": int(self.rotate_physical_by_frame),
            "jodo_edge_channels": self.edge_state_nf,
            "jodo_edge_loss_weight": self.edge_loss_weight,
            "jodo_reduce_mean": int(self.reduce_mean),
        }
        return info


class EnJointJODOGaussianDiffusion(EnJointJODOFrameDiffusion):
    """The identical JoDo diffusion in centered physical N-atom space."""

    def __init__(self, *args, **kwargs):
        if "frame_group" in kwargs:
            raise TypeError("frame-free JoDo diffusion has no frame group")
        if "rotate_physical_by_frame" in kwargs:
            raise TypeError("frame-free JoDo diffusion cannot rotate by a frame")
        super().__init__(
            *args,
            frame_scale=1.0,
            atom_noise_scale=1.0,
            frame_group="so3",
            rotate_physical_by_frame=False,
            **kwargs,
        )
        if getattr(self.dynamics, "use_frame_nodes", True):
            raise ValueError("Gaussian JoDo diffusion requires physical-only dynamics")

    @staticmethod
    def augmented_node_mask(node_mask):
        return node_mask

    @classmethod
    def augmented_edge_mask(cls, node_mask):
        batch_size, n_nodes = node_mask.shape[:2]
        graph_edges = node_mask[:, :, None, :] * node_mask[:, None, :, :]
        diagonal = torch.eye(n_nodes, device=node_mask.device, dtype=torch.bool)
        graph_edges = graph_edges * (~diagonal)[None, :, :, None]
        return graph_edges.reshape(batch_size, n_nodes * n_nodes)

    @staticmethod
    def augment_context(context):
        return context

    def _draw_rotation(self, node_mask, fixed=False):
        del node_mask, fixed
        return None

    def frame_base(self, rotation, node_mask):
        if rotation is not None:
            raise ValueError("Gaussian JoDo diffusion has no rotation")
        return node_mask.new_zeros(
            node_mask.size(0), node_mask.size(1), self.n_dims + self.in_node_nf
        )

    def physical_residual(self, physical_state, rotation, node_mask):
        if rotation is not None:
            raise ValueError("Gaussian JoDo diffusion has no rotation")
        return self.project_state(physical_state, node_mask)

    def project_augmented_state(self, state, node_mask):
        return self.project_state(state, node_mask)

    def unlift_state(self, state, node_mask):
        return self.project_state(state, node_mask)

    def augment_edge_state(self, edge_state, node_mask):
        expected_shape = (
            node_mask.size(0),
            node_mask.size(1),
            node_mask.size(1),
            self.edge_state_nf,
        )
        if edge_state.shape != expected_shape:
            raise ValueError(
                f"physical JoDo edge state must have shape {expected_shape}"
            )
        return edge_state

    def sample_augmented_prior(
        self, node_mask, rotation=None, fixed=False, physical_prior=None
    ):
        if rotation is not None:
            raise ValueError("Gaussian JoDo diffusion has no rotation")
        if physical_prior is None:
            physical_prior = self._draw_physical_noise(node_mask, fixed=fixed)
        prior = self.project_state(physical_prior, node_mask)
        return prior, None, self.frame_base(None, node_mask)

    def _draw_transition_noise(self, node_mask):
        return self._draw_physical_noise(node_mask)

    def log_info(self):
        info = super().log_info()
        info.update(
            {
                "jodo_prior_haar_so3": 0,
                "jodo_prior_haar_o3": 0,
                "jodo_prior_gaussian": 1,
                "jodo_frame_scale": 0.0,
                "jodo_rotate_physical_by_frame": 0,
            }
        )
        return info
