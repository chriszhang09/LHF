"""Pinned upstream JODO DGT with optional fixed Haar-frame conditioning."""

import math
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from backbones.molecular.diffusion import utils
from backbones.molecular.diffusion.geometry import FRAME_NODE_COUNT, FRAME_ROLE_COUNT
from backbones.molecular.third_party.jodo.models.mol_gnn import DGT_concat as UpstreamDGTConcat


class _RoleContextLinear(nn.Linear):
    """Linear layer with transient ordered-frame role context.

    The upstream JoDo forward path remains unchanged: this drop-in replacement
    appends wrapper-provided role features immediately before the original
    node/edge embedding projection.  Parameter names remain ``weight`` and
    ``bias`` under the upstream ``node_emb``/``edge_emb`` keys.
    """

    def __init__(self, base_in_features, role_features, out_features):
        self.base_in_features = int(base_in_features)
        self.role_features = int(role_features)
        super().__init__(self.base_in_features + self.role_features, int(out_features))
        self._role_context = None

    def set_role_context(self, context):
        if context.ndim != 2 or context.size(-1) != self.role_features:
            raise ValueError("ordered-frame role context has the wrong shape")
        self._role_context = context

    def clear_role_context(self):
        self._role_context = None

    def forward(self, value):
        if value.ndim != 2 or value.size(-1) != self.base_in_features:
            raise ValueError("JoDo embedding input has the wrong shape")
        context = self._role_context
        if context is None or context.shape[:-1] != value.shape[:-1]:
            raise RuntimeError("ordered-frame role context was not installed")
        augmented = torch.cat(
            [
                value,
                context.to(device=value.device, dtype=value.dtype),
            ],
            dim=-1,
        )
        return F.linear(augmented, self.weight, self.bias)


class FrameAugmentedUpstreamJointJODODynamics(nn.Module):
    """Official JoDo ``DGT_concat`` with only Haar-frame adaptations.

    All message passing, attention, distance bases, time modulation, edge
    heads, and prediction heads come from the vendored upstream implementation
    at the revision recorded in ``third_party/jodo/UPSTREAM_REVISION``.  The
    only architectural inputs added here are four ordered node roles
    (physical, frame axis 1, frame axis 2, frame axis 3) and the ordered role
    pair on each edge. Frame-involving edges remain active in both of JODO's
    structural attention heads, independently of the spatial cutoff. JoDo
    predicts clean molecular data, and
    chemical edge outputs are restricted to physical-atom pairs.
    """

    condition_time = True
    evolve_frame = False

    def __init__(
        self,
        generated_node_nf,
        context_node_nf=0,
        n_dims=3,
        hidden_nf=256,
        n_layers=10,
        n_heads=16,
        edge_nf=None,
        distance_nf=None,
        dropout=0.1,
        mlp_ratio=4,
        edge_state_nf=3,
        self_condition=True,
        n_extra_heads=2,
        spatial_cutoff=3.0,
        edge_threshold=0.0,
        log_snr_time=True,
        use_frame_nodes=True,
        fully_connect_frame_nodes=True,
        frame_coordinate_only=False,
        pred_data=True,
    ):
        super().__init__()
        if n_dims != 3:
            raise ValueError("upstream JoDo Haar dynamics requires 3D")
        if generated_node_nf < 2:
            raise ValueError("upstream JoDo joint dynamics requires atoms and charges")
        if context_node_nf:
            raise ValueError("upstream unconditional JoDo has no context")
        if edge_state_nf not in {2, 3}:
            raise ValueError("upstream JoDo requires two or three edge channels")
        expected_edge_nf = hidden_nf // 4
        if edge_nf is not None and edge_nf != expected_edge_nf:
            raise ValueError(
                f"upstream JoDo fixes edge width to nf/4={expected_edge_nf}"
            )
        if distance_nf is not None and distance_nf not in {
            expected_edge_nf - 1,
            expected_edge_nf,
        }:
            raise ValueError("upstream JoDo fixes the complete distance width to nf/4")
        self.generated_node_nf = int(generated_node_nf)
        self.context_node_nf = 0
        self.n_dims = 3
        self.edge_state_nf = int(edge_state_nf)
        self.self_condition = bool(self_condition)
        self.log_snr_time = bool(log_snr_time)
        self.use_frame_nodes = bool(use_frame_nodes)
        self.fully_connect_frame_nodes = bool(fully_connect_frame_nodes)
        if self.fully_connect_frame_nodes and not self.use_frame_nodes:
            raise ValueError(
                "fully connected frame conditioning requires virtual frame nodes"
            )
        self.frame_coordinate_only = bool(frame_coordinate_only)
        if self.frame_coordinate_only and not self.use_frame_nodes:
            raise ValueError(
                "coordinate-only frame conditioning requires virtual frame nodes"
            )
        self.pred_data = bool(pred_data)

        config = SimpleNamespace(
            data=SimpleNamespace(atom_types=self.generated_node_nf - 1),
            model=SimpleNamespace(
                include_fc_charge=True,
                nf=int(hidden_nf),
                n_heads=int(n_heads),
                dropout=float(dropout),
                dist_gbf=True,
                gbf_name="CondGaussianLayer",
                edge_quan_th=float(edge_threshold),
                n_extra_heads=int(n_extra_heads),
                CoM=True,
                mlp_ratio=int(mlp_ratio),
                spatial_cut_off=float(spatial_cutoff),
                softmax_inf=True,
                edge_ch=self.edge_state_nf,
                cond_time=True,
                n_layers=int(n_layers),
                pred_data=self.pred_data,
                trans_name="TransMixLayer",
            ),
        )
        self.backbone = UpstreamDGTConcat(config)
        if self.use_frame_nodes:
            # Preserve every upstream block and prediction head. Only the
            # first projections receive the explicit ordered-frame roles.
            node_input = self.backbone.node_emb.in_features
            edge_input = self.backbone.edge_emb.in_features
            self.backbone.node_emb = _RoleContextLinear(
                node_input, FRAME_ROLE_COUNT, int(hidden_nf)
            )
            self.backbone.edge_emb = _RoleContextLinear(
                edge_input, 2 * FRAME_ROLE_COUNT, expected_edge_nf
            )

    def _physical_mask(self, node_mask):
        if not self.use_frame_nodes:
            return node_mask
        physical = node_mask.clone()
        physical[:, -FRAME_NODE_COUNT:] = 0
        return physical

    @staticmethod
    def _ordered_roles(batch_size, n_nodes, device, dtype):
        role_index = torch.zeros(batch_size, n_nodes, device=device, dtype=torch.long)
        role_index[:, -FRAME_NODE_COUNT:] = torch.arange(
            1, FRAME_NODE_COUNT + 1, device=device
        )
        return F.one_hot(role_index, num_classes=FRAME_ROLE_COUNT).to(dtype=dtype)

    def _noise_level(self, time):
        if not self.log_snr_time:
            return time.reshape(-1)
        angle = 0.5 * math.pi * time.reshape(-1)
        alpha_squared = torch.cos(angle).square().clamp_min(1.0e-10)
        sigma_squared = torch.sin(angle).square().clamp_min(1.0e-10)
        return torch.log(alpha_squared / sigma_squared)

    def _call_backbone(
        self,
        time,
        xh,
        node_mask,
        edge_mask,
        edge_state,
        noise_level,
        cond_x,
        cond_edge,
        roles=None,
        force_extra_adj=None,
    ):
        kwargs = dict(
            edge_x=edge_state,
            noise_level=noise_level,
            cond_x=cond_x,
            cond_edge_x=cond_edge,
            force_extra_adj=force_extra_adj,
        )
        if roles is None:
            return self.backbone(
                time.reshape(-1), xh, node_mask, edge_mask, **kwargs
            )

        batch_size, n_nodes = xh.shape[:2]
        pair_mask = edge_mask.reshape(batch_size, n_nodes, n_nodes).to(
            dtype=xh.dtype
        )
        role_i = roles[:, :, None, :].expand(-1, -1, n_nodes, -1)
        role_j = roles[:, None, :, :].expand(-1, n_nodes, -1, -1)
        edge_roles = torch.cat([role_i, role_j], dim=-1)
        sparse_edge_roles = edge_roles[pair_mask.nonzero(as_tuple=True)]
        self.backbone.node_emb.set_role_context(
            roles.reshape(batch_size * n_nodes, FRAME_ROLE_COUNT)
        )
        self.backbone.edge_emb.set_role_context(sparse_edge_roles)
        try:
            return self.backbone(
                time.reshape(-1), xh, node_mask, edge_mask, **kwargs
            )
        finally:
            self.backbone.node_emb.clear_role_context()
            self.backbone.edge_emb.clear_role_context()

    def _forward_joint(
        self,
        time,
        state,
        edge_state,
        node_mask,
        edge_mask,
        context=None,
        self_condition=None,
        edge_self_condition=None,
        noise_level=None,
    ):
        del context
        batch_size, n_nodes = state.shape[:2]
        expected_state_shape = (
            batch_size,
            n_nodes,
            self.n_dims + self.generated_node_nf,
        )
        if state.shape != expected_state_shape:
            raise ValueError("upstream JoDo node state has the wrong shape")
        if edge_state.shape != (batch_size, n_nodes, n_nodes, self.edge_state_nf):
            raise ValueError("upstream JoDo edge state has the wrong shape")
        if (self_condition is None) != (edge_self_condition is None):
            raise ValueError("JoDo node and edge self-conditioning must be paired")

        physical_mask = self._physical_mask(node_mask)
        pair_mask = edge_mask.reshape(batch_size, n_nodes, n_nodes).to(
            dtype=state.dtype
        )
        chemical_pair_mask = (
            physical_mask[:, :, None, :] * physical_mask[:, None, :, :]
        ).squeeze(-1) * pair_mask
        xh = state
        cond_x = None
        cond_edge = None
        if self_condition is not None:
            cond_x = self_condition
            cond_edge = edge_self_condition * chemical_pair_mask[..., None]
        resolved_noise_level = (
            self._noise_level(time)
            if noise_level is None
            else noise_level.reshape(-1)
        )
        roles = (
            self._ordered_roles(batch_size, n_nodes, state.device, state.dtype)
            if self.use_frame_nodes
            else None
        )
        force_extra_adj = None
        if self.fully_connect_frame_nodes:
            frame_node = torch.zeros(
                batch_size, n_nodes, device=state.device, dtype=torch.bool
            )
            frame_node[:, -FRAME_NODE_COUNT:] = True
            force_extra_adj = (
                frame_node[:, :, None] | frame_node[:, None, :]
            ) & pair_mask.bool()
        node_prediction, edge_prediction = self._call_backbone(
            time,
            xh,
            node_mask,
            edge_mask,
            edge_state,
            resolved_noise_level,
            cond_x,
            cond_edge,
            roles,
            force_extra_adj,
        )

        if self.frame_coordinate_only:
            # Predict coordinates from the frame-augmented graph, but predict
            # atom fields and chemical bonds from a physical-only pass through
            # the same backbone. This keeps parameter count unchanged and
            # prevents virtual-frame messages from directly shifting chemistry.
            physical_nodes = n_nodes - FRAME_NODE_COUNT
            physical_node_mask = physical_mask[:, :physical_nodes]
            physical_pair_mask = chemical_pair_mask[
                :, :physical_nodes, :physical_nodes
            ]
            physical_edge_mask = physical_pair_mask.reshape(
                batch_size, physical_nodes * physical_nodes
            )
            physical_roles = F.one_hot(
                torch.zeros(
                    batch_size,
                    physical_nodes,
                    device=state.device,
                    dtype=torch.long,
                ),
                num_classes=FRAME_ROLE_COUNT,
            ).to(dtype=state.dtype)
            physical_prediction, physical_edge_prediction = self._call_backbone(
                time,
                xh[:, :physical_nodes],
                physical_node_mask,
                physical_edge_mask,
                edge_state[:, :physical_nodes, :physical_nodes],
                resolved_noise_level,
                None if cond_x is None else cond_x[:, :physical_nodes],
                None
                if cond_edge is None
                else cond_edge[:, :physical_nodes, :physical_nodes],
                physical_roles,
                None,
            )
            feature_padding = physical_prediction.new_zeros(
                batch_size, FRAME_NODE_COUNT, self.generated_node_nf
            )
            feature_prediction = torch.cat(
                [
                    physical_prediction[..., self.n_dims :],
                    feature_padding,
                ],
                dim=1,
            )
            node_prediction = torch.cat(
                [node_prediction[..., : self.n_dims], feature_prediction], dim=-1
            )
            edge_padding = physical_edge_prediction.new_zeros(
                batch_size,
                physical_nodes,
                FRAME_NODE_COUNT,
                self.edge_state_nf,
            )
            edge_top = torch.cat(
                [physical_edge_prediction, edge_padding], dim=2
            )
            edge_bottom = physical_edge_prediction.new_zeros(
                batch_size,
                FRAME_NODE_COUNT,
                n_nodes,
                self.edge_state_nf,
            )
            edge_prediction = torch.cat([edge_top, edge_bottom], dim=1)
        coordinate_prediction = node_prediction[..., : self.n_dims] * physical_mask
        coordinate_prediction = utils.remove_mean_with_mask(
            coordinate_prediction, physical_mask
        )
        feature_prediction = node_prediction[..., self.n_dims :] * physical_mask
        edge_prediction = edge_prediction * chemical_pair_mask[..., None]
        return (
            torch.cat([coordinate_prediction, feature_prediction], dim=-1),
            edge_prediction,
        )

    def _forward(self, time, state, node_mask, edge_mask, context=None):
        raise RuntimeError(
            "joint JODO dynamics requires the explicit edge state; use "
            "_forward_joint"
        )


class UpstreamJointJODODynamics(FrameAugmentedUpstreamJointJODODynamics):
    """Unmodified upstream JoDo DGT operating on physical atoms only."""

    def __init__(self, *args, **kwargs):
        if "use_frame_nodes" in kwargs:
            raise TypeError("UpstreamJointJODODynamics fixes use_frame_nodes=False")
        if "fully_connect_frame_nodes" in kwargs:
            raise TypeError(
                "UpstreamJointJODODynamics fixes fully_connect_frame_nodes=False"
            )
        super().__init__(
            *args,
            use_frame_nodes=False,
            fully_connect_frame_nodes=False,
            **kwargs,
        )
