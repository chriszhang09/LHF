"""EDM denoisers for physical atoms and fixed ordered Haar frames."""

import torch
from torch.nn import functional as F
from backbones.molecular.egnn.models import EGNN_dynamics_QM9
from backbones.molecular.diffusion import utils
from backbones.molecular.diffusion.geometry import FRAME_NODE_COUNT, FRAME_ROLE_COUNT


class FrameAugmentedEGNNDynamics(torch.nn.Module):
    """EGNN denoiser on atoms plus three ordered frame nodes."""

    def __init__(
        self,
        generated_node_nf,
        context_node_nf,
        n_dims=3,
        hidden_nf=64,
        device="cpu",
        n_layers=4,
        attention=False,
        tanh=False,
        norm_constant=0,
        inv_sublayers=2,
        sin_embedding=False,
        normalization_factor=100,
        aggregation_method="sum",
        static_node_conditioning=None,
        evolve_frame=False,
    ):
        super().__init__()
        if n_dims != 3:
            raise ValueError("a Haar frame requires three coordinate dimensions")
        if generated_node_nf < 0:
            raise ValueError("direct atom-feature width must be non-negative")
        if static_node_conditioning is None:
            static_node_conditioning = torch.empty(0, 0)
        static_node_conditioning = torch.as_tensor(
            static_node_conditioning, dtype=torch.float32
        )
        if static_node_conditioning.ndim != 2:
            raise ValueError(
                "static node conditioning must have shape [atoms, features]"
            )
        self.generated_node_nf = int(generated_node_nf)
        self.context_node_nf = int(context_node_nf)
        self.n_dims = int(n_dims)
        self.condition_time = True
        if evolve_frame:
            raise ValueError("Diffusion requires fixed frame nodes")
        self.evolve_frame = False
        self.static_conditioning_nf = int(static_node_conditioning.size(-1))
        self.register_buffer(
            "static_node_conditioning",
            static_node_conditioning.unsqueeze(0),
            persistent=static_node_conditioning.numel() > 0,
        )
        self.dynamics = EGNN_dynamics_QM9(
            in_node_nf=self.generated_node_nf
            + FRAME_ROLE_COUNT
            + self.static_conditioning_nf
            + 1,
            context_node_nf=self.context_node_nf,
            n_dims=self.n_dims,
            hidden_nf=hidden_nf,
            device=device,
            act_fn=torch.nn.SiLU(),
            n_layers=n_layers,
            attention=attention,
            condition_time=True,
            tanh=tanh,
            mode="egnn_dynamics",
            norm_constant=norm_constant,
            inv_sublayers=inv_sublayers,
            sin_embedding=sin_embedding,
            normalization_factor=normalization_factor,
            aggregation_method=aggregation_method,
        )

    @staticmethod
    def _physical_mask(node_mask):
        if node_mask.ndim != 3 or node_mask.size(-1) != 1:
            raise ValueError("augmented node mask must have shape [B, N+3, 1]")
        if node_mask.size(1) <= FRAME_NODE_COUNT:
            raise ValueError("augmented graph must contain physical atoms")
        return node_mask[:, :-FRAME_NODE_COUNT]

    @staticmethod
    def _roles(batch_size, n_nodes, device):
        role = torch.zeros(batch_size, n_nodes, device=device, dtype=torch.long)
        role[:, -FRAME_NODE_COUNT:] = torch.arange(
            1, FRAME_NODE_COUNT + 1, device=device
        )
        return role

    def _forward(self, time, state, node_mask, edge_mask, context=None):
        if state.ndim != 3 or state.size(-1) != self.n_dims + self.generated_node_nf:
            raise ValueError(
                "frame-augmented state has the wrong coordinate/feature width"
            )
        if node_mask.shape != state.shape[:2] + (1,):
            raise ValueError("augmented node mask does not match the state")
        batch_size, graph_nodes = state.shape[:2]
        physical_mask = self._physical_mask(node_mask)
        n_physical = graph_nodes - FRAME_NODE_COUNT
        role = F.one_hot(
            self._roles(batch_size, graph_nodes, state.device),
            num_classes=FRAME_ROLE_COUNT,
        ).to(dtype=state.dtype)
        network_parts = [state, role]
        if self.static_conditioning_nf:
            if self.static_node_conditioning.size(1) != n_physical:
                raise ValueError(
                    f"static node conditioning does not match the number of physical atoms: {self.static_node_conditioning.size(1)} != {n_physical}"
                )
            physical_conditioning = self.static_node_conditioning.to(
                device=state.device, dtype=state.dtype
            ).expand(batch_size, -1, -1)
            physical_conditioning = physical_conditioning * physical_mask
            frame_conditioning = state.new_zeros(
                batch_size, FRAME_NODE_COUNT, self.static_conditioning_nf
            )
            network_parts.append(
                torch.cat([physical_conditioning, frame_conditioning], dim=1)
            )
        network_state = torch.cat(network_parts, dim=-1)
        output = self.dynamics._forward(
            time, network_state, node_mask, edge_mask, context
        )
        raw_coordinate_prediction = output[:, :, : self.n_dims]
        atom_coordinate_prediction = utils.remove_mean_with_mask(
            raw_coordinate_prediction[:, :n_physical], physical_mask
        )
        frame_coordinate_prediction = raw_coordinate_prediction.new_zeros(
            batch_size, FRAME_NODE_COUNT, self.n_dims
        )
        coordinate_prediction = torch.cat(
            [atom_coordinate_prediction, frame_coordinate_prediction], dim=1
        )
        raw_feature_prediction = output[
            :, :, self.n_dims : self.n_dims + self.generated_node_nf
        ]
        atom_feature_prediction = raw_feature_prediction[:, :n_physical] * physical_mask
        frame_feature_prediction = raw_feature_prediction.new_zeros(
            batch_size, FRAME_NODE_COUNT, self.generated_node_nf
        )
        feature_prediction = torch.cat(
            [atom_feature_prediction, frame_feature_prediction], dim=1
        )
        return torch.cat([coordinate_prediction, feature_prediction], dim=-1)


