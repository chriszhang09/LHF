"""CLN025 EGNN coordinate denoiser model definition."""
import torch
from .egnn_layers import EGNN,EquivariantBlock,coord2diff

class BondTypedEGNN(EGNN):
    """Existing EGNN blocks, with two fixed chemical edge-type channels.

    This retains the repository distance/coordinate updates. It tells direct
    chemical bonds apart from 2-hop neighbor edges at high noise.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for i in range(self.n_layers):
            self._modules[f'e_block_{i}'] = EquivariantBlock(
                self.hidden_nf, edge_feat_nf=4, n_layers=1, attention=True,
                tanh=True, norm_constant=1, coords_range=15,
                normalization_factor=1, aggregation_method='mean')

    def forward(self, h, x, edge_index, node_mask=None, edge_mask=None,
                batch_mask=None, bond_types=None):
        distances, _ = coord2diff(x, edge_index)
        edge_attr = torch.cat([distances, bond_types], -1)
        h = self.embedding(h)
        for i in range(self.n_layers):
            h, x = self._modules[f'e_block_{i}'](
                h, x, edge_index, node_mask=node_mask, edge_mask=edge_mask,
                edge_attr=edge_attr, batch_mask=batch_mask)
        return self.embedding_out(h)*node_mask, x

class SparseCoordinateDynamics(torch.nn.Module):
    """Repository EGNN with actual sparse edges, static chemistry and no stereo labels."""
    def __init__(self, static, edges, frame, hidden, layers, bond_types=None):
        super().__init__()
        self.generated_node_nf = 0
        self.static_conditioning_nf = static.shape[-1]
        self.evolve_frame = False
        self.frame = frame
        self.register_buffer('static_node_conditioning', static[None])
        self.register_buffer('edge_index', torch.as_tensor(edges.T, dtype=torch.long))
        self.register_buffer('bond_types', None if bond_types is None else torch.tensor(bond_types, dtype=torch.float32))
        backbone = EGNN if bond_types is None else BondTypedEGNN
        self.egnn = backbone(in_node_nf=static.shape[-1]+4+1, in_edge_nf=1,
                         hidden_nf=hidden, n_layers=layers, inv_sublayers=1,
                         attention=True, tanh=True, norm_constant=1,
                         normalization_factor=1, aggregation_method='mean')
        self._cache = {}

    def _forward(self, time, state, node_mask, edge_mask, context=None):
        b, n, _ = state.shape
        p = self.static_node_conditioning.shape[1]
        key = (b, str(state.device))
        if key not in self._cache:
            offsets = torch.arange(b, device=state.device)[:, None, None] * n
            edge = (self.edge_index[None] + offsets).permute(1, 0, 2).reshape(2, -1)
            self._cache[key] = edge
        edge = self._cache[key]
        self.last_edge_count = edge.shape[1]
        static = self.static_node_conditioning.expand(b, -1, -1)
        roles = state.new_zeros(b, n, 4)
        roles[:, :p, 0] = 1
        if self.frame:
            static = torch.cat([static, static.new_zeros(b, 3, static.shape[-1])], 1)
            roles[:, p:, 1:] = torch.eye(3, device=state.device)
        t = time.reshape(-1, 1, 1).expand(b, n, 1)
        h = torch.cat([static, roles, t], -1).reshape(b*n, -1)
        x = state.reshape(b*n, 3)
        extras = {} if self.bond_types is None else dict(bond_types=self.bond_types.repeat(b, 1))
        _, y = self.egnn(h, x, edge, node_mask=node_mask.reshape(-1, 1),
                         edge_mask=None,
                         batch_mask=torch.arange(b, device=state.device).repeat_interleave(n), **extras)
        velocity = (y-x).reshape(b, n, 3)[:, :p]
        velocity = velocity - velocity.mean(1, keepdim=True)
        if self.frame:
            velocity = torch.cat([velocity, velocity.new_zeros(b, 3, 3)], 1)
        return velocity
