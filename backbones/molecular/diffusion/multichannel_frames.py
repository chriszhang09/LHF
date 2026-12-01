"""Multi-channel EGNN encoder of a clean molecule's persistent SO(3) frame.

Implements the channel-wise invariant edge features and matrix-valued vector
updates in Levy et al. (2023), arXiv:2309.03139, equations 5--7. This is an
adaptation for the existing LHF interface, not a reproduction of canon+GDM.
Each atom carries C polar vectors and H invariant features. A masked scalar
attention readout pools two polar vectors, then the shared Gram--Schmidt/Haar
completion supplies a proper frame. No noisy state or timestep enters here.
"""

import math
import torch
from torch import nn

from backbones.molecular.diffusion.learned_frames import LearnedFrameEncoder


class MultiChannelEGNNLayer(nn.Module):
    def __init__(self, hidden, channels):
        super().__init__()
        self.channels = channels
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden + channels, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.vector_mlp = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, channels * channels, bias=False), nn.Tanh())
        nn.init.xavier_uniform_(self.vector_mlp[-2].weight, gain=.1)
        self.edge_gate = nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid())
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.node_norm = nn.LayerNorm(hidden)

    def forward(self, h, vectors, node_mask, pair_mask, degree):
        batch, atoms, channels, _ = vectors.shape
        difference = vectors[:, :, None] - vectors[:, None, :]
        channel_distances = difference.square().sum(-1)
        hi = h[:, :, None].expand(-1, -1, atoms, -1)
        hj = h[:, None, :].expand(-1, atoms, -1, -1)
        message = self.edge_mlp(torch.cat([hi, hj, channel_distances], -1))
        message = message * self.edge_gate(message) * pair_mask[..., None]
        mixing = self.vector_mlp(message).reshape(batch, atoms, atoms, channels, channels)
        mixing = mixing * pair_mask[..., None, None]
        # Phi_x mixes vector channels; it never acts on the spatial dimension.
        update = torch.einsum('bijcd,bijco->biod', difference, mixing)
        vectors = (vectors + update / degree[..., None] / math.sqrt(channels)) * node_mask[..., None]
        pooled = message.sum(2) / degree
        h = self.node_norm(h + self.node_mlp(torch.cat([h, pooled], -1))) * node_mask
        return h, vectors


class MultiChannelEGNNFrameEncoder(LearnedFrameEncoder):
    def __init__(self, hidden=64, layers=5, vector_channels=8,
                 elements=(1, 6, 7, 8, 9, 17, 35),
                 degeneracy_threshold=1e-5, allow_fallback=False, fallback_mode=None):
        if hidden < 1 or layers < 1 or vector_channels < 2:
            raise ValueError('Positive encoder width/layers and at least two vector channels required')
        super().__init__(hidden=hidden, elements=elements,
                         degeneracy_threshold=degeneracy_threshold,
                         allow_fallback=allow_fallback, fallback_mode=fallback_mode)
        del self.scores
        self.vector_channels = int(vector_channels)
        self.num_layers = int(layers)
        self.embedding = nn.Sequential(nn.Linear(2 * len(elements) + 1, hidden), nn.SiLU())
        self.layers = nn.ModuleList([
            MultiChannelEGNNLayer(hidden, vector_channels) for _ in range(layers)])
        self.attention_readout = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        self.vector_readout = nn.Linear(vector_channels, 2, bias=False)

    def _encode_vectors(self, scaled, types, weights_mask, features):
        # LearnedFrameEncoder.forward disables autocast before reaching here.
        batch, atoms, _ = scaled.shape
        h = self.embedding(features) * weights_mask
        vectors = scaled[:, :, None].expand(-1, -1, self.vector_channels, -1)
        pair_mask = weights_mask[..., 0, None] * weights_mask[:, None, :, 0]
        pair_mask = pair_mask * (~torch.eye(atoms, device=scaled.device, dtype=torch.bool))[None]
        degree = pair_mask.sum(2, keepdim=True).clamp_min(1.)
        for layer in self.layers:
            h, vectors = layer(h, vectors, weights_mask, pair_mask, degree)
        attention = self.attention_readout(h).masked_fill(~weights_mask.bool(), -torch.inf).softmax(1)
        node_vectors = self.vector_readout(vectors.transpose(-1, -2)).transpose(-1, -2)
        return (attention[..., None] * node_vectors).sum(1), attention
