"""Coordinate-only diffusion for the five CLN025 backbone experiments."""

import numpy as np
import torch

from .chemical_edges import matched_physical_graph
from .diffusion.coordinate_diffusion import EnAIB9CoordinateFrameDiffusion
from .diffusion.encoder import CleanLHFEncoder
from .diffusion.gaussian_diffusion import EnAIB9CoordinateGaussianDiffusion
from .egnn import SparseCoordinateDynamics


class VelocityHead:
    """Convert a velocity prediction to the EDM epsilon parameterization."""

    def phi(self, state, time, node_mask, edge_mask, context):
        output = super().phi(state, time, node_mask, edge_mask, context)
        gamma = self.gamma(time)
        return self.sigma(gamma, state) * state + self.alpha(gamma, state) * output

    def augmented_edge_mask(self, node_mask):
        return None


class LogSNRConditioning:
    def phi(self, state, time, node_mask, edge_mask, context):
        with self.dynamics.condition_on_log_snr(-self.gamma(time)):
            return super().phi(state, time, node_mask, edge_mask, context)


class LearnedFrame:
    def __init__(self, *args, frame_encoder, **kwargs):
        super().__init__(*args, **kwargs)
        self.frame_encoder = frame_encoder
        self._clean_frame = None

    def _draw_rotation(self, node_mask, fixed=False):
        if self._clean_frame is not None:
            return self._clean_frame
        # Fix the frame once per reverse trajectory (identity-frame sampler).
        return torch.eye(3, dtype=node_mask.dtype, device=node_mask.device).expand(
            len(node_mask), -1, -1
        )

    def forward(self, x, h, node_mask=None, edge_mask=None, context=None):
        if self._clean_frame is not None:
            raise RuntimeError("Nested losses are unsupported")
        z = self.fixed_integer.expand(len(x), -1, -1)[..., 0]
        self._clean_frame = self.frame_encoder(x, z, node_mask)
        try:
            return super().forward(x, h, node_mask, edge_mask, context)
        finally:
            self._clean_frame = None


class EGNNBase(VelocityHead, EnAIB9CoordinateGaussianDiffusion):
    pass


class EGNNLHF(LearnedFrame, VelocityHead, EnAIB9CoordinateFrameDiffusion):
    pass


class RadiusBase(VelocityHead, LogSNRConditioning, EnAIB9CoordinateGaussianDiffusion):
    pass


class RadiusLHF(
    LearnedFrame, VelocityHead, LogSNRConditioning, EnAIB9CoordinateFrameDiffusion
):
    pass


def create_model(meta, args):
    z = np.asarray(meta["atomic_numbers"])
    n = len(z)
    if n != 93 or not set(z).issubset({6, 7, 8}):
        raise ValueError("Expected 93 CLN025 heavy atoms (C/N/O)")
    distance = np.asarray(meta["graph_distances"])
    cat = torch.tensor(np.eye(3)[np.searchsorted([6, 7, 8], z)], dtype=torch.float32)
    degrees = torch.tensor((distance == 1).sum(1)[:, None] / 4, dtype=torch.float32)
    static = torch.cat([cat, degrees, torch.eye(n)], dim=-1)
    framed = args.method == "lhf"
    extra = args.method == "extra_edges"
    if args.method not in {"base", "extra_edges", "lhf"}:
        raise ValueError(f"Unknown method {args.method}")
    if args.backbone == "egnn":
        physical = (
            matched_physical_graph(distance, 6 * n + 6)
            if extra
            else (distance > 0) & (distance <= 2)
        )
        size = n + 3 * framed
        adjacency = np.ones((size, size), dtype=bool)
        adjacency[:n, :n] = physical
        np.fill_diagonal(adjacency, False)
        edges = np.argwhere(adjacency)
        hops = np.zeros((size, size), dtype=int)
        hops[:n, :n] = distance
        hop = hops[edges[:, 0], edges[:, 1]]
        dynamics = SparseCoordinateDynamics(
            static,
            edges,
            framed,
            args.hidden,
            args.layers,
            np.stack([hop == 1, hop == 2], axis=-1),
        )
        wrapper = EGNNLHF if framed else EGNNBase
    else:
        options = dict(
            xscale=args.xscale,
            hidden_nf=args.hidden,
            n_layers=args.layers,
            use_frame_nodes=framed,
            extra_edges=extra,
        )
        if args.backbone in {"painn", "ewald_painn"}:
            from .painn import EwaldPaiNNDynamics

            dynamics = EwaldPaiNNDynamics(
                static, use_ewald=args.backbone == "ewald_painn", **options
            )
        elif args.backbone == "equiformer_v1":
            from .equiformer_v1 import EquiformerDynamics

            dynamics = EquiformerDynamics(static, symmetry="e3", **options)
        elif args.backbone == "equiformer_v3":
            from .equiformer_v3 import EquiformerDynamics

            dynamics = EquiformerDynamics(static, symmetry="se3", **options)
            dynamics.register_buffer(
                "atomic_numbers", torch.as_tensor(z, dtype=torch.long)
            )
        else:
            raise ValueError(f"Unknown backbone {args.backbone}")
        wrapper = RadiusLHF if framed else RadiusBase
    frame_options = {}
    if framed:
        encoder = CleanLHFEncoder(hidden=64)
        if args.backbone.startswith("equiformer"):
            encoder.scores[-1].bias.requires_grad_(False)
        frame_options = dict(
            frame_encoder=encoder,
            frame_scale=2.0,
            frame_group="so3",
            rotate_physical_by_frame=False,
        )
    model = wrapper(
        dynamics=dynamics,
        fixed_categorical=cat,
        fixed_integer=torch.tensor(z[:, None]),
        timesteps=args.timesteps,
        noise_schedule="polynomial_2",
        noise_precision=1e-5,
        loss_type="l2",
        norm_values=(args.xscale, 1.0, 1.0),
        **frame_options,
    )
    model.random_so3_augmentation = (
        False  # One proper rotation is drawn in the training loop.
    )
    if args.backbone == "egnn":
        model.register_buffer("graph_edges", torch.as_tensor(edges, dtype=torch.long))
    return model, dict(
        backbone=args.backbone,
        method=args.method,
        physical_nodes=n,
        virtual_nodes=3 * framed,
        extra_physical_edges=(6 * n + 6) * extra,
        auxiliary_edges=(6 * n + 6) * framed,
        parameters=sum(p.numel() for p in model.parameters()),
    )
