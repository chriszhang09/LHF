from backbones.molecular.diffusion.config import normalize_diffusion_args
import torch
from torch.distributions.categorical import Categorical
import numpy as np
from backbones.molecular.egnn.models import EGNN_dynamics_QM9
from backbones.molecular.edm.backbone import FrameAugmentedEGNNDynamics
from backbones.molecular.diffusion.edm_direct_diffusion import (
    EnEDMFrameDiffusion,
    EnEDMGaussianDiffusion,
)
from backbones.molecular.diffusion.jodo_joint_diffusion import (
    EnJointJODOFrameDiffusion,
    EnJointJODOGaussianDiffusion,
)
from rdkit import Chem
from backbones.molecular.diffusion.clean_edm import EnLHFCleanFrameDiffusion
from backbones.molecular.diffusion.jodo_learned_frames import EnLHFCleanJointJODODiffusion
from backbones.molecular.diffusion.learned_frames import LearnedFrameEncoder
from backbones.molecular.diffusion.multichannel_frames import MultiChannelEGNNFrameEncoder


def _lhf_structure(args, dataset_info):
    if args.frame_conditioning == "haar":
        return EnEDMFrameDiffusion, {}
    if args.frame_conditioning != "lhf_gen":
        raise ValueError("Choose clean LHF or the backbone baseline.")
    elements = [1, 6, 7, 8, 9, 17, 35]
    atom_numbers = [Chem.GetPeriodicTable().GetAtomicNumber(symbol)
                    for symbol in dataset_info["atom_decoder"]]
    elements.extend(number for number in atom_numbers if number not in elements)
    common = dict(elements=elements, hidden=args.frame_hidden,
                  allow_fallback=not args.no_frame_fallback,
                  fallback_mode=args.frame_fallback_mode)
    if args.frame_encoder == "multichannel_egnn":
        encoder = MultiChannelEGNNFrameEncoder(layers=args.frame_encoder_layers,
                                               vector_channels=args.frame_vector_channels, **common)
    else:
        encoder = LearnedFrameEncoder(**common)
    kwargs = dict(frame_encoder=encoder, frame_regularization_weight=args.frame_regularization_weight)
    if args.dataset == "geom":
        kwargs["frame_atomic_numbers"] = atom_numbers
    return EnLHFCleanFrameDiffusion, kwargs


def get_model(args, device, dataset_info, dataloader_train):
    histogram = dataset_info["n_nodes"]
    if args.dataset == "geom_jodo":
        counts, frequencies = torch.unique(
            dataloader_train.dataset.num_atoms.long(), sorted=True, return_counts=True
        )
        histogram = dict(zip(counts.tolist(), frequencies.tolist()))
    in_node_nf = len(dataset_info["atom_decoder"]) + int(args.include_charges)
    aggregation_method = getattr(args, "aggregation_method", "sum")
    normalize_diffusion_args(args)
    prior = args.prior
    if args.model not in {"egnn_dynamics", "jodo_joint_dgt"}:
        raise ValueError("only EDM egnn_dynamics and JODO jodo_joint_dgt are supported")
    if (args.probabilistic_model == "jodo_diffusion") != (
        args.model == "jodo_joint_dgt"
    ):
        raise ValueError(
            "jodo_diffusion requires jodo_joint_dgt; EDM requires egnn_dynamics"
        )
    nodes_dist = DistributionNodes(histogram)
    prop_dist = None
    if len(args.conditioning) > 0:
        prop_dist = DistributionProperty(dataloader_train, args.conditioning)
    if args.probabilistic_model == "jodo_diffusion":
        from backbones.molecular.jodo.backbone import (
            FrameAugmentedUpstreamJointJODODynamics,
            UpstreamJointJODODynamics,
        )
        dynamics_class = (
            UpstreamJointJODODynamics
            if prior == "gaussian"
            else FrameAugmentedUpstreamJointJODODynamics
        )
        dynamics = dynamics_class(
            generated_node_nf=in_node_nf,
            context_node_nf=args.context_node_nf,
            n_dims=3,
            hidden_nf=args.nf,
            n_layers=args.n_layers,
            n_heads=getattr(args, "jodo_heads", 16),
            edge_nf=getattr(args, "jodo_edge_nf", None),
            distance_nf=getattr(args, "jodo_distance_nf", None),
            dropout=getattr(args, "jodo_dropout", 0.1),
            mlp_ratio=getattr(args, "jodo_mlp_ratio", 2),
            spatial_cutoff=getattr(args, "jodo_spatial_cutoff", 3.0),
            edge_state_nf=3 if getattr(args, "dataset", None) == "geom_jodo" else 2,
            self_condition=getattr(args, "jodo_self_condition", True),
            **(
                {
                    "fully_connect_frame_nodes": getattr(
                        args, "jodo_frame_fully_connected", True
                    )
                }
                if prior != "gaussian"
                else {}
            ),
            frame_coordinate_only=(
                prior != "gaussian"
                and getattr(args, "jodo_frame_coordinate_only", False)
            ),
            log_snr_time=True,
            pred_data=True,
        )
        diffusion_class = (
            EnJointJODOGaussianDiffusion
            if prior == "gaussian"
            else EnJointJODOFrameDiffusion
        )
        frame_kwargs = {}
        if prior != "gaussian":
            frame_kwargs = {
                "frame_scale": getattr(args, "frame_scale", 2.0),
                "atom_noise_scale": getattr(args, "frame_atom_noise_scale", 1.0),
                "frame_group": "o3" if prior == "o3_frame" else "so3",
                "rotate_physical_by_frame": bool(
                    getattr(args, "rotate_coordinates_by_frame", False)
                ),
            }
            if args.frame_conditioning == 'lhf_gen':
                # Share the clean encoder vocabulary with EDM; JODO's wrapper
                # maps categorical labels to atomic numbers, not formal charge.
                _, learned_kwargs = _lhf_structure(args, dataset_info)
                diffusion_class = EnLHFCleanJointJODODiffusion
                frame_kwargs.update(learned_kwargs, atom_decoder=dataset_info['atom_decoder'])
        diffusion = diffusion_class(
            dynamics=dynamics,
            in_node_nf=in_node_nf,
            n_dims=3,
            norm_values=args.normalize_factors,
            include_charges=args.include_charges,
            diffusion_steps=getattr(args, "diffusion_steps", 1000),
            training_time_epsilon=getattr(args, "jodo_training_time_eps", 1e-05),
            sampling_time_epsilon=getattr(args, "jodo_sampling_time_eps", 0.001),
            noise_align=getattr(args, "jodo_noise_align", True),
            self_condition=getattr(args, "jodo_self_condition", True),
            edge_loss_weight=getattr(args, "jodo_edge_loss_weight", 0.1),
            edge_norm=getattr(args, "jodo_edge_norm", 1.0),
            reduce_mean=getattr(args, "jodo_reduce_mean", False),
            **frame_kwargs,
        )
        return (diffusion, nodes_dist, prop_dist)
    if args.probabilistic_model == "edm_diffusion":
        if prior == "gaussian":
            dynamics = EGNN_dynamics_QM9(
                in_node_nf=in_node_nf + 1,
                context_node_nf=args.context_node_nf,
                n_dims=3,
                hidden_nf=args.nf,
                device=device,
                act_fn=torch.nn.SiLU(),
                n_layers=args.n_layers,
                attention=args.attention,
                condition_time=True,
                tanh=args.tanh,
                mode="egnn_dynamics",
                norm_constant=args.norm_constant,
                inv_sublayers=args.inv_sublayers,
                sin_embedding=args.sin_embedding,
                normalization_factor=args.normalization_factor,
                aggregation_method=aggregation_method,
                reflection_equiv=getattr(args, "reflection_equiv", True),
            )
            diffusion_class = EnEDMGaussianDiffusion
            frame_kwargs = {}
        else:
            dynamics = FrameAugmentedEGNNDynamics(
                generated_node_nf=in_node_nf,
                context_node_nf=args.context_node_nf,
                n_dims=3,
                hidden_nf=args.nf,
                device=device,
                n_layers=args.n_layers,
                attention=args.attention,
                tanh=args.tanh,
                norm_constant=args.norm_constant,
                inv_sublayers=args.inv_sublayers,
                sin_embedding=args.sin_embedding,
                normalization_factor=args.normalization_factor,
                aggregation_method=aggregation_method,
            )
            diffusion_class, learned_kwargs = _lhf_structure(args, dataset_info)
            rotate_physical_by_frame = getattr(
                args, "rotate_coordinates_by_frame", None
            )
            if rotate_physical_by_frame is None:
                rotate_physical_by_frame = False
            frame_kwargs = {
                "frame_scale": getattr(args, "frame_scale", 2.0),
                "atom_noise_scale": getattr(args, "frame_atom_noise_scale", 1.0),
                "frame_group": "o3" if prior == "o3_frame" else "so3",
                "rotate_physical_by_frame": rotate_physical_by_frame,
                **learned_kwargs,
            }
        diffusion = diffusion_class(
            dynamics=dynamics,
            in_node_nf=in_node_nf,
            n_dims=3,
            timesteps=getattr(args, "diffusion_steps", 1000),
            parametrization="eps",
            noise_schedule=getattr(args, "diffusion_noise_schedule", "polynomial_2"),
            noise_precision=getattr(args, "diffusion_noise_precision", 1e-05),
            loss_type=getattr(args, "diffusion_loss_type", "l2"),
            norm_values=args.normalize_factors,
            norm_biases=(None, 0.0, 0.0),
            include_charges=args.include_charges,
            **frame_kwargs,
        )
        return (diffusion, nodes_dist, prop_dist)
def get_optim(args, generative_model):
    kwargs = {"lr": args.lr, "amsgrad": True, "weight_decay": 1e-12}
    if getattr(args, "fused_optimizer", False) and (
        not getattr(args, "deterministic", False)
    ):
        if not getattr(args, "cuda", False):
            raise ValueError("--fused_optimizer requires CUDA")
        kwargs["fused"] = True
    optim = torch.optim.AdamW(generative_model.parameters(), **kwargs)
    for group in optim.param_groups:
        group.setdefault("initial_lr", group["lr"])
    return optim


class DistributionNodes:

    def __init__(self, histogram):
        self.n_nodes = []
        prob = []
        self.keys = {}
        for i, nodes in enumerate(histogram):
            self.n_nodes.append(nodes)
            self.keys[nodes] = i
            prob.append(histogram[nodes])
        self.n_nodes = torch.tensor(self.n_nodes)
        prob = np.array(prob)
        prob = prob / np.sum(prob)
        self.prob = torch.from_numpy(prob).float()
        entropy = torch.sum(self.prob * torch.log(self.prob + 1e-30))
        print("Entropy of n_nodes: H[N]", entropy.item())
        self.m = Categorical(torch.tensor(prob))

    def sample(self, n_samples=1):
        idx = self.m.sample((n_samples,))
        return self.n_nodes[idx]

    def log_prob(self, batch_n_nodes):
        assert len(batch_n_nodes.size()) == 1
        idcs = [self.keys[i.item()] for i in batch_n_nodes]
        idcs = torch.tensor(idcs).to(batch_n_nodes.device)
        log_p = torch.log(self.prob + 1e-30)
        log_p = log_p.to(batch_n_nodes.device)
        log_probs = log_p[idcs]
        return log_probs


class DistributionProperty:

    def __init__(self, dataloader, properties, num_bins=1000, normalizer=None):
        self.num_bins = num_bins
        self.distributions = {}
        self.properties = properties
        for prop in properties:
            self.distributions[prop] = {}
            self._create_prob_dist(
                dataloader.dataset.data["num_atoms"],
                dataloader.dataset.data[prop],
                self.distributions[prop],
            )
        self.normalizer = normalizer

    def set_normalizer(self, normalizer):
        self.normalizer = normalizer

    def _create_prob_dist(self, nodes_arr, values, distribution):
        min_nodes, max_nodes = (torch.min(nodes_arr), torch.max(nodes_arr))
        for n_nodes in range(int(min_nodes), int(max_nodes) + 1):
            idxs = nodes_arr == n_nodes
            values_filtered = values[idxs]
            if len(values_filtered) > 0:
                probs, params = self._create_prob_given_nodes(values_filtered)
                distribution[n_nodes] = {"probs": probs, "params": params}

    def _create_prob_given_nodes(self, values):
        n_bins = self.num_bins
        prop_min, prop_max = (torch.min(values), torch.max(values))
        prop_range = prop_max - prop_min + 1e-12
        histogram = torch.zeros(n_bins)
        for val in values:
            i = int((val - prop_min) / prop_range * n_bins)
            if i == n_bins:
                i = n_bins - 1
            histogram[i] += 1
        probs = histogram / torch.sum(histogram)
        probs = Categorical(torch.tensor(probs))
        params = [prop_min, prop_max]
        return (probs, params)

    def normalize_tensor(self, tensor, prop):
        assert self.normalizer is not None
        mean = self.normalizer[prop]["mean"]
        mad = self.normalizer[prop]["mad"]
        return (tensor - mean) / mad

    def sample(self, n_nodes=19):
        vals = []
        for prop in self.properties:
            dist = self.distributions[prop][n_nodes]
            idx = dist["probs"].sample((1,))
            val = self._idx2value(idx, dist["params"], len(dist["probs"].probs))
            val = self.normalize_tensor(val, prop)
            vals.append(val)
        vals = torch.cat(vals)
        return vals

    def sample_batch(self, nodesxsample):
        vals = []
        for n_nodes in nodesxsample:
            vals.append(self.sample(int(n_nodes)).unsqueeze(0))
        vals = torch.cat(vals, dim=0)
        return vals

    def _idx2value(self, idx, params, n_bins):
        prop_range = params[1] - params[0]
        left = float(idx) / n_bins * prop_range + params[0]
        right = float(idx + 1) / n_bins * prop_range + params[0]
        val = torch.rand(1) * (right - left) + left
        return val
