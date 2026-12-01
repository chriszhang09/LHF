import numpy as np
import torch
import torch.nn.functional as F
from backbones.molecular.diffusion.utils import (
    assert_mean_zero_with_mask,
    assert_correctly_masked,
)
from eval.molecular.metrics.stability import check_stability


def rotate_chain(z):
    assert z.size(0) == 1
    z_h = z[:, :, 3:]
    n_steps = 30
    theta = 0.6 * np.pi / n_steps
    Qz = torch.tensor(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    ).float()
    Qx = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(theta), -np.sin(theta)],
            [0.0, np.sin(theta), np.cos(theta)],
        ]
    ).float()
    Qy = torch.tensor(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ]
    ).float()
    Q = torch.mm(torch.mm(Qz, Qx), Qy)
    Q = Q.to(z.device)
    results = []
    results.append(z)
    for i in range(n_steps):
        z_x = results[-1][:, :, :3]
        new_x = torch.matmul(z_x.view(-1, 3), Q.T).view(1, -1, 3)
        new_z = torch.cat([new_x, z_h], dim=2)
        results.append(new_z)
    results = torch.cat(results, dim=0)
    return results


def reverse_tensor(x):
    return x[torch.arange(x.size(0) - 1, -1, -1)]


def sample_chain(args, device, flow, n_tries, dataset_info, prop_dist=None):
    n_samples = 1
    if args.dataset.startswith("qm9"):
        n_nodes = 19
    elif args.dataset == "fmg_chiral":
        n_nodes = 16
    elif args.dataset in {"aib9", "chignolin"}:
        n_nodes = dataset_info["max_n_nodes"]
    elif args.dataset in {"geom", "geom_jodo"}:
        n_nodes = 44
    else:
        raise ValueError()
    if args.context_node_nf > 0:
        context = prop_dist.sample(n_nodes).unsqueeze(1).unsqueeze(0)
        context = context.repeat(1, n_nodes, 1).to(device)
    else:
        context = None
    node_mask = torch.ones(n_samples, n_nodes, 1).to(device)
    edge_mask = (1 - torch.eye(n_nodes)).unsqueeze(0)
    edge_mask = edge_mask.repeat(n_samples, 1, 1).view(-1, 1).to(device)
    if args.probabilistic_model in {"diffusion", "edm_diffusion", "jodo_diffusion"}:
        one_hot, charges, x = (None, None, None)
        for i in range(n_tries):
            keep_frames = min(
                100, getattr(flow, "T", getattr(flow, "diffusion_steps", 100))
            )
            chain = flow.sample_chain(
                n_samples,
                n_nodes,
                node_mask,
                edge_mask,
                context,
                keep_frames=keep_frames,
            )
            chain = reverse_tensor(chain)
            chain = torch.cat([chain, chain[-1:].repeat(10, 1, 1)], dim=0)
            x = chain[-1:, :, 0:3]
            num_classes = len(dataset_info["atom_decoder"])
            categorical_end = 3 + num_classes
            one_hot = chain[-1:, :, 3:categorical_end]
            one_hot = torch.argmax(one_hot, dim=2)
            atom_type = one_hot.squeeze(0).cpu().detach().numpy()
            x_squeeze = x.squeeze(0).cpu().detach().numpy()
            mol_stable = check_stability(x_squeeze, atom_type, dataset_info)[0]
            x = chain[:, :, 0:3]
            one_hot = chain[:, :, 3:categorical_end]
            one_hot = F.one_hot(torch.argmax(one_hot, dim=2), num_classes=num_classes)
            if args.include_charges:
                charges = torch.round(
                    chain[:, :, categorical_end : categorical_end + 1]
                ).long()
            else:
                charges = chain.new_zeros(
                    chain.size(0), chain.size(1), 0, dtype=torch.long
                )
            if mol_stable:
                print("Found stable molecule to visualize :)")
                break
            elif i == n_tries - 1:
                print("Did not find stable molecule, showing last sample.")
    else:
        raise ValueError
    return (one_hot, charges, x)


def sample(
    args,
    device,
    generative_model,
    dataset_info,
    prop_dist=None,
    nodesxsample=torch.tensor([10]),
    context=None,
    fix_noise=False,
):
    max_n_nodes = dataset_info["max_n_nodes"]
    assert int(torch.max(nodesxsample)) <= max_n_nodes
    batch_size = len(nodesxsample)
    node_mask = torch.zeros(batch_size, max_n_nodes)
    for i in range(batch_size):
        node_mask[i, 0 : nodesxsample[i]] = 1
    edge_mask = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
    diag_mask = ~torch.eye(edge_mask.size(1), dtype=torch.bool).unsqueeze(0)
    edge_mask *= diag_mask
    edge_mask = edge_mask.view(batch_size * max_n_nodes * max_n_nodes, 1).to(device)
    node_mask = node_mask.unsqueeze(2).to(device)
    if args.context_node_nf > 0:
        if context is None:
            context = prop_dist.sample_batch(nodesxsample)
        context = context.unsqueeze(1).repeat(1, max_n_nodes, 1).to(device) * node_mask
    else:
        context = None
    if args.probabilistic_model in {"diffusion", "edm_diffusion", "jodo_diffusion"}:
        x, h = generative_model.sample(
            batch_size, max_n_nodes, node_mask, edge_mask, context, fix_noise=fix_noise
        )
        assert_correctly_masked(x, node_mask)
        assert_mean_zero_with_mask(x, node_mask)
        one_hot = h["categorical"]
        charges = h["integer"]
        assert_correctly_masked(one_hot.float(), node_mask)
        if args.include_charges:
            assert_correctly_masked(charges.float(), node_mask)
    else:
        raise ValueError(args.probabilistic_model)
    return (one_hot, charges, x, node_mask)


def sample_sweep_conditional(
    args, device, generative_model, dataset_info, prop_dist, n_nodes=19, n_frames=100
):
    nodesxsample = torch.tensor([n_nodes] * n_frames)
    context = []
    for key in prop_dist.distributions:
        min_val, max_val = prop_dist.distributions[key][n_nodes]["params"]
        mean, mad = (
            prop_dist.normalizer[key]["mean"],
            prop_dist.normalizer[key]["mad"],
        )
        min_val = (min_val - mean) / mad
        max_val = (max_val - mean) / mad
        context_row = torch.tensor(np.linspace(min_val, max_val, n_frames)).unsqueeze(1)
        context.append(context_row)
    context = torch.cat(context, dim=1).float().to(device)
    one_hot, charges, x, node_mask = sample(
        args,
        device,
        generative_model,
        dataset_info,
        prop_dist,
        nodesxsample=nodesxsample,
        context=context,
        fix_noise=True,
    )
    return (one_hot, charges, x, node_mask)
