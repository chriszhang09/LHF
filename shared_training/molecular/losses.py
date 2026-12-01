import torch


def sum_except_batch(x):
    return x.view(x.size(0), -1).sum(dim=-1)


def assert_correctly_masked(variable, node_mask):
    assert (variable * (1 - node_mask)).abs().sum().item() < 1e-08


def compute_loss_and_nll(
    args, generative_model, nodes_dist, x, h, node_mask, edge_mask, context
):
    bs, n_nodes, n_dims = x.size()
    if args.probabilistic_model in {"diffusion", "edm_diffusion"}:
        edge_mask = edge_mask.view(bs, n_nodes * n_nodes)
        assert_correctly_masked(x, node_mask)
        nll = generative_model(x, h, node_mask, edge_mask, context)
        N = node_mask.squeeze(2).sum(1).long()
        log_pN = nodes_dist.log_prob(N)
        assert nll.size() == log_pN.size()
        nll = nll - log_pN
        nll = nll.mean(0)
        reg_term = torch.tensor([0.0]).to(nll.device)
        mean_abs_z = 0.0
    elif args.probabilistic_model in {"jodo_diffusion"}:
        edge_mask = edge_mask.view(bs, n_nodes * n_nodes)
        assert_correctly_masked(x, node_mask)
        diffusion_loss = generative_model(x, h, node_mask, edge_mask, context).mean(0)
        nll = diffusion_loss
        reg_term = torch.tensor([0.0], device=nll.device)
        mean_abs_z = 0.0
    else:
        raise ValueError(args.probabilistic_model)
    return (nll, reg_term, mean_abs_z)
