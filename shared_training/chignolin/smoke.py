"""Run an offline CLN025 model check on random coordinates and a synthetic chain graph."""

import argparse
from types import SimpleNamespace

import numpy as np
import torch

from backbones.chignolin.model import create_model


BACKBONES = ("egnn", "painn", "ewald_painn", "equiformer_v1", "equiformer_v3")


def check(backbone, method):
    n = 93
    atom_ids = np.arange(n)
    topology = dict(
        atomic_numbers=np.resize([6, 7, 8], n),
        graph_distances=np.abs(atom_ids[:, None] - atom_ids),
    )
    args = SimpleNamespace(
        backbone=backbone,
        method=method,
        hidden=64 if "equiformer" in backbone else 16,
        layers=1,
        xscale=4.0,
        timesteps=8,
    )
    torch.manual_seed(200)
    model, _ = create_model(topology, args)
    positions = torch.randn(1, n, 3) * 5
    positions -= positions.mean(1, keepdim=True)
    mask = torch.ones(1, n, 1)
    features = dict(integer=model.fixed_integer, categorical=model.fixed_categorical)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss = model(positions, features, mask, None, None).mean()
    loss.backward()
    if not loss.isfinite():
        raise RuntimeError("Nonfinite training loss")
    if method == "lhf":
        gradient = model.frame_encoder.scores[0].weight.grad
        if gradient is None or not gradient.isfinite().all() or gradient.norm() == 0:
            raise RuntimeError("The denoising loss must update the clean frame encoder")
        torch.testing.assert_close(model._draw_rotation(mask)[0], torch.eye(3))
    optimizer.step()
    model.eval()
    with torch.no_grad():
        sample, _ = model.sample(1, n, mask, None, None)
    if sample.shape != positions.shape or not sample.isfinite().all():
        raise RuntimeError("Expected finite sampled physical coordinates")
    print(f"{backbone} / {method} passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BACKBONES + ("all",), default="egnn")
    parser.add_argument(
        "--method", choices=("base", "extra_edges", "lhf", "all"), default="lhf"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    backbones = BACKBONES if args.backbone == "all" else (args.backbone,)
    methods = ("base", "extra_edges", "lhf") if args.method == "all" else (args.method,)
    for backbone in backbones:
        for method in methods:
            check(backbone, method)


if __name__ == "__main__":
    main()
