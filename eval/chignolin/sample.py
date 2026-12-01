"""Sample CLN025 conformations from an EMA checkpoint and score the ensemble."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from backbones.chignolin.model import create_model
from data.processing.chignolin import save_json, sha256
from .metrics import evaluate


def seed_noise(seed, device):
    """Seed the CPU and the selected CUDA device used to draw diffusion noise."""
    torch.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def sample_and_evaluate(model, count, batch_size, meta, out):
    out.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    chunks = []
    model.eval()
    with torch.no_grad():
        for offset in range(0, count, batch_size):
            b = min(batch_size, count - offset)
            mask = torch.ones(b, meta["n_atoms"], 1, device=device)
            x, _ = model.sample(b, meta["n_atoms"], mask, None, None)
            if not torch.isfinite(x).all():
                raise RuntimeError("Nonfinite generated coordinates")
            chunks.append(x.cpu().numpy())
    x = np.concatenate(chunks)
    np.save(out / "samples.npy", x)
    metrics = evaluate(x, meta)
    save_json(out / "metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, default=10042)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.count < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("count and batch size must be positive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device(args.device)
    config = checkpoint["config"]
    torch.set_num_threads(config["threads"])
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    batch_size = args.batch_size or config["sample_batch_size"]
    topology_path = args.data / "topology.json"
    if sha256(topology_path) != checkpoint["dataset_topology_sha256"]:
        raise ValueError("Prepared topology differs from the training checkpoint")
    meta = json.loads(topology_path.read_text())
    model, _ = create_model(meta, SimpleNamespace(**config))
    model.load_state_dict(checkpoint["ema"], strict=True)
    model.to(device)
    seed_noise(args.seed, device)
    sample_and_evaluate(model, args.count, batch_size, meta, args.out)


if __name__ == "__main__":
    main()
