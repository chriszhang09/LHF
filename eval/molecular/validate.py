"""Compute held-out validation/test objectives without generating molecules."""

import argparse
from pathlib import Path
import sys


import torch

from eval.molecular.checkpoint import (
    add_checkpoint_arguments,
    load_checkpoint,
    write_metrics,
)
from shared_training.molecular.loops import test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_checkpoint_arguments(parser)
    parser.add_argument("--split", choices=["valid", "test", "both"], default="both")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--max_batches", type=int, default=0, help="0 evaluates every batch"
    )
    parser.add_argument("--output", type=Path, default=None)
    options = parser.parse_args()
    if options.batch_size < 1 or options.max_batches < 0:
        parser.error("batch_size must be positive and max_batches must be non-negative")
    args, device, loaders, info, model, nodes_dist, _, norms, checkpoint = (
        load_checkpoint(options, options.batch_size)
    )
    if args.chiral_prior_fold:
        parser.error(
            "the terminal prior-fold diagnostic has no matched held-out likelihood"
        )
    splits = ["valid", "test"] if options.split == "both" else [options.split]
    scores = {}
    for split in splits:
        loader = loaders.get(split, loaders.get("val") if split == "valid" else None)
        if loader is None or len(loader) == 0:
            raise ValueError(f"No examples in the {split} split")
        scores[split] = test(
            args,
            loader,
            0,
            model,
            device,
            torch.float32,
            norms,
            nodes_dist,
            partition=split,
            dataset_info=info,
        )
    objective = (
        "jodo_denoising_loss"
        if args.probabilistic_model == "jodo_diffusion"
        else "edm_negative_elbo_with_node_count"
    )
    result = {
        "checkpoint": str(checkpoint),
        "dataset": args.dataset,
        "prior": args.prior,
        "seed": args.seed,
        "objective": objective,
        "max_batches": options.max_batches,
        "scores": scores,
    }
    write_metrics(
        options.output or options.model_path / "eval" / "validation.json", result
    )


if __name__ == "__main__":
    main()
