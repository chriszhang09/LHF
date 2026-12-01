"""Generate diffusion samples and report coordinate-inferred and generated-graph quality."""

import argparse
from pathlib import Path

import torch

from shared_training.molecular import utils
from eval.molecular.checkpoint import (
    add_checkpoint_arguments,
    load_checkpoint,
    write_metrics,
)
from eval.molecular.metrics.molecular import molecular_metrics
from shared_training.molecular.sampling import sample
from eval.molecular.visualizer import save_xyz_file


@torch.no_grad()
def generate(
    args,
    device,
    model,
    nodes_dist,
    prop_dist,
    dataset_info,
    n_samples,
    batch_size,
    xyz_dir=None,
):
    if n_samples < 1 or batch_size < 1:
        raise ValueError("sample count and batch size must be positive")
    batches = {"one_hot": [], "x": [], "node_mask": []}
    for start in range(0, n_samples, batch_size):
        count = min(batch_size, n_samples - start)
        with utils.cuda_autocast(args, device):
            one_hot, charges, x, node_mask = sample(
                args,
                device,
                model,
                dataset_info,
                prop_dist=prop_dist,
                nodesxsample=nodes_dist.sample(count),
            )
        for name, value in [("one_hot", one_hot), ("x", x), ("node_mask", node_mask)]:
            batches[name].append(value.detach().cpu())
        if args.model == "jodo_joint_dgt":
            bonds = model.last_sampled_bond_orders
            if bonds is None:
                raise RuntimeError("JODO sampling did not decode chemical bonds")
            batches.setdefault("formal_charges", []).append(charges.detach().cpu())
            batches.setdefault("bond_orders", []).append(bonds.detach().cpu())
        if xyz_dir is not None:
            save_xyz_file(
                str(xyz_dir),
                one_hot,
                charges,
                x,
                dataset_info,
                id_from=start,
                name="molecule",
                node_mask=node_mask,
            )
        print(f"Generated {start + count}/{n_samples} molecules")
    return {name: torch.cat(values) for name, values in batches.items()}


def main(sample_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    add_checkpoint_arguments(parser)
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--batch_size_gen", type=int, default=32)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument(
        "--save_to_xyz", type=lambda v: v.lower() in {"true", "1"}, default=False
    )
    parser.add_argument("--xyz_output_dir", type=Path, default=None)
    parser.add_argument(
        "--save_generated_samples",
        action="store_true",
        help="accepted for compatibility; tensor samples are always saved",
    )
    parser.add_argument("--diffusion_steps_override", type=int, default=None)
    options = parser.parse_args()
    args, device, _, info, model, nodes_dist, prop_dist, _, checkpoint = (
        load_checkpoint(options)
    )
    if options.diffusion_steps_override is not None:
        steps = options.diffusion_steps_override
        if steps < 1:
            parser.error("--diffusion_steps_override must be positive")
        if args.probabilistic_model == "jodo_diffusion":
            model.diffusion_steps = steps
        else:
            if args.diffusion_noise_schedule == "learned":
                parser.error("a learned EDM schedule cannot change its number of steps")
            from backbones.molecular.diffusion.en_diffusion import PredefinedNoiseSchedule

            model.gamma = PredefinedNoiseSchedule(
                args.diffusion_noise_schedule,
                timesteps=steps,
                precision=args.diffusion_noise_precision,
            ).to(device)
            model.T = steps
    output_dir = options.output_dir or options.model_path / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    xyz_dir = (
        options.xyz_output_dir or output_dir / "xyz" if options.save_to_xyz else None
    )
    molecules = generate(
        args,
        device,
        model,
        nodes_dist,
        prop_dist,
        info,
        options.n_samples,
        options.batch_size_gen,
        xyz_dir,
    )
    metadata = {
        "dataset": args.dataset,
        "prior": args.prior,
        "frame_conditioning": args.frame_conditioning,
        "sampling_frame": "identity" if args.frame_conditioning == "lhf_gen" else args.prior,
        "seed": args.seed,
        "checkpoint": str(checkpoint),
        "n_samples": options.n_samples,
        "diffusion_steps": options.diffusion_steps_override or args.diffusion_steps,
    }
    archive = output_dir / "generated_samples.pt"
    temporary = archive.with_suffix(".pt.tmp")
    torch.save({"format_version": 1, **metadata, **molecules}, temporary)
    temporary.replace(archive)
    print(f"Saved samples to {archive}")
    if sample_only:
        return
    result = molecular_metrics(molecules, info)
    write_metrics(output_dir / "metrics.json", {**metadata, **result})


if __name__ == "__main__":
    main()
