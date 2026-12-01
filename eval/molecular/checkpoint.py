"""Shared checkpoint loading for diffusion sampling and held-out validation."""

import json
import math
import pickle
from pathlib import Path

import torch

from shared_training.molecular import utils
from data.loaders.molecular.metadata import get_dataset_info
from backbones.molecular.diffusion.config import normalize_diffusion_args
from data.loaders.molecular.dataset import retrieve_dataloaders
from backbones.molecular.model import get_model
from shared_training.molecular.context import compute_mean_mad


def add_checkpoint_arguments(parser):
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument(
        "--checkpoint_file",
        type=Path,
        default=None,
        help="checkpoint relative to model_path, or an absolute path",
    )
    parser.add_argument(
        "--datadir",
        type=str,
        default=None,
        help="override the dataset location saved in args.pickle",
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    parser.add_argument("--seed", "--seed_override", dest="seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)


def load_checkpoint(options, batch_size=32):
    with (options.model_path / "args.pickle").open("rb") as handle:
        args = normalize_diffusion_args(pickle.load(handle))
    device = torch.device(
        options.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    args.device, args.cuda, args.no_cuda = (
        str(device),
        device.type == "cuda",
        device.type != "cuda",
    )
    args.ddp = False
    args.dp = False
    args.rank, args.world_size, args.is_main_process = 0, 1, True
    args.seed = args.loader_seed = options.seed
    args.num_workers, args.batch_size = options.num_workers, batch_size
    args.num_valid = args.num_test = -1
    args.max_eval_batches = getattr(options, "max_batches", 0)
    args.n_report_steps = 100
    if options.datadir is not None:
        args.datadir = options.datadir
    for name, value in {
        "normalization_factor": 1,
        "aggregation_method": "sum",
        "augment_noise": 0.0,
        "conditioning": [],
        "filter_n_atoms": None,
    }.items():
        if not hasattr(args, name):
            setattr(args, name, value)
    utils.seed_everything(args)
    utils.configure_cuda(args, device)
    loaders, _ = retrieve_dataloaders(args)
    dataset_info = get_dataset_info(args.dataset, args.remove_h)
    model, nodes_dist, prop_dist = get_model(
        args, device, dataset_info, loaders["train"]
    )
    property_norms = None
    if prop_dist is not None:
        property_norms = compute_mean_mad(loaders, args.conditioning, args.dataset)
        prop_dist.set_normalizer(property_norms)
    filename = options.checkpoint_file or Path(
        "generative_model_ema.npy" if args.ema_decay > 0 else "generative_model.npy"
    )
    checkpoint = filename if filename.is_absolute() else options.model_path / filename
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True), strict=True
    )
    model.to(device).eval()
    return (
        args,
        device,
        loaders,
        dataset_info,
        model,
        nodes_dist,
        prop_dist,
        property_norms,
        checkpoint,
    )


def write_metrics(path, result):
    """Write portable JSON, using null for unavailable/non-finite metrics."""

    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(result), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    print(f"Saved metrics to {path}")
